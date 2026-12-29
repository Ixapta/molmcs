import json
import random
from itertools import product
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

from pytest import fixture, raises

from molmcs import *
from molmcs.chem_graph import *

P, C, O, R = parse_smiles_subset, V5Config, V5Objective, RingPolicy
answer = attrgetter("num_bonds", "num_atoms", "atom_pairs", "bond_pairs")
NATIVE = Path(__file__).resolve().parents[1] / "native/v5"
STRESS, CAGE = build_symmetry_stress_suite(), "C12C3C1C23"
PAIRS = [(r.left, r.right) for r in (*STRESS, *build_fep_suite(), *build_chembl_mmp_suite())]
SMALL = [P(s) for s in (
    "C1CC1 CC(C)C c1ccccc1 C=CC=CC=C C1CC2CC12 Cc1ccncc1 CC1CC1C=O C1CC1C1CC1 [2H]OC1=CCC1 "
    "CC(=O)NC=C C1CC1.CCO [13CH3]C(C)(N)C#N c1ccoc1C C1C2CC1C2 CN(C)C(F)=O").split()]


@fixture(scope="module")
def library():
    return build_v5_library()


def test_optima_match_the_reference_in_every_mode(library):
    rng, counted = random.Random(8645), 0
    for modes in product(V5AtomCompare, [*V5BondCompare][1:], O, R, ValencePolicy):
        atom, bond, objective, ring, valence = modes
        split = objective is O.MCES_DISCONNECTED
        rules = normalize_config(McsConfig(
            atomCompare=AtomCompare(atom), bondCompare=BondCompare(bond.removesuffix("_compat")),
            ringMatchesRingOnly=[*RuleMode][ring is not R.RELAXED],
            completeRingsOnly=[*RuleMode][ring is R.COMPLETE_RINGS],
            matchValences=RuleMode(valence),
            mces=[*ObjectiveMode][split], connected=[*Connectivity][split]))
        for left, right in (rng.sample(SMALL, 2) for _ in range(3)):
            known = (solve_reference_mces if split else solve_reference_mcs)(
                left, right, rules, 20_000)
            if known.status.name != "OPTIMAL":
                continue
            counted += 1
            found = solve_v5_pair(left, right, C(*modes), library_path=library)
            assert answer(found)[:len(known.value)] == known.value
            image, kept = dict(found.atom_pairs), [left.bonds[x] for x, _ in found.bond_pairs]
            assert [{image[a], image[b]} for a, b in kept] == [
                {*right.bonds[y]} for _, y in found.bond_pairs]
            assert verify_chemical_bijection(left, right, found.atom_pairs, kept, rules).valid
    assert counted > 500


def test_batches_ignore_threads_and_certify_embeddings():
    for objective in O:
        config = C(objective=objective, bond_compare=V5BondCompare.ORDER_EXACT)
        one, two = (solve_v5_batch(PAIRS, config, threads=n) for n in (1, 2))
        assert [*map(answer, one)] == [*map(answer, two)]
        for record, result in zip(STRESS, one):
            assert not record.embedding or result.num_bonds == len(record.left.bonds)
            assert not result.timed_out
    # It takes 25 if greedy starts search in full.
    config = C(objective=O.MCES_DISCONNECTED, bond_compare=V5BondCompare.ORDER_COMPAT)
    assert solve_v5_pair(P("CC=CC"), P("CCc1ccccc1CC"), config).nodes_visited < 16


def test_cmake_build_and_witness(library, tmp_path):
    before, run = {*NATIVE.iterdir()}, v5_engine._run
    log = run("cmake", "-S", str(NATIVE), "-B", str(tmp_path))
    log += run("cmake", "--build", str(tmp_path), "--target", "molmcs_v5")
    assert "warning" not in log.lower() and {*NATIVE.iterdir()} == before
    built = tmp_path / "libmolmcs_v5.so"
    assert load_v5_engine(built).name == load_v5_engine(library).name == "v5_linesplit_champion"

    witness = []
    for left, right, objective, bonds in [
        ("c1ccccc1", "CCCCCC", O.FMCS_CONNECTED, 5), ("c1ccccc1", "C=CC=CC=C", O.FMCS_CONNECTED, 1),
        *(("C1CC1", "CC(C)C", objective, 2) for objective in O),
        # 192 bonds, three per atom: the central C-C is lost.
        ("CC(C)(C)C(C)(C)C", ".".join([CAGE] * 32), O.MCES_DISCONNECTED, 6),
    ]:
        pair, config = (P(left), P(right)), C(objective=objective)
        found = solve_v5_pair(*pair, config, library_path=built)
        assert found.num_bonds == bonds
        assert answer(found) == answer(*solve_v5_batch([pair], config))
        witness.append([left, right, objective, *answer(found)])
    (tmp_path / "witness.json").write_text(json.dumps(witness))


def test_duck_typed_molecules():
    def view(**values):
        return SimpleNamespace(**{k: lambda v=v: v for k, v in values.items()})
    atom = view(GetAtomicNum=6, GetTotalValence=4, GetIsotope=0, IsInRing=0, GetIsAromatic=0)
    bond = view(GetBeginAtomIdx=0, GetEndAtomIdx=1, GetBondType=1, IsInRing=0)
    assert solve_v5_pair(view(GetAtoms=[atom] * 2, GetBonds=[bond]), P("CCO")).num_bonds == 1


def test_invalid_input_fails_closed():
    small = P("CC")
    for big in P("C" * 129), P(CAGE * 32):  # 129 atoms, 223 bonds
        with raises(ValueError):
            solve_v5_pair(small, big)
    for threads in 0, 65:
        with raises(ValueError):
            solve_v5_batch([(small, small)], threads=threads)
    with raises(ValueError):
        C(timeout_ns=-1)
    for field in vars(C()):
        with raises(TypeError):
            C(**{field: "bogus"})
    with raises(TypeError):
        solve_v5_pair("CC", small)
    assert __version__ == "0.1.0" and V5Engine and solve_mcs
