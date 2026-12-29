import hashlib
import json
import random
import sys
from dataclasses import replace

import pytest

import molmcs as package
from molmcs.benchmark_suite import *
from molmcs.bijection_oracle import *
from molmcs.chem_graph import *
from molmcs.bench_contract import *

P, C = parse_smiles_subset, McsConfig
ON, FREE = RuleMode.STRICT, Connectivity.FRAGMENTED
BASE, RINGS, CHIRAL = C(), C(completeRingsOnly=ON), C(matchChiralTag=ON)
VALENCE, MCES = C(matchValences=ON), C(mces=ObjectiveMode.EDGE_SUBGRAPH)
INDUCED = C(mces=ObjectiveMode.INDUCED_ATOMS)
EXACT = replace(INDUCED, bondCompare=BondCompare.ORDER_EXACT)
LEFT, RIGHT = "C[C@H](N)O", "C[C@@H](N)O"


def _reason(function, *args):
    with pytest.raises(ValueError) as caught:
        function(*args)
    return caught.value.reason.value


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _component(start, edges):
    seen = {start}
    for _ in edges:
        seen |= {atom for edge in edges if seen & set(edge) for atom in edge}
    return frozenset(seen)


def test_suites_codec_rings_and_containment():
    suites, again = (
        (build_fep_suite(), build_chembl_mmp_suite(), build_symmetry_stress_suite()) for _ in "ab"
    )
    assert [*map(suite_digest, suites)] == [*map(suite_digest, again)]
    assert [len({r.stratum for r in suite}) for suite in suites] == [8, 36, 5]
    origins = [" ".join({r.provenance for r in suite}) for suite in suites]
    assert origins == ["representative_reconstruction", "generated", "generated"]
    for g in {g for suite in suites for r in suite for g in (r.left, r.right)}:
        data = encode_graph(g)
        assert decode_graph(data) == g and encode_graph(decode_graph(data)) == data
        parts = {_component(atom, g.bonds) for atom in range(len(g.atoms))}
        assert len(g.rings.basis) == len(g.bonds) - len(g.atoms) + len(parts)
    for r in suites[2]:  # a verified full embedding attains min(|E1|, |E2|)
        pairs = [*enumerate(r.embedding)]
        assert verify_chemical_bijection(r.left, r.right, pairs, r.left.bonds, BASE).valid
        assert len(r.left.bonds) <= len(r.right.bonds)


def test_rejections_are_typed():
    cases = {"": "empty", "C*": "token", "C/C=C/C": "token", "[Xx]": "bracket", "C(C": "branch",
             "C1CC": "ring_closure", "CC=": "dangling_bond", "CC(C)(C)(C)C": "valence",
             "cc": "aromatic", "[C@H2](C)C": "stereo", "C12CC12": "bond_field"}
    assert {text: _reason(P, text) for text in cases} == cases
    data = encode_graph(P(LEFT))
    assert {_reason(decode_graph, data[:n]) for n in range(len(data))} == {"truncated"}
    swapped = data[:-18] + data[-13:-8] + data[-18:-13]
    swapped += hashlib.sha256(swapped).digest()[:8]
    broken = [data + b"x", b"X" + data[1:], data[:4] + b"\t" + data[5:], data[:-1] + b"\0", swapped]
    reasons = ["trailing", "magic", "version", "checksum", "noncanonical"]
    assert [_reason(decode_graph, item) for item in broken] == reasons


def test_ring_perception():
    cases = {"c1ccccc1": [6], "c1ccc2ccccc2c1": [6, 6], "C1CCC2(C1)CCCCC2": [5, 6],
             "C1CC2CCC1C2": [5, 5], "C12C3C4C1C5C2C3C45": [4] * 5}
    for text, sizes in cases.items():
        g, tailed = P(text), P(text + "CC")
        assert [ring.bit_count() for ring in g.rings.basis] == sizes
        assert g.rings.bond_mask == 2 ** len(g.bonds) - 1
        assert perceive_rings(len(tailed.atoms), tailed.bonds).bond_mask.bit_count() == len(g.bonds)
    assert len(g.rings.relevant) == 6  # every cube face; a basis holds five


A, B, ANY = atoms_compatible, bonds_compatible, AtomCompare.ANY
TAG, CYCLES = "[C@H](C)(N)O", "C1CC1 C1CCC1"


@pytest.mark.parametrize(("check", "config", "accepted", "rejected"), [
    (A, BASE, f"C [13CH4], N [NH4+], C {TAG}, C1CC1 C", "C N"),
    (A, C(ANY), "C [H], C N", ""),
    (A, C(ANY, matchValences=ON), "N NC", "C N, N [NH4+]"),
    (A, C(AtomCompare.ISOTOPES), "C N", "C [13CH4]"),
    (A, C(AtomCompare.ANY_HEAVY), "C N", "C [H]"),
    (A, CHIRAL, f"{TAG} {TAG}", f"C {TAG}"),
    (A, C(ringMatchesRingOnly=ON), CYCLES, "C1CC1 C"),
    (A, RINGS, CYCLES, "C1CC1 C"),
    (B, BASE, "c1ccccc1 CC, c1ccccc1 C=C, C1CC1 CC", "CC C=C, c1ccccc1 C#C"),
    (B, C(bondCompare=BondCompare.ANY), "CC C#C", ""),
    (B, C(ANY, BondCompare.ANY, ON), "CC C#C", "C1CC1 CC"),
    (B, C(bondCompare=BondCompare.ORDER_EXACT), "CC CC", "c1ccccc1 CC, c1ccccc1 C=C"),
    (B, RINGS, CYCLES, "C1CC1 CC"),
])
def test_predicate_matrix(check, config, accepted, rejected):
    for pairs, expected in ((accepted, True), (rejected, False)):
        for pair in filter(None, pairs.split(", ")):
            left, right = map(P, pair.split())
            assert check(left, 0, right, 0, config) is expected


@pytest.mark.parametrize(("case", "config", "fault"), [
    ("CCC CCC 012 01 12", BASE, ""),
    ("CCC CCC 010 01 12", BASE, "duplicate_target"),
    ("CCC CCC 0123 01 12", BASE, "index_range"),
    ("CCC CCO 012 01 12", BASE, "atom_type"),
    ("CCC CC=C 012 01 12", BASE, "bond_type"),
    ("C1CC1 CCC 012 01 12", BASE, ""),
    ("C1CC1 CCC 012 01 02 12", BASE, "missing_bond"),
    ("C1CC1 CCC 012 01 12", INDUCED, "not_induced"),
    ("CCC C1CC1 012 01 12", INDUCED, "not_induced"),
    ("CC.CC CCCC 0123 01 23", BASE, "disconnected"),
    ("CC.CC CCCC 0123 01 23", MCES, ""),
    ("C C 0", BASE, ""),
    ("C C 0", MCES, "isolated_atom"),
    ("CC.CC CCCC 0123 01 23", C(connected=FREE), ""),
    ("CC.C CCC 012 01", C(connected=FREE), "isolated_atom"),
    ("C1CCCC1 C1CC1 01201 01 12 23 34 04", RINGS, "duplicate_target"),
    ("C1CC1 C1CC1 012 01 02 12", RINGS, ""),
    ("C1CC1 C1CC1 012 01 12", RINGS, "open_ring"),
    (f"{LEFT} {LEFT} 0123 01 12 13", CHIRAL, ""),
    (f"{LEFT} {RIGHT} 0123 01 12 13", BASE, ""),
    (f"{LEFT} {RIGHT} 0123 01 12 13", CHIRAL, "chiral_parity"),
    ("CN CN 01 01", VALENCE, ""),
    ("CN C[NH3+] 01 01", VALENCE, "valence"),
])
def test_single_fault_mutations(case, config, fault):
    left, right, targets, *bonds = case.split()
    pairs, bonds = [*enumerate(map(int, targets))], [tuple(map(int, bond)) for bond in bonds]
    verdict = verify_chemical_bijection(P(left), P(right), pairs, bonds, config)
    assert (verdict.valid, " ".join(verdict.faults)) == (not fault, fault)


def test_verifier_work_is_linear():
    for unit in ("C", "C1CC(CC1)", "c1ccc(cc1)"):
        for g in (P(unit * n) for n in (2, 4, 8, 16)):
            pairs = [(i, i) for i, _ in enumerate(g.atoms)]
            for config in (RINGS, CHIRAL, INDUCED):
                verdict = verify_chemical_bijection(g, g, pairs, g.bonds, config)
                assert verdict.valid and verdict.work <= 12 * (len(g.atoms) + len(g.bonds))


def _score(g, h, config, image):
    target = {frozenset(pair): j for j, pair in enumerate(h.bonds)}
    kept = {i: target.get(frozenset(map(image.get, pair))) for i, pair in enumerate(g.bonds)}
    kept = {i: j for i, j in kept.items() if j is not None and bonds_compatible(g, i, h, j, config)}
    if config.completeRingsOnly is ON:
        chosen = sum(1 << i for i in kept)
        whole = [ring for ring in g.rings.relevant if ring & chosen == ring and
                 sum(1 << j for i, j in kept.items() if ring >> i & 1) in h.rings.relevant]
        kept = {i: j for i, j in kept.items()
                if not g.bond_rings[i] or any(ring >> i & 1 for ring in whole)}
    edges = [g.bonds[i] for i in kept]
    parts = {_component(atom, edges) for atom in image}
    if config.mces is INDUCED.mces:
        inside = [sum(ends.issuperset(pair) for pair in graph.bonds)
                  for graph, ends in ((g, set(image)), (h, set(image.values())))]
        exact = inside == [len(kept)] * 2 and (config.connected is FREE or len(parts) == 1)
        return (len(image) * exact,)
    if config.mces is MCES.mces:
        return (len(kept),)
    if config.connected is FREE:
        return len(kept), len({a for edge in edges for a in edge}) or 1
    return max((sum(edge[0] in part for edge in edges), len(part)) for part in parts)


def _exhaustive(g, h, config):
    images = [{}]
    for u in range(len(g.atoms)):
        images += [{**image, u: v} for image in images for v in range(len(h.atoms))
                   if v not in image.values() and atoms_compatible(g, u, h, v, config)]
    empty = (0, 0) if config.mces is BASE.mces else (0,)
    return max([empty, *(_score(g, h, config, image) for image in images[1:])])


def _random_graph(rng):
    size = rng.randint(3, 6)
    pairs = {(rng.randrange(b), b) for b in range(1, size)}
    pairs |= {tuple(sorted(rng.sample(range(size), 2))) for _ in range(rng.randint(0, 3))}
    atoms = [AtomSpec(rng.choice((6, 6, 7))) for _ in range(size)]
    return build_mol_graph(atoms, [(*pair, rng.choice((1, 1, 2, 12))) for pair in sorted(pairs)])


@pytest.mark.parametrize("config", [
    BASE, RINGS, MCES, INDUCED, VALENCE, C(connected=FREE), replace(EXACT, connected=FREE),
    replace(RINGS, mces=MCES.mces), C(ANY, BondCompare.ANY, ON),
])
def test_solvers_match_exhaustive_enumeration(config):
    rng, config = random.Random(8645), normalize_config(config)
    solve = solve_reference_mces if config.mces is MCES.mces else solve_reference_mcs
    for _ in range(12):
        g, h = _random_graph(rng), _random_graph(rng)
        result = solve(g, h, config)
        assert (result.status, result.value) == ("optimal", _exhaustive(g, h, config))
        assert verify_chemical_bijection(g, h, result.atom_pairs, result.bonds, config).valid
        order = rng.sample(range(len(g.atoms)), len(g.atoms))
        assert solve(h, permute_graph(g, order), config).value == result.value


def test_delta_y_and_chirality():
    assert solve_reference_mces(P("C1CC1"), P("CC(C)C"), BASE).value == (2,)
    left = P(LEFT)
    assert solve_reference_mcs(left, permute_graph(left, [3, 1, 0, 2]), CHIRAL).value == (3, 4)
    assert solve_reference_mcs(left, P(RIGHT), CHIRAL).value == (2, 3)


def test_external_corpus_contract(tmp_path):
    path = tmp_path / "pairs.tsv"
    good = f"{CORPUS_HEADER}\na\tCC\tCO\tpublished_record\nb\tCN\tCO\tgenerated\n"

    def load(text, pinned, *count):
        path.write_text(text)
        return load_external_corpus(path, _sha(pinned.encode()), *count)

    assert [r.left_smiles for r in load(good, good, 2)] == ["CC", "CN"]
    assert PRODUCTION_PAIR_COUNT == 10_000
    assert _reason(load, good, good) == _reason(load, good, good, 3) == "count"
    assert _reason(load, good.replace("CN", "CS"), good, 2) == "digest"
    for bad in (good.replace("pair_id", "id"), good.replace("\tgenerated", "")):
        assert _reason(load, bad, bad, 2) == "schema"


@pytest.mark.parametrize(("script", "outcome", "verdict"), [
    ("echo molmcs-result 0 5 double 3", "completed", "match"),
    ("echo molmcs-result 0 5 double 2", "completed", "mismatch"),
    ("echo molmcs-result 1 5 double 3", "cancelled", "ineligible"),
    ("echo std::bad_alloc >&2; exit 1", "memory_limit", "ineligible"),
    ("exec sleep 9", "timeout", "ineligible"),
])
def test_records_from_a_protocol_double(tmp_path, script, outcome, verdict):
    """Exercises the external-solver protocol; claims nothing about a real comparator."""
    path, kind, g = tmp_path / "solver", Comparator.MCSPLIT_DAL, P("CCC")
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(int("700", 8))
    solver = ExternalSolver(path, _sha(path.read_bytes()))
    record = run_comparator(kind, g, g, EXACT, {kind: solver}, 1)
    assert (record.outcome, record.origin) == (outcome, "measured")
    reference, starved = (solve_reference_mcs(g, g, EXACT, budget) for budget in (99, 1))
    assert check_parity(reference, record).verdict == verdict
    assert len(record_timing_cell([record]).censored_ns) == (outcome != "completed")
    assert starved.status == "budget_exhausted"
    for other, reason in ((starved, "reference_not_optimal"),
                          (solve_reference_mcs(g, g, INDUCED), "configuration_mismatch")):
        assert reason in check_parity(other, record).reasons
    modeled = replace(record, origin=Origin.MODELED, seal="")
    assert check_parity(reference, modeled).verdict == "ineligible"
    assert record_timing_cell([modeled]).measured_ns == ()
    for source, change in ((modeled, {"origin": Origin.MEASURED}), (record, {"value": (9,)}),
                           (record, {"origin": Origin.MODELED})):
        with pytest.raises(ValueError, match="execution seal"):
            replace(source, **change)
    assert detect_comparators({kind: replace(solver, sha256="")})[kind] == "identity_mismatch"


def test_witness_covers_activation_surface(tmp_path):
    g, h = map(P, ("CC(=O)Nc1ccccc1", "CC(=O)Nc1ccccc1F"))
    table, kind, states = tmp_path / "one.tsv", Comparator.RDFMCS, detect_comparators()
    table.write_text(f"{CORPUS_HEADER}\na\tCC\tCO\tgenerated")
    assert "rdkit" not in sys.modules
    mcs, record = solve_reference_mcs(g, h, BASE), run_comparator(kind, g, h, BASE)
    claims = {"installed": ("completed", "match"), "absent": ("comparator_absent", "ineligible")}
    assert (record.outcome, check_parity(mcs, record).verdict) == claims[states[kind]]
    idle, stress = run_comparator(Comparator.RRSPLIT, g, h, BASE), build_symmetry_stress_suite()
    reasons = ("outcome_comparator_absent", "origin_not_executed")
    assert check_parity(mcs, idle) == ParityReport("ineligible", reasons)
    calls = [
        (P, LEFT), (build_mol_graph, g.atoms, [(0, 1, 1)]),
        (perceive_rings, 10, g.bonds), (encode_graph, g), (decode_graph, encode_graph(g)),
        (permute_graph, g, range(10)), (normalize_config, RINGS), (A, g, 0, h, 1, BASE),
        (B, g, 0, h, 0, BASE), (build_fep_suite,), (build_chembl_mmp_suite,),
        (build_symmetry_stress_suite,), (load_external_corpus, table, _sha(table.read_bytes()), 1),
        (suite_digest, stress), (solve_reference_mcs, g, h, BASE),
        (solve_reference_mces, g, h, BASE),
        (verify_chemical_bijection, g, h, mcs.atom_pairs, mcs.bonds, BASE), (detect_comparators,),
        (run_comparator, kind, g, h, EXACT), (record_timing_cell, [idle]),
        (check_parity, mcs, idle),
    ]
    witness = {call.__name__: _sha(repr(call(*args)).encode()) for call, *args in calls}
    assert len(witness) == 21 and set(witness) <= set(package.__all__)
    path = tmp_path / "witness.json"
    path.write_text(json.dumps(witness | {"comparators": states}, sort_keys=True))
    assert json.loads(path.read_text())["comparators"] == states
    assert mcs.value == (10, 10)
