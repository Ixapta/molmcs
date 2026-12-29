import hashlib
import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from itertools import cycle, product
from pathlib import Path
from types import SimpleNamespace

import pytest

import molmcs as package
from molmcs.benchmark_suite import *
from molmcs.bijection_oracle import *
from molmcs.build_gate import *
from molmcs.chem_graph import *
from molmcs.simd_engine import *
from molmcs.bench_contract import *

P, C, Q, OPTIMAL = parse_smiles_subset, McsConfig, EngineParams, EngineStatus.OPTIMAL
LANES = package.simd_engine._ISA_LANES
ON, FREE = RuleMode.STRICT, C(connected=Connectivity.FRAGMENTED)
BASE, RINGS, CHIRAL = C(), C(completeRingsOnly=ON), C(matchChiralTag=ON)
FUSED, INDANE = "C1CCC2CCCCC2C1", "C1CCC2CCCC2C1"
MCES, INDUCED = C(mces=ObjectiveMode.EDGE_SUBGRAPH), C(mces=ObjectiveMode.INDUCED_ATOMS)
STRESS = [(r.left, r.right) for r in build_symmetry_stress_suite()]
PAIRS = [(r.left, r.right) for r in (*build_fep_suite(), *build_chembl_mmp_suite())] + STRESS


def _build_release(directory):
    command = compose_compile_command(BuildKind.RELEASE, directory, detect_toolchain())
    subprocess.run(command, check=True)
    return Path(command[-1])


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    """Compile side by side, so that the slow sanitizer build delays only the tests that need it."""
    with ThreadPoolExecutor() as pool:
        release = pool.submit(_build_release, tmp_path_factory.mktemp("release"))
        artifacts = pool.submit(build_artifacts, tmp_path_factory.mktemp("native"))
        # The v5 test modules find this library cached; if it fails, they fail and say why.
        pool.submit(package.build_v5_library)
        yield release, artifacts


@pytest.fixture(scope="module")
def engine(builds):
    return load_engine(builds[0].result())


@pytest.fixture(scope="module")
def built(builds):
    artifacts = builds[1].result()
    load_engine(artifacts.outputs[BuildKind.RELEASE])
    return artifacts


def _size(left, right, config, params=Q()):
    result = solve_mcs(left, right, config, params)
    assert result.status is OPTIMAL
    return result.value


def _reference(left, right, config):
    exact = config.mces is ObjectiveMode.EDGE_SUBGRAPH
    return (solve_reference_mces if exact else solve_reference_mcs)(left, right, config, 20_000)


def _shuffled(rng, graph):
    return permute_graph(graph, rng.sample(range(len(graph.atoms)), len(graph.atoms)))


def _fragment(rng, graph, size):
    keep = [rng.randrange(len(graph.atoms))]
    while len(keep) < size:
        near = {y for x in keep for y, _ in graph.incident[x]}
        keep.append(rng.choice(sorted(near - {*keep})))
    place = {x: i for i, x in enumerate(keep)} | {IMPLICIT_H: IMPLICIT_H}
    atoms = [replace(a, stereo=tuple(place[y] for y in a.stereo)) if {*a.stereo} <= {*place}
             else replace(a, stereo=(), chirality=ChiralTag.UNSPECIFIED)
             for a in (graph.atoms[x] for x in keep)]
    return build_mol_graph(atoms, [
        (place[a], place[b], order) for (a, b), order in zip(graph.bonds, graph.orders)
        if {a, b} <= {*place}])


def _rdkit_like(graph):
    def view(**values):
        return SimpleNamespace(**{"Get" + k: lambda v=v: v for k, v in values.items()})
    return view(
        Atoms=[view(AtomicNum=a.element, Isotope=a.isotope, FormalCharge=a.charge,
                    TotalNumHs=a.hydrogens, ChiralTag="CHI_TETRAHEDRAL_" + a.chirality.upper()
                    if a.stereo else "CHI_UNSPECIFIED") for a in graph.atoms],
        Bonds=[view(BeginAtomIdx=a, EndAtomIdx=b, BondType=order)
               for (a, b), order in zip(graph.bonds, graph.orders)])


def test_fuzzed_optima_match_the_reference_under_all_settings(engine):
    rng, counted, seen = random.Random(8645), 0, set()
    kinds = {field.name: type(field.default) for field in fields(C)}
    lanes = [LANES[name] for name, label in detect_isa().items() if label is IsaLabel.EXECUTED]
    grid = [Q(sweep_lane_bits=lane, popcount_unroll=n) for lane in lanes for n in (1, 2, 4)]
    grid += [Q(layout, partition_strategy=s, branch_policy=p, ring_propagation_order=r,
               reward_decay_permille=decay, restart_threshold=restart, orbit_depth=depth)
             for (s, p, r), decay, restart, layout, depth in zip(
                 product(PartitionStrategy, BranchPolicy, RingOrder), cycle((0, 500, 900, 1000)),
                 cycle((1, 30, 4096)), cycle(BitsetLayout), cycle((0, 1, 128)))]
    for pair in PAIRS[:120] + PAIRS[:60]:
        config = normalize_config(C(**{name: rng.choice([*kind]) for name, kind in kinds.items()}))
        left, right = (_fragment(rng, graph, rng.randint(4, 10)) for graph in pair)
        known = _reference(left, right, config)
        if known.status is SolveStatus.OPTIMAL:
            counted += 1
            seen |= {(name, getattr(config, name)) for name in kinds}
            assert {_size(left, right, config, q) for q in grid} == {known.value}
            assert _size(_shuffled(rng, right), _shuffled(rng, left), config) == known.value
    assert counted >= 120 and seen == {(name, v) for name, kind in kinds.items() for v in kind}


def test_dedicated_regressions(engine):
    amine = "CC[C@H](N)O"
    for left, right, config, value in [
        ("c1ccccc1", "C1=CCCC=C1", BASE, (6, 6)), ("CC", "C=C", BASE, (0, 1)),
        ("C1CC1", "CC(C)C", BASE, (2, 3)), ("C1CC1", "CC(C)C", MCES, (2,)),
        ("CCCC", "CCCNCC", BASE, (2, 3)), ("CCCC", "CCCNCC", FREE, (2, 4)),
        ("CCNCC", "CCOCC", BASE, (1, 2)), ("CCNCC", "CCOCC", MCES, (2,)),
        (FUSED, INDANE, BASE, (9, 9)), (FUSED, INDANE, RINGS, (6, 6)),
        (amine, "CC[C@@H](N)O", BASE, (4, 5)), (amine, "CC[C@@H](N)O", CHIRAL, (3, 4)),
        ("C[C@H](O)[C@H](O)C", "C[C@H](O)[C@@H](O)C", CHIRAL, (4, 5)),
    ]:
        pair = P(left), P(right)
        found = {_size(*pair, config, Q(orbit_depth=depth)) for depth in (0, 128)}
        assert found == {value} == {_reference(*pair, config).value}


def test_full_size_fixtures_and_orbit_pruning(engine):
    for config in (BASE, RINGS, CHIRAL, FREE, MCES, INDUCED):
        results = solve_batch(PAIRS, config)
        assert results == solve_batch(PAIRS, config) == solve_batch(PAIRS, config, threads=2)
        for pair, r in zip(PAIRS, results, strict=True):
            assert r.status is OPTIMAL
            assert verify_chemical_bijection(*pair, r.atom_pairs, r.bonds, config).valid
    for config in (BASE, MCES):
        nodes = [0, 0]
        plain = solve_batch(STRESS, config, Q(orbit_depth=0, node_budget=100_000))
        for (left, right), r, slow in zip(
                STRESS, solve_batch(STRESS, config, Q(node_budget=1000)), plain, strict=True):
            v, items = len(right.bonds), sum(len(g.atoms) + len(g.bonds) for g in (left, right))
            assert (r.status, len(r.bonds), len(r.atom_pairs)) == (
                OPTIMAL, len(left.bonds), len(left.atoms))
            assert r.peak_arena_bytes <= 16384 + 34 * (v + 1) ** 2 + 512 * v + 128 * items
            if slow.status is OPTIMAL:
                assert slow.value == r.value
                nodes = [nodes[0] + r.nodes, nodes[1] + slow.nodes]
        assert nodes[0] < nodes[1]


def test_kernels_agree_and_isa_labels_are_truthful(engine):
    rng, labels, refused = random.Random(3), detect_isa(), (EngineStatus.UNSUPPORTED_ISA, 0)
    assert labels["scalar"] is IsaLabel.EXECUTED
    for bits, size in product((64, 128), range(34)):
        masks = [(rng.getrandbits(bits), rng.getrandbits(bits) & rng.getrandbits(bits))
                 for _ in range(size)]
        bound = OPTIMAL, sum(min(a.bit_count(), b.bit_count()) for a, b in masks)
        for (name, lane), unroll in product(LANES.items(), (1, 2, 4)):
            expected = bound if labels[name] is IsaLabel.EXECUTED else refused
            assert sweep_upper_bound(masks, bits, lane, unroll) == expected
    assert solve_mcs(*STRESS[0], BASE, Q(sweep_lane_bits=32)).status is refused[0]


def test_size_limits_and_budgets(engine):
    for size, (config, extra) in product((63, 64, 65, 127, 128, 129), ((MCES, 1), (INDUCED, 0))):
        chain = build_mol_graph([AtomSpec(6 + (i % 5 == 0)) for i in range(size + extra)],
                                [(i, i + 1, 1) for i in range(size + extra - 1)])
        for layout, limit in zip(BitsetLayout, (128, 64, 128), strict=True):
            r = solve_mcs(chain, _shuffled(random.Random(size), chain), config, Q(layout))
            state = (OPTIMAL, (size,)), (EngineStatus.UNSUPPORTED_SIZE, ())
            assert (r.status, r.value) == state[size > limit]
    assert solve_mcs(*PAIRS[0], BASE, Q(node_budget=2)).status is EngineStatus.BUDGET_EXHAUSTED
    assert FindMCS(PAIRS[0], Q(node_budget=2)).canceled and not FindMCS(PAIRS[0]).canceled


def test_build_gate(built):
    native, driver = Path(__file__).parents[1] / "native", built.outputs[BuildKind.SANITIZED]
    assert b"planted" not in built.outputs[BuildKind.RELEASE].read_bytes()
    for command in built.commands.values():
        assert {"-std=c++20", "-Wall", "-Wextra", "-Werror"} <= {*command}
    with pytest.raises(BuildError):
        build_artifacts(native)
    baseline, v5 = ({p.suffix for name in names for p in (native / name).rglob("*") if p.is_file()}
                  for names in (("include", "src"), ("v5",)))
    assert baseline == {".hpp", ".cpp"} and v5 <= {".h", ".hpp", ".cpp", ".txt"}
    assert {p.name for p in native.iterdir()} == {"include", "src", "v5"}
    for config, layout in ((replace(RINGS, matchChiralTag=ON), "wide128"), (INDUCED, "adaptive")):
        data = pack_workload(PAIRS, config, Q(BitsetLayout(layout)), threads=2)
        report = run_sanitizer_workload(driver, data)
        assert (report.returncode, report.findings, report.stderr) == (0, (), "")
        assert report.rows == tuple(
            (1, len(r.bonds), len(r.atom_pairs)) for r in solve_batch(PAIRS, config))
    assert all(run_planted_bug_probe(driver, data, bug).detected for bug in PlantedBug)


def test_front_ends(engine):
    left, right = views = [_rdkit_like(P(f"C[C@H]({x})c1ccccc1")) for x in "NO"]
    for graph in map(P, ("C[C@@]([H])(N)O", "C[C@H](N)c1ccccc1")):
        assert coerce_molecule(_rdkit_like(graph)) == graph
    empty = MolGraph(*[()] * 4, 0, (), (), perceive_rings(0, []), ())
    assert RascalMCES(empty, empty) == []
    flat = replace(graph, atoms=tuple(
        replace(a, hydrogens=0, stereo=a.stereo[1:]) for a in graph.atoms))
    found = FindMCS(views, atomCompare="CompareElements", bondCompare="CompareOrder",
                    ringMatchesRingOnly=True, completeRingsOnly=True, threshold=1.0)
    assert (found.numBonds, found.numAtoms, found.canceled) == (8, 8, False)
    assert found.smartsString.count("#6") == 8 and found.smartsString.count(":%10") == 2
    (match,) = RascalMCES(left, right, ignoreBondOrders=False)
    assert (len(match.bondMatches), len(match.atomMatches)) == (8, 8)
    assert match.similarity == 16**2 / 18**2
    assert RascalMCES(left, right, similarityThreshold=0.9) == []
    for function, mols, options in (
        (FindMCS, [[left] * 3], {}), (RascalMCES, [left] * 3, {}), (FindMCS, ["CC"], {}),
        (FindMCS, [views], {"threshold": 0.5}), (FindMCS, [views], {"seedSmarts": "C"}),
        (FindMCS, [views], {"atomCompare": "CompareNothing"}), (RascalMCES, views, {"extra": 1}),
        (RascalMCES, views, {"ignoreBondOrders": "False"}), (solve_mcs, (flat, flat, CHIRAL), {}),
        (coerce_molecule, [_rdkit_like(empty)], {}), (coerce_molecule, [_rdkit_like(flat)], {}),
    ):
        with pytest.raises(ValueError):
            function(*mols, **options)


def test_witness_covers_activation_surface(built, tmp_path):
    start, states = time.perf_counter(), detect_comparators()
    pair = P("CC(=O)Nc1ccccc1"), P("CC(=O)Nc1ccncc1")
    tools, (release, driver) = built.toolchain, built.outputs.values()
    data = pack_workload([pair], BASE)
    evidence = {function.__name__: str(function(*given)) for function, *given in (
        (detect_toolchain,), (compose_compile_command, BuildKind.RELEASE, tmp_path, tools),
        (load_engine, release), (run_sanitizer_workload, driver, data), (detect_isa,),
        (coerce_molecule, pair[0]), (run_planted_bug_probe, driver, data, PlantedBug.SHIFT),
        (pack_workload, [pair], BASE), (sweep_upper_bound, [(7, 3)]), (solve_mcs, *pair, BASE),
        (solve_mces, *pair, MCES), (solve_batch, [pair], INDUCED), (FindMCS, pair),
        (RascalMCES, *pair),
    )} | {"build_artifacts": str(built)}
    assert len(evidence) == 15 and {*evidence} <= {*package.__all__}
    # RDKit itself misses one-bond MCESs and some matches of aromatic to alternating bonds, so these
    # pairs have neither.
    fused = P(FUSED), P(INDANE)
    fmcs, rascal, *_ = Comparator
    for kind, mols, value, config in (
        (fmcs, pair, FindMCS(pair)[1::-1], BASE),
        (fmcs, pair, FindMCS(pair, bondCompare="CompareAny", matchValences=True)[1::-1],
         C(bondCompare=BondCompare.ANY, matchValences=ON)),
        (fmcs, fused, FindMCS(fused, completeRingsOnly=True)[1::-1], RINGS),
        (rascal, pair, (len(RascalMCES(*pair)[0].bondMatches),),
         replace(MCES, bondCompare=BondCompare.ORDER_EXACT)),
        (rascal, fused, (len(RascalMCES(*fused, ignoreBondOrders=True)[0].bondMatches),),
         replace(MCES, bondCompare=BondCompare.ANY)),
    ):
        known, record = _reference(*mols, config), run_comparator(kind, *mols, config)
        verdict = check_parity(known, record).verdict
        assert value == known.value and (record.value, verdict) == {
            "installed": (value, "match"), "absent": ((), "ineligible")}[states[kind]]
        evidence[f"parity {config}"] = kind, states[kind], verdict, value
    stable = re.sub(r"/[^ ']+|handle.*?>", "", json.dumps(evidence, sort_keys=True))
    witness = {"evidence": evidence, "digest": hashlib.sha256(stable.encode()).hexdigest(),
               "seconds": time.perf_counter() - start}
    (tmp_path / "witness.json").write_text(json.dumps(witness))
