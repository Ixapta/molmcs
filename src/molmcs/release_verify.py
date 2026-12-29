"""Release verification and benchmark replay."""

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from importlib import util
from itertools import combinations
import json
from time import perf_counter

from .benchmark_suite import build_chembl_mmp_suite, build_fep_suite, build_symmetry_stress_suite
from .bijection_oracle import solve_reference_mces, solve_reference_mcs, verify_chemical_bijection
from .chem_graph import BondCompare, Connectivity, McsConfig, ObjectiveMode, RuleMode, parse_smiles_subset
from .fep_mapper import compute_similarity_matrix, map_fep_pair
from .rdkit_dropin import FindMCES, FindMCS
from .v5_engine import RingPolicy, V5BondCompare, V5Config, V5Objective, ValencePolicy, load_v5_engine


class RegressionMode(StrEnum):
    OFFLINE_TIER1 = "offline_tier1"
    LIVE_RDKIT = "live_rdkit"


class RegressionStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    COMPARATOR_UNAVAILABLE = "comparator_unavailable"


class ReproMode(StrEnum):
    OFFLINE_SMOKE = "offline_smoke"
    LIVE_RDKIT = "live_rdkit"


class ComparatorProvenance(StrEnum):
    OFFLINE_REFERENCE_ONLY = "offline_reference_only"
    RECORDED_LIVE = "recorded_live"


@dataclass(frozen=True)
class Baseline:
    suite: str
    pairs: int
    rdkit_ms: float
    v5_ms: float
    speedup: float
    rdkit_timeouts: int = 0
    v5_8t_ms: float | None = None
    speedup_8t: float | None = None
    exact: int | None = None


@dataclass(frozen=True)
class RecordedBaselines:
    provenance: str
    rows: tuple[Baseline, ...]
    rdkit_8proc_ms: float
    all_pairs_rates: tuple[float, float, float, float]
    speedup_vs_8proc: float
    protac_rescue: tuple[str, tuple[int, int, float], tuple[int, int, float], float]
    validation: str
    peak_rss_mb: tuple[float, float]


RECORDED_BASELINES = RecordedBaselines(
    "Recorded reference measurements on 80 FDA/clinical drugs. "
    "AMD EPYC Zen 3, 8 cores, GCC 12.2, upstream RDKit 2026.09.3.",
    (
        Baseline("A default", 60, 41218.34, 109.88, 375.13, 6, 42.98, 959.02),
        Baseline("A ring+complete", 60, 27562.28, 20.32, 1356.29, 3),
        Baseline("A matchValences", 60, 41163.28, 108.78, 378.42, 6),
        Baseline("B all-pairs", 780, 37994.01, 1319.66, 28.79, 0, 170.54, 222.79),
        Baseline("C-1 disconnected MCES", 40, 6784.27, 114.65, 59.18, 0, 79.75, 85.07, 40),
        Baseline("C-2 connected MCES", 40, 5986.30, 12.58, 475.96, 1, 6.83, 876.58, 40),
    ),
    6102.66, (20.5, 127.8, 591.1, 4573.7), 35.78,
    ("ARV110 vs ARV471", (28, 25, 0.9), (18, 17, 5107.3), 5675),
    "0 bijection/parity errors across 1,200+ evaluations, 420/420 reference oracle valid, "
    "ASan/UBSan clean, 0 mapping differences across 920 pairs at 1T and 8T.",
    (241.0, 683.5),
)


@dataclass(frozen=True)
class RegressionReport:
    mode: RegressionMode
    status: RegressionStatus
    threads: int
    bijection_faults: int
    bijection_sha256_1t: str | None
    bijection_sha256_nt: str | None
    delta_y_bonds: tuple[int, ...]
    reference_parity: bool | None
    full_embedding_parity: bool | None
    dropin_parity: bool | None
    fep_parity: bool | None
    live_parity: bool | None
    replay_sha256: str
    elapsed_seconds: float
    rdkit_seconds: float | None


@dataclass(frozen=True)
class ReproRow:
    suite: str
    pair_count: int
    bijection_faults: int
    bijection_sha256_1t: str
    bijection_sha256_nt: str
    pairs_per_second_1t: float
    pairs_per_second_nt: float
    rdkit_seconds: float | None


@dataclass(frozen=True)
class ReproReport:
    mode: ReproMode
    status: RegressionStatus
    comparator_provenance: ComparatorProvenance | None
    threads: int
    rows: tuple[ReproRow, ...]
    replay_sha256: str


_CONFIGS = (
    V5Config(),
    V5Config(ring_policy=RingPolicy.COMPLETE_RINGS),
    V5Config(valence_policy=ValencePolicy.STRICT),
    V5Config(bond_compare=V5BondCompare.ORDER_EXACT, objective=V5Objective.MCES_DISCONNECTED),
    V5Config(bond_compare=V5BondCompare.ORDER_EXACT, objective=V5Objective.MCES_CONNECTED),
)
_COMPACT = (("Cc1ccccc1", "Oc1ccccc1"), ("CC(=O)NC", "CC(=O)OC"), ("CC1CC1", "C1CC1O"))
_DELTA = ("C1CC1", "CC(C)C")
_UNAVAILABLE = RegressionStatus.COMPARATOR_UNAVAILABLE


def _digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _answer(result):
    return result.num_bonds, result.num_atoms, result.atom_pairs, result.bond_pairs


def _graphs(smiles):
    return tuple(map(parse_smiles_subset, smiles))


def _available(find_spec_fn):
    detect = util.find_spec if find_spec_fn is None else find_spec_fn
    return detect("rdkit") is not None


def _rules(config):
    edge = config.objective is not V5Objective.FMCS_CONNECTED
    ring = config.ring_policy is RingPolicy.COMPLETE_RINGS
    return McsConfig(
        bondCompare=BondCompare.ORDER_EXACT if edge else BondCompare.ORDER,
        ringMatchesRingOnly=RuleMode.STRICT if ring else RuleMode.RELAXED,
        completeRingsOnly=RuleMode.STRICT if ring else RuleMode.RELAXED,
        matchValences=RuleMode(config.valence_policy),
        mces=ObjectiveMode.EDGE_SUBGRAPH if edge else ObjectiveMode.BONDS_THEN_ATOMS,
        connected=Connectivity.FRAGMENTED if config.objective is V5Objective.MCES_DISCONNECTED
        else Connectivity.CONNECTED,
    )


def _faults(left, right, result, rules):
    atoms, bonds = result.atom_pairs, result.bond_pairs
    faults = int(result.timed_out) + (len(atoms) != result.num_atoms) + (len(bonds) != result.num_bonds)
    if any(not (0 <= i < len(left.bonds) and 0 <= j < len(right.bonds)) for i, j in bonds):
        return faults + 1
    image = dict(atoms)
    kept = tuple(left.bonds[i] for i, _ in bonds)
    faults += len(verify_chemical_bijection(left, right, atoms, kept, rules).faults)
    faults += sum({image.get(a), image.get(b)} != set(right.bonds[j])
                  for (a, b), (_, j) in zip(kept, bonds, strict=True))
    return faults


def _audit(pairs, results, rules):
    return sum(_faults(*pair, result, rules) for pair, result in zip(pairs, results, strict=True))


def _live(smiles, config):
    from rdkit import Chem
    from rdkit.Chem import rdFMCS, rdRascalMCES

    pairs = [tuple(map(Chem.MolFromSmiles, pair)) for pair in smiles]
    began = perf_counter()
    counts = []
    for pair in pairs:
        if config.objective is V5Objective.MCES_DISCONNECTED:
            options = rdRascalMCES.RascalOptions()
            options.similarityThreshold = 0.0
            options.timeout = 5
            matches = rdRascalMCES.FindMCES(*pair, options)
            counts.append((max(len(m.bondMatches()) for m in matches),)
                          if matches and all(not m.timedOut for m in matches) else ())
        else:
            exact = config.objective is V5Objective.MCES_CONNECTED
            rings = config.ring_policy is RingPolicy.COMPLETE_RINGS
            order = rdFMCS.BondCompare.CompareOrderExact if exact else rdFMCS.BondCompare.CompareOrder
            result = rdFMCS.FindMCS(
                pair, timeout=5, bondCompare=order, ringMatchesRingOnly=rings,
                completeRingsOnly=rings, matchValences=config.valence_policy is ValencePolicy.STRICT,
            )
            counts.append(() if result.canceled else (result.numBonds,) if exact
                          else (result.numBonds, result.numAtoms))
    return tuple(counts), perf_counter() - began


def _adapters(engine, threads, path):
    graphs = _graphs(("Cc1ccccc1", "Oc1ccccc1", "Fc1ccccc1"))
    pair = graphs[:2]
    direct = engine.solve((pair,), _CONFIGS[0], 1)[0]
    mcs = FindMCS(pair, library_path=path)
    matches = FindMCES(*pair, library_path=path)
    mces = engine.solve((pair,), _CONFIGS[3], 1)[0]
    dropin = (not mcs.canceled and _answer(direct) ==
              (mcs.numBonds, mcs.numAtoms, mcs.atomMap, mcs.bondMap)
              and len(matches) == 1 and not matches[0].timedOut
              and _answer(mces) == (matches[0].numBonds, matches[0].numAtoms,
                                    tuple(matches[0].atomMatches()), tuple(matches[0].bondMatches())))
    mapping = map_fep_pair(*pair, library_path=path)
    ring = engine.solve((pair,), _CONFIGS[1], 1)[0]
    matrix = compute_similarity_matrix(graphs, threads=threads, library_path=path)
    indices = tuple(combinations(range(len(graphs)), 2))
    expected = engine.solve(tuple((graphs[i], graphs[j]) for i, j in indices), _CONFIGS[0], 1)
    matrix_ok = []
    for (i, j), result in zip(indices, expected, strict=True):
        size_i = len(graphs[i].atoms) + len(graphs[i].bonds)
        size_j = len(graphs[j].atoms) + len(graphs[j].bonds)
        score = (result.num_atoms + result.num_bonds) ** 2 / (size_i * size_j)
        for a, b in ((i, j), (j, i)):
            matrix_ok.append((matrix.bond_counts[a, b], matrix.atom_counts[a, b],
                              matrix.similarity[a, b]) == (result.num_bonds, result.num_atoms, score))
    fep = (_answer(ring) == (mapping.num_core_bonds, mapping.num_core_atoms,
                            mapping.atom_pairs, mapping.bond_pairs)
           and mapping.componentA_to_componentB == dict(ring.atom_pairs) and all(matrix_ok))
    return dropin, fep


def verify_package_regression(
    mode=RegressionMode.OFFLINE_TIER1, *, threads=4, library_path=None, pair_solver=None,
    find_spec_fn=None,
) -> RegressionReport:
    """Audit exactness, mapping integrity, thread replay and package adapters."""
    mode = RegressionMode(mode)
    live = mode is RegressionMode.LIVE_RDKIT
    began = perf_counter()
    if live and not _available(find_spec_fn):
        return RegressionReport(mode, _UNAVAILABLE, threads, 0, None, None, (), None, None,
                                None, None, None, _digest((mode, _UNAVAILABLE, threads)),
                                perf_counter() - began, None)

    engine = load_v5_engine(library_path)
    stress = build_symmetry_stress_suite()
    compact = tuple(map(_graphs, _COMPACT))
    records = (*stress, *build_fep_suite(), *build_chembl_mmp_suite(pairs_per_stratum=1)[::6])
    cases = (*compact, *((r.left, r.right) for r in records))
    reference, embeddings, delta, serial, parallel = [], [], [], [], []
    faults, live_parity, rdkit_seconds = 0, None, None
    live_counts = []
    for config in _CONFIGS:
        rules = _rules(config)
        edge = rules.mces is ObjectiveMode.EDGE_SUBGRAPH
        solve_ref = solve_reference_mces if edge else solve_reference_mcs
        pairs = cases if config.ring_policy is RingPolicy.COMPLETE_RINGS else (*cases, _graphs(_DELTA))
        one = engine.solve(pairs, config, 1)
        many = engine.solve(pairs, config, threads)
        faults += _audit(pairs, one, rules) + _audit(pairs, many, rules)
        serial.append(tuple(map(_answer, one)))
        parallel.append(tuple(map(_answer, many)))
        if pair_solver is not None:
            injected = tuple(pair_solver(*pair, config, library_path=library_path) for pair in pairs)
            faults += _audit(pairs, injected, rules)
            reference.append(tuple(map(_answer, injected)) == serial[-1])
        for pair, result in zip(compact, one[:len(compact)], strict=True):
            expected = solve_ref(*pair, rules)
            reference.append(expected.status.name == "OPTIMAL"
                             and _answer(result)[:len(expected.value)] == expected.value)
        for i, record in enumerate(stress, len(compact)):
            retained = tuple(zip(range(len(record.left.atoms)), record.embedding, strict=True))
            witness = verify_chemical_bijection(record.left, record.right, retained, record.left.bonds, rules)
            embeddings.append(witness.valid and one[i].num_bonds == len(record.left.bonds)
                              and one[i].num_atoms == len(record.left.atoms))
        if len(pairs) != len(cases):
            delta.append(one[-1].num_bonds)
        if live:
            count = 1 if config.objective is V5Objective.MCES_DISCONNECTED else len(compact)
            counts, seconds = _live(_COMPACT[:count], config)
            live_counts.extend(counts)
            rdkit_seconds = seconds if rdkit_seconds is None else rdkit_seconds + seconds
            agrees = counts == tuple(_answer(r)[:1 if edge else 2] for r in one[:count])
            live_parity = agrees if live_parity is None else live_parity and agrees

    a, b = _digest(serial), _digest(parallel)
    dropin, fep = _adapters(engine, threads, library_path)
    exact, embedded, delta = all(reference), all(embeddings), tuple(delta)
    passed = all((faults == 0, a == b, exact, embedded, dropin, fep, delta == (2,) * 4))
    if live and live_parity is not True:
        passed = False
    status = RegressionStatus.PASS if passed else RegressionStatus.FAIL
    evidence = (mode, status, threads, faults, a, b, delta, exact, embedded, dropin, fep, live_parity)
    return RegressionReport(*evidence, _digest((evidence, live_counts)),
                            perf_counter() - began, rdkit_seconds)


def run_repro_benchmark(
    mode=ReproMode.OFFLINE_SMOKE, *, threads=4, library_path=None, find_spec_fn=None,
) -> ReproReport:
    """Measure paired workloads at 1T and the requested thread count."""
    mode = ReproMode(mode)
    live = mode is ReproMode.LIVE_RDKIT
    if live and not _available(find_spec_fn):
        return ReproReport(mode, _UNAVAILABLE, None, threads, (), _digest((mode, _UNAVAILABLE, threads)))
    provenance = ComparatorProvenance.RECORDED_LIVE if live else ComparatorProvenance.OFFLINE_REFERENCE_ONLY
    engine = load_v5_engine(library_path)
    series = ("Cc1ccccc1", "Oc1ccccc1", "Fc1ccccc1", "Clc1ccccc1")
    suites = (
        ("Bundled FEP", tuple((r.left_smiles, r.right_smiles) for r in build_fep_suite())),
        ("Symmetry-Stress", tuple((r.left_smiles, r.right_smiles) for r in build_symmetry_stress_suite())),
        ("Congeneric all-pairs", tuple(combinations(series, 2))),
    )
    config = _CONFIGS[0]
    rules = _rules(config)
    rows, evidence, passed = [], [], True
    for name, smiles in suites:
        pairs = tuple(map(_graphs, smiles))
        began = perf_counter()
        one = engine.solve(pairs, config, 1)
        elapsed_one = perf_counter() - began
        began = perf_counter()
        many = engine.solve(pairs, config, threads)
        elapsed_many = perf_counter() - began
        a, b = (_digest(tuple(map(_answer, results))) for results in (one, many))
        faults = _audit(pairs, one, rules) + _audit(pairs, many, rules)
        counts, seconds = _live(smiles, config) if live else ((), None)
        passed = passed and faults == 0 and a == b
        if live:
            passed = passed and counts == tuple(_answer(r)[:2] for r in one)
        replay = (name, len(pairs), faults, a, b)
        evidence.append((replay, counts))
        rows.append(ReproRow(*replay, len(pairs) / elapsed_one, len(pairs) / elapsed_many, seconds))
    status = RegressionStatus.PASS if passed else RegressionStatus.FAIL
    return ReproReport(mode, status, provenance, threads, tuple(rows),
                       _digest((mode, status, provenance, threads, evidence)))


def render_repro_markdown(report: ReproReport) -> str:
    """Render measured throughput with explicit comparator provenance."""
    provenance = report.comparator_provenance or "unavailable"
    lines = [
        f"Status **{report.status.value}** · Comparator **{provenance}**",
        "",
        f"| Suite | Pairs | 1T pairs/s | {report.threads}T pairs/s | Bijection faults | Replay match | RDKit s |",
        "| --- | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for row in report.rows:
        rdkit = "—" if row.rdkit_seconds is None else f"{row.rdkit_seconds:.4f}"
        replay = "yes" if row.bijection_sha256_1t == row.bijection_sha256_nt else "no"
        lines.append(f"| {row.suite} | {row.pair_count} | {row.pairs_per_second_1t:,.1f} | "
                     f"{row.pairs_per_second_nt:,.1f} | {row.bijection_faults} | {replay} | {rdkit} |")
    return "\n".join(lines) + "\n"
