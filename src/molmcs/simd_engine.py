"""ctypes front end of the native engine, with rdFMCS and rdRascalMCES style calls.

Load a library with ``load_engine`` first. Every returned map passed ``verify_chemical_bijection``.
"""

import ctypes
from array import array
from collections import namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import accumulate, chain, pairwise
from pathlib import Path
from typing import NamedTuple

from molmcs.bijection_oracle import verify_chemical_bijection
from molmcs.chem_graph import (
    IMPLICIT_H, AtomCompare, AtomSpec, BondCompare, BondOrder, ChiralTag, Connectivity, McsConfig,
    MolGraph, ObjectiveMode, RuleMode, _bits, build_mol_graph, normalize_config,
)
from molmcs.bench_contract import _rdkit_name

MAX_VERTICES = 128
_STRICT = RuleMode.STRICT
_SWITCH = {"True": _STRICT, "False": RuleMode.RELAXED}

# The position of a member, counted from 1, is its native code.
EngineStatus = StrEnum("EngineStatus", "OPTIMAL BUDGET_EXHAUSTED UNSUPPORTED_SIZE UNSUPPORTED_ISA")
BitsetLayout = StrEnum("BitsetLayout", "ADAPTIVE NARROW64 WIDE128")
PartitionStrategy = StrEnum("PartitionStrategy", "MIN_MAX MIN_PRODUCT MIN_LEFT")
BranchPolicy = StrEnum("BranchPolicy", "MCSPLIT_DAL RRSPLIT MCSPLIT_DAL_PR")
RingOrder = StrEnum("RingOrder", "ASCENDING DESCENDING")
IsaLabel = StrEnum("IsaLabel", "NOT_COMPILED COMPILED_NOT_EXECUTED EXECUTED")
_ISA_LANES = {"scalar": 64, "neon": 128, "avx2": 256, "avx512": 512}


@dataclass(frozen=True)
class EngineParams:
    """Settings in native order. They change the work spent, never an optimal size."""

    bitset_layout: BitsetLayout = BitsetLayout.ADAPTIVE
    sweep_lane_bits: int = 1  # the engine picks the path
    popcount_unroll: int = 1
    partition_strategy: PartitionStrategy = PartitionStrategy.MIN_MAX
    orbit_depth: int = MAX_VERTICES
    branch_policy: BranchPolicy = BranchPolicy.MCSPLIT_DAL
    reward_decay_permille: int = 900
    restart_threshold: int = 4096
    ring_propagation_order: RingOrder = RingOrder.ASCENDING
    node_budget: int = 20_000_000


class EngineResult(NamedTuple):
    """``value`` is that of ReferenceResult, or empty for unsupported requests."""

    status: EngineStatus
    config: McsConfig
    value: tuple[int, ...] = ()
    atom_pairs: tuple[tuple[int, int], ...] = ()
    bonds: tuple[tuple[int, int], ...] = ()
    nodes: int = 0
    sweeps: int = 0
    orbit_prunes: int = 0
    peak_arena_bytes: int = 0


McsResult = namedtuple("McsResult", "numAtoms numBonds canceled smartsString atomMap")
RascalResult = namedtuple("RascalResult", "bondMatches atomMatches similarity timedOut")


class _Outcome(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("status", "bonds", "atoms")] + [
        (name, ctypes.c_int64) for name in ("nodes", "sweeps", "orbit_prunes", "peak_arena_bytes")]


_active: list[ctypes.CDLL] = []


def load_engine(library: Path) -> ctypes.CDLL:
    """Load a release library and make it the engine of this process."""
    engine = ctypes.CDLL(str(library))  # its scalars are all C ints
    _active[:] = [engine]
    return engine


def _engine():
    if not _active:
        raise RuntimeError("call load_engine first")
    return _active[0]


def sweep_upper_bound(
    bidomains: Sequence[tuple[int, int]], set_bits: int = 64, lane_bits: int = 1, unroll: int = 1
) -> tuple[EngineStatus, int]:
    """sum(min(|L|, |R|)) over (left mask, right mask) pairs, on the requested path."""
    if set_bits not in (64, 128):
        raise ValueError("the set width is 64 or 128 bits")
    data = b"".join(mask.to_bytes(set_bits // 8, "little") for mask in chain(*bidomains))
    bound = _engine().molmcs_sweep(data, len(bidomains), set_bits // 64, lane_bits, unroll)
    return (EngineStatus.UNSUPPORTED_ISA, 0) if bound < 0 else (EngineStatus.OPTIMAL, bound)


def detect_isa() -> dict[str, IsaLabel]:
    """Label each path; EXECUTED means that a probe sweep just ran on it and was right."""
    probe = [((1 << 64) - 1 >> i, (1 << i) - 1) for i in range(64)]
    labels = {}
    for name, lane in _ISA_LANES.items():
        labels[name] = tuple(IsaLabel)[_engine().molmcs_isa_state(lane) - 1]
        if labels[name] is IsaLabel.EXECUTED and sweep_upper_bound(probe, 64, lane)[1] != 1024:
            raise RuntimeError(f"wrong {name} sweep")
    return labels


def _pack_graph(graph, config, labels):
    induced = config.mces is ObjectiveMode.INDUCED_ATOMS
    fits = len(graph.atoms if induced else graph.bonds) <= MAX_VERTICES  # refused otherwise
    rings = graph.rings.relevant if fits and config.completeRingsOnly is _STRICT else ()
    ring_rule = config.ringMatchesRingOnly is _STRICT
    words = [len(graph.atoms), len(graph.bonds), len(rings)]
    for index, atom in enumerate(graph.atoms):
        kind = {"elements": atom.element, "isotopes": atom.isotope,
                "any_heavy": atom.element == 1}.get(config.atomCompare)
        tagged = config.matchChiralTag is _STRICT and bool(atom.stereo)
        if tagged and len(atom.stereo) != 4:
            raise ValueError(f"atom {index} needs four stereo neighbours")
        # Equal keys: atoms_compatible.
        key = (kind, config.matchValences is _STRICT and graph.valences[index], tagged,
               ring_rule and graph.rings.atom_mask >> index & 1)
        words += (labels.setdefault(key, len(labels)), tagged and _code(atom.chirality),
                  *(atom.stereo if tagged else (IMPLICIT_H,) * 4))
    for index, (pair, order) in enumerate(zip(graph.bonds, graph.orders, strict=True)):
        kind = 0 if config.bondCompare is BondCompare.ANY else _code(order) - 1
        words += (*pair, kind + 4 * (ring_rule and graph.rings.bond_mask >> index & 1))
    for ring in rings:
        if induced:
            ring = sum(1 << x for x in {x for i in _bits(ring) for x in graph.bonds[i]})
        words += array("i", ring.to_bytes(16, "little"))
    return words


def _code(member):
    return tuple(type(member)).index(member) + 1


def pack_workload(
    pairs: Sequence[tuple[MolGraph, MolGraph]], config: McsConfig,
    params: EngineParams = EngineParams(), threads: int = 1,
) -> bytes:
    """Serialize problems for the engine and the sanitized driver (see molmcs_engine.hpp)."""
    config = normalize_config(config)
    low = min(params.restart_threshold, params.node_budget, params.orbit_depth + 1, threads)
    if low < 1 or threads > 8 or not 0 <= params.reward_decay_permille <= 1000:
        raise ValueError(f"parameter out of range: {params}, {threads} threads")
    # Single and double bonds match aromatic ones but not each other.
    masks = [9, 10, 4, 11] if config.bondCompare is BondCompare.ORDER else [1, 2, 4, 8]
    settings = (_code(x) if isinstance(x, StrEnum) else x for x in vars(params).values())
    words = [*settings, threads, len(pairs)]
    for pair in pairs:
        labels = {}
        words += (_code(config.mces), config.connected is Connectivity.CONNECTED, *masks)
        words += (mask << 4 for mask in masks)
        words += chain(*(_pack_graph(graph, config, labels) for graph in pair))
    return array("i", words).tobytes()


def _decode(left, right, config, row, images):
    status = tuple(EngineStatus)[row.status - 1]
    if status.startswith("unsupported"):
        return EngineResult(status, config)
    atoms = tuple((x, y) for x, y in enumerate(images[: len(left.atoms)]) if y >= 0)
    mapped = zip(left.bonds, images[len(left.atoms) :], strict=True)
    bonds = tuple(pair for pair, image in mapped if image >= 0)
    verdict = verify_chemical_bijection(left, right, atoms, bonds, config)
    if not verdict.valid or (row.bonds, row.atoms) != (len(bonds), len(atoms)):
        raise RuntimeError(f"invalid map: {verdict.faults}")
    value = {"edge_subgraph": (row.bonds,), "induced_atoms": (row.atoms,)}.get(
        config.mces, (row.bonds, row.atoms))
    return EngineResult(status, config, value, atoms, bonds, row.nodes, row.sweeps,
                        row.orbit_prunes, row.peak_arena_bytes)


def solve_batch(
    pairs: Sequence[tuple[MolGraph, MolGraph]], config: McsConfig,
    params: EngineParams = EngineParams(), threads: int = 1,
) -> tuple[EngineResult, ...]:
    """Solve independent pairs on native threads, in input order."""
    config = normalize_config(config)
    data = pack_workload(pairs, config, params, threads)
    ends = [0, *accumulate(len(left.atoms) + len(left.bonds) for left, _ in pairs)]
    rows, images = (_Outcome * len(pairs))(), (ctypes.c_int * ends[-1])()
    _engine().molmcs_solve(data, rows, images)
    return tuple(_decode(*pair, config, row, images[start:end])
                 for pair, row, (start, end) in zip(pairs, rows, pairwise(ends), strict=True))


def solve_mcs(
    left: MolGraph, right: MolGraph, config: McsConfig, params: EngineParams = EngineParams()
) -> EngineResult:
    """Exact optimum of the objective in ``config``."""
    return solve_batch([(left, right)], config, params)[0]


def solve_mces(
    left: MolGraph, right: MolGraph, config: McsConfig, params: EngineParams = EngineParams()
) -> EngineResult:
    """Exact maximum common edge subgraph, possibly disconnected."""
    return solve_mcs(left, right, replace(config, mces=ObjectiveMode.EDGE_SUBGRAPH), params)


def coerce_molecule(mol: object) -> MolGraph:
    """Accept a MolGraph or anything with the RDKit ``Mol`` read methods."""
    if isinstance(mol, MolGraph):
        return mol
    if not {"GetAtoms", "GetBonds"} <= {*dir(mol)}:
        raise ValueError(f"not a molecule: {type(mol).__name__}")
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType())) for b in mol.GetBonds()]
    atoms = []
    for index, atom in enumerate(mol.GetAtoms()):
        tag, hydrogens = str(atom.GetChiralTag()).rpartition("_")[2].lower(), atom.GetTotalNumHs()
        # RDKit's tags refer to the bond order, with the hydrogen after the first neighbour.
        around = [a + b - index for a, b, _ in bonds if index in (a, b)]
        around[1:1] = [IMPLICIT_H] * hydrogens
        atoms.append(AtomSpec(
            atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(), hydrogens,
            ChiralTag(tag), () if tag == ChiralTag.UNSPECIFIED else tuple(around)))
    return build_mol_graph(atoms, bonds)


def _bond_matches(left, right, result):
    image = dict(result.atom_pairs)
    return tuple((left.bonds.index((a, b)), right.bonds.index(tuple(sorted((image[a], image[b])))))
                 for a, b in result.bonds)


def _smarts(left, right, result):
    links, tokens = {x: {} for x, _ in result.atom_pairs}, {}
    for x, y in result.atom_pairs:
        kinds = {f"#{left.atoms[x].element}", f"#{right.atoms[y].element}"}
        if result.config.atomCompare is AtomCompare.ISOTOPES:
            kinds = {f"{left.atoms[x].isotope}*"}
        tokens[x] = f"[{','.join(sorted(kinds))}]"
    for (a, b), (i, j) in zip(result.bonds, _bond_matches(left, right, result), strict=True):
        orders = sorted({left.orders[i], right.orders[j]})
        links[a][b] = links[b][a] = ",".join("-=#:"[_code(order) - 1] for order in orders)
    parent = dict.fromkeys([*links][:1])
    queue = [*parent]
    for x in queue:
        queue += (new := links[x].keys() - parent)
        parent |= dict.fromkeys(new, x)
    loops = [(a, b) for a, b in result.bonds if parent[a] != b and parent[b] != a]
    for label, (a, b) in enumerate(loops, 10):
        for x in (a, b):
            tokens[x] += f"{links[a][b]}%{label}"
    for x in reversed(queue[1:]):
        tokens[parent[x]] += f"({links[x][parent[x]]}{tokens[x]})"
    return tokens[queue[0]] if queue else ""


def _names(kind):
    return {text: member for member in kind for text in (member.value, _rdkit_name(member.value))}


def _run(solver, mols, options, params, settings, fixed, config):
    if len(mols) != 2:
        raise ValueError(f"exactly two molecules are compared, got {len(mols)}")
    for name, value in options.items():
        if str(value) in settings.get(name, ()):
            config = replace(config, **{name: settings[name][str(value)]})
        elif fixed.get(name, params) not in (value, str(value)):
            raise ValueError(f"unsupported: {name}={value!r}")
    left, right = map(coerce_molecule, mols)
    result = solver(left, right, config, params)
    if not result.value:
        raise ValueError(result.status.value)
    return left, right, result, result.status is not EngineStatus.OPTIMAL


def FindMCS(
    mols: Sequence[object], params: EngineParams = EngineParams(), **options: object
) -> McsResult:
    """Pairwise rdFMCS.FindMCS with its keyword names: the compare modes and rule flags of
    McsConfig, and the ``fixed`` ones below. The limit is a node budget."""
    settings = {"atomCompare": _names(AtomCompare), "bondCompare": _names(BondCompare)}
    settings |= dict.fromkeys(
        ("matchValences", "ringMatchesRingOnly", "completeRingsOnly", "matchChiralTag"), _SWITCH)
    fixed = {"maximizeBonds": True, "threshold": 1}
    left, right, result, canceled = _run(
        solve_mcs, mols, options, params, settings, fixed, McsConfig())
    return McsResult(len(result.atom_pairs), len(result.bonds), canceled,
                     _smarts(left, right, result), result.atom_pairs)


def RascalMCES(
    *mols: object, params: EngineParams = EngineParams(), similarityThreshold: float = 0.7,
    **options: object,
) -> list[RascalResult]:
    """Pairwise rdRascalMCES.FindMCES: at most one result, none below the Johnson threshold.
    Options are RascalOptions fields; unlike there, completeAromaticRings is always False."""
    ignore = options.get("ignoreBondOrders") is True
    config = McsConfig(bondCompare=BondCompare.ANY if ignore else BondCompare.ORDER_EXACT)
    left, right, result, late = _run(
        solve_mces, mols, options, params, {"ringMatchesRingOnly": _SWITCH},
        {"completeAromaticRings": False, "allBestMCESs": False, "ignoreBondOrders": ignore}, config)
    sizes = [len(x.atoms) + len(x.bonds) for x in (left, right)]
    similarity = (len(result.atom_pairs) + len(result.bonds)) ** 2 / max(sizes[0] * sizes[1], 1)
    if similarity < similarityThreshold:
        return []
    return [RascalResult(_bond_matches(left, right, result), result.atom_pairs, similarity, late)]
