"""Pairwise rdFMCS and rdRascalMCES adapters for the v5 engine."""

from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module, util
from math import isfinite

from molmcs.chem_graph import GraphError, MolGraph, parse_smiles_subset
from molmcs.v5_engine import (
    PackedMolV5, RingPolicy, V5AtomCompare, V5BondCompare, V5Config, V5Objective,
    ValencePolicy, solve_v5_batch, solve_v5_pair,
)


class AtomCompare:
    CompareAny = V5AtomCompare.ANY
    CompareElements = V5AtomCompare.ELEMENTS
    CompareIsotopes = V5AtomCompare.ISOTOPES
    CompareAnyHeavyAtom = V5AtomCompare.ANY_HEAVY


class BondCompare:
    CompareAny = V5BondCompare.ANY
    CompareOrder = V5BondCompare.ORDER_RDKIT
    CompareOrderExact = V5BondCompare.ORDER_EXACT


class McesConnectivity(StrEnum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"


class RascalBondOrderMode(StrEnum):
    EXACT = "exact"
    IGNORE = "ignore"


Pairs = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class DropInMCSResult:
    numAtoms: int
    numBonds: int
    canceled: bool
    smartsString: str
    atomMap: Pairs
    bondMap: Pairs
    nodes: int
    elapsed_ns: int


@dataclass(frozen=True)
class DropInMCESResult:
    numBonds: int
    numAtoms: int
    timedOut: bool
    similarity: float
    _bond_matches: Pairs
    _atom_matches: Pairs
    nodes: int
    elapsed_ns: int

    def bondMatches(self):
        return list(self._bond_matches)

    def atomMatches(self):
        return list(self._atom_matches)


def _molecule(mol):
    if isinstance(mol, MolGraph):
        return mol
    if isinstance(mol, str):
        try:
            return parse_smiles_subset(mol)
        except GraphError:
            if util.find_spec("rdkit") is None:
                raise
            parsed = import_module("rdkit.Chem").MolFromSmiles(mol)
            if parsed is None:
                raise
            return parsed
    if callable(getattr(mol, "to_rdkit", None)):
        mol = mol.to_rdkit()
    if callable(getattr(mol, "GetAtoms", None)) and callable(getattr(mol, "GetBonds", None)):
        return mol
    raise ValueError(f"not a molecule: {type(mol).__name__}")


def _pair(values):
    if not hasattr(values, "__iter__") or isinstance(values, (str, bytes)):
        raise ValueError("expected an iterable of exactly two molecules")
    values = tuple(values)
    if len(values) != 2:
        raise ValueError("expected exactly two molecules")
    return tuple(map(_molecule, values))


def _flags(options, allowed):
    if unknown := options.keys() - allowed:
        raise ValueError(f"unsupported options: {', '.join(sorted(unknown))}")
    for name, value in options.items():
        if type(value) is not bool:
            raise ValueError(f"{name} must be a bool")


def _rings(policy, options):
    policy = RingPolicy(policy)
    if options.get("completeRingsOnly"):
        return RingPolicy.COMPLETE_RINGS
    if options.get("ringMatchesRingOnly") and policy is RingPolicy.RELAXED:
        return RingPolicy.RING_ONLY
    return policy


def _timeout(seconds):
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        raise ValueError("timeout must be a number of seconds")
    if not isfinite(seconds) or not 0 <= seconds < (2**63 - 1) / 1e9:
        raise ValueError("timeout is outside the supported range")
    return max(1, round(seconds * 1e9)) if seconds else 0


def _compare(value, namespace, native):
    name = str(value)
    if hasattr(namespace, name) and name.startswith("Compare"):
        return getattr(namespace, name)
    return native(value)


def _fmcs(atom, bond, ring, valence, timeout, options):
    _flags(options, {"ringMatchesRingOnly", "completeRingsOnly", "matchValences"})
    valence = ValencePolicy(valence)
    if options.get("matchValences"):
        valence = ValencePolicy.STRICT
    return V5Config(_compare(atom, AtomCompare, V5AtomCompare),
                    _compare(bond, BondCompare, V5BondCompare),
                    ring_policy=_rings(ring, options), valence_policy=valence,
                    timeout_ns=_timeout(timeout))


_RASCAL_FLAGS = {"singleLargestFrag", "ignoreBondOrders", "ringMatchesRingOnly",
                 "completeRingsOnly", "matchValences"}
# The other RDKit 2026.09.3 fields with the values accepted for each. All are RDKit defaults except
# completeAromaticRings=False, which is what the engine does. It does not complete aromatic rings;
# the default True is accepted, without effect, so that an unmodified RascalOptions() works.
_RASCAL_FIXED = {
    "allBestMCESs": (False,), "completeAromaticRings": (False, True),
    "completeSmallestRings": (False,), "equivalentAtoms": ("",),
    "exactConnectionsMatch": (False,), "ignoreAtomAromaticity": (True,),
    "maxBestMCESs": (10000,), "maxBondMatchPairs": (1000,), "maxFragSeparation": (-1,),
    "minCliqueSize": (0,), "minFragSize": (-1,), "returnEmptyMCES": (False,),
}


def _rascal_options(opts):
    if opts is None:
        return {}
    supported = _RASCAL_FLAGS | {"similarityThreshold", "timeout"}
    names = {name for name in dir(opts)
             if not name.startswith("_") and not callable(getattr(opts, name))}
    if not names & supported:
        raise ValueError("expected a RascalOptions-like object")
    for name in names - supported:
        value, allowed = getattr(opts, name), _RASCAL_FIXED.get(name, ())
        # Compare types too, since False == 0 and True == 1.
        if not any(type(value) is type(ok) and value == ok for ok in allowed):
            raise ValueError(f"unsupported RascalOptions field: {name}={value!r}")
    return {name: getattr(opts, name) for name in names & supported}


def _mces(connectivity, ring, order, timeout, threshold, options):
    _flags(options, _RASCAL_FLAGS)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("similarityThreshold must be numeric")
    if not 0 <= threshold <= 1:
        raise ValueError("similarityThreshold must be in [0, 1]")
    connectivity = McesConnectivity(connectivity)
    order = RascalBondOrderMode(order)
    if options.get("singleLargestFrag"):
        connectivity = McesConnectivity.CONNECTED
    if options.get("ignoreBondOrders"):
        order = RascalBondOrderMode.IGNORE
    return V5Config(
        bond_compare=V5BondCompare.ANY if order is RascalBondOrderMode.IGNORE
        else V5BondCompare.ORDER_EXACT,
        objective=V5Objective("mces_" + connectivity),
        ring_policy=_rings(ring, options),
        valence_policy=ValencePolicy.STRICT if options.get("matchValences")
        else ValencePolicy.RELAXED, timeout_ns=_timeout(timeout),
    )


def _sizes(mol):
    if isinstance(mol, MolGraph):
        return len(mol.atoms), len(mol.bonds)
    return len(tuple(mol.GetAtoms())), len(tuple(mol.GetBonds()))


def _johnson(atoms, bonds, left_size, right_size):
    return (atoms + bonds) ** 2 / max(left_size * right_size, 1)


def _smarts(pair, result, config):
    """Serialize the mapped subgraph with branches and explicit ring closures."""
    if not result.atom_pairs:
        return ""
    left, right = [PackedMolV5(mol).columns for mol in pair]
    tokens = {}
    for a, b in result.atom_pairs:
        if config.atom_compare is V5AtomCompare.ISOTOPES:
            tokens[a] = f"[{left[2][a]}*]"
        else:
            elements = sorted({left[0][a], right[0][b]})
            tokens[a] = "[" + ",".join(f"#{element}" for element in elements) + "]"
    links = {a: {} for a in tokens}
    for i, j in result.bond_pairs:
        a, b = int(left[5][i]), int(left[6][i])
        orders = sorted({left[7][i], right[7][j]})
        symbol = ",".join({1: "-", 2: "=", 3: "#", 12: ":"}.get(o, "~") for o in orders)
        links[a][b] = links[b][a] = symbol
    root = next(iter(tokens))
    children = {a: [] for a in tokens}
    seen = {root}
    closures = set()

    def visit(a, parent):
        for b, symbol in links[a].items():
            if b not in seen:
                children[a].append((b, symbol))
                seen.add(b)
                visit(b, a)
            elif b != parent and (b, symbol) not in children[a]:
                closures.add(tuple(sorted((a, b))))

    visit(root, None)
    for number, (a, b) in enumerate(sorted(closures), 1):
        label = str(number) if number < 10 else f"%{number}"
        tokens[a] += links[a][b] + label
        tokens[b] += label

    def render(a):
        branches = [symbol + render(b) for b, symbol in children[a]]
        return tokens[a] + "".join(f"({branch})" for branch in branches[:-1]) + "".join(branches[-1:])

    return render(root)


def _mcs_result(pair, result, config):
    return DropInMCSResult(result.num_atoms, result.num_bonds, result.timed_out,
                           _smarts(pair, result, config), result.atom_pairs, result.bond_pairs,
                           result.nodes_visited, result.elapsed_ns)


def _mces_result(pair, result, threshold):
    score = _johnson(result.num_atoms, result.num_bonds, *(sum(_sizes(mol)) for mol in pair))
    if score < threshold:
        return []
    return [DropInMCESResult(result.num_bonds, result.num_atoms, result.timed_out, score,
                             result.bond_pairs, result.atom_pairs, result.nodes_visited,
                             result.elapsed_ns)]


def FindMCS(mols, *, atomCompare=V5AtomCompare.ELEMENTS, bondCompare=V5BondCompare.ORDER_RDKIT,
            ring_policy=RingPolicy.RELAXED, valence_policy=ValencePolicy.RELAXED,
            timeout=3600.0, library_path=None, **rdkit_options) -> DropInMCSResult:
    config = _fmcs(atomCompare, bondCompare, ring_policy, valence_policy, timeout, rdkit_options)
    pair = _pair(mols)
    return _mcs_result(pair, solve_v5_pair(*pair, config, library_path=library_path), config)


def FindMCSBatch(pairs, *, threads=1, atomCompare=V5AtomCompare.ELEMENTS,
                 bondCompare=V5BondCompare.ORDER_RDKIT, ring_policy=RingPolicy.RELAXED,
                 valence_policy=ValencePolicy.RELAXED, timeout=60.0, library_path=None,
                 **rdkit_options) -> tuple[DropInMCSResult, ...]:
    config = _fmcs(atomCompare, bondCompare, ring_policy, valence_policy, timeout, rdkit_options)
    pairs = tuple(map(_pair, pairs))
    results = solve_v5_batch(pairs, config, threads=threads, library_path=library_path)
    return tuple(_mcs_result(p, r, config) for p, r in zip(pairs, results, strict=True))


def FindMCES(mol1, mol2, opts=None, *, connectivity=McesConnectivity.DISCONNECTED,
             ring_policy=RingPolicy.RELAXED, bond_order_mode=RascalBondOrderMode.EXACT,
             similarityThreshold: float | None = None, timeout: float | None = None,
             library_path=None, **rascal_options) -> list[DropInMCESResult]:
    """Explicit keywords override ``opts``; the defaults are threshold 0.0 and 60 seconds."""
    options = _rascal_options(opts)
    option_timeout = options.pop("timeout", 60.0)
    option_threshold = options.pop("similarityThreshold", 0.0)
    timeout = option_timeout if timeout is None else timeout
    threshold = option_threshold if similarityThreshold is None else similarityThreshold
    config = _mces(connectivity, ring_policy, bond_order_mode, timeout, threshold,
                   options | rascal_options)
    pair = _pair((mol1, mol2))
    return _mces_result(pair, solve_v5_pair(*pair, config, library_path=library_path), threshold)


def FindMCESBatch(pairs, *, threads=1, connectivity=McesConnectivity.DISCONNECTED,
                  ring_policy=RingPolicy.RELAXED, bond_order_mode=RascalBondOrderMode.EXACT,
                  similarityThreshold=0.0, timeout=60.0, library_path=None,
                  **rascal_options) -> tuple[list[DropInMCESResult], ...]:
    config = _mces(connectivity, ring_policy, bond_order_mode, timeout, similarityThreshold,
                   rascal_options)
    pairs = tuple(map(_pair, pairs))
    results = solve_v5_batch(pairs, config, threads=threads, library_path=library_path)
    return tuple(_mces_result(p, r, similarityThreshold) for p, r in zip(pairs, results, strict=True))
