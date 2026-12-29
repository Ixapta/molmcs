"""Linear-time bijection verifier and exact modular-product reference solvers.

The verifier proves validity only. Maximality needs an OPTIMAL reference result or a verified full
embedding.
"""

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import product

from molmcs.chem_graph import (
    AtomCompare, BondCompare, BondOrder, ChiralTag, Connectivity, McsConfig, MolGraph,
    ObjectiveMode, RuleMode, _bits, atoms_compatible, bonds_compatible, encode_graph,
    normalize_config,
)

DEFAULT_NODE_BUDGET = 200_000

Fault = StrEnum(
    "Fault",
    "INDEX_RANGE DUPLICATE_SOURCE DUPLICATE_TARGET ATOM_TYPE VALENCE CHIRAL_TAG CHIRAL_PARITY "
    "RING_MEMBERSHIP UNMAPPED_ENDPOINT DUPLICATE_BOND MISSING_BOND BOND_TYPE DISCONNECTED "
    "ISOLATED_ATOM NOT_INDUCED OPEN_RING",
)
SolveStatus = StrEnum("SolveStatus", "OPTIMAL BUDGET_EXHAUSTED")


@dataclass(frozen=True)
class Verdict:
    valid: bool
    faults: tuple[Fault, ...]
    work: int


@dataclass(frozen=True)
class ReferenceResult:
    """``value`` is (bonds, atoms), (bonds,) or (atoms,) according to ``config.mces``."""

    status: SolveStatus
    config: McsConfig
    pair_digest: str
    value: tuple[int, ...]
    atom_pairs: tuple[tuple[int, int], ...]
    bonds: tuple[tuple[int, int], ...]  # mapped bonds as left atom indices
    nodes: int


def _pair_digest(left, right):
    return hashlib.sha256(encode_graph(left) + encode_graph(right)).hexdigest()


def _find_bond(graph, a, b):
    return next((bond for other, bond in graph.incident[a] if other == b), -1)


def _parity_agrees(left, u, right, v, image):
    """Fewer than three common neighbours leave the parity undetermined."""
    target = right.atoms[v].stereo
    slots = [target.index(image[n]) if n in image else -1 for n in left.atoms[u].stereo]
    if slots.count(-1) > 1:
        return True
    slots = [5 - sum(slots) if slot < 0 else slot for slot in slots]
    swaps = sum(slots[i] > slots[j] for i in range(4) for j in range(i + 1, 4))
    return (swaps % 2 == 0) == (left.atoms[u].chirality is right.atoms[v].chirality)


def _open_rings(left, right, image):
    """Whether a mapped ring bond lies in no fully mapped ring, and the work spent."""
    counts = defaultdict(list)
    for bond in image:
        for ring in left.bond_rings[bond]:
            counts[ring].append(bond)
    covered, work = 0, len(image) + sum(map(len, counts.values()))
    for ring, members in counts.items():
        mask = left.rings.relevant[ring]
        if len(members) == mask.bit_count():
            target = sum(1 << j for j in set(map(image.get, members)))
            candidates = right.bond_rings[image[members[0]]]
            work += len(members) + len(candidates)
            covered |= mask * any(right.rings.relevant[other] == target for other in candidates)
    return any(left.bond_rings[i] and not covered >> i & 1 for i in image), work


def _atom_faults(left, u, right, v, config):
    """Restates the atom rules independently of atoms_compatible."""
    a, b, strict = left.atoms[u], right.atoms[v], RuleMode.STRICT
    differs = {
        AtomCompare.ELEMENTS: a.element != b.element,
        AtomCompare.ISOTOPES: a.isotope != b.isotope,
        AtomCompare.ANY_HEAVY: [a.element, b.element].count(1) == 1,
    }.get(config.atomCompare)
    crossing = (left.rings.atom_mask >> u ^ right.rings.atom_mask >> v) & 1
    untagged = [a.chirality, b.chirality].count(ChiralTag.UNSPECIFIED)
    checks = {
        Fault.ATOM_TYPE: differs,
        Fault.VALENCE: config.matchValences is strict and left.valences[u] != right.valences[v],
        Fault.CHIRAL_TAG: config.matchChiralTag is strict and untagged == 1,
        Fault.RING_MEMBERSHIP: config.ringMatchesRingOnly is strict and crossing,
    }
    return [fault for fault, failed in checks.items() if failed]


def _bond_faults(left, i, right, j, config):
    kinds, rule = {left.orders[i], right.orders[j]}, config.bondCompare
    mixed = BondOrder.AROMATIC in kinds and BondOrder.TRIPLE not in kinds
    allowed = len(kinds) == 1 or rule is BondCompare.ANY or (mixed and rule is BondCompare.ORDER)
    crossing = bool(left.bond_rings[i]) != bool(right.bond_rings[j])
    crossing = crossing and config.ringMatchesRingOnly is RuleMode.STRICT
    return [Fault.BOND_TYPE] * (not allowed) + [Fault.RING_MEMBERSHIP] * crossing


def verify_chemical_bijection(
    left: MolGraph, right: MolGraph, atom_pairs: Sequence[tuple[int, int]],
    bonds: Sequence[tuple[int, int]], config: McsConfig,
) -> Verdict:
    """Return every fault of a map given as (left, right) atom pairs and left bond atom pairs.
    ``work`` is O(|V'| + |E'|), as degrees are capped and ring tables precomputed."""
    config = normalize_config(config)
    faults, image, inverse, bond_image = [], {}, {}, {}
    work = len(atom_pairs) + len(bonds)
    for u, v in atom_pairs:
        if not (0 <= u < len(left.atoms) and 0 <= v < len(right.atoms)):
            faults.append(Fault.INDEX_RANGE)
            continue
        faults += [Fault.DUPLICATE_SOURCE] * (u in image)
        faults += [Fault.DUPLICATE_TARGET] * (v in inverse)
        faults += _atom_faults(left, u, right, v, config)
        image[u], inverse[v] = v, u
    links = {u: {} for u in image}
    for a, b in bonds:
        if a not in image or b not in image:
            faults.append(Fault.UNMAPPED_ENDPOINT)
            continue
        work += len(left.incident[a]) + len(right.incident[image[a]])
        i, j = _find_bond(left, a, b), _find_bond(right, image[a], image[b])
        if min(i, j) < 0:
            faults.append(Fault.MISSING_BOND)
            continue
        faults += [Fault.DUPLICATE_BOND] * (i in bond_image)
        faults += _bond_faults(left, i, right, j, config)
        bond_image[i], links[a][b], links[b][a] = j, image[b], image[a]
    if config.connected is Connectivity.CONNECTED and image:
        queue = [next(iter(image))]
        seen = set(queue)
        for atom in queue:
            work += 1 + len(links[atom])
            queue += [other for other in links[atom] if other not in seen]
            seen.update(links[atom])
        faults += [Fault.DISCONNECTED] * (len(seen) != len(image))
    single_atom = len(image) == 1 and config.mces is ObjectiveMode.BONDS_THEN_ATOMS
    if config.mces is ObjectiveMode.INDUCED_ATOMS:
        for u, v in image.items():
            work += len(left.incident[u]) + len(right.incident[v])
            lost = any(n in image and i not in bond_image for n, i in left.incident[u])
            extra = any(inverse.get(n, u) not in {u, *links[u]} for n, _ in right.incident[v])
            faults += [Fault.NOT_INDUCED] * (lost or extra)
    elif not single_atom and not all(links.values()):
        faults.append(Fault.ISOLATED_ATOM)
    if config.matchChiralTag is RuleMode.STRICT and Fault.DUPLICATE_TARGET not in faults:
        for u, v in image.items():
            work += 1
            tagged = left.atoms[u].stereo and right.atoms[v].stereo
            if tagged and not _parity_agrees(left, u, right, v, links[u]):
                faults.append(Fault.CHIRAL_PARITY)
    if config.completeRingsOnly is RuleMode.STRICT:
        is_open, spent = _open_rings(left, right, bond_image)
        work += spent
        faults += [Fault.OPEN_RING] * is_open
    return Verdict(not faults, tuple(dict.fromkeys(faults)), work)


def _solve(left, right, config, budget):
    """Maximum clique of a modular product by branch and bound.

    Vertices are oriented bond pairs (atom pairs when induced), so a clique carries its atom map
    and delta-Y exchanges cannot occur. ``rows``/``columns`` index vertices by left/right item.
    """
    induced = config.mces is ObjectiveMode.INDUCED_ATOMS
    linked = config.connected is Connectivity.CONNECTED
    closing = config.completeRingsOnly is RuleMode.STRICT
    atom_ok, bond_ok = (
        {(i, j) for i in range(len(a)) for j in range(len(b)) if rule(left, i, right, j, config)}
        for a, b, rule in ((left.atoms, right.atoms, atoms_compatible),
                           (left.bonds, right.bonds, bonds_compatible))
    )
    best, best_map, best_bonds, nodes, exhausted = (0,), {}, {}, 0, False
    if config.mces is ObjectiveMode.BONDS_THEN_ATOMS:
        best, best_map = (0, min(1, len(atom_ok))), dict(sorted(atom_ok)[:1])
    vertices = [(u, v, ((u, v),)) for u, v in sorted(atom_ok)] if induced else [
        (i, j, maps)
        for i, j in sorted(bond_ok)
        for image in (right.bonds[j], right.bonds[j][::-1])
        if atom_ok.issuperset(maps := tuple(zip(left.bonds[i], image, strict=True)))
    ]
    rows, columns, sources, targets, using = (defaultdict(int) for _ in range(5))
    for index, (row, column, maps) in enumerate(vertices):
        rows[row] |= 1 << index
        columns[column] |= 1 << index
        for u, v in maps:
            using[u, v] |= 1 << index
            sources[u] |= 1 << index
            targets[v] |= 1 << index
    edges = []  # (consistent, adjacent) vertices per vertex
    for index, (row, column, maps) in enumerate(vertices):
        clash = touch = 0
        for u, v in maps:
            clash |= (sources[u] | targets[v]) & ~using[u, v]
            touch |= 0 if induced else using[u, v]
        if induced:
            for (n, i), (m, j) in product(left.incident[row], right.incident[column]):
                touch |= using[n, m] if (i, j) in bond_ok else 0
            for n, _ in left.incident[row]:
                clash |= sources[n]
            for m, _ in right.incident[column]:
                clash |= targets[m]
            clash &= ~touch
        edges.append((~(clash | 1 << index), touch))

    def _extend(index, atoms, bonds):
        """Add a vertex; False when a mapped centre is inverted."""
        row, column, maps = vertices[index]
        atoms.update(maps)
        if induced:
            near = [(i, atoms[n]) for n, i in left.incident[row] if n in atoms]
            bonds.update((i, _find_bond(right, column, m)) for i, m in near)
        else:
            bonds[row] = column
        for u, v in atoms.items() if config.matchChiralTag is RuleMode.STRICT else ():
            image = {n: atoms[n] for n, i in left.incident[u] if i in bonds}
            if left.atoms[u].stereo and not _parity_agrees(left, u, right, v, image):
                return False
        return True

    def _close_rings(allowed, chosen):
        """Drop left ring bonds that can no longer close; 0 when a chosen one is stranded."""
        covered, alive = 0, sum(1 << i for i in rows if i in chosen or rows[i] & allowed)
        for ring in left.rings.relevant:
            covered |= 0 if ring & ~alive else ring
        for i in _bits(alive & left.rings.bond_mask & ~covered):
            allowed &= 0 if i in chosen else ~rows[i]
        return allowed

    def _bound(allowed, atoms, bonds):
        gain = min(sum(1 for g in side.values() if g & allowed) for side in (rows, columns))
        if induced:
            return (atoms + gain,)
        fresh = gain + (atoms == 0) if linked else 2 * gain
        limit = min(len(left.atoms), len(right.atoms), atoms + fresh)
        return (bonds + gain, limit)[: len(best)]

    def _visit(atoms, bonds, allowed, near):
        nonlocal best, best_map, best_bonds, nodes, exhausted
        value = (len(atoms),) if induced else (len(bonds), len(atoms))[: len(best)]
        if value > best and not (closing and _open_rings(left, right, bonds)[0]):
            best, best_map, best_bonds = value, atoms, bonds
        while nodes < budget:
            nodes += 1
            if closing and not induced:
                allowed = _close_rings(allowed, bonds)
            if not allowed or _bound(allowed, len(atoms), len(bonds)) <= best:
                return
            pool = allowed & near if linked and atoms else allowed
            if not pool:
                return
            row = min((g & pool for g in rows.values() if g & pool), key=int.bit_count)
            for index in sorted(_bits(row), key=lambda i: -(edges[i][0] & allowed).bit_count()):
                grown, joined = dict(atoms), dict(bonds)
                if _extend(index, grown, joined):
                    _visit(grown, joined, allowed & edges[index][0], near | edges[index][1])
            allowed &= ~row  # leave this left item unmatched
        exhausted = True

    _visit({}, {}, (1 << len(vertices)) - 1, 0)
    status = SolveStatus.BUDGET_EXHAUSTED if exhausted else SolveStatus.OPTIMAL
    pairs = tuple(sorted(best_map.items()))
    mapped = tuple(left.bonds[i] for i in sorted(best_bonds))
    return ReferenceResult(status, config, _pair_digest(left, right), best, pairs, mapped, nodes)


def solve_reference_mcs(
    left: MolGraph, right: MolGraph, config: McsConfig, node_budget: int = DEFAULT_NODE_BUDGET
) -> ReferenceResult:
    """Exact (bonds, atoms) or induced-atom optimum if the status is OPTIMAL."""
    config = normalize_config(config)
    if config.mces is ObjectiveMode.EDGE_SUBGRAPH:
        raise ValueError("edge_subgraph objective belongs to solve_reference_mces")
    return _solve(left, right, config, node_budget)


def solve_reference_mces(
    left: MolGraph, right: MolGraph, config: McsConfig, node_budget: int = DEFAULT_NODE_BUDGET
) -> ReferenceResult:
    """Exact maximum common edge subgraph, possibly disconnected."""
    config = normalize_config(replace(config, mces=ObjectiveMode.EDGE_SUBGRAPH))
    return _solve(left, right, config, node_budget)
