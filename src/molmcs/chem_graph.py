"""Molecular graphs, a bounded SMILES reader, a canonical codec and MCS predicates."""

import hashlib
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from itertools import groupby

MAX_ATOMS = 1024
MAX_DEGREE = 8
MAX_CYCLES = 4096
IMPLICIT_H = -1

# Every StrEnum value below is the lower-case member name.
RejectReason = StrEnum(
    "RejectReason",
    "EMPTY SIZE ATOM_FIELD BOND_FIELD DEGREE STEREO RING_FAMILY PERMUTATION TOKEN BRACKET BRANCH "
    "RING_CLOSURE DANGLING_BOND VALENCE AROMATIC MAGIC VERSION TRUNCATED TRAILING CHECKSUM "
    "NONCANONICAL",
)
_R = RejectReason


class GraphError(ValueError):
    def __init__(self, reason: StrEnum, detail: object) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


class BondOrder(IntEnum):
    """Values equal the RDKit BondType codes."""

    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    AROMATIC = 12


ChiralTag = StrEnum("ChiralTag", "UNSPECIFIED CCW CW")
AtomCompare = StrEnum("AtomCompare", "ANY ELEMENTS ISOTOPES ANY_HEAVY")
BondCompare = StrEnum("BondCompare", "ANY ORDER ORDER_EXACT")
RuleMode = StrEnum("RuleMode", "RELAXED STRICT")
Connectivity = StrEnum("Connectivity", "CONNECTED FRAGMENTED")
ObjectiveMode = StrEnum("ObjectiveMode", "BONDS_THEN_ATOMS EDGE_SUBGRAPH INDUCED_ATOMS")


@dataclass(frozen=True)
class McsConfig:
    """Predicate matrix; the defaults are those of rdFMCS.FindMCS."""

    atomCompare: AtomCompare = AtomCompare.ELEMENTS
    bondCompare: BondCompare = BondCompare.ORDER
    ringMatchesRingOnly: RuleMode = RuleMode.RELAXED
    completeRingsOnly: RuleMode = RuleMode.RELAXED
    matchValences: RuleMode = RuleMode.RELAXED
    matchChiralTag: RuleMode = RuleMode.RELAXED
    connected: Connectivity = Connectivity.CONNECTED
    mces: ObjectiveMode = ObjectiveMode.BONDS_THEN_ATOMS


@dataclass(frozen=True)
class AtomSpec:
    """``stereo`` lists a tagged atom's four neighbours in SMILES order."""

    element: int
    isotope: int = 0
    charge: int = 0
    hydrogens: int = 0
    chirality: ChiralTag = ChiralTag.UNSPECIFIED
    stereo: tuple[int, ...] = ()


@dataclass(frozen=True)
class RingSet:
    """Bond masks of one minimum cycle basis (SSSR) and of the union of all such bases."""

    basis: tuple[int, ...]
    relevant: tuple[int, ...]
    atom_mask: int
    bond_mask: int


@dataclass(frozen=True)
class MolGraph:
    atoms: tuple[AtomSpec, ...]
    bonds: tuple[tuple[int, int], ...]
    orders: tuple[BondOrder, ...]
    valences: tuple[int, ...]
    aromatic_mask: int
    adjacency: tuple[int, ...]
    incident: tuple[tuple[tuple[int, int], ...], ...]  # (neighbour, bond index) per atom
    rings: RingSet
    bond_rings: tuple[tuple[int, ...], ...]  # indices into rings.relevant per bond


_NUMBERS = dict(H=1, B=5, C=6, N=7, O=8, F=9, Si=14, P=15, S=16, Cl=17, Se=34, Br=35, I=53)
_VALENCES = {5: (3,), 6: (4,), 7: (3,), 8: (2,), 15: (3, 5), 16: (2, 4, 6)}
_VALENCES |= dict.fromkeys((9, 17, 35, 53), (1,))
_SYMBOLS = dict(zip("-=#:", BondOrder, strict=True))
_TOKEN = re.compile(
    r"(?P<atom>\[[^\[\]]*\]|Br|Cl|[BCNOPSFIbcnops])|(?P<bond>[-=#:])|(?P<open>\()|(?P<close>\))"
    r"|(?P<ring>%[0-9]{2}|[0-9])|(?P<dot>\.)|(?P<unknown>[\s\S])"
)
_BRACKET = re.compile(
    r"\[([0-9]{1,3})?(Si|Se|Cl|Br|[HBCNOFPSI]|se|[bcnops])(@@?)?(H[0-9]?)?([+-][0-9]?)?\]"
)
_HEADER = struct.Struct(">4sBHH")
_ATOM = struct.Struct(">BHbBB4h")
_BOND = struct.Struct(">HHB")
_MAGIC, _VERSION, _DIGEST_BYTES = b"MCSG", 1, 8
_NO_STEREO = (-2, -2, -2, -2)
_TAGS = tuple(ChiralTag)


def _require(condition, reason, detail=""):
    if not condition:
        raise GraphError(reason, detail)


def _bits(mask):
    return [index for index in range(mask.bit_length()) if mask >> index & 1]


def _reduce(rows, vector):
    while vector and (row := rows.get(vector.bit_length())):
        vector ^= row
    return vector


def _cycles_through(root, links):
    """Every relevant cycle with highest atom ``root``, plus some that reduce to shorter ones."""
    paths, level, found = {root: [0]}, [root], set()  # atom -> bond masks of its shortest paths
    while level:
        fresh = {}
        for atom in level:
            for other, bond in links[atom]:
                if other < root and other not in paths:
                    fresh.setdefault(other, []).extend(b | 1 << bond for b in paths[atom])
                    _require(len(fresh[other]) <= MAX_CYCLES, _R.RING_FAMILY, root)
        paths |= fresh
        level = fresh
    for atom, routes in paths.items():
        for other, bond in links[atom]:
            for route in paths.get(other, ()) if other < atom < root else ():
                found.update(route ^ b ^ 1 << bond for b in routes)
                _require(len(found) <= MAX_CYCLES, _R.RING_FAMILY, root)
    return found


def _incidence(atom_count, bonds):
    links = [[] for _ in range(atom_count)]
    for index, (a, b) in enumerate(bonds):
        links[a].append((b, index))
        links[b].append((a, index))
    return links


def perceive_rings(atom_count: int, bonds: Sequence[tuple[int, int]]) -> RingSet:
    links = _incidence(atom_count, bonds)
    routes = {}  # atom -> bond mask of its spanning-tree path
    for root in range(atom_count):
        queue = [] if root in routes else [root]
        routes.setdefault(root, 0)
        for atom in queue:
            for other, bond in links[atom]:
                if other not in routes:
                    routes[other] = routes[atom] | 1 << bond
                    queue.append(other)
    bond_mask = 0
    for bond, (a, b) in enumerate(bonds):
        bond_mask |= routes[a] ^ routes[b] ^ 1 << bond  # fundamental cycle, 0 for a tree bond
    links = [[(n, bond) for n, bond in row if bond_mask >> bond & 1] for row in links]
    cycles = set().union(*(_cycles_through(root, links) for root in range(atom_count))) - {0}
    basis, relevant, rows = [], [], {}
    for _, group in groupby(sorted(cycles, key=lambda c: (c.bit_count(), c)), int.bit_count):
        group = list(group)
        relevant += [cycle for cycle in group if _reduce(rows, cycle)]
        for cycle in group:
            if rest := _reduce(rows, cycle):
                rows[rest.bit_length()] = rest
                basis.append(cycle)
    atom_mask = sum(1 << atom for atom, row in enumerate(links) if row)
    return RingSet(tuple(basis), tuple(relevant), atom_mask, bond_mask)


def _total_valence(atom, orders):
    aromatic = orders.count(BondOrder.AROMATIC)
    total = atom.hydrogens + sum(orders) - 12 * aromatic + aromatic * 3 // 2
    allowed = [v for v in _VALENCES.get(atom.element, ()) if v <= total]
    if aromatic and allowed and total - allowed[-1] <= 1:
        return allowed[-1]  # [nH], o, s, exocyclic C=O: drop the 1.5-order excess like RDKit
    return total


def build_mol_graph(atoms: Sequence[AtomSpec], bonds: Sequence[tuple[int, int, int]]) -> MolGraph:
    count = len(atoms)
    _require(count, _R.EMPTY)
    _require(count <= MAX_ATOMS, _R.SIZE, count)
    table = {}
    for a, b, order in bonds:
        key = (min(a, b), max(a, b))
        valid = 0 <= key[0] < key[1] < count and key not in table and order in tuple(BondOrder)
        _require(valid, _R.BOND_FIELD, (a, b, order))
        table[key] = BondOrder(order)
    pairs = tuple(sorted(table))
    orders = tuple(table[pair] for pair in pairs)
    incident = _incidence(count, pairs)
    around = [[orders[bond] for _, bond in row] for row in incident]
    for atom, row in zip(atoms, incident, strict=True):
        valid = 1 <= atom.element <= 118 and 0 <= atom.isotope <= 999
        valid = valid and -8 <= atom.charge <= 8 and 0 <= atom.hydrogens <= 8
        _require(valid, _R.ATOM_FIELD, atom)
        _require(len(row) <= MAX_DEGREE, _R.DEGREE, atom)
        expected = []
        if atom.chirality is not ChiralTag.UNSPECIFIED:
            expected = [IMPLICIT_H] * atom.hydrogens + sorted(other for other, _ in row)
            valid = len(expected) == 4 and atom.hydrogens < 2
        _require(valid and sorted(atom.stereo) == expected, _R.STEREO, atom)
    rings = perceive_rings(count, pairs)
    member = [[r for r, m in enumerate(rings.relevant) if m >> i & 1] for i in range(len(pairs))]
    return MolGraph(
        tuple(atoms), pairs, orders, tuple(map(_total_valence, atoms, around)),
        sum(1 << i for i, row in enumerate(around) if BondOrder.AROMATIC in row),
        tuple(sum(1 << other for other, _ in row) for row in incident),
        tuple(map(tuple, incident)), rings, tuple(map(tuple, member)),
    )


def _bracket_atom(token):
    match = _BRACKET.fullmatch(token)
    _require(match, _R.BRACKET, token)
    isotope, symbol, chiral, hydrogens, charge = match.groups("")
    signed = charge + "1" if len(charge) == 1 else charge
    count = int(hydrogens[1:] or 1) if hydrogens else 0
    tag = _TAGS[len(chiral)]
    number = _NUMBERS[symbol.capitalize()]
    return AtomSpec(number, int(isotope or 0), int(signed or 0), count, tag), symbol


def parse_smiles_subset(text: str) -> MolGraph:
    """Read organic and bracket atoms, ``- = # :``, branches, ring closures and ``.``.

    An unmarked bond between aromatic atoms is aromatic inside a ring and single otherwise, so a
    single ring bond between them (fluorene) needs ``-``.
    """
    atoms, lower, organic, order, bonds, stack = [], [], [], [], [], []
    open_rings = {}  # label -> (atom, bond symbol, slot in the atom's neighbour order)
    previous, pending = -1, ""
    for match in _TOKEN.finditer(text):
        kind, token = match.lastgroup, match.group()
        _require(kind != "unknown", _R.TOKEN, match)
        if kind == "atom":
            index = len(atoms)
            organic.append(token[0] != "[")
            atom, symbol = _bracket_atom(f"[{token}]" if organic[-1] else token)
            atoms.append(atom)
            lower.append(symbol.islower())
            order.append([])
            if previous >= 0:
                bonds.append((previous, index, pending))
                order[previous].append(index)
                order[index].append(previous)
            order[index] += [IMPLICIT_H] * atom.hydrogens
            previous, pending = index, ""
            continue
        _require(previous >= 0, _R.DANGLING_BOND, match)
        if kind == "ring":
            label = int(token.lstrip("%"))
            if label in open_rings:
                other, symbol, slot = open_rings.pop(label)
                _require(pending in ("", symbol) or not symbol, _R.RING_CLOSURE, match)
                bonds.append((other, previous, symbol or pending))
                order[other][slot] = previous
                order[previous].append(other)
            else:
                open_rings[label] = (previous, pending, len(order[previous]))
                order[previous].append(IMPLICIT_H)
            pending = ""
            continue
        _require(not pending, _R.DANGLING_BOND, match)
        if kind == "bond":
            pending = token
        elif kind == "open":
            stack.append(previous)
        else:
            _require(bool(stack) == (kind == "close"), _R.BRANCH, match)
            previous = stack.pop() if stack else -1
    _require(atoms, _R.EMPTY)
    _require(len(atoms) <= MAX_ATOMS, _R.SIZE, len(atoms))
    _require(not pending and previous >= 0, _R.DANGLING_BOND)
    _require(not stack, _R.BRANCH)
    pairs = [(a, b) for a, b, _ in bonds]
    _require(not open_rings and all(a != b for a, b in pairs), _R.RING_CLOSURE)
    ring_mask = perceive_rings(len(atoms), pairs).bond_mask
    orders = []
    for index, (a, b, symbol) in enumerate(bonds):
        aromatic = lower[a] and lower[b] and ring_mask >> index & 1
        _require(symbol != ":" or aromatic, _R.AROMATIC, (a, b))
        orders.append(_SYMBOLS[symbol or "-:"[bool(aromatic)]])
    for index, row in enumerate(_incidence(len(atoms), pairs)):
        atom, around = atoms[index], [orders[bond] for _, bond in row]
        aromatic = around.count(BondOrder.AROMATIC) >= 2
        _require(aromatic or not lower[index], _R.AROMATIC, index)
        if organic[index]:
            used = _total_valence(atom, around)
            room = [valence - used for valence in _VALENCES[atom.element] if valence >= used]
            _require(room, _R.VALENCE, index)
            atom = replace(atom, hydrogens=room[0])
        if atom.chirality is not ChiralTag.UNSPECIFIED:
            atom = replace(atom, stereo=tuple(order[index]))
        atoms[index] = atom
    return build_mol_graph(atoms, [(*p, o) for p, o in zip(pairs, orders, strict=True)])


def encode_graph(graph: MolGraph) -> bytes:
    parts = [_HEADER.pack(_MAGIC, _VERSION, len(graph.atoms), len(graph.bonds))]
    for a in graph.atoms:
        tag, stereo = _TAGS.index(a.chirality), a.stereo or _NO_STEREO
        parts.append(_ATOM.pack(a.element, a.isotope, a.charge, a.hydrogens, tag, *stereo))
    for pair, order in zip(graph.bonds, graph.orders, strict=True):
        parts.append(_BOND.pack(*pair, order))
    body = b"".join(parts)
    return body + hashlib.sha256(body).digest()[:_DIGEST_BYTES]


def decode_graph(data: bytes) -> MolGraph:
    """Inverse of encode_graph; rejects every other byte string."""
    _require(data[:4] == _MAGIC[: len(data)], _R.MAGIC, data[:4])
    _require(len(data) >= _HEADER.size, _R.TRUNCATED, len(data))
    _, version, atom_count, bond_count = _HEADER.unpack_from(data)
    _require(version == _VERSION, _R.VERSION, version)
    middle = _HEADER.size + atom_count * _ATOM.size
    end = middle + bond_count * _BOND.size
    size = end + _DIGEST_BYTES
    _require(len(data) == size, _R.TRUNCATED if len(data) < size else _R.TRAILING, len(data))
    digest = hashlib.sha256(data[:end]).digest()[:_DIGEST_BYTES]
    _require(digest == data[end:], _R.CHECKSUM)
    atoms = []
    for *fields, tag, a, b, c, d in _ATOM.iter_unpack(data[_HEADER.size : middle]):
        _require(tag < len(_TAGS), _R.STEREO, tag)
        stereo = () if a == _NO_STEREO[0] else (a, b, c, d)
        atoms.append(AtomSpec(*fields, _TAGS[tag], stereo))
    graph = build_mol_graph(atoms, list(_BOND.iter_unpack(data[middle:end])))
    _require(encode_graph(graph) == data, _R.NONCANONICAL)
    return graph


def permute_graph(graph: MolGraph, permutation: Sequence[int]) -> MolGraph:
    """Relabel atoms: old index ``i`` becomes ``permutation[i]``."""
    atoms = list(graph.atoms)
    _require(sorted(permutation) == [*range(len(atoms))], _R.PERMUTATION, permutation)
    for old, atom in enumerate(graph.atoms):
        stereo = tuple(n if n == IMPLICIT_H else permutation[n] for n in atom.stereo)
        atoms[permutation[old]] = replace(atom, stereo=stereo)
    pairs = zip(graph.bonds, graph.orders, strict=True)
    return build_mol_graph(atoms, [(permutation[a], permutation[b], o) for (a, b), o in pairs])


def normalize_config(config: McsConfig) -> McsConfig:
    """completeRingsOnly implies ringMatchesRingOnly; MCES is always fragmented."""
    if config.completeRingsOnly is RuleMode.STRICT:
        config = replace(config, ringMatchesRingOnly=RuleMode.STRICT)
    if config.mces is ObjectiveMode.EDGE_SUBGRAPH:
        config = replace(config, connected=Connectivity.FRAGMENTED)
    return config


def _ring_rule_holds(config, left_mask, i, right_mask, j):
    strict = RuleMode.STRICT in (config.ringMatchesRingOnly, config.completeRingsOnly)
    return not strict or left_mask >> i & 1 == right_mask >> j & 1


def atoms_compatible(left: MolGraph, u: int, right: MolGraph, v: int, config: McsConfig) -> bool:
    """matchChiralTag compares only tag presence here, as parity needs a map."""
    a, b = left.atoms[u], right.atoms[v]
    accepted = {
        AtomCompare.ANY: True,
        AtomCompare.ELEMENTS: a.element == b.element,
        AtomCompare.ISOTOPES: a.isotope == b.isotope,
        AtomCompare.ANY_HEAVY: (a.element == 1) == (b.element == 1),
    }[config.atomCompare]
    relaxed = RuleMode.RELAXED
    accepted &= config.matchValences is relaxed or left.valences[u] == right.valences[v]
    accepted &= config.matchChiralTag is relaxed or bool(a.stereo) == bool(b.stereo)
    return accepted and _ring_rule_holds(config, left.rings.atom_mask, u, right.rings.atom_mask, v)


def bonds_compatible(left: MolGraph, i: int, right: MolGraph, j: int, config: McsConfig) -> bool:
    """ORDER is not transitive: aromatic matches single and double, which differ."""
    a, b = left.orders[i], right.orders[j]
    accepted = config.bondCompare is BondCompare.ANY or a is b
    if config.bondCompare is BondCompare.ORDER:
        accepted = accepted or (BondOrder.AROMATIC in (a, b) and BondOrder.TRIPLE not in (a, b))
    return accepted and _ring_rule_holds(config, left.rings.bond_mask, i, right.rings.bond_mask, j)
