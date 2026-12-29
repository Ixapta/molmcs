"""Certified FEP mappings and exact all-pairs similarities."""

from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import combinations
from math import exp, isfinite
from time import perf_counter_ns

import numpy as np

from .bijection_oracle import verify_chemical_bijection
from .chem_graph import McsConfig, MolGraph, RuleMode
from .rdkit_dropin import Pairs, _johnson, _molecule, _sizes
from .simd_engine import coerce_molecule
from .v5_engine import (
    RingPolicy, V5BondCompare, V5Config, V5Objective, ValencePolicy, solve_v5_batch, solve_v5_pair,
)


class FepMappingPolicy(StrEnum):
    RING_PRESERVING = "ring_preserving"
    STRICT_VALENCE_RING = "strict_valence_ring"
    SCAFFOLD_RELAXED = "scaffold_relaxed"


class FepScoringMetric(StrEnum):
    LOMAP_EXP = "lomap_exp"
    TANIMOTO_MCES = "tanimoto_mces"
    JOHNSON_SIMILARITY = "johnson_similarity"


MatrixObjective = StrEnum("MatrixObjective", "FMCS_CONNECTED MCES_DISCONNECTED MCES_CONNECTED")


@dataclass(frozen=True)
class FepAtomMapping:
    componentA_to_componentB: dict[int, int]
    atom_pairs: Pairs
    bond_pairs: Pairs
    num_core_atoms: int
    num_core_bonds: int
    num_perturbation_atoms: int
    lomap_score: float
    johnson_similarity: float
    ring_preserved: bool
    valence_preserved: bool
    bijection_valid: bool


@dataclass(frozen=True)
class FepNetworkEdge:
    left_idx: int
    right_idx: int
    left_label: str
    right_label: str
    mapping: FepAtomMapping


@dataclass(frozen=True)
class FepPerturbationNetwork:
    labels: tuple[str, ...]
    edges: tuple[FepNetworkEdge, ...]
    total_lomap_score: float
    num_ligands: int


@dataclass(frozen=True)
class SimilarityMatrixResult:
    labels: tuple[str, ...]
    bond_counts: np.ndarray
    atom_counts: np.ndarray
    similarity: np.ndarray
    objective: MatrixObjective
    metric: FepScoringMetric
    threads: int
    wall_ns: int


def _fep_config(policy, beta):
    if not isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    policy = FepMappingPolicy(policy)
    return V5Config(
        ring_policy=RingPolicy.RELAXED if policy is FepMappingPolicy.SCAFFOLD_RELAXED
        else RingPolicy.COMPLETE_RINGS,
        valence_policy=ValencePolicy.STRICT if policy is FepMappingPolicy.STRICT_VALENCE_RING
        else ValencePolicy.RELAXED,
    )


def _fep_input(value):
    mol = _molecule(value)
    if isinstance(mol, MolGraph):
        return mol, tuple(range(len(mol.bonds)))
    graph = coerce_molecule(mol)
    source_indices = {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))): i
        for i, bond in enumerate(mol.GetBonds())
    }
    graph = replace(graph, valences=tuple(atom.GetTotalValence() for atom in mol.GetAtoms()))
    return graph, tuple(source_indices[bond] for bond in graph.bonds)


def _closed(graph, selected):
    mask = sum(1 << i for i in selected)
    covered = 0
    for ring in graph.rings.relevant:
        if ring & mask == ring:
            covered |= ring
    return mask & graph.rings.bond_mask == covered


def _mapping(left_input, right_input, result, config, beta):
    left, left_indices = left_input
    right, right_indices = right_input
    if result.timed_out:
        raise ValueError("FEP mapping requires an exact result")
    atom_pairs, pairs = result.atom_pairs, result.bond_pairs
    valence = all(left.valences[a] == right.valences[b] for a, b in atom_pairs)
    ring = all((left.rings.atom_mask >> a & 1) == (right.rings.atom_mask >> b & 1)
               for a, b in atom_pairs)
    ring = ring and _closed(left, (a for a, _ in pairs)) and _closed(right, (b for _, b in pairs))
    rule = RuleMode.STRICT if config.ring_policy is RingPolicy.COMPLETE_RINGS else RuleMode.RELAXED
    oracle_config = McsConfig(
        ringMatchesRingOnly=rule, completeRingsOnly=rule,
        matchValences=RuleMode.STRICT if config.valence_policy is ValencePolicy.STRICT
        else RuleMode.RELAXED,
    )
    verdict = verify_chemical_bijection(left, right, atom_pairs,
                                        tuple(left.bonds[a] for a, _ in pairs), oracle_config)
    if not verdict.valid:
        raise ValueError(f"invalid FEP bijection: {verdict.faults}")
    if rule is RuleMode.STRICT and not ring:
        raise ValueError("FEP mapping does not preserve rings")
    if config.valence_policy is ValencePolicy.STRICT and not valence:
        raise ValueError("FEP mapping does not preserve valence")
    atoms, bonds = result.num_atoms, result.num_bonds
    perturbation = len(left.atoms) + len(right.atoms) - 2 * atoms
    score = exp(-beta * perturbation)
    if score == 0:
        raise ValueError("Lomap score underflow")
    return FepAtomMapping(
        dict(atom_pairs), atom_pairs, tuple((left_indices[a], right_indices[b]) for a, b in pairs),
        atoms, bonds, perturbation, score, _johnson(atoms, bonds, sum(_sizes(left)), sum(_sizes(right))),
        ring, valence, verdict.valid,
    )


def map_fep_pair(mol_a, mol_b, *, policy=FepMappingPolicy.RING_PRESERVING, beta=0.1,
                 library_path=None) -> FepAtomMapping:
    config = _fep_config(policy, beta)
    left, right = _fep_input(mol_a), _fep_input(mol_b)
    result = solve_v5_pair(left[0], right[0], config, library_path=library_path)
    return _mapping(left, right, result, config, beta)


def _labels(size, labels):
    names = tuple(map(str, range(size))) if labels is None else tuple(labels)
    if len(names) != size:
        raise ValueError("provide one label per molecule")
    return names


def build_fep_perturbation_network(ligands, *, labels=None, policy=FepMappingPolicy.RING_PRESERVING,
                                   beta=0.1, threads=1, library_path=None) -> FepPerturbationNetwork:
    config = _fep_config(policy, beta)
    inputs = tuple(map(_fep_input, ligands))
    names = _labels(len(inputs), labels)
    indices = tuple(combinations(range(len(inputs)), 2))
    results = solve_v5_batch(((inputs[i][0], inputs[j][0]) for i, j in indices),
                             config, threads=threads, library_path=library_path)
    edges = [
        FepNetworkEdge(i, j, names[i], names[j], _mapping(inputs[i], inputs[j], result, config, beta))
        for (i, j), result in zip(indices, results, strict=True)
    ]
    parents = list(range(len(inputs)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    tree = []
    for link in sorted(edges, key=lambda link: (-link.mapping.lomap_score,
                                                link.left_idx, link.right_idx)):
        a, b = root(link.left_idx), root(link.right_idx)
        if a != b:
            parents[a] = b
            tree.append(link)
    return FepPerturbationNetwork(names, tuple(tree), sum(e.mapping.lomap_score for e in tree),
                                  len(inputs))


def compute_similarity_matrix(molecules, *, labels=None, objective=MatrixObjective.FMCS_CONNECTED,
                              ring_policy=RingPolicy.RELAXED, metric=FepScoringMetric.JOHNSON_SIMILARITY,
                              threads=1, library_path=None) -> SimilarityMatrixResult:
    began = perf_counter_ns()
    objective, metric = MatrixObjective(objective), FepScoringMetric(metric)
    molecules = tuple(map(_molecule, molecules))
    size = len(molecules)
    names = _labels(size, labels)
    counts = tuple(map(_sizes, molecules))
    atoms = np.diag(np.array([a for a, _ in counts], dtype=np.int32))
    bonds = np.diag(np.array([b for _, b in counts], dtype=np.int32))
    similarities = np.eye(size, dtype=np.float64)
    indices = tuple(combinations(range(size), 2))
    config = V5Config(
        objective=V5Objective(objective), ring_policy=RingPolicy(ring_policy),
        bond_compare=V5BondCompare.ORDER_RDKIT if objective is MatrixObjective.FMCS_CONNECTED
        else V5BondCompare.ORDER_EXACT,
    )
    results = solve_v5_batch(((molecules[i], molecules[j]) for i, j in indices),
                             config, threads=threads, library_path=library_path)
    for (i, j), result in zip(indices, results, strict=True):
        a, b = result.num_atoms, result.num_bonds
        atoms[i, j] = atoms[j, i] = a
        bonds[i, j] = bonds[j, i] = b
        left, right = sum(counts[i]), sum(counts[j])
        if metric is FepScoringMetric.LOMAP_EXP:
            score = exp(-0.1 * (counts[i][0] + counts[j][0] - 2 * a))
        elif metric is FepScoringMetric.TANIMOTO_MCES:
            score = b / max(counts[i][1] + counts[j][1] - b, 1)
        else:
            score = _johnson(a, b, left, right)
        similarities[i, j] = similarities[j, i] = score
    return SimilarityMatrixResult(names, bonds, atoms, similarities, objective, metric, threads,
                                  perf_counter_ns() - began)
