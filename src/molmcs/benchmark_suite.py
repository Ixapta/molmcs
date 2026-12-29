"""Deterministic molecule-pair suites with mandatory provenance.

The embedded FEP series are representative reconstructions of each target's chemotype. They were
not checked against published ligand files and are never labelled as published records.
"""

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations, product
from pathlib import Path

from molmcs.chem_graph import (
    MolGraph, _require, encode_graph, parse_smiles_subset,
)

PRODUCTION_PAIR_COUNT = 10_000
CORPUS_HEADER = "pair_id\tleft_smiles\tright_smiles\tprovenance"

Provenance = StrEnum("Provenance", "PUBLISHED_RECORD REPRESENTATIVE_RECONSTRUCTION GENERATED")
SuiteKind = StrEnum("SuiteKind", "FEP CHEMBL_MMP SYMMETRY_STRESS EXTERNAL_CORPUS")
TransformClass = StrEnum(
    "TransformClass", "SUBSTITUENT_SWAP LINKER_CHANGE RING_REPLACEMENT CHAIN_GROWTH"
)
CorpusReject = StrEnum("CorpusReject", "MISSING_FILE DIGEST SCHEMA COUNT")


@dataclass(frozen=True)
class PairRecord:
    """``embedding`` sends left atom i to right atom embedding[i]; once verified it certifies the
    whole left molecule as an optimum."""

    suite: SuiteKind
    stratum: tuple[str, ...]
    pair_id: str
    left_smiles: str
    right_smiles: str
    provenance: Provenance
    left: MolGraph
    right: MolGraph
    embedding: tuple[int, ...] = ()


# target -> (scaffold, substituents); every pair of substituents becomes one record
_FEP_SERIES = {
    "TyK2": ("O=C(Nc1cc(NC(=O){})ccn1)c1c(Cl)cccc1Cl", "C CC C4CC4 C4CCC4"),
    "CDK2": ("NS(=O)(=O)c1ccc(Nc2nc({})c3nc[nH]c3n2)cc1", "OCC4CCCCC4 OCC OC(C)C C"),
    "BACE": ("CN1C(=O)C(C)(c2cccc({})c2)N=C1N", "c4cccnc4 c4cccc(Cl)c4 Cl OC"),
    "Jnk1": ("CCOc1nc(NC(=O)Cc2cccc({})c2)cc(N)c1C#N", "F Cl OC C(F)(F)F"),
    "MCL1": ("OC(=O)c1[nH]c2ccccc2c1CCCOc1cccc({})c1", "C Cl C(F)(F)F c4ccccc4"),
    "p38": ("Cc1ccc(C(=O)NC2CC2)cc1-c1ccc({})cc1", "F C(=O)N C#N OCC4CC4"),
    "PTP1B": ("OC(=O)COc1c(C(=O)O)sc({})c1Br", "c4ccccc4 c4cccc(N)c4 C C4CCCCC4"),
    "Thrombin": ("Clc1cccc(CNC(=O)[C@@H]2CCCN2C(=O){})c1", "CN CC4CCCCC4 CCc4ccccc4 C"),
}
# family -> (core, appended groups); the appended text never renumbers the core atoms
_STRESS_SERIES = {
    "poly_cf3": ("FC(F)(F)c1cc(C(F)(F)F)ccc1", "C(F)(F)F OC(F)(F)F C(C(F)(F)F)C(F)(F)F SC(F)(F)F"),
    "perfluorinated": ("FC(F)(F)C(F)(F)C(F)(F)", "F C(F)(F)F C(F)(F)C(F)(F)C(F)(F)F OC(F)(F)F"),
    "tert_butyl": ("CC(C)(C)c1cc(C(C)(C)C)ccc1", "C(C)(C)C OC(C)(C)C [Si](C)(C)C(C)(C)C CC(C)(C)C"),
    "multi_phenyl": ("c1ccccc1C(c1ccccc1)", "c1ccccc1 (c1ccccc1)c1ccccc1 Cc1ccccc1 Oc1ccccc1"),
    "fused_polycyclic": ("c1ccc2cc3cc4ccccc4cc3cc2c1", "C c1ccc2ccccc2c1 C(F)(F)F OC"),
}
_HEAVY_BINS = ((12, 27), (28, 38), (39, 50))
_SUBSTITUENTS = ("F", "Cl", "Br", "CO", "N#C", "CC")
_LINKERS = ("O", "N", "S", "CO", "C(=O)N")
_TAIL_UNITS = ("CC", "OCC", "C(C)C", "NC(=O)C", "C(F)C", "SCC")
_BENZENE, _PYRIDINE = "c1ccc(cc1)", "c1ccc(cn1)"


def _record(suite, stratum, index, smiles, origin, embedding=()):
    pair_id = "/".join((suite.value, *stratum, str(index)))
    left, right = map(parse_smiles_subset, smiles)
    return PairRecord(suite, stratum, pair_id, *smiles, origin, left, right, embedding)


def build_fep_suite() -> tuple[PairRecord, ...]:
    """All ligand pairs of eight representative congeneric series."""
    origin = Provenance.REPRESENTATIVE_RECONSTRUCTION
    return tuple(
        _record(SuiteKind.FEP, (target,), index, (core.format(a), core.format(b)), origin)
        for target, (core, groups) in _FEP_SERIES.items()
        for index, (a, b) in enumerate(combinations(groups.split(), 2))
    )


def _matched_pair(rng, bounds, ring_count, transform):
    head, other_head = rng.sample(_SUBSTITUENTS, 2)
    linker, other_linker = rng.sample(_LINKERS, 2)
    aryl = _BENZENE * ring_count
    left = head + aryl + linker + rng.choice(_TAIL_UNITS)
    target = rng.randint(bounds[0], bounds[1] - 4)
    while len(parse_smiles_subset(left).atoms) < target:
        left += rng.choice(_TAIL_UNITS)
    tail = left[len(head + aryl + linker) :]
    right = {
        TransformClass.SUBSTITUENT_SWAP: other_head + aryl + linker + tail,
        TransformClass.LINKER_CHANGE: head + aryl + other_linker + tail,
        TransformClass.RING_REPLACEMENT: head + _PYRIDINE + aryl[len(_BENZENE) :] + linker + tail,
        TransformClass.CHAIN_GROWTH: left + "C",
    }[transform]
    return left, right


def build_chembl_mmp_suite(pairs_per_stratum: int = 2, seed: int = 8645) -> tuple[PairRecord, ...]:
    """Generated ChEMBL-like pairs per (heavy atoms, rings, transform) of the left molecule."""
    rng, records = random.Random(seed), []
    kind, origin = SuiteKind.CHEMBL_MMP, Provenance.GENERATED
    for bounds, rings, transform in product(_HEAVY_BINS, (1, 2, 3), TransformClass):
        stratum = ("heavy_{}_{}".format(*bounds), f"rings_{rings}", transform.value)
        for index in range(pairs_per_stratum):
            pair = _matched_pair(rng, bounds, rings, transform)
            records.append(_record(kind, stratum, index, pair, origin))
    return tuple(records)


def build_symmetry_stress_suite() -> tuple[PairRecord, ...]:
    """High-symmetry pairs in the style of RDKit issue 8645, each with a full embedding."""
    kind, origin, records = SuiteKind.SYMMETRY_STRESS, Provenance.GENERATED, []
    for family, (core, groups) in _STRESS_SERIES.items():
        embedding = tuple(range(len(parse_smiles_subset(core).atoms)))
        for index, group in enumerate(groups.split()):
            pair = (core, core + group)
            records.append(_record(kind, (family,), index, pair, origin, embedding))
    return tuple(records)


def load_external_corpus(
    path: Path, expected_sha256: str, expected_count: int = PRODUCTION_PAIR_COUNT
) -> tuple[PairRecord, ...]:
    """Load a pinned corpus; a molecule outside the SMILES subset is an error, never dropped."""
    _require(path.is_file(), CorpusReject.MISSING_FILE, path.name)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    _require(actual == expected_sha256, CorpusReject.DIGEST, actual)
    header, *lines = data.decode("ascii", "replace").rstrip("\n").split("\n")
    rows = [line.split("\t") for line in lines]
    valid = all(len(row) == 4 and all(row) and row[3] in list(Provenance) for row in rows)
    valid = valid and header == CORPUS_HEADER and len({row[0] for row in rows}) == len(rows)
    _require(valid, CorpusReject.SCHEMA, header)
    _require(len(rows) == expected_count, CorpusReject.COUNT, len(rows))
    return tuple(
        PairRecord(SuiteKind.EXTERNAL_CORPUS, (), *row[:3], Provenance(row[3]),
                   *map(parse_smiles_subset, row[1:3])) for row in rows
    )


def suite_digest(records: Sequence[PairRecord]) -> str:
    rows = [[encode_graph(v).hex() if isinstance(v, MolGraph) else v for v in vars(r).values()]
            for r in records]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
