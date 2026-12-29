import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import molmcs as package
from molmcs import (
    McsConfig, build_fep_suite, build_v5_library, parse_smiles_subset, simd_engine,
    solve_reference_mces, solve_reference_mcs, verify_chemical_bijection,
)
from molmcs.chem_graph import BondCompare, Connectivity, RuleMode
from molmcs.fep_mapper import (
    MatrixObjective, build_fep_perturbation_network, compute_similarity_matrix, map_fep_pair,
)
from molmcs.molmcs_cli import run_molmcs_cli
from molmcs.rdkit_dropin import FindMCS, FindMCSBatch, FindMCES, FindMCESBatch


@pytest.fixture(scope="module")
def library():
    return build_v5_library()


def _witness(tmp_path, name, value):
    assert threading.current_thread() is threading.main_thread()
    (tmp_path / f"{name}.json").write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


class DuckMol:
    def GetAtoms(self):
        class Atom:
            def GetAtomicNum(self):
                return 6

            def GetTotalValence(self):
                return 4

            def GetIsotope(self):
                return 0

            def IsInRing(self):
                return False

            def GetIsAromatic(self):
                return False

        return [Atom(), Atom()]

    def GetBonds(self):
        class Bond:
            def GetBeginAtomIdx(self):
                return 0

            def GetEndAtomIdx(self):
                return 1

            def GetBondType(self):
                return 1

            def IsInRing(self):
                return False

        return [Bond()]


class RascalOptions:
    singleLargestFrag = True
    ignoreBondOrders = False
    similarityThreshold = 0.0


@pytest.mark.parametrize("option", [None, "ringMatchesRingOnly", "completeRingsOnly", "matchValences"])
def test_fmcs(library, tmp_path, option):
    pair = tuple(map(parse_smiles_subset, ("CC1CC1", "CCC1CC1")))
    flags = {option: True} if option else {}
    config = McsConfig(**{key: RuleMode.STRICT for key in flags})
    ref = solve_reference_mcs(*pair, config)
    direct = FindMCS(pair, library_path=library, **flags)
    batch, duck = FindMCSBatch([pair, (DuckMol(), "CC")], threads=2, library_path=library, **flags)
    for result in (direct, batch):
        assert (result.numBonds, result.numAtoms) == ref.value
        assert verify_chemical_bijection(
            *pair, result.atomMap, tuple(pair[0].bonds[i] for i, _ in result.bondMap), config
        ).valid
        assert result.smartsString
    assert duck.numBonds == 1
    _witness(tmp_path, "fmcs", {"pair": direct.atomMap, "batch": batch.atomMap, "duck": duck.atomMap})


@pytest.mark.parametrize("connected", [False, True])
def test_mces(library, tmp_path, connected):
    inputs = [("C1CC1", "CC(C)C"), ("CC.CC", "CC.CC")]
    flags = {"singleLargestFrag": connected}
    config = McsConfig(bondCompare=BondCompare.ORDER_EXACT,
                       connected=Connectivity.CONNECTED if connected else Connectivity.FRAGMENTED)
    batch = FindMCESBatch(inputs, threads=2, library_path=library, **flags)
    witness = []
    for smiles, (result,) in zip(inputs, batch, strict=True):
        pair = tuple(map(parse_smiles_subset, smiles))
        oracle = solve_reference_mcs if connected else solve_reference_mces
        ref = oracle(*pair, config)
        direct, = FindMCES(*pair, library_path=library, **flags)
        assert direct.atomMatches() == result.atomMatches()
        assert result.numBonds == ref.value[0]
        assert verify_chemical_bijection(
            *pair, result.atomMatches(), tuple(pair[0].bonds[i] for i, _ in result.bondMatches()),
            ref.config,
        ).valid
        witness.append(result.bondMatches())
    assert batch[0][0].numBonds == 2
    assert batch[1][0].numBonds == (1 if connected else 2)
    assert FindMCES(DuckMol(), "CC", RascalOptions(), library_path=library)[0].similarity == 1
    assert FindMCES("CC", "CCC", similarityThreshold=1, library_path=library) == []
    _witness(tmp_path, "mces", witness)


def test_readme_quickstart_uses_the_dropin():
    assert package.FindMCS is FindMCS and package.FindMCES is FindMCES
    assert callable(simd_engine.FindMCS) and simd_engine.FindMCS is not FindMCS
    left, right = "Cc1ccccc1", "Oc1ccccc1"
    mcs = package.FindMCS([left, right], completeRingsOnly=True)
    assert (mcs.numBonds, mcs.numAtoms, mcs.canceled) == (6, 6, False)
    assert len(mcs.atomMap) == 6
    mces = package.FindMCES(left, right)[0]
    assert (mces.numBonds, len(mces.bondMatches()), mces.timedOut) == (6, 6, False)


# Every field of rdRascalMCES.RascalOptions() in RDKit 2026.09.3 with its default.
RASCAL_DEFAULTS = dict(
    allBestMCESs=False, completeAromaticRings=True, completeSmallestRings=False,
    equivalentAtoms="", exactConnectionsMatch=False, ignoreAtomAromaticity=True,
    ignoreBondOrders=False, maxBestMCESs=10000, maxBondMatchPairs=1000, maxFragSeparation=-1,
    minCliqueSize=0, minFragSize=-1, returnEmptyMCES=False, ringMatchesRingOnly=False,
    similarityThreshold=0.7, singleLargestFrag=False, timeout=60,
)


def _rascal(**changes):
    return SimpleNamespace(**RASCAL_DEFAULTS | changes)


def test_all_rascal_options_fields(library):
    assert len(RASCAL_DEFAULTS) == 17
    similar, distant = ("Cc1ccccc1", "Oc1ccccc1"), ("CC", "CCCC")
    for changes in ({}, {"completeAromaticRings": False, "similarityThreshold": 0.0}):
        assert FindMCES(*similar, _rascal(**changes), library_path=library)[0].numBonds == 6
    # The threshold and the timeout of the options hold unless a keyword overrides them.
    assert FindMCES(*distant, _rascal(), library_path=library) == []
    assert FindMCES(*distant, _rascal(), similarityThreshold=0.0, library_path=library)
    with pytest.raises(ValueError, match="timeout"):
        FindMCES(*similar, _rascal(timeout=-5), library_path=library)
    assert FindMCES(*similar, _rascal(timeout=-5), timeout=60.0, library_path=library)


@pytest.mark.parametrize(("field", "value"), [
    ("minCliqueSize", 2), ("minFragSize", 3), ("allBestMCESs", True),
    ("completeSmallestRings", True), ("exactConnectionsMatch", True),
    ("ignoreAtomAromaticity", False), ("equivalentAtoms", "[F,Cl]"), ("maxBestMCESs", 1),
    ("maxBondMatchPairs", 5), ("maxFragSeparation", 2), ("returnEmptyMCES", True),
    ("minCliqueSize", False), ("allBestMCESs", 0), ("completeAromaticRings", 1),
    ("minFragSize", -1.0), ("singleLargestFrag", 1), ("unknownField", 0),
])
def test_unsupported_rascal_options(field, value):
    with pytest.raises(ValueError, match=field):
        FindMCES("CC", "CC", _rascal(**{field: value}))


def test_reject_options_and_arity():
    with pytest.raises(ValueError):
        FindMCS(["CC"])
    with pytest.raises(ValueError):
        FindMCSBatch([("CC", "CC", "CC")])
    with pytest.raises(ValueError):
        FindMCS(["CC", "CC"], threshold=0.5)
    with pytest.raises(ValueError):
        FindMCES("CC", "CC", unsupported=True)
    with pytest.raises(ValueError):
        FindMCESBatch([("CC",)])


def test_fep(library, tmp_path):
    records = build_fep_suite()
    for record in records:
        mapping = map_fep_pair(record.left, record.right, library_path=library)
        assert mapping.ring_preserved and mapping.valence_preserved and mapping.bijection_valid
    ligands = [records[0].left, *(record.right for record in records[:3])]
    config = McsConfig(ringMatchesRingOnly=RuleMode.STRICT, completeRingsOnly=RuleMode.STRICT)
    first = map_fep_pair(*ligands[:2], library_path=library)
    ref = solve_reference_mcs(*ligands[:2], config)
    assert (first.num_core_bonds, first.num_core_atoms) == ref.value
    tree = build_fep_perturbation_network(ligands, threads=2, library_path=library)
    assert tree == build_fep_perturbation_network(ligands, library_path=library)
    assert len(tree.edges) == len(ligands) - 1
    reached = {0}
    for _ in ligands:
        for link in tree.edges:
            if reached.intersection((link.left_idx, link.right_idx)):
                reached.update((link.left_idx, link.right_idx))
    assert len(reached) == len(ligands)
    for link in tree.edges:
        left, right = ligands[link.left_idx], ligands[link.right_idx]
        mapping = link.mapping
        assert mapping.ring_preserved and mapping.valence_preserved and mapping.bijection_valid
        assert mapping.componentA_to_componentB == dict(mapping.atom_pairs)
        assert 0 < mapping.lomap_score <= 1
        assert verify_chemical_bijection(
            left, right, mapping.atom_pairs, tuple(left.bonds[i] for i, _ in mapping.bond_pairs),
            config,
        ).valid
    _witness(tmp_path, "fep", {"mapping": first.atom_pairs, "tree": [
        (link.left_idx, link.right_idx, link.mapping.atom_pairs) for link in tree.edges
    ]})


@pytest.mark.parametrize("objective", list(MatrixObjective))
def test_matrix(library, tmp_path, objective):
    args = dict(objective=objective, library_path=library)
    molecules = ["CC.CC", "CCC", "C1CC1"]
    first = compute_similarity_matrix(molecules, threads=1, **args)
    second = compute_similarity_matrix(molecules, threads=2, **args)
    for field, dtype in (("bond_counts", np.int32), ("atom_counts", np.int32),
                         ("similarity", np.float64)):
        array = getattr(first, field)
        assert array.shape == (3, 3) and array.dtype == dtype
        assert array.tobytes() == getattr(second, field).tobytes()
        np.testing.assert_array_equal(array, array.T)
    np.testing.assert_array_equal(first.similarity.diagonal(), 1.0)
    _witness(tmp_path, "matrix", first.similarity.tolist())


def test_cli(library, tmp_path):
    source = tmp_path / "ligands.smi"
    source.write_text("CC left\nCCC right\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    command = [sys.executable, "-B", "-m", "molmcs.molmcs_cli"]
    pair = ["--left", "CC", "--right", "CCC"]
    values = {}
    for name, args in (("info", []), ("pair", pair), ("fep", pair),
                       ("matrix", ["--smiles-file", str(source), "--threads", "2"])):
        output = tmp_path / f"{name}.json"
        argv = [name, *args, "--library-path", str(library), "--json-out", str(output)]
        assert run_molmcs_cli(argv) == 0
        output.unlink()
        process = subprocess.run(command + argv, cwd=tmp_path, env=env, capture_output=True)
        assert process.returncode == 0, process.stderr
        values[name] = json.loads(output.read_text(encoding="utf-8"))
        for timing in ("elapsed_ns", "wall_ns"):
            values[name].pop(timing, None)
    assert run_molmcs_cli(["pair", "--left", "CC"]) != 0
    assert run_molmcs_cli(["matrix", "--smiles-file", str(tmp_path / "absent")]) != 0
    assert subprocess.run(command + ["bad"], cwd=tmp_path, env=env, capture_output=True).returncode != 0
    assert "Copyright (c) 2026 Ixapta" in (root / "LICENSE").read_text()
    _witness(tmp_path, "cli", values)
