from dataclasses import asdict, replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import current_thread, main_thread

import pytest

import molmcs as package
import setup as native_setup
from molmcs import (
    ComparatorProvenance, RegressionMode, RegressionStatus, ReproMode, build_v5_library,
    render_repro_markdown, run_repro_benchmark, solve_v5_pair, v5_engine,
    verify_package_regression,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def library():
    return build_v5_library()


def _tree(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in folder.rglob("*") if path.is_file()}


def test_wheel_bundles_every_native_source(tmp_path):
    expected = _tree(ROOT / "native")
    assert "v5/v5_common.hpp" not in expected
    assert {f"v5/{name}" for name in ("v5_engine.cpp", "CMakeLists.txt",
                                      *v5_engine._REQUIRED_V5_HEADERS)} < {*expected}
    assert {"include/molmcs_engine.hpp", "src/molmcs_engine.cpp"} < {*expected}
    collected = native_setup.collect_native_sources(ROOT)
    assert sorted(relative.as_posix() for _, relative in collected) == sorted(expected)
    copied = native_setup.copy_native_sources(ROOT, tmp_path / "copy")
    assert _tree(tmp_path / "copy") == expected and len(copied) == len(expected)

    runs = []

    class FakeBuildPy:
        build_lib = str(tmp_path / "lib")

        def run(self):
            runs.append(self)

        def get_outputs(self, include_bytecode=1):
            return [f"module{include_bytecode}.py"]

    command = native_setup.make_build_py_class(FakeBuildPy)()
    command.run()
    bundle = tmp_path / "lib" / "molmcs" / "_native"
    assert type(command).__name__ == "BuildPyWithNative" and runs == [command]
    assert _tree(bundle) == expected
    module, *outputs = command.get_outputs(include_bytecode=0)
    assert module == "module0.py"
    assert {*map(Path, outputs)} == {bundle / name for name in expected}


def test_native_dir_of_checkouts_and_wheels(tmp_path):
    assert v5_engine._resolve_native_dir() == ROOT / "native" / "v5"
    package_dir = tmp_path / "lib" / "site-packages" / "molmcs"
    module = package_dir / "v5_engine.py"
    native_setup.copy_native_sources(ROOT, package_dir / "_native")
    assert v5_engine._resolve_native_dir(module) == package_dir.resolve() / "_native" / "v5"
    native_setup.copy_native_sources(ROOT, tmp_path / "lib" / "native")
    assert v5_engine._resolve_native_dir(str(module)) == tmp_path.resolve() / "lib/native/v5"


def test_offline_replay(library, tmp_path):
    assert current_thread() is main_thread()
    regression = verify_package_regression(RegressionMode.OFFLINE_TIER1, threads=4, library_path=library)
    assert regression.status is RegressionStatus.PASS, regression
    assert regression.bijection_faults == 0
    assert regression.reference_parity and regression.full_embedding_parity
    assert regression.dropin_parity and regression.fep_parity
    assert regression.delta_y_bonds == (2, 2, 2, 2)
    assert regression.bijection_sha256_1t == regression.bijection_sha256_nt
    assert len(regression.bijection_sha256_1t) == 64
    assert verify_package_regression(library_path=library).replay_sha256 == regression.replay_sha256

    repro = run_repro_benchmark(ReproMode.OFFLINE_SMOKE, threads=4, library_path=library)
    assert repro.status is RegressionStatus.PASS
    assert repro.comparator_provenance is ComparatorProvenance.OFFLINE_REFERENCE_ONLY
    assert run_repro_benchmark(library_path=library).replay_sha256 == repro.replay_sha256
    assert all(row.bijection_faults == 0 and row.rdkit_seconds is None for row in repro.rows)
    assert all(row.bijection_sha256_1t == row.bijection_sha256_nt for row in repro.rows)
    assert json.loads(json.dumps(asdict(repro), allow_nan=False))["status"] == "pass"

    # Fix the timing cells for a deterministic witness of the renderer's exact output.
    frozen_rows = tuple(replace(row, pairs_per_second_1t=1.0, pairs_per_second_nt=2.0)
                        for row in repro.rows)
    markdown = render_repro_markdown(replace(repro, rows=frozen_rows))
    assert "| Suite | Pairs | 1T pairs/s | 4T pairs/s |" in markdown
    assert "| Congeneric all-pairs | 6 | 1.0 | 2.0 | 0 | yes | — |" in markdown
    witness = {
        "verify_package_regression": regression.replay_sha256,
        "run_repro_benchmark": repro.replay_sha256,
        "render_repro_markdown": markdown,
    }
    (tmp_path / "release_witness.json").write_text(json.dumps(witness, sort_keys=True), encoding="utf-8")


@pytest.mark.parametrize("field", ("atom_pairs", "bond_pairs"))
def test_corrupted_mapping(library, field):
    injected = False

    def corrupt(left, right, config, *, library_path):
        nonlocal injected
        result = solve_v5_pair(left, right, config, library_path=library_path)
        if injected:
            return result
        injected = True
        pairs = getattr(result, field)
        return replace(result, **{field: ((pairs[0][0], 999), *pairs[1:])})

    report = verify_package_regression(library_path=library, pair_solver=corrupt)
    assert injected
    assert report.status is RegressionStatus.FAIL
    assert report.bijection_faults > 0


def test_live_comparator(library):
    def absent(module):
        assert module == "rdkit"
        return None

    regression = verify_package_regression(RegressionMode.LIVE_RDKIT, find_spec_fn=absent)
    repro = run_repro_benchmark(ReproMode.LIVE_RDKIT, find_spec_fn=absent)
    assert regression.status is repro.status is RegressionStatus.COMPARATOR_UNAVAILABLE
    assert regression.rdkit_seconds is None and regression.live_parity is None
    assert not repro.rows and repro.comparator_provenance is None

    actual = verify_package_regression(RegressionMode.LIVE_RDKIT, library_path=library)
    if find_spec("rdkit") is None:
        assert actual.status is RegressionStatus.COMPARATOR_UNAVAILABLE
        assert actual.rdkit_seconds is None
    else:
        assert actual.status is RegressionStatus.PASS, actual
        assert actual.live_parity and actual.rdkit_seconds > 0


@pytest.mark.parametrize(("script", "mode"), (
    ("verify_package_regression.py", "offline_tier1"),
    ("repro_vs_rdkit.py", "offline_smoke"),
))
def test_script(library, tmp_path, script, mode):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, "-B", str(Path("benchmarks") / script), "--mode", mode, "--threads", "4",
         "--library-path", str(library), "--json-out", str(output)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": "src"}, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["mode"] == mode
    assert report["status"] == "pass"
    assert len(report["replay_sha256"]) == 64


def test_package_and_readme():
    assert package.__version__ == "0.1.0"
    for name in (
        "v5_engine", "rdkit_dropin", "fep_mapper", "molmcs_cli", "release_verify",
        "FindMCS", "FindMCES", "map_fep_pair", "compute_similarity_matrix", "verify_package_regression",
    ):
        assert name in package.__all__
        assert getattr(package, name) is not None
    assert not (ROOT / "benchmarks" / "__init__.py").exists()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert any("rdFMCS.FindMCS" in line and "rdRascalMCES.FindMCES" in line
               for line in readme.splitlines())
    for phrase in (
        "OpenFE", "map_fep_pair", "compute_similarity_matrix", "80 FDA and clinical drug molecules",
        "ARV110 vs ARV471", "4,574 pairs/s", "59.2x / 85.1x",
        "rdRascalMCES(singleLargestFrag=True)", "Bosutinib vs Lapatinib",
        "Pazopanib vs Imatinib", "V5Objective.MCES_CONNECTED",
    ):
        assert phrase in readme
    assert not re.search(r"[\w.+-]+@[\w.-]+\.\w+|/(?:home|Users|tmp|mnt)/|[A-Za-z]:\\", readme)
