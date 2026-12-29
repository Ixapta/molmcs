"""v5 ABI and offline wheel parity."""

import base64
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from email import message_from_bytes
from hashlib import sha256
from itertools import combinations
from operator import attrgetter
from pathlib import Path

import numpy
import pytest

from molmcs import bijection_oracle as oracle, build_gate, chem_graph as cg
from molmcs import rdkit_dropin, v5_engine as v5

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "molmcs"
RELEASE = PACKAGE + "-0.1.0"
SEED = 8645

DRIVER = r"""
#include "molmcs_api.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error ABI checks require assertions
#endif

struct Buffers {
  int32_t a[4]{-1,-1,-1,-1}, b[4]{-1,-1,-1,-1}, x[2]{-1,-1}, y[2]{-1,-1};
  MolMcsResultC bind() { return {-1,-1,1,{},0,0,a,b,x,y}; }

  void check(MolMcsResultC out, MolGraphC l, MolGraphC r, int bonds) {
    assert(out.num_bonds == bonds && out.num_atoms == 2*bonds && !out.timed_out);
    assert(out.out_atom_left == a && out.out_atom_right == b);
    assert(out.out_bond_left == x && out.out_bond_right == y);
    for (int k=out.num_atoms; k<4; ++k) assert(a[k]==-1 && b[k]==-1);
    for (int k=bonds; k<2; ++k) assert(x[k]==-1 && y[k]==-1);
    int image[4]{-1,-1,-1,-1};
    bool used[4]{};
    for (int k=0; k<out.num_atoms; ++k) {
      int i=a[k], j=b[k];
      assert(0<=i && i<l.num_atoms && 0<=j && j<r.num_atoms);
      assert(image[i]<0 && !used[j] && l.atom_element[i]==r.atom_element[j]);
      image[i]=j;
      used[j]=true;
    }
    for (int k=0; k<bonds; ++k) {
      int i=x[k], j=y[k];
      assert(0<=i && i<l.num_bonds && 0<=j && j<r.num_bonds);
      assert(k==0 || (i!=x[0] && j!=y[0]));
      int u=image[l.bond_u[i]], v=image[l.bond_v[i]];
      assert((u==r.bond_u[j] && v==r.bond_v[j]) || (v==r.bond_u[j] && u==r.bond_v[j]));
    }
  }
};

int main() {
  const char* engine=molmcs_engine_name();
  assert(std::strcmp(engine,"v5_linesplit_champion")==0);
  int32_t o[]{6,6,8}, n[]{6,6,7}, vo[]{4,4,2}, vn[]{4,4,3};
  int32_t c[129]{}, val[129]{}, iso[129]{};
  for (int i=0; i<129; ++i) { c[i]=6; val[i]=4; }
  int32_t u[]{0,1}, v[]{1,2}, s[]{0,2}, t[]{1,3}, order[]{1,1};
  uint8_t flags[129]{};
  MolGraphC cco{3,2,o,vo,iso,flags,flags,u,v,order,flags};
  MolGraphC ccn{3,2,n,vn,iso,flags,flags,u,v,order,flags};
  MolGraphC split{4,2,c,val,iso,flags,flags,s,t,order,flags};
  MolMcsConfigC cfg{ATOM_COMPARE_ELEMENTS,BOND_COMPARE_ORDER_EXACT,OBJ_FMCS_CONNECTED};
  auto pair = [&](MolGraphC l, MolGraphC r, int bonds) {
    Buffers maps;
    auto out=maps.bind();
    assert(molmcs_solve_pair(&l,&r,&cfg,&out)==0);
    maps.check(out,l,r,bonds);
  };
  pair(cco,ccn,1);
  pair(split,split,1);
  cfg.objective=OBJ_MCES_DISCONNECTED;
  pair(split,split,2);
  MolGraphC left[]{cco,split}, right[]{ccn,split};
  Buffers first, second;
  MolMcsResultC outs[]{first.bind(),second.bind()};
  assert(molmcs_solve_batch(2,left,right,&cfg,outs,2)==0);
  first.check(outs[0],cco,ccn,1);
  second.check(outs[1],split,split,2);

  auto big=split;
  big.num_atoms=129;
  int a=molmcs_solve_pair(nullptr,&ccn,&cfg,outs);
  int b=molmcs_solve_pair(&big,&ccn,&cfg,outs);
  cfg.objective=3;
  int d=molmcs_solve_pair(&cco,&ccn,&cfg,outs);
  assert(a==-1 && b==-2 && d==-3);
  std::printf("complete %s %d %d %d\n",engine,a,b,d);
}
"""


def _sanitize(tmp, run, compiler):
    native = ROOT / "native/v5"
    unit, probe = tmp / "probe.cpp", tmp / "probe"
    unit.write_text(DRIVER)
    run(compiler, "-std=c++20", "-O2", "-march=native", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-fno-sanitize-recover=all", "-fno-pie", "-no-pie", "-I", native,
        native / "v5_engine.cpp", unit, "-o", probe)
    binary = probe.read_bytes()
    assert b"__asan_report_" in binary and b"__ubsan_handle_" in binary
    done = run(probe)
    assert done.stderr == "" and done.stdout == "complete v5_linesplit_champion -1 -2 -3\n", done
    _, engine, *codes = done.stdout.split()
    return dict(returncode=done.returncode, engine=engine, codes=list(map(int, codes)))


BUILDER = """
import runpy, shutil, sys, tomllib
from pathlib import Path
from pip._vendor.distlib.wheel import Wheel

root, purelib, dist = map(Path, sys.argv[1:])
project = tomllib.loads((root / 'pyproject.toml').read_text())['project']
wheel = Wheel()
wheel.name = project['name'].replace('-', '_')
wheel.version = project['version']
wheel.dirname = str(dist)
package = purelib / wheel.name
package.mkdir(parents=True)
for module in (root / 'src' / wheel.name).glob('*.py'):
    shutil.copyfile(module, package / module.name)
setup = runpy.run_path(str(root / 'setup.py'), run_name='wheel_builder')
copied = setup['copy_native_sources'](root, package / '_native')
assert len(copied) == 12
info = purelib / f'{wheel.name}-{wheel.version}.dist-info'
info.mkdir()
shutil.copyfile(root / 'PKG-INFO', info / 'METADATA')
shutil.copyfile(root / 'LICENSE', info / 'LICENSE')
wheel.build({'purelib': str(purelib)}, tags={'pyver': ['py3'], 'abi': ['none'],
            'arch': ['any']}, wheel_version=(1, 0))
"""


def _identity(data):
    info = message_from_bytes(data)
    assert info.get_all("Metadata-Version") == ["2.2"]
    assert info.get_all("License") == ["MIT"]
    assert info.get_all("Name") == ["molmcs"]
    assert info.get_all("Version") == ["0.1.0"]
    assert info.get_all("Requires-Python") == [">=3.12"]
    assert info.get_all("Requires-Dist") == ["numpy>=2.0"]


def _check_wheel(wheel, payload, pkg_info):
    info = RELEASE + ".dist-info/"
    record = info + "RECORD"
    with zipfile.ZipFile(wheel) as archive:
        expected = [*payload, record, info + "WHEEL", info + "METADATA", info + "LICENSE"]
        assert sorted(archive.namelist()) == sorted(expected)
        assert archive.read(info + "METADATA") == pkg_info
        _identity(archive.read(info + "METADATA"))
        tags = message_from_bytes(archive.read(info + "WHEEL"))
        assert tags["Wheel-Version"] == "1.0" and tags["Tag"] == "py3-none-any"
        assert tags["Root-Is-Purelib"] == "true"
        assert archive.read(info + "LICENSE") == (ROOT / "LICENSE").read_bytes()
        rows = [[record, "", ""]]
        for name in expected:
            data = archive.read(name)
            if name in payload:
                assert data == payload[name].read_bytes(), name
            if name != record:
                digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                rows.append([name, "sha256=" + digest, str(len(data))])
        assert sorted(csv.reader(archive.read(record).decode().splitlines())) == sorted(rows)


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _distributions(tmp, run, tools_python):
    stage, dist, unpack = tmp / "stage", tmp / "dist", tmp / "sdist_unpack"
    dist.mkdir()
    # Independent of setup.py's globs.
    modules = [ROOT / "src" / PACKAGE / f"{name}.py" for name in (
        "__init__ benchmark_suite bijection_oracle build_gate chem_graph fep_mapper "
        "molmcs_cli rdkit_dropin release_verify simd_engine bench_contract v5_engine").split()]
    native = [ROOT / "native" / name for name in (
        "include/molmcs_bitset.hpp include/molmcs_engine.hpp src/molmcs_engine.cpp "
        "v5/CMakeLists.txt v5/molmcs_api.h v5/v5_connected.hpp v5/v5_connected_core.hpp "
        "v5/v5_connected_search.hpp v5/v5_engine.cpp v5/v5_linesplit_mces.hpp "
        "v5/v5_linesplit_solve.hpp v5/v5_core_common.hpp").split()]
    assert len(modules) == len(native) == 12
    payload = {f"{PACKAGE}/{p.name}": p for p in modules}
    for p in native:
        payload[f"{PACKAGE}/_native/{p.relative_to(ROOT / 'native')}"] = p
    inputs = "pyproject.toml setup.py MANIFEST.in README.md LICENSE".split()
    inputs.extend(str(p.relative_to(ROOT)) for p in payload.values())
    for name in inputs:
        _copy(ROOT / name, stage / name)
    project = tomllib.loads((stage / "pyproject.toml").read_text())["project"]
    dependency, = project["dependencies"]
    pkg_info = ("Metadata-Version: 2.2\nName: {name}\nVersion: {version}\n"
                "Summary: {description}\nLicense: {license}\nRequires-Python: {requires-python}\n"
                f"Requires-Dist: {dependency}\n\n").format_map(project)
    (stage / "PKG-INFO").write_text(pkg_info)
    sdist = dist / (RELEASE + ".tar.gz")
    members = [*inputs, "PKG-INFO"]
    with tarfile.open(sdist, "w:gz") as archive:
        archive.add(stage, RELEASE, recursive=False)
        for name in members:
            archive.add(stage / name, f"{RELEASE}/{name}")
    with tarfile.open(sdist) as archive:
        expected = [RELEASE] + [f"{RELEASE}/{name}" for name in members]
        assert sorted(archive.getnames()) == sorted(expected)
        assert archive.getmember(RELEASE).isdir()
        assert all(archive.getmember(name).isfile() for name in expected[1:])
        archive.extractall(unpack, filter="data")
    root = unpack / RELEASE
    unpacked_info = (root / "PKG-INFO").read_bytes()
    assert unpacked_info == pkg_info.encode()
    _identity(unpacked_info)
    for name in inputs:
        assert (root / name).read_bytes() == (ROOT / name).read_bytes(), name
    run(sys.executable, "-I", "-B", "-m", "venv", tmp / "tools")
    run(tools_python, "-I", "-B", "-c", BUILDER, root, tmp / "purelib", dist)
    wheel = dist / (RELEASE + "-py3-none-any.whl")
    assert set(dist.iterdir()) == {sdist, wheel}
    _check_wheel(wheel, payload, unpacked_info)
    return wheel, dict(sdist_sha256=sha256(sdist.read_bytes()).hexdigest(),
                       wheel_sha256=sha256(wheel.read_bytes()).hexdigest(),
                       modules=len(modules), native=len(native), payload=len(payload))


INSTALLED = """
import json, os, shlex, sys, sysconfig
from pathlib import Path
import numpy
import molmcs as package

tmp = Path.cwd().resolve()
purelib = Path(sysconfig.get_path('purelib')).resolve()
assert purelib.is_relative_to(tmp / 'runtime')
assert Path(sys.argv[1]) not in {Path(p).resolve() for p in sys.path}
assert Path(numpy.__file__).resolve().is_relative_to(purelib)
origin = Path(package.__file__).resolve()
assert origin.is_relative_to(tmp) and origin.is_relative_to(purelib)
assert package.__version__ == '0.1.0'
native = origin.parent / '_native/v5'
assert package.v5_engine._resolve_native_dir().resolve() == native
assert (native / 'v5_engine.cpp').is_file() and (native / 'molmcs_api.h').is_file()
# Check GCC's actual inputs.
os.environ['DEPENDENCIES_OUTPUT'] = 'compile/inputs.d'
library = package.build_v5_library(opt_level=1).resolve(strict=True)
assert library.is_relative_to(tmp / 'compile') and library.is_file()
deps = shlex.split((tmp / 'compile/inputs.d').read_text())
inputs = {Path(p).resolve() for p in deps if p.endswith(('.cpp', '.hpp', '.h'))}
assert {native / 'v5_engine.cpp', native / 'molmcs_api.h'} <= inputs
assert all(p.parent == native for p in inputs)
result = package.FindMCS(['CCO', 'CCN'], library_path=library)
assert result.numBonds == len(result.bondMap) == 1 and result.bondMap == ((0, 0),)
assert result.numAtoms == len(result.atomMap) == 2 and result.canceled is False
assert set(dict(result.atomMap)) == set(dict(result.atomMap).values()) == {0, 1}
print(json.dumps(dict(origin=str(origin), version=package.__version__,
                      library=str(library), result=vars(result))))
"""


def _install(tmp, run, tools_python, wheel):
    runtime = tmp / "runtime"
    run(sys.executable, "-B", "-I", "-m", "venv", "--without-pip", runtime)
    python = runtime / "bin/python"
    query = "import sysconfig; print(sysconfig.get_path('purelib'))"
    purelib = Path(run(python, "-B", "-I", "-c", query).stdout.strip()).resolve(strict=True)
    assert purelib.is_relative_to(runtime)
    assert "include-system-site-packages = false" in (runtime / "pyvenv.cfg").read_text()
    site = Path(numpy.__file__).resolve().parents[1]
    for name in ("numpy", "numpy.libs", f"numpy-{numpy.__version__}.dist-info"):
        assert (site / name).is_dir()
        for source in (site / name).rglob("*"):
            if source.is_file() and "__pycache__" not in source.parts:
                _copy(source, purelib / source.relative_to(site))
    with pytest.raises(subprocess.CalledProcessError) as missing:
        run(python, "-B", "-I", "-c", f"import {PACKAGE}")
    error = missing.value
    assert error.returncode == 1
    assert error.stderr.strip().endswith(f"ModuleNotFoundError: No module named '{PACKAGE}'")
    run(tools_python, "-B", "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-cache-dir", "install", "--no-index", "--no-deps", "--no-build-isolation",
        "--no-compile", "--target", purelib, wheel)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith(PACKAGE + "/"):
                target = (purelib / name).resolve(strict=True)
                assert target.is_relative_to(purelib) and target.read_bytes() == archive.read(name)
    build = tmp / "compile"
    build.mkdir()
    check = run(python, "-B", "-I", "-c", INSTALLED, ROOT / "src", scratch=build)
    installed = json.loads(check.stdout)
    # A cache hit must preserve the installed build.
    inode = Path(installed["library"]).stat().st_ino
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(build))
        library = v5.build_v5_library(opt_level=1, native_dir=purelib / PACKAGE / "_native/v5")
    assert str(library) == installed["library"] and library.stat().st_ino == inode
    result = rdkit_dropin.FindMCS(["CCO", "CCN"], library_path=library)
    replay = json.loads(json.dumps(vars(result)))
    for key, value in installed["result"].items():
        if key != "elapsed_ns":
            assert replay[key] == value, key
    return dict(installed, preinstall=error.stderr.strip().splitlines()[-1])


def _graph(rng, kind):
    # Retain a split, an isolate, a triangle or a branch while adding random edges.
    cores = ([(0, 1), (2, 3)], [(0, 1)], [(0, 1), (1, 2), (0, 2)],
             [(0, 1), (0, 2), (0, 3)], [], [])
    n = rng.randint((4, 3, 3, 4, 2, 1)[kind], 6)
    elements = [6] * n if kind == 4 else rng.choices((6, 7, 8), k=n)
    if kind == 3:
        elements[0] = 6
    valence = {6: 4, 7: 3, 8: 2}
    room = [valence[z] for z in elements]
    edges = []
    extra = [p for p in combinations(range(n), 2) if p not in cores[kind]]
    rng.shuffle(extra)
    for a, b in cores[kind] + extra:
        if (kind == 0 and a < 2 <= b) or (kind == 1 and b == n - 1):
            continue
        limit = min(room[a], room[b], 2)
        if limit:
            order = 1 if (a, b) in cores[kind] else rng.randint(1, limit)
            edges.append((a, b, order))
            room[a] -= order
            room[b] -= order
        if len(edges) == 6:
            break
    graph = cg.build_mol_graph([cg.AtomSpec(z) for z in elements], edges)
    assert all(v <= valence[a.element] for a, v in zip(graph.atoms, graph.valences, strict=True))
    return graph


def _corpus():
    rng = random.Random(SEED)
    fixed = [("C", "N"), ("C", "C"), ("CC.CC", "CC.CC"), ("C1CC1", "C1CC1"),
             ("C1CC1", "CC(C)C"), ("C=C", "CC")]
    pairs = [tuple(map(cg.parse_smiles_subset, p)) for p in fixed]
    for i in range(48):
        left = _graph(rng, i % 6)
        if i % 5 == 0:
            indices = list(range(len(left.atoms)))
            rng.shuffle(indices)
            right = cg.permute_graph(left, indices)
        else:
            right = _graph(rng, rng.randrange(6))
        pairs.append((left, right))
    return pairs


def _check_map(left, right, result, rules):
    for pairs, count, sources, targets in (
        (result.atom_pairs, result.num_atoms, left.atoms, right.atoms),
        (result.bond_pairs, result.num_bonds, left.bonds, right.bonds),
    ):
        assert len(pairs) == count
        for side, items in enumerate((sources, targets)):
            indices = {p[side] for p in pairs}
            assert len(indices) == count and indices <= set(range(len(items)))
    image = dict(result.atom_pairs)
    kept = [left.bonds[i] for i, j in result.bond_pairs]
    for (a, b), (_, j) in zip(kept, result.bond_pairs, strict=True):
        assert {image[a], image[b]} == set(right.bonds[j])
    verdict = oracle.verify_chemical_bijection(left, right, result.atom_pairs, kept, rules)
    assert verdict.valid and not verdict.faults, verdict


def _parity(library):
    def encode(pairs):
        return [cg.encode_graph(graph) for pair in pairs for graph in pair]

    corpus = _corpus()
    encoded = encode(corpus)
    assert len(set(corpus)) == len(corpus) == 54 and encoded == encode(_corpus())
    rules = cg.McsConfig(bondCompare=cg.BondCompare.ORDER_EXACT)
    answer = attrgetter("num_bonds", "num_atoms", "atom_pairs", "bond_pairs")
    mappings = []
    for index, (left, right) in enumerate(corpus):
        for objective, solve in (
            (v5.V5Objective.FMCS_CONNECTED, oracle.solve_reference_mcs),
            (v5.V5Objective.MCES_DISCONNECTED, oracle.solve_reference_mces),
        ):
            reference = solve(left, right, rules)
            assert reference.status is oracle.SolveStatus.OPTIMAL, (index, objective)
            cfg = v5.V5Config(objective=objective, bond_compare=v5.V5BondCompare.ORDER_EXACT)
            result = v5.solve_v5_pair(left, right, cfg, library_path=library)
            replay = v5.solve_v5_pair(left, right, cfg, library_path=library)
            assert result.timed_out is replay.timed_out is False
            assert answer(result) == answer(replay), (index, objective)
            value = (result.num_bonds,)
            if objective is v5.V5Objective.FMCS_CONNECTED:
                value = (result.num_bonds, result.num_atoms)
            assert value == reference.value, (index, objective)
            _check_map(left, right, result, reference.config)
            mappings.append(answer(result))
    assert len(mappings) == 108
    return dict(seed=SEED, pairs=len(corpus), comparisons=len(mappings),
                corpus_sha256=sha256(b"".join(encoded)).hexdigest(),
                mapping_sha256=sha256(json.dumps(mappings).encode()).hexdigest())


def _rejections():
    reasons = cg.RejectReason
    atoms = [cg.AtomSpec(6)] * 2
    bad = [[(0, 0, 1)], [(0, 1, 1), (1, 0, 1)], [(0, 2, 1)], [(0, 1, 4)]]
    cases = [(cg.build_mol_graph, ([], []), reasons.EMPTY),
             (cg.parse_smiles_subset, ("C1CC",), reasons.RING_CLOSURE)]
    cases.extend((cg.build_mol_graph, (atoms, edges), reasons.BOND_FIELD) for edges in bad)
    rejected = []
    for construct, args, reason in cases:
        with pytest.raises(cg.GraphError) as refusal:
            construct(*args)
        assert refusal.value.reason is reason
        rejected.append(reason.value)
    cc = cg.parse_smiles_subset("CC")
    rules = cg.McsConfig(bondCompare=cg.BondCompare.ORDER_EXACT)
    assert oracle.verify_chemical_bijection(cc, cc, [(0, 0), (1, 1)], cc.bonds, rules).valid
    broken = oracle.verify_chemical_bijection(cc, cc, [(0, 0), (1, 0)], cc.bonds, rules)
    assert not broken.valid and oracle.Fault.DUPLICATE_TARGET in broken.faults
    return dict(graphs=len(rejected), reasons=rejected, mappings=int(not broken.valid))


def test_packaging_release(tmp_path):
    start = time.monotonic()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=str(tmp_path),
               PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1",
               PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
               UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")

    def run(*argv, scratch=scratch):
        try:
            return subprocess.run(list(map(str, argv)), cwd=tmp_path, check=True,
                                  env=dict(env, TMPDIR=str(scratch)), text=True,
                                  capture_output=True, timeout=44 - (time.monotonic() - start))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as failure:
            failure.add_note(f"stdout={failure.stdout}\nstderr={failure.stderr}")
            raise

    tools_python = tmp_path / "tools/bin/python"
    compiler = build_gate.detect_toolchain().compiler
    with ThreadPoolExecutor(max_workers=1) as pool:
        sanitized = pool.submit(_sanitize, tmp_path, run, compiler)
        wheel, archives = _distributions(tmp_path, run, tools_python)
        installed = _install(tmp_path, run, tools_python, wheel)
        abi = sanitized.result()
    parity = _parity(installed["library"])
    rejections = _rejections()
    witness = dict(sanitizer=abi, archives=archives, installed=installed, parity=parity,
                   rejections=rejections, state_delta_observed=Path(installed["library"]).is_file())
    assert witness["state_delta_observed"] is True
    assert not (tmp_path / "packaging_release_witness.json").exists()
    (tmp_path / "packaging_release_witness.json").write_text(
        json.dumps(witness, sort_keys=True, allow_nan=False), encoding="utf-8")
    assert json.loads((tmp_path / "packaging_release_witness.json").read_text(
        encoding="utf-8")) == witness
    assert time.monotonic() - start < 45
