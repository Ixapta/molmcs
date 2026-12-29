"""Exact MCS and MCES through the native v5 engine, compiled on first use."""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, fields
from enum import StrEnum
from functools import cache
from pathlib import Path

import numpy as np

from molmcs.build_gate import BuildError, detect_toolchain
from molmcs.chem_graph import MolGraph

MAX_V5_ATOMS, MAX_V5_BONDS, MAX_V5_THREADS = 128, 192, 64
_LIBRARY = "libmolmcs_v5.so"
_REQUIRED_V5_HEADERS = ("molmcs_api.h", "v5_core_common.hpp", "v5_connected_core.hpp",
                        "v5_connected.hpp", "v5_connected_search.hpp",
                        "v5_linesplit_mces.hpp", "v5_linesplit_solve.hpp")
_Path = str | Path | None

# The first three list their members in the order of the native codes.
V5Objective = StrEnum("V5Objective", "FMCS_CONNECTED MCES_DISCONNECTED MCES_CONNECTED")
V5AtomCompare = StrEnum("V5AtomCompare", "ELEMENTS ANY ISOTOPES ANY_HEAVY")
V5BondCompare = StrEnum("V5BondCompare", "ORDER_RDKIT ORDER_EXACT ANY ORDER_COMPAT")
V5BuildSystem = StrEnum("V5BuildSystem", "DIRECT_CXX CMAKE")
RingPolicy = StrEnum("RingPolicy", "RELAXED RING_ONLY COMPLETE_RINGS")
ValencePolicy = StrEnum("ValencePolicy", "RELAXED STRICT")

# The structs of molmcs_api.h, with runs of pointers as arrays.
_GRAPH = np.dtype([("counts", "i4", 2), ("columns", "u8", 9)])
_CONFIG = np.dtype([("compare", "i4", 3), ("rules", "u1", 4), ("timeout_ns", "i8")])
_RESULT = np.dtype([("num_bonds", "i4"), ("num_atoms", "i4"), ("timed_out", "u1"),
                    ("nodes", "u8"), ("elapsed", "i8"), ("out", "u8", 4)], align=True)


@dataclass(frozen=True)
class V5Config:
    """Aromatic bonds match single ones by ``ORDER_RDKIT`` and also double by ``ORDER_COMPAT``."""

    atom_compare: V5AtomCompare = V5AtomCompare.ELEMENTS
    bond_compare: V5BondCompare = V5BondCompare.ORDER_RDKIT
    objective: V5Objective = V5Objective.FMCS_CONNECTED
    ring_policy: RingPolicy = RingPolicy.RELAXED
    valence_policy: ValencePolicy = ValencePolicy.RELAXED
    timeout_ns: int = 0  # 0: no limit

    def __post_init__(self):
        for field in fields(self):
            if not isinstance(getattr(self, field.name), type(field.default)):
                raise TypeError(f"{field.name} must be a {type(field.default).__name__}")
        if self.timeout_ns >> 63:
            raise ValueError("timeout_ns must lie in 0..2**63-1")


@dataclass(frozen=True)
class V5Result:
    """Pairs are (left, right) indices. The result is optimal unless ``timed_out``."""

    num_bonds: int
    num_atoms: int
    timed_out: bool
    atom_pairs: tuple[tuple[int, int], ...]
    bond_pairs: tuple[tuple[int, int], ...]
    nodes_visited: int
    elapsed_ns: int
    engine_name: str


class PackedMolV5:
    """Native view of a MolGraph or of anything with the RDKit ``Mol`` read methods."""

    def __init__(self, mol: object):
        if isinstance(mol, MolGraph):
            atoms = [(a.element, valence, a.isotope, mol.rings.atom_mask >> i & 1,
                      mol.aromatic_mask >> i & 1)
                     for i, (a, valence) in enumerate(zip(mol.atoms, mol.valences))]
            bonds = [(*pair, order, len(rings) > 0)
                     for pair, order, rings in zip(mol.bonds, mol.orders, mol.bond_rings)]
        elif hasattr(mol, "GetBonds"):
            atoms = [(a.GetAtomicNum(), a.GetTotalValence(), a.GetIsotope(), a.IsInRing(),
                      a.GetIsAromatic()) for a in mol.GetAtoms()]
            bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType()), b.IsInRing())
                     for b in mol.GetBonds()]
        else:
            raise TypeError(f"not a molecule: {type(mol).__name__}")
        self.columns = []  # keeps the memory behind ``struct`` alive
        for kinds, rows, limit in ("iiiBB", atoms, MAX_V5_ATOMS), ("iiiB", bonds, MAX_V5_BONDS):
            if len(rows) > limit:
                raise ValueError(f"molecule exceeds {MAX_V5_ATOMS} atoms or {MAX_V5_BONDS} bonds")
            table = np.array(rows, np.int32).reshape(-1, len(kinds)).T
            self.columns += [x.astype(kind) for x, kind in zip(table, kinds)]
        self.struct = (len(atoms), len(bonds)), [x.ctypes.data for x in self.columns]


def _run(*command):
    done = subprocess.run(command, capture_output=True, text=True, input="")
    if done.returncode:
        raise BuildError(done.stderr + done.stdout)
    return done.stdout + done.stderr


def _resolve_native_dir(module_file: _Path = None) -> Path:
    """Prefer the sources of a checkout or editable install to those bundled in a wheel."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    candidates = [root / "native" / "v5" for root in origin.parents[2:3]]
    candidates.append(origin.parent / "_native" / "v5")
    return next((path for path in candidates if (path / "v5_engine.cpp").is_file()),
                candidates[0])


def build_v5_library(
    build_system: V5BuildSystem = V5BuildSystem.DIRECT_CXX, opt_level: int = 3,
    native_dir: Path | None = None,
) -> Path:
    """Compile the engine into a content-addressed temporary directory."""
    if opt_level not in range(4):
        raise ValueError("opt_level must lie in 0..3")
    source = Path(native_dir or _resolve_native_dir()).resolve(strict=True)
    missing = [name for name in _REQUIRED_V5_HEADERS if not (source / name).is_file()]
    if missing:
        raise BuildError(f"{source} lacks {', '.join(missing)}")
    tools, optimize = detect_toolchain(), f"-O{opt_level}"
    cxx = str(tools.compiler)
    # Native code suits no other CPU, so the digest covers all that the compiler says of this one.
    host = _run(cxx, "-march=native", "-dM", "-E", "-xc++", "-")
    avx2 = {"__AVX2__", "__BMI__", "__BMI2__", "__POPCNT__"} <= {*host.split()}
    digest = hashlib.sha256(
        repr((tools, V5BuildSystem(build_system), optimize, avx2, host)).encode())
    for path in sorted(source.glob("*.*")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    home = Path(tempfile.gettempdir()).resolve() / f"ixapta_molmcs_v5_{digest.hexdigest()[:24]}"
    # Only a checkout has a repository root; around an installed package lies the environment.
    checkouts = [root for root in Path(__file__).resolve().parents[2:3]
                 if (root / "pyproject.toml").is_file()]
    if any(home.is_relative_to(tree) for tree in (source, *checkouts)):
        raise BuildError(f"{home} lies inside the source tree")
    home.mkdir(mode=0o700, exist_ok=True)
    if home.stat().st_uid != os.getuid():
        raise BuildError(f"{home} belongs to another user")
    library = home / _LIBRARY
    if library.exists():
        return library
    with tempfile.TemporaryDirectory(dir=home) as work:
        if build_system == V5BuildSystem.CMAKE:
            _run("cmake", "-S", str(source), "-B", work, f"-DCMAKE_CXX_COMPILER={cxx}",
                 f"-DCMAKE_CXX_FLAGS_RELEASE={optimize}", f"-DMOLMCS_V5_ENABLE_AVX2={avx2}")
            _run("cmake", "--build", work, "--target", "molmcs_v5")
        else:
            isa = "-march=native -mavx2 -mbmi -mbmi2 -mpopcnt".split() * avx2
            _run(cxx, "-std=c++20", optimize, *isa, "-fPIC", "-shared", "-pthread",
                 str(source / "v5_engine.cpp"), "-o", f"{work}/{_LIBRARY}")
        os.replace(f"{work}/{_LIBRARY}", library)
    return library


class V5Engine:
    """A loaded native library."""

    def __init__(self, library_path: str | Path):
        self.library = ctypes.CDLL(str(Path(library_path).resolve(strict=True)))
        self.library.molmcs_engine_name.restype = ctypes.c_char_p
        self.name = self.library.molmcs_engine_name().decode()

    def solve(self, pairs, config, threads):
        if not isinstance(config, V5Config):
            raise TypeError("config must be a V5Config")
        if threads not in range(1, MAX_V5_THREADS + 1):
            raise ValueError(f"threads must lie in 1..{MAX_V5_THREADS}")
        packed = [(PackedMolV5(left), PackedMolV5(right)) for left, right in pairs]
        choices = config.atom_compare, config.bond_compare, config.objective
        rules = (config.ring_policy is RingPolicy.RING_ONLY,
                 config.ring_policy is RingPolicy.COMPLETE_RINGS,
                 config.valence_policy is ValencePolicy.STRICT, 0)
        native = np.array(
            ([[*type(c)].index(c) for c in choices], rules, config.timeout_ns), _CONFIG)
        buffers = np.zeros((len(packed), 4, MAX_V5_BONDS), np.int32)
        results = np.zeros(len(packed), _RESULT)
        results["out"] = [[row.ctypes.data for row in rows] for rows in buffers] or 0
        left, right = (np.array([p[side].struct for p in packed], _GRAPH) for side in (0, 1))
        code = self.library.molmcs_solve_batch(
            len(packed), left.ctypes, right.ctypes, native.ctypes, results.ctypes, threads)
        if code:
            raise RuntimeError(f"the native engine refused the input with code {code}")
        return tuple(
            V5Result(bonds, atoms, late > 0, tuple(zip(a[:atoms], b[:atoms])),
                     tuple(zip(x[:bonds], y[:bonds])), nodes, elapsed, self.name)
            for (bonds, atoms, late, nodes, elapsed, _), (a, b, x, y)
            in zip(results.tolist(), buffers.tolist()))


_load, _build_once = cache(V5Engine), cache(build_v5_library)


def load_v5_engine(library_path: _Path = None) -> V5Engine:
    """Load the given library, else a build of the bundled sources."""
    return _load(str(library_path or _build_once()))


def solve_v5_pair(
    left: object, right: object, config: V5Config = V5Config(), *, library_path: _Path = None,
) -> V5Result:
    return load_v5_engine(library_path).solve([(left, right)], config, 1)[0]


def solve_v5_batch(
    pairs: Iterable[tuple[object, object]], config: V5Config = V5Config(), *, threads: int = 1,
    library_path: _Path = None,
) -> tuple[V5Result, ...]:
    """Results keep the input order and do not depend on the thread count."""
    return load_v5_engine(library_path).solve(pairs, config, threads)
