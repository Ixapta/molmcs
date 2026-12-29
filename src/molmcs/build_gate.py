"""Compilation of the native engine and its sanitizer gate.

The sanitized driver shares the source of the release library; only it has the planted bugs.
"""

import shutil
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

_ROOT = Path(__file__).resolve().parents[2]
_NATIVE = _ROOT / "native"
# LeakSanitizer needs ptrace, which sandboxes deny.
_OPTIONS = {"ASAN_OPTIONS": "detect_leaks=0"}

BuildKind = StrEnum("BuildKind", "RELEASE SANITIZED")
PlantedBug = StrEnum("PlantedBug", "HEAP_WRITE SHIFT")

_RECIPES = {
    BuildKind.RELEASE: ("libmolmcs.so", 3, "-fPIC", "-shared"),
    BuildKind.SANITIZED: (
        "molmcs_driver", 1, "-DMOLMCS_DRIVER", "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
    ),
}
_REPORTS = "ERROR: AddressSanitizer: ", ": runtime error: "
_EXPECTED = {
    PlantedBug.HEAP_WRITE: _REPORTS[0] + "heap-buffer-overflow",
    PlantedBug.SHIFT: _REPORTS[1] + "shift exponent",
}


class BuildError(RuntimeError):
    """No compiler, a refused target or a failed compilation."""


class Toolchain(NamedTuple):
    compiler: Path
    version: str


class BuildArtifacts(NamedTuple):
    toolchain: Toolchain
    outputs: dict[BuildKind, Path]
    commands: dict[BuildKind, tuple[str, ...]]


class SanitizerReport(NamedTuple):
    returncode: int
    findings: tuple[str, ...]
    rows: tuple[tuple[int, ...], ...]  # status, bonds and atoms of each pair
    stderr: str
    options: dict[str, str] = _OPTIONS


class ProbeReport(NamedTuple):
    bug: PlantedBug
    detected: bool
    report: SanitizerReport


def detect_toolchain(compiler: str = "g++") -> Toolchain:
    found = shutil.which(compiler)
    if found is None:
        raise BuildError(f"no C++ compiler named {compiler!r}")
    banner = subprocess.run([found, "--version"], capture_output=True, text=True, check=True)
    return Toolchain(Path(found), banner.stdout.splitlines()[0])


def compose_compile_command(
    kind: BuildKind, build_dir: Path, toolchain: Toolchain
) -> tuple[str, ...]:
    output, opt_level, *flags = _RECIPES[kind]
    return (
        str(toolchain.compiler), "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-O{opt_level}",
        "-pthread", *flags, f"-I{_NATIVE}/include", f"{_NATIVE}/src/molmcs_engine.cpp",
        "-o", str(build_dir / output),
    )


def build_artifacts(build_dir: Path) -> BuildArtifacts:
    """Compile both artifacts concurrently into a directory outside the repository."""
    build_dir = build_dir.resolve()
    if build_dir.is_relative_to(_ROOT):
        raise BuildError(f"build directory lies inside the source tree: {build_dir}")
    build_dir.mkdir(parents=True, exist_ok=True)
    tools = detect_toolchain()
    commands = {kind: compose_compile_command(kind, build_dir, tools) for kind in BuildKind}
    running = [subprocess.Popen(command, stderr=subprocess.PIPE, text=True, cwd=build_dir)
               for command in commands.values()]
    errors = [process.communicate()[1] for process in running]
    if any(process.returncode for process in running):
        raise BuildError("\n".join(errors))
    return BuildArtifacts(tools, {kind: Path(c[-1]) for kind, c in commands.items()}, commands)


def run_sanitizer_workload(driver: Path, workload: bytes, mode: str = "clean") -> SanitizerReport:
    """Run all sweeps and a packed workload in the sanitized driver, or trigger a bug."""
    done = subprocess.run(
        [str(driver), mode], input=workload, capture_output=True, timeout=60, env=_OPTIONS)
    stderr = done.stderr.decode(errors="replace")
    findings = tuple(marker for marker in _REPORTS if marker in stderr)
    rows = tuple(tuple(map(int, line.split())) for line in done.stdout.splitlines())
    return SanitizerReport(done.returncode, findings, rows, stderr)


def run_planted_bug_probe(driver: Path, workload: bytes, bug: PlantedBug) -> ProbeReport:
    """Trigger one planted defect, to be reported by the matching sanitizer alone."""
    report = run_sanitizer_workload(driver, workload, bug.value)
    alone = len(report.findings) == 1 and _EXPECTED[bug] in report.stderr
    return ProbeReport(bug, alone and report.returncode != 0, report)
