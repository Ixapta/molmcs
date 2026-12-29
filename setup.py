"""Bundle the native C++ sources into wheels; the project metadata lives in pyproject.toml."""

import shutil
from pathlib import Path

_PACKAGE = "molmcs"
_NATIVE_PATTERNS = (
    ("v5", ("*.h", "*.hpp", "*.cpp", "*.txt")),
    ("include", ("*.hpp",)),
    ("src", ("*.cpp",)),
)


def collect_native_sources(repo_root: Path) -> tuple[tuple[Path, Path], ...]:
    """Pair every native source with its path relative to the bundled ``_native`` directory."""
    native = Path(repo_root) / "native"
    return tuple(
        (path, path.relative_to(native))
        for folder, patterns in _NATIVE_PATTERNS
        for pattern in patterns
        for path in sorted((native / folder).glob(pattern))
    )


def copy_native_sources(repo_root: Path, dest_dir: Path) -> list[str]:
    """Copy the native sources below ``dest_dir`` and return the paths written."""
    copied = []
    for source, relative in collect_native_sources(repo_root):
        target = Path(dest_dir) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(target))
    return copied


def make_build_py_class(base_cmd: type) -> type:
    """Extend a ``build_py`` command; taking the base keeps this module free of setuptools."""
    repo_root = Path(__file__).resolve().parent

    class BuildPyWithNative(base_cmd):
        def _native_dir(self) -> Path:
            return Path(self.build_lib) / _PACKAGE / "_native"

        def run(self):
            super().run()
            copy_native_sources(repo_root, self._native_dir())

        def get_outputs(self, include_bytecode=1):
            bundled = [str(self._native_dir() / relative)
                       for _, relative in collect_native_sources(repo_root)]
            return [*super().get_outputs(include_bytecode), *bundled]

    return BuildPyWithNative


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    BuildPyWithNative = make_build_py_class(build_py)
    setup(cmdclass={"build_py": BuildPyWithNative})
