"""Verify distribution contents when the checkout has older build outputs."""

import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


def test_wheel_excludes_obsolete_build_outputs(tmp_path):
    """A removed module must not ship when setuptools reuses an existing build tree."""
    pytest.importorskip("setuptools.command.bdist_wheel")
    core = Path(__file__).resolve().parents[3]
    for name in ("setup.py", "pyproject.toml", "MANIFEST.in", "README.md"):
        shutil.copyfile(core / name, tmp_path / name)
    package = tmp_path / "skyulf"
    package.mkdir()
    (package / "__init__.py").write_text("value = 1\n", encoding="utf-8")
    (package / "py.typed").touch()
    stale = tmp_path / "build/lib/skyulf/retired.py"
    stale.parent.mkdir(parents=True)
    stale.touch()

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_wheel; build_wheel('dist')",
        ],
        cwd=tmp_path,
        check=True,
    )
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    with ZipFile(wheel) as archive:
        assert {name for name in archive.namelist() if name.startswith("skyulf/")} == {
            "skyulf/__init__.py",
            "skyulf/py.typed",
        }
