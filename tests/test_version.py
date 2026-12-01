"""``riseup.__version__`` is the installed release, the one ``pyproject.toml`` declares."""

import importlib.metadata
import tomllib
from pathlib import Path

import riseup


def test_the_version_is_the_installed_release():
    assert riseup.__version__ == importlib.metadata.version("riseup")


def test_the_version_is_the_one_pyproject_declares():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert riseup.__version__ == pyproject["project"]["version"]
