"""LightGBM's stand-in: RISE UP imports where LightGBM's native library cannot load (macOS without libomp).

scikit-digital-health imports LightGBM when it is imported; RISE UP uses no part of LightGBM, so
where it cannot load a placeholder stands in for it (``riseup/preprocessing/_lightgbm.py``).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from riseup.preprocessing import _lightgbm

ROOT = Path(__file__).resolve().parents[2]

#: What loading LightGBM's native library raises on a Mac without libomp, in the shape dlopen gives it.
UNLOADABLE = (
    'raise OSError("dlopen(lib_lightgbm.dylib, 0x0006): Library not loaded: @rpath/libomp.dylib")\n'
)


def _run(code: str, fake_root: Path | None) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter, with ``fake_root`` first on ``sys.path`` when given."""
    prefix = f"import sys; sys.path.insert(0, {str(fake_root)!r})\n" if fake_root else ""
    return subprocess.run([sys.executable, "-I", "-c", prefix + code], capture_output=True,
                          text=True, encoding="utf-8", timeout=600, check=False)


@pytest.fixture
def unloadable_lightgbm(tmp_path: Path) -> Path:
    """A directory holding a ``lightgbm`` package whose import fails as a missing libomp makes it.

    As in LightGBM, a submodule loads before the one that loads the native library fails, so the
    failed import leaves a submodule behind for the stand-in to clear.
    """
    package = tmp_path / "lightgbm"
    package.mkdir()
    (package / "__init__.py").write_text("from . import compat\nfrom . import libpath\n",
                                         encoding="utf-8", newline="\n")
    (package / "compat.py").write_text("LOADED = True\n", encoding="utf-8", newline="\n")
    (package / "libpath.py").write_text(UNLOADABLE, encoding="utf-8", newline="\n")
    return tmp_path


def test_riseup_and_skdh_import_where_lightgbm_cannot_load(unloadable_lightgbm: Path) -> None:
    result = _run(
        "import riseup.preprocessing.schema, riseup.preprocessing.sensors.accelerometer.sleep_window\n"
        "import skdh, skdh.context, lightgbm\n"
        "print(type(lightgbm).__name__, sorted(n for n in sys.modules if n.startswith('lightgbm.')))\n",
        unloadable_lightgbm,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "UnloadableLightGBM []"


def test_using_the_stand_in_says_why_lightgbm_is_absent(unloadable_lightgbm: Path) -> None:
    result = _run(
        "import riseup.preprocessing, lightgbm\n"
        "print(hasattr(lightgbm, 'Booster'))\n"
        "try:\n"
        "    lightgbm.Booster\n"
        "except AttributeError as error:\n"
        "    print(error)\n",
        unloadable_lightgbm,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("False\n")
    assert "brew install libomp" in result.stdout
    assert "Library not loaded: @rpath/libomp.dylib" in result.stdout


def test_the_stand_in_answers_dunder_probes_as_a_plain_module() -> None:
    stand_in = _lightgbm.UnloadableLightGBM("reason")
    assert not hasattr(stand_in, "__path__")
    assert stand_in.__spec__.name == _lightgbm.LIGHTGBM
    with pytest.raises(AttributeError, match="lightgbm.Booster is not available"):
        stand_in.Booster  # noqa: B018


def test_a_loadable_lightgbm_is_left_alone() -> None:
    if _run("import lightgbm", None).returncode != 0:
        pytest.skip("LightGBM's native library cannot load on this computer")
    result = _run(
        "import riseup.preprocessing, lightgbm\nprint(type(lightgbm).__name__, hasattr(lightgbm, 'Booster'))\n",
        None,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "module True"


def test_every_skdh_import_sits_behind_the_stand_in() -> None:
    """``riseup/preprocessing/__init__.py`` runs the stand-in, so ``skdh`` is imported only below it."""
    outside = []
    for path in sorted((ROOT / "riseup").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(name == "skdh" or name.startswith("skdh.") for name in names):
                relative = path.relative_to(ROOT).as_posix()
                if not relative.startswith("riseup/preprocessing/"):
                    outside.append(f"{relative}:{node.lineno}")
    assert not outside, f"skdh imported outside riseup.preprocessing, before the stand-in runs: {outside}"
