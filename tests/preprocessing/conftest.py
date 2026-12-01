"""Shared pytest fixtures for riseup.preprocessing tests.

``data/ICL/``, ``data/E4/`` and ``data/EP/`` are gitignored local roots and will
not exist in CI. Tests that need one should request
the matching ``*_data_root`` fixture, which skips automatically when the
directory is absent.

Most tests should NOT take these. A test that needs raw signal is better served
by a fixture it constructs itself, which runs everywhere; these exist for the
few that run on a local root.
"""

from pathlib import Path

import pytest

ICL_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "ICL"


@pytest.fixture
def icl_data_root() -> Path:
    if not ICL_DATA_ROOT.exists():
        pytest.skip("needs a local Axivity study root, which the public tree leaves out")
    return ICL_DATA_ROOT


@pytest.fixture
def icl_store(icl_data_root: Path) -> Path:
    """A dataset root whose canonical store has been built.

    Tests that want real *derivatives* rather than real raw signal use this.
    It skips until ``riseup.run.axivity`` has been run, the same way
    ``icl_data_root`` skips without the raw data -- these tests check the
    pipeline's current output, so pointing them at a stale on-disk snapshot
    would quietly turn them into tests of a frozen past run.
    """
    if not (icl_data_root / "wearables").is_dir():
        pytest.skip("needs the local Axivity study root's canonical tables, which the public tree leaves out")
    return icl_data_root


E4_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "E4"


@pytest.fixture
def e4_data_root() -> Path:
    """A local E4 root, gitignored.

    Same contract as ``icl_data_root``. Most E4 tests build a small real-format
    root in ``tmp_path`` instead and do **not** take this fixture. The E4
    pathway ships a writer of its CSV export
    (``riseup.preprocessing.datasets.e4.synthetic``), which its own tests read
    back through the reader; the adapter's golden fixtures stay in
    ``tests/preprocessing/datasets/e4/_fixtures.py`` (the narrowed stated
    exception). This one is for the few tests that run on a local root.
    """
    if not E4_DATA_ROOT.exists():
        pytest.skip("needs a local E4 study root, which the public tree leaves out")
    return E4_DATA_ROOT


@pytest.fixture
def e4_store(e4_data_root: Path) -> Path:
    """A real E4 root whose canonical store has been built."""
    if not (e4_data_root / "wearables").is_dir():
        pytest.skip("needs the local E4 study root's canonical tables, which the public tree leaves out")
    return e4_data_root


EPLUS_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "EP"


@pytest.fixture
def eplus_data_root() -> Path:
    """A local EmbracePlus root, gitignored.

    Same contract as ``e4_data_root``. The EmbracePlus adapter ships no
    ``synthetic.py`` (a stated exception): its fixtures live in
    ``tests/preprocessing/datasets/eplus/_fixtures.py``, and this fixture is
    for the few tests that run on a local root.
    """
    if not EPLUS_DATA_ROOT.exists():
        pytest.skip("needs a local EmbracePlus study root, which the public tree leaves out")
    return EPLUS_DATA_ROOT


@pytest.fixture
def eplus_cache(eplus_data_root: Path) -> Path:
    """A real EmbracePlus root whose segment index has been built."""
    if not (eplus_data_root / "cache" / "_MANIFEST").is_file():
        pytest.skip("needs the local EmbracePlus study root's segment index, which the public tree leaves out")
    return eplus_data_root
