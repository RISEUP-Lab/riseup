"""What the demo tests share: the default longitudinal root (seed 0, 120 people, 168 days) and the default episodic
root (seed 0, 80 people), each made, written and taken through the user's route once a test session.

The planted effects on seed 0 (``test_longitudinal.py``, ``test_episodic.py``) read the written roots; the
acceptances (``test_acceptance_longitudinal.py``, ``test_acceptance_episodic.py``) add the feature stores, label
files and splits a user makes, then run the experiments on them. Building and preparing them once is most of the
demo tests' time.
"""

from __future__ import annotations

import pathlib

import pytest

from riseup.demo import episodic, longitudinal, write
from riseup.demo.root import DemoRoot
from tests.demo import _effects


@pytest.fixture(scope="session")
def default_demo() -> DemoRoot:
    """``longitudinal.build(0)``, in memory."""
    return longitudinal.build(0, progress=False)


@pytest.fixture(scope="session")
def default_root(default_demo: DemoRoot, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The default root, written by the demo writer. Its tables are only read; :func:`prepared_root` adds the user's
    files beside them, and a test that changes a root makes its own."""
    root = tmp_path_factory.mktemp("default") / "riseup-demo-longitudinal"
    write.write_root(root, default_demo, command="pytest")
    return root


@pytest.fixture(scope="session")
def prepared_root(default_root: pathlib.Path) -> pathlib.Path:
    """The default root with what a user makes before an experiment: both feature stores, the label files and the
    two splits, each by its runner (``_effects.prepare``)."""
    _effects.prepare(default_root)
    return default_root


@pytest.fixture(scope="session")
def episodic_demo() -> DemoRoot:
    """``episodic.build(0)``, in memory."""
    return episodic.build(0, progress=False)


@pytest.fixture(scope="session")
def episodic_root(episodic_demo: DemoRoot, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The default episodic root, written by the demo writer; only read here, as :func:`default_root` is."""
    root = tmp_path_factory.mktemp("episodic") / "riseup-demo-episodic"
    write.write_root(root, episodic_demo, command="pytest")
    return root


@pytest.fixture(scope="session")
def episodic_prepared_root(episodic_root: pathlib.Path) -> pathlib.Path:
    """The default episodic root with its three one-day feature sets, label files and split, each by its runner
    (``_effects.prepare_episodic``)."""
    _effects.prepare_episodic(episodic_root)
    return episodic_root
