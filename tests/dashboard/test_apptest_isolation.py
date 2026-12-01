"""A Streamlit ``AppTest`` leaves no trace that breaks a spawned process pool started by a later test.

``AppTest.run`` installs its temporary script as ``sys.modules["__main__"]`` and leaves it there. A process pool
started with ``spawn`` (the novelty experiments' pools, on every platform the tests run on) re-runs ``__main__``
from that file in each worker, whose body calls a function the worker never defined: the worker dies and the pool
breaks (``BrokenProcessPool``). ``tests/conftest.py``'s ``_keep_main_module`` puts ``__main__`` back after each
test; the two tests below, in this order, hold it: the first runs an ``AppTest``, the second needs a spawned pool.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import sys

import pytest


def test_an_apptest_replaces_main_while_the_test_runs():
    """The hazard itself: during the test that ran it, ``__main__`` is Streamlit's script."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def draw():
        import streamlit as st

        st.write("a trivial page")

    before = sys.modules["__main__"]
    app = AppTest.from_function(draw, default_timeout=60).run()
    assert not app.exception
    assert sys.modules["__main__"] is not before


def test_a_spawned_process_pool_runs_after_an_apptest():
    """After the test above, a spawned worker re-runs the real ``__main__`` and completes its job."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=1,
                                                mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(abs, -3).result(timeout=120) == 3
