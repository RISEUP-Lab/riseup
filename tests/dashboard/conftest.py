"""What the dashboard's tests share: Streamlit, without which they are skipped rather than fail to collect.

``riseup`` does not depend on Streamlit; its ``dashboard`` extra does. Nearly every module here imports the app, or a
helper that does, at module level, so where Streamlit is not installed each is reported skipped, with the reason,
before it is imported. The modules in :data:`RUN_WITHOUT_STREAMLIT` are collected as usual: they read source only, or
import the app inside a test behind their own skip. Where Streamlit is installed, nothing here changes anything.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

#: Whether Streamlit is installed here.
STREAMLIT: bool = importlib.util.find_spec("streamlit") is not None

#: Why a module is skipped where Streamlit is not installed.
STREAMLIT_REASON = "needs Streamlit, which the dashboard extra installs"

#: The modules collected even where Streamlit is not installed: the layering sweep, which reads source, and those
#: that import the app inside a test behind a skip of their own.
RUN_WITHOUT_STREAMLIT: frozenset[str] = frozenset({
    "test_import_purity.py", "test_apptest_isolation.py", "test_exit_codes.py",
})


class _NeedsStreamlit(pytest.Module):
    """A test module collected as one skip, never imported."""

    def collect(self):
        pytest.skip(STREAMLIT_REASON)


def pytest_pycollect_makemodule(module_path: pathlib.Path, parent: pytest.Collector) -> pytest.Module | None:
    """Where Streamlit is not installed, each module outside :data:`RUN_WITHOUT_STREAMLIT` is a skip; otherwise
    pytest's own collector (``None``)."""
    if STREAMLIT or module_path.name in RUN_WITHOUT_STREAMLIT:
        return None
    return _NeedsStreamlit.from_parent(parent, path=module_path)
