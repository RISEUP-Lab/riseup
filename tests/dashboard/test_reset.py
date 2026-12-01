"""A tab's Reset (``riseup.dashboard.reset``): every choice on the tab cleared after a small confirmation, so the tab
starts afresh; the open dataset, the tab on screen, the other tabs' choices and anything running are left alone.

Rendered through ``AppTest`` on a fixture root only."""

from __future__ import annotations

import pathlib

import pytest
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import jobs
from riseup.dashboard import reset
from riseup.dashboard import state

APP = str(pathlib.Path(cli.app_script_path()))

#: Each tab with a Reset: its name on the tab bar, its confirm button's key, the prefixes it clears.
TABS = {
    "Dataset": ("dataset", ("riseup.dataset",)),
    "Preprocess": ("preprocess", ("riseup.preprocess",)),
    "Explore": ("explore", ("riseup.explore",)),
    "Study design": ("design", ("riseup.design", "riseup.models")),
    "Models": ("models", ("riseup.models",)),
    "Results": ("results", ("riseup.results",)),
}

#: A choice stood in for on every tab, to see whose a reset clears.
PLANTED = {prefix: f"{prefix}.a_choice" for prefix in
           ("riseup.dataset", "riseup.preprocess", "riseup.explore", "riseup.design", "riseup.models",
            "riseup.results")}


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))


def _root(tmp_path):
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    return e4fx.write_release_root(tmp_path / "release", hours=0.05)


def _run(root, tab: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = tab
    app.session_state[state.ROOT_KEY] = str(root)
    app.session_state[state.FILESYSTEM_KEY] = None
    for key in PLANTED.values():
        app.session_state[key] = "chosen"
    app.run()
    assert not app.exception, app.exception
    return app


def _held(app) -> set[str]:
    return {key for key in PLANTED.values() if key in app.session_state}


@pytest.mark.parametrize("tab", list(TABS))
def test_a_tab_s_reset_clears_its_choices_and_nothing_else(tmp_path, tab):
    root = _root(tmp_path)
    button, prefixes = TABS[tab]
    app = _run(root, tab)
    assert _held(app) == set(PLANTED.values())  # nothing cleared without the confirmation
    app.button(key=f"riseup.reset.{button}").click().run()
    assert not app.exception, app.exception
    cleared = {PLANTED[prefix] for prefix in prefixes}
    assert _held(app) == set(PLANTED.values()) - cleared
    assert app.session_state[state.ROOT_KEY] == str(root)  # the dataset stays open
    assert app.session_state["riseup.tab"] == tab


def test_study_design_s_reset_says_models_is_reset_too(tmp_path):
    app = _run(_root(tmp_path), "Study design")
    texts = "\n".join(str(c.value) for c in app.caption)
    assert "The Models tab is reset too" in texts


def test_a_reset_puts_a_changed_setting_back_to_its_default(tmp_path):
    """A real choice, not a planted one: an advanced setting changed, then the tab reset."""
    root = _root(tmp_path)
    app = _run(root, "Preprocess")
    app.number_input(key=f"riseup.preprocess.e4.eda_max_slew.{root}").set_value(12.0).run()
    command = next(c.value for c in app.code if "riseup.run.e4" in c.value)
    assert "--eda-max-slew 12" in command
    app.button(key="riseup.reset.preprocess").click().run()
    assert not app.exception, app.exception
    command = next(c.value for c in app.code if "riseup.run.e4" in c.value)
    assert "--eda-max-slew" not in command


@pytest.mark.parametrize("key, prefixes, owned", [
    ("riseup.design.split.name", ("riseup.design",), True),
    ("riseup.design::kept", ("riseup.design",), True),
    ("riseup.design", ("riseup.design",), True),
    ("riseup.dataset.demo", ("riseup.design",), False),
    ("riseup.designer", ("riseup.design",), False),
    (state.ROOT_KEY, ("riseup.data_root",), False),  # never, whatever the prefix
    ("riseup.tab", ("riseup.tab",), False),
    (3, ("riseup.design",), False),
])
def test_a_reset_owns_only_its_tab_s_keys(key, prefixes, owned):
    assert reset.owned(key, prefixes) is owned
