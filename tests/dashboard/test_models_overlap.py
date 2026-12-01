"""Models: two models reading overlapping inputs are composed so that they can run; what cannot be is said.

Two models reading overlapping families of one feature set ("mean and sd only" against "all features"), or the
same summary of a night measure, are never each *Ready* on their card and then refused once the experiment composes,
in the library's raw words, the bar jumping back to ② with ③ locked and still *Done*. The library's rule stands
(every model's inputs are one table, so a column comes from one source,
``models.experiment._check_family_overlap``); the page writes what the rule asks
(``experiments.compose.disjoint_inputs``), **only where two models collide**, so an experiment whose models do not
collide keeps its spec and its id.

On the stranger root (``_journey.labelled_root``), models put in the session as an opened file holds them: two
models sharing a family compose and pass the check, each card naming the families its model reads; one night
summary asked from two numbers of nights is said on the cards, naming the other model; and a step answered after
one that is to choose again is *On hold* on the bar, never *Done*.
"""

from __future__ import annotations

import pytest
import streamlit as st

from riseup.dashboard import jobs
from riseup.dashboard import steps as steps_ui
from riseup.viz.views import steps as steps_view
from tests.dashboard import _journey as j
from tests.dashboard.test_models_tab import _designed

pytest.importorskip("sklearn")

ONE_DAY = "E60_L1_S1_enmo"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    st.cache_data.clear()


def _bar_words(app) -> list[str]:
    """The first line under each of the bar's buttons, without its colour and icon."""
    lines = [c.value for c in app.caption if c.value.startswith((":orange[", ":green[", ":gray["))
             and ":material/" in c.value and "**" not in c.value]
    return [line.split(": ", 1)[1].rstrip("]") if ": " in line else line for line in lines][:5]


def _rungs(app, root) -> dict:
    return app.session_state[f"riseup.models::rungs.classification.{root}"]


def _night_sets(app, root) -> dict:
    return app.session_state[f"riseup.models::night_sets.classification.{root}"]


# --- on the stranger root -------------------------------------------------------------------------------------------


def test_two_models_sharing_a_family_compose_and_each_card_names_the_families_it_reads(tmp_path):
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    _rungs(app, root).update({
        "narrow": {"model": "logreg", "sources": [f"features:{ONE_DAY}[descriptive]", f"window_qc:{ONE_DAY}"]},
        "broad": {"model": "hgb", "sources": [f"features:{ONE_DAY}[descriptive,cosinor]", f"window_qc:{ONE_DAY}"]}})
    j.models_step(app, root, 2)
    assert not j.ok(app).error and not app.warning, j.texts(app)
    texts = j.texts(app)
    assert f"reads the feature set `{ONE_DAY}` (descriptive); the quality measures" in texts
    assert f"reads the feature set `{ONE_DAY}` (cosinor and descriptive); the quality measures" in texts
    assert _bar_words(app)[:4] == ["Done", "Done", "Done", "Optional"]
    assert not j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 5)).disabled


def test_one_night_summary_asked_from_two_numbers_of_nights_is_said_on_the_cards_and_three_is_on_hold(tmp_path):
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    _rungs(app, root).update({"one": {"model": "logreg", "sources": ["nights:one_nights"]},
                              "two": {"model": "hgb", "sources": ["nights:two_nights"]}})
    _night_sets(app, root).update({"one_nights": {"columns": ["TST"], "statistics": ["mean"], "min_nights": 1},
                                   "two_nights": {"columns": ["TST", "WASO"], "statistics": ["mean"],
                                                  "min_nights": 2}})
    j.models_step(app, root, 2)
    said = [w.value for w in j.ok(app).warning]
    (one,) = [w for w in said if w.startswith("This model reads")]
    assert "the mean of Total sleep (TST) from at least 1 night, and `two` from at least 2" in one
    assert "the same “from at least (nights)”" in one
    assert not app.error  # the library's refusal never reaches the page: the cards say it first
    # ② is to choose again; ③, answered, waits for it: on hold, never Done, and not counted as done.
    assert _bar_words(app) == ["Done", "To choose", steps_view.ON_HOLD, "Optional", "Not yet"]
    assert any(c.value.startswith("1 of 4 needed steps done") for c in app.caption)
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 3)).disabled
    j.by_key(app.button, f"riseup.models.do.remove.two.{root}").click().run()
    assert _bar_words(j.ok(app))[:3] == ["Done", "Done", "Done"] and not app.warning

