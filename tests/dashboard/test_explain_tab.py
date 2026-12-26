"""The Explain tab through Streamlit's ``AppTest``.

- **Where it sits**: between Results and Contact, marked experimental; before a dataset it says where to start.
- **Picking**: an experiment, then a model with a kept model; a clustering or novelty experiment is explained in a
  later version; a readout of a frozen foundation model says why it is not explained, with no way to try (Results
  points here under a kept model: ``test_results_panes``).
- **Making one** (the supervised root): **Check** runs the runner's own dry run, its plan said in words and each
  button worded from it; launched in the background, finished, then read under a summary that says the scope
  sentence once, its views one sub-tab each, and **New explanation** last. A refusal is shown in the runner's words;
  on a governed root the commands only.
- **Under nested cross-validation**, a kept model whose rounds kept no model of their own is read in sample, said
  once, before it starts.
- **A pooled explanation and its control** (written through the real writers, ``tests.viz._explanation_runs``): each
  view drawn, each sub-tab opened in turn; the control's reading (one draw of chance) and its agreement with the
  model said; the numbers rounded, with the interval across the parts and the evidence; an explanation an earlier
  version wrote listed as such and never read; a network's day and week drawn by integrated gradients and occlusion
  side by side; every view drawn without the whole attributions table read, each figure from its own rows and
  columns, fewer rows than the table but each method's heatmap of people (every row of its method and output); each
  figure drawn from its slice the one the whole table draws, pixel for pixel, for a table model and a network; an
  explanation written again while the app is open read again, its index and its slices together.
"""

from __future__ import annotations

import pathlib
import sys
import typing as t

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import navigation
from riseup.dashboard import state
from riseup.dashboard.tabs import explain as tab
from riseup.experiments import readers
from riseup.models.explain import explanations as explanations_mod
from riseup.models.explain import tables
from riseup.viz.render import explain as drawing
from riseup.viz.views import explain as view
from riseup.viz.views import model as model_view
from tests.experiments import _analyse_roots as ar

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

pytest.importorskip("sklearn")

APP = str(pathlib.Path(cli.app_script_path()))


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return tmp_path_factory.mktemp("home")


@pytest.fixture(autouse=True)
def _home_and_fresh_caches(home, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(home))
    monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, "1")  # the tab is shown only where this asks for it
    st.cache_data.clear()


@pytest.fixture(scope="module")
def supervised(tmp_path_factory):
    return ar.supervised_root(tmp_path_factory.mktemp("explain-supervised"))


@pytest.fixture(scope="module")
def nested(tmp_path_factory):
    return ar.nested_supervised_root(tmp_path_factory.mktemp("explain-nested"))


def _k(root, name: str) -> str:
    return f"riseup.explain.{name}.{root}"


def _ok(app: AppTest) -> AppTest:
    assert not app.exception, app.exception
    return app


def _by_key(elements, key):
    return next(e for e in elements if e.key == key)


def _texts(app) -> str:
    parts = [m.value for m in app.markdown] + [e.value for e in app.info] + [e.value for e in app.warning] + \
        [e.value for e in app.success] + [e.value for e in app.error] + [c.value for c in app.caption] + \
        [s.value for s in app.subheader]
    return "\n".join(str(p) for p in parts)


def _open(root, *, tab: str = "Explain", timeout: float = 300) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=timeout)
    app.session_state["riseup.tab"] = tab
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    return _ok(app)


def _model(root, analysis_id: str, rung: str) -> AppTest:
    app = _open(root)
    _by_key(app.selectbox, _k(root, "experiment")).select(analysis_id).run()
    _by_key(_ok(app).selectbox, _k(root, f"rung.{analysis_id}")).select(rung).run()
    return _ok(app)


class _Seen(t.NamedTuple):
    """What every sub-tab showed, opened in turn: their titles, the text, the tables, the figures, and how many times
    the scope sentence was said in each."""
    titles: list[str]
    texts: str
    frames: list
    figures: int
    scope: list[int]


def _new_explanation(app: AppTest, root) -> AppTest:
    """Run the page with **New explanation** open, where the model has explanations (and so sub-tabs): AppTest keeps no
    sub-tab open across a click, so it is opened again on every run."""
    if view.NEW_TITLE in [tab.label for tab in app.tabs]:
        app.session_state[_k(root, "view")] = view.NEW_TITLE
    return _ok(app.run())


def _every_view(app: AppTest, root) -> _Seen:
    """Open each of the explanation's sub-tabs in turn (and, in **What it relies on**, both single inputs and sets of
    inputs, where both are drawn), gathering what each shows."""
    titles = [tab.label for tab in app.tabs if tab.label in {*view.SECTION_TITLES.values(), view.NEW_TITLE}]
    texts, frames, figures, scope = [], [], 0, []
    [run] = [s.value for s in app.selectbox if s.key and s.key.startswith("riseup.explain.run.")]
    for title in titles:
        for kind in (("input", "group") if title == view.SECTION_TITLES["relies_on"] else (None,)):
            app.session_state[_k(root, "view")] = title
            if kind is not None:
                app.session_state[_k(root, f"kind.{run}")] = kind
            _ok(app.run())
            texts.append(_texts(app))
            frames += [d.value for d in app.dataframe]
            figures += len(app.get("imagelist")) + len(app.get("image"))
            scope.append([m.value for m in app.markdown].count(view.SCOPE_WORDS))
    return _Seen(titles, "\n".join(texts), frames, figures, scope)


# --- where it sits ----------------------------------------------------------------------------------------


def test_the_tab_sits_between_results_and_contact_marked_experimental():
    assert navigation.TAB_TITLES[-3:] == navigation.shown_titles()[-3:] == ("Results", "Explain", "Contact")
    app = _open(None)
    assert view.EXPERIMENTAL_WORDS in [c.value for c in app.caption]
    assert "Open a dataset on the **Dataset** tab first." in _texts(app)


# --- picking ------------------------------------------------------------------------------------------------


def test_a_clustering_or_novelty_experiment_is_explained_in_a_later_version(supervised, monkeypatch):
    from riseup.experiments import readers

    root, analysis_id = supervised
    monkeypatch.setattr(readers, "is_clustering", lambda record: True)
    app = _open(root)
    assert view.LATER_VERSION_WORDS in [i.value for i in app.info]
    assert not [b for b in app.button if b.key and b.key.startswith("riseup.explain.check")]


def test_a_readout_says_why_it_is_not_explained_with_no_way_to_try(tmp_path_factory):
    from riseup.viz.views import readouts as readouts_view
    from tests.models.foundation import _fake

    patch = pytest.MonkeyPatch()
    _fake.register(patch)
    try:
        root, analysis_id = ar.readout_root(tmp_path_factory.mktemp("explain-readout"))
        app = _model(root, analysis_id, "probe")
        assert readouts_view.EXPLAIN_WORDS.format(model="Fake") in [i.value for i in app.info]
        assert not [b for b in app.button if b.key and b.key.startswith("riseup.explain.check")]
        app = _model(root, analysis_id, "steps_logreg")
        assert _k(root, f"check.{analysis_id}.steps_logreg") in {b.key for b in app.button}
    finally:
        patch.undo()


# --- making one ---------------------------------------------------------------------------------------------


def test_a_kept_model_is_checked_explained_and_drawn_section_by_section(supervised, home):
    pytest.importorskip("shap")
    root, analysis_id = supervised
    app = _model(root, analysis_id, "hgb")
    texts = _texts(app)
    assert "**Explain this model**" in texts and tab.NONE_YET in texts
    assert view.maker_words(["permutation importance", "SHAP", "input effects (ALE and ICE)"]) in texts
    assert view.KEPT_IN_SAMPLE_WORDS in texts  # the words the buttons use, said before them
    assert not [b for b in app.button if b.key and b.key.startswith(_k(root, "launch").rsplit(".", 1)[0] + ".launch")]
    _by_key(app.button, _k(root, f"check.{analysis_id}.hgb")).click().run()
    _ok(app)
    launch = [b for b in app.button if b.key and ".launch." in b.key]
    assert launch and all(b.label.startswith("Explain ") for b in launch)  # each worded from its own dry run
    # The counts of the work are behind "What the check printed", the time estimate on its face.
    assert any(line.startswith("The work: about") for line in (c.value for c in app.caption))
    assert not [m for m in app.markdown if m.value.startswith("The work: about")]
    scored = _by_key(app.button, _k(root, f"launch.scored.{analysis_id}.hgb"))
    scored.click().run()
    _ok(app)
    [record] = [r for r in jobs.runs_for(str(root)) if r.runner == "explain"]
    assert "--kept" in record.argv and f"{analysis_id}/hgb" in record.argv
    jobs.wait(record, timeout=600)
    assert jobs.outcome(record)["exit_code"] == 0, jobs.tail(record)
    st.cache_data.clear()
    app = _model(root, analysis_id, "hgb")
    assert "finished: pick it under **Explanation** below" in _texts(app)
    assert f"**{view.SUMMARY_HEADING}**" in _texts(app)
    seen = _every_view(app, root)
    assert seen.titles[0] == view.SECTION_TITLES["relies_on"] and seen.titles[-1] == view.NEW_TITLE
    assert view.SECTION_TITLES["checks"] in seen.titles and view.SECTION_TITLES["day_week"] not in seen.titles
    assert view.SECTION_TITLES["direction"] in seen.titles and "**Input effects (ALE)**" in seen.texts
    assert set(seen.scope) == {1}  # said once, above the views, whichever is open
    assert "Saved in the dataset in a folder of its own under `runs/`" in seen.texts  # behind the summary's expander
    assert seen.figures >= 1 and "SHAP value" not in seen.texts
    # One model, one round: no interval across the parts, and no words of it; two evidence states.
    assert not [f for f in seen.frames if view.NUMBERS_ACROSS_PARTS in f.columns]
    assert view.ACROSS_PARTS_WORDS not in seen.texts and "Pooled over rounds" not in seen.texts
    assert "lighter shade" not in seen.texts


def test_a_refusal_is_shown_in_the_runners_words(supervised, monkeypatch):
    from riseup.viz.views import model as model_view

    root, analysis_id = supervised
    real = model_view.explain_argv
    monkeypatch.setattr(model_view, "explain_argv",
                        lambda *a, **kw: [*real(*a, **kw)[:2], "--kept", f"{analysis_id}/no_such_rung"])
    app = _model(root, analysis_id, "logreg")
    _by_key(app.button, _k(root, f"check.{analysis_id}.logreg")).click().run()
    _ok(app)
    assert "RISE UP refused this, and said why:" in "\n".join(e.value for e in app.error)
    assert not [b for b in app.button if b.key and ".launch." in b.key]


def test_a_governed_root_shows_the_commands_only(supervised, monkeypatch):
    """Each command after what it explains, worded from the kept model's protocol: a single split's on its evaluation
    set."""
    root, analysis_id = supervised
    monkeypatch.setattr(guards, "is_governed_root", lambda r: True)
    app = _new_explanation(_model(root, analysis_id, "hgb"), root)
    commands = [c.value for c in app.code if "-m riseup.run.explain" in c.value]
    assert len(commands) == 3 and all(f"{analysis_id}/hgb" in c for c in commands)
    assert any("--control" in c for c in commands) and any("--subset all" in c for c in commands)
    assert "started from a terminal" in _texts(app)
    assert not [b for b in app.button if b.key and (".check." in b.key or ".launch." in b.key)]
    captions = [c.value for c in app.caption]
    assert view.governed_words("single_split")["scored"] in captions
    assert view.governed_words("nested_cv")["scored"] not in captions


def test_a_governed_nested_kept_model_says_the_order_its_default_reads_in(nested, monkeypatch):
    root, analysis_id = nested
    monkeypatch.setattr(guards, "is_governed_root", lambda r: True)
    app = _model(root, analysis_id, "logreg")
    assert view.governed_words("nested_cv")["scored"] in [c.value for c in app.caption]


def test_a_nested_kept_model_without_its_rounds_models_is_in_sample_said_once_before_it_starts(nested):
    root, analysis_id = nested
    app = _model(root, analysis_id, "logreg")
    _by_key(app.button, _k(root, f"check.{analysis_id}.logreg")).click().run()
    _ok(app)
    warnings = [w.value for w in app.warning if explanations_mod.IN_SAMPLE in w.value]
    assert warnings and all(w.count(explanations_mod.IN_SAMPLE) == 1 for w in warnings)
    assert "honest" not in "\n".join(warnings)


# --- a pooled explanation and its control -------------------------------------------------------------------


def _drawn(root: pathlib.Path, kept_id: str) -> AppTest:
    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import explain as tab
        from riseup.experiments import readers

        root = st.session_state["root"]
        kept_id = st.session_state["kept_id"]
        tab._render_explanation(root, None, {"kept_id": kept_id}, readers.explanations(root, kept_id=kept_id), None)

    app = AppTest.from_function(draw, default_timeout=120)
    app.session_state["root"] = str(root)
    app.session_state["kept_id"] = kept_id
    app.run()
    return _ok(app)


@pytest.fixture
def pooled(tmp_path):
    from tests.viz import _explanation_runs as er

    er.write_split(tmp_path)
    er.table_run(tmp_path)
    er.table_run(tmp_path, run_id="explain-00000000000000c1", control="hgb_permuted@seed0",
                 created="2031-02-03T10:00:00+00:00")
    er.earlier_run(tmp_path)
    er.network_run(tmp_path)
    er.network_run(tmp_path, run_id="explain-00000000000000d1", control="cnn_permuted@seed0",
                   created="2031-02-04T10:00:00+00:00")
    return tmp_path


def test_a_pooled_table_explanation_is_drawn_with_its_control_beside_it(pooled):
    app = _drawn(pooled, "kept-hgb")
    summary = _texts(app)
    picked = _by_key(app.selectbox, _k(pooled, "run.kept-hgb"))
    assert len(picked.options) == 1 and picked.options[0].startswith("the models the experiment scored")
    assert view.earlier_words(1) in summary
    assert "**Explained**: each of the 3 copies of this model the experiment trained and scored" in summary
    assert "**Model**: `hgb`" in summary
    seen = _every_view(app, pooled)
    assert seen.titles == [view.SECTION_TITLES[s] for s in ("relies_on", "direction", "person", "checks")]
    texts = seen.texts
    assert view.CONTROL_CHANCE_WORDS in texts and view.TECHNIQUE_WORDS["control_marks"] in texts
    scoring = readers.explanation(pooled, "explain-00000000000000a1").scoring
    for line in view.interval_details(scoring, explanandum="scoring_rounds", n_rounds=3, across_rounds=True):
        assert line in texts  # 3 rounds pooled: the whiskers' caution, the interval across the parts, three states
    assert view.permutation_words(scoring, n_rounds=3, across_rounds=True) in texts
    _numbers_are_the_corrected_interval(seen.frames, pooled, "explain-00000000000000a1")
    assert "against 1.00 among the model's own rounds" in texts  # the control's SHAP agreement, beside the rounds'
    assert view.TECHNIQUE_WORDS["control"] in texts and view.ATTRIBUTION_WORDS.format(item="input") in texts
    assert f"**{view.ATTRIBUTION_HEADING}**" in texts
    assert "path-dependent" in texts  # TreeSHAP named, behind the expander
    assert view.TECHNIQUE_WORDS["shap"] in texts and view.TECHNIQUE_WORDS["ale"] in texts
    assert view.ALE_POINTS_WORDS not in texts  # no curve's points are whole numbers: every axis marks deciles
    assert "The inputs drawn: up to 10, at most 2 from each set of inputs" in texts  # the run's own rule
    assert any(list(f.columns)[:2] == ["round", "people"] or "round" in f.columns for f in seen.frames)
    assert any("all rounds" in f.columns for f in seen.frames)  # each round's rank beside the pooled one
    assert set(seen.scope) == {1}
    assert "SHAP value" not in texts and "Shap:" not in texts
    # The score's interval across the parts, from the three rounds' scores 0.70, 0.72 and 0.74: in the summary and
    # on the pooled row of each round's scores.
    assert ("across the parts, which also counts how the score would move with another training run: "
            "0.641 to 0.799") in summary
    [scores] = [f for f in seen.frames if view.SCORE_ACROSS_PARTS in f.columns]
    assert list(scores[view.SCORE_ACROSS_PARTS]) == ["", "", "", "0.641 to 0.799"]


@pytest.mark.parametrize("held", [True, False], ids=["values-on-the-points", "values-off-the-points"])
def test_whole_number_points_are_marked_and_said_unless_the_attributions_hold_values_off_them(tmp_path, held):
    from tests.viz import _explanation_runs as er

    er.write_split(tmp_path)
    shap = er.table_attributions()  # values near 5,000: off the points 0 to 4
    er.table_run(tmp_path, effects=er.counted(er.table_effects(), er.INPUTS[0]),
                 attributions=er.counted_attributions(shap, er.INPUTS[0]) if held else shap)
    app = _drawn(tmp_path, "kept-hgb")
    app.session_state[_k(tmp_path, "view")] = view.SECTION_TITLES["direction"]
    texts = _texts(_ok(app.run()))
    assert view.TECHNIQUE_WORDS["ale"] in texts and (view.ALE_POINTS_WORDS in texts) == held


def _numbers_are_the_corrected_interval(frames: list, root, run_id: str) -> None:
    """Under each pooled permutation chart, its numbers: the interval across the parts of each input drawn is the
    statistic's corrected interval of its rounds' values, at the level of the people interval; the people interval
    is the stored one; the evidence is the state the bar is drawn in; the mean and the rounds are rounded."""
    from riseup.analysis import bootstrap
    from riseup.experiments import readers
    from riseup.experiments import results as experiment_results
    from riseup.models.io import runs
    from riseup.viz.views import results as results_view

    numbers = [f for f in frames if view.NUMBERS_ACROSS_PARTS in f.columns]
    assert len(numbers) == 2  # each input, then the sets of inputs
    assert list(numbers[0].columns)[0] == "input" and list(numbers[1].columns)[0] == "set of inputs"
    importance = readers.explanation(root, run_id).importance
    level = experiment_results.record_level(runs.read_manifest(runs.run_dir(root, run_id)))
    for table, kind in zip(numbers, ("input", "group")):
        mine = importance.loc[(importance["method"] == "permutation") & (importance["kind"] == kind)]
        for row in table.itertuples(index=False):
            name = row[0]
            rows = mine.loc[mine["input"] == name]
            values = rows.loc[rows["round"] != "all"].sort_values("round")["value"].to_numpy(dtype=float)
            pooled = rows.loc[rows["round"] == "all"].iloc[0]
            shown = dict(zip(table.columns, row))
            low, high = bootstrap.corrected_t_interval(values, level)
            assert shown[view.NUMBERS_ACROSS_PARTS] == results_view.interval_words(low, high).replace("-0.000",
                                                                                                     "0.000")
            people = results_view.interval_words(pooled["ci_low"], pooled["ci_high"])
            assert shown[view.NUMBERS_INTERVAL] == people.replace("-0.000", "0.000")
            state = view.evidence([pooled["ci_low"]], [low])[0]
            assert shown[view.NUMBERS_EVIDENCE] == view.EVIDENCE_NAMES[state]
            assert shown[view.NUMBERS_POOLED] == round(float(pooled["value"]), view.NUMBERS_DECIMALS)


def test_a_networks_day_and_week_are_drawn_by_both_methods_side_by_side(pooled):
    app = _drawn(pooled, "kept-cnn")
    seen = _every_view(app, pooled)
    # The views over everyone, the hour and the day among them, before one person.
    assert seen.titles == [view.SECTION_TITLES[s] for s in ("relies_on", "day_week", "person", "checks")]
    assert view.OCCLUSION_CAUTION in seen.texts and view.GRADIENTS_BASELINE_WORDS in seen.texts
    assert view.DAY_WEEK_WORDS.format(output=view.towards_words("case")) in seen.texts
    assert "Each channel" not in seen.texts  # one kind: no switch
    assert "**Hour of the day**" in seen.texts and "**Day of the window**" in seen.texts
    assert seen.texts.count("among the model's own rounds") == 2  # integrated gradients' and occlusion's
    assert seen.figures >= 4


def test_each_figure_reads_only_the_rows_and_columns_it_draws(pooled, monkeypatch):
    """The figures of local attributions are drawn from the rows they show and only the columns they read
    (``viz.render.explain.ATTRIBUTION_COLUMNS_READ``), read through the cache (``cache.attribution_slice``): a method's
    hour or day grid, one person's day-by-hour map of one channel, the control's agreement from each explanation's
    hour grid; SHAP's dependence on one input, the values the ALE ticks are checked against (of the inputs drawn
    only), one person's windows and each method's heatmap of people. No read holds every column, and every read holds
    fewer rows than the table but the heatmap's, which reads every row of its method and output: it ranks the inputs
    by their mean push over every window, then averages each person's (the fixture's table holds only SHAP's rows for
    one output, so there that is every row)."""
    from riseup.models.io import runs

    real, asked = runs.read_attributions, []

    def recorded(base, run_id, **kwargs):
        read = real(base, run_id, **kwargs)
        asked.append((run_id, tuple(sorted(f[0] for f in kwargs.get("filters") or ())), len(read), tuple(read.columns)))
        return read

    monkeypatch.setattr(runs, "read_attributions", recorded)
    _every_view(_drawn(pooled, "kept-cnn"), pooled)
    network = real(pooled, "explain-00000000000000b1")
    reads = [(filtered, n, columns) for run_id, filtered, n, columns in asked if run_id == "explain-00000000000000b1"]
    assert {filtered for filtered, _, _ in reads} == {
        ("axis", "method", "output"),  # a method's grid on one axis, and the agreement's hour rows
        ("axis", "input", "method", "output", "participant_id"),  # one person's day-by-hour map of one channel
    }
    assert ("axis", "method", "output") in {filtered for run_id, filtered, _, _ in asked
                                            if run_id == "explain-00000000000000d1"}  # the control's hour grid
    assert all(n < len(network) and len(columns) < len(tables.ATTRIBUTION_COLUMNS) for _, n, columns in reads)
    asked.clear()
    _every_view(_drawn(pooled, "kept-hgb"), pooled)
    table = real(pooled, "explain-00000000000000a1")
    reads = [(filtered, n, columns) for run_id, filtered, n, columns in asked if run_id == "explain-00000000000000a1"]
    assert {filtered for filtered, _, _ in reads} == {
        ("axis", "input", "method", "output"),  # SHAP's dependence on one input
        ("axis", "input"),  # the values the ALE ticks are checked against, of the inputs drawn
        ("axis", "output", "participant_id"),  # one person's windows
        ("axis", "method", "output"),  # SHAP's heatmap of people
    }
    heatmap = int(((table["method"] == "shap") & (table["axis"] == "input") & (table["output"] == "case")).sum())
    for filtered, n, columns in reads:
        assert len(columns) < len(tables.ATTRIBUTION_COLUMNS), filtered
        if filtered == ("axis", "method", "output"):
            assert n == heatmap and set(columns) == set(drawing.ATTRIBUTION_COLUMNS_READ["person_heatmap"])
        else:
            assert n < len(table), filtered


def _pixels(fig) -> np.ndarray:
    """A figure drawn to pixels, as the page would show it."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def _filtered(frame: pd.DataFrame, **equal) -> pd.DataFrame:
    """The rows of a whole table holding the values given (one of them, for a list or tuple), every column."""
    keep = np.ones(len(frame), dtype=bool)
    for column, value in equal.items():
        if value is not None:
            held = frame[column].isin(list(value)) if isinstance(value, (list, tuple)) else frame[column] == value
            keep &= held.fillna(False).to_numpy(dtype=bool)
    return frame.loc[keep]


#: The functions the Explain tab hands slices of the attributions to.
_FROM_ROWS: tuple[str, ...] = tuple(drawing.ATTRIBUTION_COLUMNS_READ)


@pytest.mark.parametrize("kept_id, run_id, control_id, called", [
    ("kept-hgb", "explain-00000000000000a1", "explain-00000000000000c1",
     {"beeswarm", "heatmap_people", "person_heatmap", "shap_dependence", "ale_ticks", "control_agreement"}),
    ("kept-cnn", "explain-00000000000000b1", "explain-00000000000000d1",
     {"channel_heatmap", "channel_limit", "person_map", "control_agreement"}),
], ids=["table-model", "network"])
def test_every_figure_drawn_from_a_slice_is_the_one_the_whole_table_draws(pooled, monkeypatch, kept_id, run_id,
                                                                          control_id, called):
    """What the tab hands each function drawing local attributions (``viz.render.explain``), the ALE ticks
    (``view.ale_ticks``) and the control's agreement (``view.control_agreement``, ``agreement_items``) gives what the
    whole table gives: each figure drawn from its slice is, pixel for pixel, the figure drawn from the whole table
    with the same choices (the windows of one person, :func:`drawing.beeswarm`, from that person's rows of it), and
    each value is equal, the agreement's read from the whole tables filtered in memory. A slice missing rows or a
    column a figure reads fails here, whichever view it is in."""
    from riseup.models.io import runs

    whole = {r: runs.read_attributions(pooled, r) for r in (run_id, control_id)}
    seen: dict[str, int] = {}
    differs: list[str] = []

    def scope(name: str) -> pd.DataFrame:
        # What the tab draws the figure from by design: the whole table, but one person's rows for their windows.
        if name == "beeswarm":
            return _filtered(whole[run_id], participant_id=st.session_state[_k(pooled, f"person.{run_id}")])
        return whole[run_id]

    def against_whole(name, real):
        def drawn(attributions, *args, **kwargs):
            got = real(attributions, *args, **kwargs)
            expected = real(scope(name), *args, **kwargs)
            same = (np.array_equal(_pixels(got), _pixels(expected)) if hasattr(got, "savefig") else got == expected)
            seen[name] = seen.get(name, 0) + 1
            if not same:
                differs.append(f"{name}({kwargs})")
            return got
        return drawn

    for name in _FROM_ROWS:
        monkeypatch.setattr(drawing, name, against_whole(name, getattr(drawing, name)))
    real_ticks = view.ale_ticks

    def ticks(effects, *, attributions=None, **kwargs):
        got = real_ticks(effects, attributions=attributions, **kwargs)
        seen["ale_ticks"] = seen.get("ale_ticks", 0) + 1
        if got != real_ticks(effects, attributions=whole[run_id], **kwargs):
            differs.append(f"ale_ticks({kwargs})")
        return got

    monkeypatch.setattr(view, "ale_ticks", ticks)

    def whole_rows(found, *, columns=None, **equal):
        return _filtered(whole[found.run.run_id], **equal)

    for name in ("control_agreement", "agreement_items"):
        def agreement(model, control, *, rows=None, _name=name, _real=getattr(view, name), **kwargs):
            got = _real(model, control, rows=rows, **kwargs)
            seen[_name] = seen.get(_name, 0) + 1
            if got != _real(model, control, rows=whole_rows, **kwargs):
                differs.append(f"{_name}({kwargs})")
            return got
        monkeypatch.setattr(view, name, agreement)

    _every_view(_drawn(pooled, kept_id), pooled)
    assert called <= set(seen), sorted(called - set(seen))
    assert not differs, differs


def test_an_explanation_written_again_while_the_app_is_open_is_read_again_with_its_slices(pooled):
    """The cached explanation and its slices are keyed on when its attributions were written
    (``readers.attributions_written``): written again (``--overwrite`` while the app is open), the next read takes
    the new file, its index and its slices together, never an index of one file beside rows of the other."""
    import os

    from riseup.dashboard import cache
    from riseup.models.io import runs

    root, run_id = str(pooled), "explain-00000000000000a1"
    written = readers.attributions_written(root, run_id)
    found = cache.explanation(root, run_id, None, written)
    assert written is not None and found.written == written
    before = cache.attribution_slice(root, run_id, None, found.written, columns=("value",), axis="input")
    table = runs.read_attributions(root, run_id)
    runs.write_attributions(root, run_id, table.assign(value=table["value"] * 2))
    path = pathlib.Path(runs.run_dir(root, run_id)) / runs.ATTRIBUTIONS_NAME
    os.utime(path, (written + 60, written + 60))  # a later write, whatever the clock's resolution
    again = cache.explanation(root, run_id, None, readers.attributions_written(root, run_id))
    assert again.written == written + 60
    after = cache.attribution_slice(root, run_id, None, again.written, columns=("value",), axis="input")
    assert after["value"].tolist() == (before["value"] * 2).tolist()
    st.cache_data.clear()


@pytest.mark.parametrize("kept_id", ["kept-hgb", "kept-cnn"])
def test_every_view_is_drawn_without_reading_the_attributions_whole(pooled, monkeypatch, kept_id):
    """Neither reading an explanation back (``readers.explanation``: which rows its attributions hold, never the
    rows) nor drawing any of its views, its control's agreement included, reads the whole attributions table: each
    figure reads its own slice, so the page never holds the table."""
    from riseup.models.io import runs

    real = runs.read_attributions

    def sliced_only(base, run_id, **kwargs):
        assert kwargs.get("filters") or kwargs.get("columns"), f"{run_id}: the whole attributions table was read"
        return real(base, run_id, **kwargs)

    monkeypatch.setattr(runs, "read_attributions", sliced_only)
    seen = _every_view(_drawn(pooled, kept_id), pooled)
    assert view.SECTION_TITLES["person"] in seen.titles and seen.figures
    assert "among the model's own rounds" in seen.texts  # the control's agreement was read


def test_a_networks_agreement_says_why_it_is_not_given_where_the_rounds_cannot_be_read(pooled):
    """The split gone, nobody's round can be told: the network's agreement with its control is not given, and the
    checks say why, rather than pooling the cells over every window."""
    (pooled / "splits").rename(pooled / "splits_moved")
    seen = _every_view(_drawn(pooled, "kept-cnn"), pooled)
    assert "which round read each person could not be read back" in seen.texts
    assert view.SECTION_TITLES["checks"] in seen.titles


# --- end to end: a nested experiment that kept its scoring models, and its control ------------------------------


@pytest.fixture(scope="module")
def kept_rounds(tmp_path_factory):
    """A ``nested_cv`` experiment run with ``--keep-scoring-models``: a logistic regression and its permutation
    control (two draws), each round's model kept; the rung and its control explained the same way."""
    from riseup import experiments
    from riseup.models import experiment as ex
    from riseup.run import explain as runner
    from tests.models import _kept_root as kr

    directory = tmp_path_factory.mktemp("explain-kept-rounds")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    rungs = {"logreg": {"model": "logreg", "sources": [kr.FEATURES]},
             "logreg_permuted": {"model": "logreg", "sources": [kr.FEATURES], "permute_targets": "persons",
                                 "seeds": [0, 1]},
             "prior": {"model": "dummy_prior", "sources": []}}
    ran = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "cv", rungs=rungs), progress=False,
                          options=ex.ExperimentOptions(keep_scoring_models=True))
    analysis_id = ran.scored["analysis_id"]
    for control in ((), ("--control",)):
        assert runner.main(["--data-root", str(root), "--kept", f"{analysis_id}/logreg", "--n-draws", "50",
                            "--no-figures", *control]) == 0
    return root, analysis_id


def test_a_kept_rounds_explanation_is_read_with_its_control_paired_and_checked(kept_rounds):
    root, analysis_id = kept_rounds
    app = _model(root, analysis_id, "logreg")
    [runs] = [s for s in app.selectbox if s.key and s.key.startswith("riseup.explain.run.")]
    assert len(runs.options) == 1 and runs.options[0].startswith("the models the experiment scored")
    summary = _texts(app)
    assert ("each of the 3 copies of this model the experiment trained and scored, one per round, on the people its "
            "round held out") in summary
    assert "**Task**: " in summary and "**Study design**: Nested cross-validation" in summary
    assert "**Score**: " in summary
    assert not [w for w in app.warning if explanations_mod.IN_SAMPLE in w.value]  # held out: never in sample
    seen = _every_view(app, root)
    texts, frames = seen.texts, seen.frames
    assert view.CONTROL_CHANCE_WORDS in texts  # the control's explanation was paired
    assert "**Input effects (ALE)**" in texts and "**One line per window (ICE)**" in texts
    assert "**The coefficients**" in texts and view.TECHNIQUE_WORDS["coefficients"] in texts
    assert "rank correlation of the two orders of inputs" in texts
    # Each round's rank beside the pooled one, of the inputs relied on; where none is, the sentence that says so.
    ranked = any("all rounds" in f.columns for f in frames)
    assert ranked != (view.NO_RANKS_WORDS in texts)
    assert any(list(f["round"])[-1:] == ["the mean over rounds"] for f in frames if "round" in f.columns)
    # Pooled over the rounds: the interval across the parts beside the people interval, and its words.
    numbers = [f for f in frames if view.NUMBERS_ACROSS_PARTS in f.columns]
    assert numbers and all(f[view.NUMBERS_ACROSS_PARTS].str.contains(" to ").any() for f in numbers)
    assert {"round 0", "round 1", "round 2"} <= set(numbers[-1].columns)
    assert view.ACROSS_PARTS_WORDS in texts and "re-draw people only" in texts
    # Check, in its own sub-tab: the default plan, everyone, and the control, each button worded from its own dry run.
    _new_explanation(app, root)
    _by_key(app.button, _k(root, f"check.{analysis_id}.logreg")).click()
    _new_explanation(app, root)
    labels = [b.label for b in _ok(app).button if b.key and ".launch." in b.key]
    assert labels == ["Explain the models the experiment scored",
                      "Explain the kept model, on everyone it was trained on (in sample)",
                      "Explain its control: the models the experiment scored"]
    captions = [c.value for c in app.caption]
    assert ("Its permutation control, trained and scored on shuffled labels: each of the 3 copies of this model the "
            "experiment trained and scored") in "\n".join(captions)
    assert any(c.startswith("The kept model, on people it was fitted on: in sample") for c in captions)
