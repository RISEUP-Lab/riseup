"""The Models tab: a spec the loaders refuse, a governed root, a clustering composed, and a recorded one reopened.

On the stranger root with a label file and a split
(``_journey.labelled_root``):

- **one path**: train models for the study designed on Study design, with no way to apply a
  model already trained, even on a dataset keeping some; **before a study is designed** it says so and points at
  Study design;
- **a spec the loaders refuse** is refused on the page in the loader's own words, and nothing is written;
- **a governed root** shows the command and no Launch button;
- **a clustering composed from nothing**: everyone's recordings, the groupings picked on Study design, a floor whose
  number of clusters the user gives, a k-means model; checked, saved under ``specs/``, and opened again from there
  into both tabs with every choice where it was;
- **under Describe, one learner per number of clusters**: the page says the number is the one typed and how several
  are compared, offers no search, and adds k-means twice, the second under a free name carrying its number;
- **a recorded clustering opened from the runs list** ("Start a new experiment from this one"): Study design and
  Models show it as it ran; another grouping is added, it is saved under a new name and planned by the runner's own
  dry run.

The journey end to end, through a launched experiment, is ``test_journey.py``.
"""

from __future__ import annotations

import json

import pytest
import streamlit as st

from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.experiments import specs
from tests.dashboard import _journey as j
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    st.cache_data.clear()


def test_before_a_study_is_designed_the_tab_points_at_study_design(tmp_path):
    """Study design not drawn this session (tabs are drawn only while open): nothing is known of what it still needs,
    so the tab points there, naming its panes."""
    from riseup.viz.views import models_view
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Models")
    assert not j.has_key(app.radio, j.models_key("path", root))  # one path
    texts = j.texts(app)
    assert models_view.INTRO in [c.value for c in app.caption]
    assert [i.value for i in app.info] == [view.UNSEEN_WORDS]
    assert "Design the study first, on the **Study design** tab: ① Which analysis do you want to run?;" in texts
    assert j.summary(app) is None and j.missing_box(app) is None
    assert "None yet. An experiment is recorded here when it finishes." in texts


def test_a_study_half_designed_lists_what_study_design_still_needs_each_with_its_pane(tmp_path):
    """The answers Study design still needs, as it listed them, each pane named as
    Study design's, in place of the generic sentence; once designed, the summary instead."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    still = app.session_state[f"riseup.design::missing.{root}"]
    assert [m.pane for m in still] == [2, 3, 4, 5] and app.session_state[f"riseup.design::design.{root}"] is None
    j.go(app, "Models")
    box = j.missing_box(app).value
    assert box == view.missing_words(still, on_models=True)
    assert box.startswith("**Study design** is not finished. Still to choose: the label file (step ② of the "
                          "Study design tab, Which labels do you want to use?); the windows (step ③ of the Study "
                          "design tab, Segmentation and windowing);")
    assert "Design the study first" not in j.texts(app) and j.summary(app) is None
    assert not any(h.value.startswith("①") for h in app.subheader)  # no pane of Models' own is drawn
    j.go(app, "Study design")
    j.design_classification(app, root)
    j.go(app, "Models")
    assert j.missing_box(app) is None and j.summary(app) is not None


# --- one path: no Apply ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def supervised(tmp_path_factory):
    """The kept-models root with one classification experiment (``hgb``, ``logreg`` and a floor), each model kept;
    a few seconds."""
    return ar.supervised_root(tmp_path_factory.mktemp("kept"))


def test_a_dataset_keeping_trained_models_offers_no_way_to_apply_one(supervised):
    """Testing a kept model on another dataset left the dashboard: on a dataset whose
    experiment kept its models, Models draws no path to choose, no list of kept models and no command applying one;
    the experiment recorded is still listed, to open."""
    root, analysis_id = supervised
    app = j.ok(j.run(root, "Models"))
    assert not j.has_key(app.radio, j.models_key("path", root))
    assert not [w for w in (*app.radio, *app.selectbox, *app.text_input, *app.button)
                if w.key and ".apply." in w.key]
    texts = j.texts(app)
    assert "Apply a model already trained" not in texts and "A model kept on another dataset" not in texts
    assert not any("riseup.run.apply" in c.value for c in app.code)
    # The kept models' table (one row per kept model, its learner and when it was kept) is gone; the experiments
    # recorded are still listed.
    assert not [d for d in app.dataframe if {"learner", "kept"} <= set(d.value.columns)]
    assert analysis_id in j.by_key(app.selectbox, f"riseup.models.runs.record.{root}").options


@pytest.fixture(scope="module")
def applied(tmp_path_factory):
    """The supervised root with its kept models applied to it again (``ar.applied_root``); some seconds."""
    return ar.applied_root(tmp_path_factory.mktemp("applied"))


def test_an_experiment_applying_kept_models_says_whom_each_was_scored_on_or_nobody_and_why(applied):
    """Picked among the recorded experiments, an experiment applying kept models to the dataset they were kept on
    says, beside its recipe, whom each model was scored on, as its record says (``scored_on``): the evaluation set of
    the experiment the model was kept from, and only there, with the count; a nested cross-validation's final model
    on nobody, and why, in the page's words. Its ``units`` list every labelled person all the same."""
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    root, analysis_id = applied
    record = results_io.read_record(root, analysis_id)
    own, final = record["scored_on"]["own"], record["scored_on"]["final"]
    assert own["scoring"] == "held_out" and final["scoring"] is None and final["reason"]
    app = j.ok(j.run(root, "Models"))
    assert results_view.APPLIED_SCORING_HEADING not in j.texts(app)  # nothing picked yet
    j.by_key(app.selectbox, f"riseup.models.runs.record.{root}").select(analysis_id).run()
    j.ok(app)
    texts = j.texts(app)
    assert results_view.APPLIED_SCORING_HEADING in texts
    assert (f"**own** was kept on this dataset, so it is scored on the evaluation set of the experiment it was kept "
            f"from only ({own['n_people_scored']} people)") in texts
    assert "**final** is scored on nobody here: its model is the final one of a nested cross-validation" in texts
    assert "nested_cv" not in texts and "outer rounds" not in texts  # the record's words never shown as they are


def _designed(root, cutoff: str | None = "none"):
    """Study design filled in on the labelled root (people set aside once), then the Models tab opened with a
    metric and, unless ``cutoff`` is ``None``, where the cut-off between the two groups comes from."""
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    k = lambda name: j.models_key(name, root)  # noqa: E731
    j.models_step(app, root, 3)  # the tab opens on ①, which Hold-out states; ② holds the trivial baseline
    j.by_key(app.selectbox, k("classification.metric")).select("auroc").run()
    if cutoff is not None:
        j.choose_cutoff(app, root, cutoff)
    return j.ok(app)


def test_one_step_is_on_screen_at_a_time_under_its_own_heading_and_the_reader_is_never_moved(tmp_path):
    """The step bar: the tab opens on ①; each step is drawn alone, under its own heading, in a panel with Back and
    Next; a step becoming settled moves no one (the step is sticky); ⑤ says *Ready* once its plan passed."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import models_view
    from riseup.viz.views import steps as steps_view

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    headings = lambda: [h.value for h in app.subheader if h.value in models_view.STEP_HEADINGS]  # noqa: E731
    assert headings() == [models_view.STEP_HEADINGS[0]]  # a first visit opens on ①, which Hold-out states
    # ③ is still to choose, so ④ and ⑤ cannot be opened; Next on ③ waits for it.
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 4)).disabled
    j.by_key(app.button, steps_ui.next_key("riseup.models", str(root))).click().run()
    assert headings() == [models_view.STEP_HEADINGS[1]]
    j.by_key(j.ok(app).button, steps_ui.next_key("riseup.models", str(root))).click().run()
    assert headings() == [models_view.STEP_HEADINGS[2]]
    assert j.by_key(j.ok(app).button, steps_ui.next_key("riseup.models", str(root))).disabled
    assert "Still to choose: the score to choose by, where the cut-off between groups comes from." in j.texts(app)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    assert headings() == [models_view.STEP_HEADINGS[2]]  # settled, and the reader is still on ③
    assert not j.by_key(app.button, steps_ui.next_key("riseup.models", str(root))).disabled
    for number in range(1, 6):
        j.models_step(app, root, number)
        assert headings() == [models_view.STEP_HEADINGS[number - 1]], number
    assert not j.has_key(app.button, steps_ui.next_key("riseup.models", str(root)))  # ⑤ is the last step
    bar = [c.value for c in app.caption]
    bar = bar[bar.index(":green[:material/check_circle: Done]"):]
    # Two lines under each button: the state, then the answer in a few words. ⑤ was opened, its plan passed, and
    # the bar says so: Ready, and every needed step done (④, optional, is not counted).
    done = ":green[:material/check_circle: Done]"
    assert bar[:9] == [done, "on the model-selection set", done, "1 model", done, "AUROC",
                       ":gray[:material/add_circle: Optional]", "none added",
                       ":green[:material/check_circle: Ready]"], bar[:10]
    assert bar[9] == f"All 4 needed steps done. {steps_view.LEGEND}"
    assert [b.label.replace("*", "").split(" ", 1)[1] for b in app.button
            if b.key and ".do.step." in b.key and b.key.split(".")[4].isdigit()] == list(models_view.STEP_TITLES)
    j.by_key(app.button, steps_ui.back_key("riseup.models", str(root))).click().run()
    assert headings() == [models_view.STEP_HEADINGS[3]]


def test_model_selection_asks_only_how_each_round_chooses_under_nested_cross_validation(tmp_path):
    """Models ① *Model selection*: no line stating the design and no glossary line for
    it, since Your study states it; under nested cross-validation each round's choice is asked, nothing preselected,
    each answer with what it costs and refuses, and the experiment records the protocol as before."""
    from riseup.viz.views import model as model_view
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    texts = j.texts(app)
    # The tab opens on Your study, as Study design drew it, not on a sentence of its own.
    lines = j.summary_lines(app)
    assert lines[0] == "**Analysis**: Classification" and lines[3] == "**Results**: one result per recording session"
    assert lines[4].startswith("**Split**: Nested cross-validation on `mine_v1`, which deals 12 people into 3 folds")
    assert not j.summary_open(app)  # closed on Models
    assert "The question, from" not in texts
    assert "① Model selection" in [h.value for h in app.subheader]
    assert "How the people are used" not in texts and "decided in Study design ⑤" not in texts
    assert model_view.GLOSSARY["nested cross-validation"] not in texts
    assert not [m for m in (models_view.HOLD_OUT_SELECTION_WORDS, models_view.DESCRIBE_SELECTION_WORDS) if m in texts]
    inner = j.by_key(app.radio, j.models_key("classification.inner", root))
    assert inner.label == "How should each round choose its best model?" and inner.value is None
    assert list(inner.options) == list(models_view.INNER_WORDS.values()) == [
        "On the next fold, as its model-selection set", "By cross-validation over the remaining folds"]
    # A classification of two groups: the next fold says the cut-off cannot then be chosen on the model-selection set.
    assert list(inner.proto.captions) == models_view.inner_captions(clustering=False, tuned_cutoff_refused=True)
    assert list(inner.proto.captions)[0].endswith("With this answer, ③ cannot choose the cut-off (the score that "
                                                  "separates the two groups) on the model-selection set.")
    assert not j.has_key(app.number_input, j.models_key("seed", root))  # no seed asked
    assert "Still to choose: how each round chooses its best model." in j.texts(app)
    inner.set_value("holdout").run()
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input("turns").run()
    j.checks_pass(app, root)
    j.save(app, root)
    experiment, _ = specs.read_experiment(root, "turns")
    assert (experiment["protocol"], experiment["inner"]) == ("nested_cv", "holdout")


def test_under_nested_cross_validation_model_selection_says_one_folds_people_and_the_candidate_settings(tmp_path):
    """Above ①'s question: the one fixed line of advice, ending with how many people of each group one fold holds,
    counted over the people with windows in the study (two people dealt into the split have none), as the
    experiment's plan counts its people per part; then how many candidate settings each round compares, said once ②
    holds a model that learns, as many as the plan's trials; no answer marked as recommended. Under Hold-out none of
    it is said."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, without_windows=2, sex_column=True)
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    advice = [m.value for m in app.markdown if m.value.startswith(models_view.INNER_ADVICE)]
    assert advice == [f"{models_view.INNER_ADVICE} Here, one fold holds 1 to 2 *a* and 1 to 2 *b*."], advice
    assert models_view.CANDIDATES_LATER in [c.value for c in app.caption]  # the trivial baseline alone
    assert "recommend" not in j.texts(app).lower()
    inner = j.by_key(app.radio, j.models_key("classification.inner", root))
    assert inner.value is None  # nothing preselected
    inner.set_value("holdout").run()
    a = lambda name: f"riseup.models.add.{name}.{root}"  # noqa: E731
    j.choose_model(app, root, "table", "hgb")
    j.by_key(app.selectbox, a("sex.hgb")).select("geschlecht").run()
    j.by_key(app.radio, _set("hgb", "search", root)).set_value("search").run()
    j.by_key(j.ok(app).selectbox, _set("hgb", "method", root)).select("grid").run()
    j.by_key(app.selectbox, _set("hgb", "how.max_depth", root)).select("values").run()
    j.by_key(app.text_input, _set("hgb", "values.max_depth", root)).input("2, 3, 4").run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}").click().run()
    j.models_step(j.ok(app), root, 1)
    assert models_view.candidates_words(4) in [c.value for c in app.caption]  # the trivial baseline and 3 trials
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.checks_pass(app, root)
    # The plan, made by the experiment's own dry run: its people per part and its trials say the same.
    frames = [d.value for d in app.dataframe]
    people = next(f for f in frames if list(f.columns) == ["a", "b"])
    # Every fold of the split holds 2 of each group; the two without a window, one of each, are in two folds.
    assert sorted(people["a"]) == [1, 2, 2] and sorted(people["b"]) == [1, 2, 2], people
    assert advice[0].endswith(models_view.fold_sizes_words(people))
    tries = next(f for f in frames if "tries" in f.columns)["tries"].tolist()
    assert sorted(tries) == ["", "3 combinations per round (grid)"], tries
    hold_out = tmp_path / "hold_out"
    hold_out.mkdir()
    again = j.labelled_root(hold_out)
    app = j.design_classification(j.run(again, "Study design"), again)
    j.go(app, "Models")
    texts = j.texts(app)
    assert models_view.INNER_ADVICE not in texts and models_view.CANDIDATES_LATER not in texts


def _read_only(app) -> dict[str, str]:
    """Models ⑤'s table of the settings the page does not ask, as ``{setting: value as JSON}``; each row says what it
    does in a third column."""
    from riseup.viz.views import models_view

    table = next(d.value for d in app.dataframe if tuple(d.value.columns) == models_view.READ_ONLY_COLUMNS)
    assert table["what it does"].astype(bool).all()
    return dict(zip(table["setting"], table["value"]))


def test_under_hold_out_model_selection_says_what_is_chosen_and_asks_nothing_and_the_seeds_are_read_only(tmp_path):
    """Models ① under Hold-out: one sentence, no question, no seed asked; the experiment's seed
    and the search seed are listed read only in ⑤ beside the bootstrap's, the composer's own fields unchanged."""
    import copy

    from riseup.experiments import compose
    from riseup.viz.views import models_view

    fixed = copy.deepcopy(compose.FIXED_FIELDS)
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    texts = j.texts(j.models_step(app, root, 1))
    assert models_view.HOLD_OUT_SELECTION_WORDS in texts and "How the people are used" not in texts
    assert not j.has_key(app.radio, j.models_key("classification.inner", root))
    assert not j.has_key(app.number_input, j.models_key("seed", root))
    shown = _read_only(j.models_step(app, root, 5))
    assert shown[models_view.SEED_ROW] == "0" and shown[models_view.SEARCH_SEED_ROW] == "0"
    assert json.loads(shown["bootstrap"]) == {"n": 1000, "seed": 0}
    assert compose.FIXED_FIELDS == fixed
    assert _check_and_save(app, root, "plain")["seed"] == models_view.EXPERIMENT_SEED


def test_an_opened_experiments_seed_is_kept_on_saving_it_again_and_left_behind_by_a_changed_study(tmp_path):
    """A seed edited in the saved file (7) is the experiment's while that study is the one
    designed: shown read only and saved again; once the study is changed, the page's seed (0) is used again, so the
    opened seed never travels unseen into another study."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = _designed(root)
    experiment = _check_and_save(app, root, "seven")
    edited, task = specs.read_experiment(root, "seven")
    specs.write_specs(root, "seven", task, {**{k: v for k, v in edited.items() if k != "task"}, "seed": 7},
                      overwrite=True)
    assert specs.read_experiment(root, "seven")[0]["seed"] == 7 and experiment["seed"] == 0
    # Opened in a new session, on Study design, then Models.
    again = j.run(root, "Study design")
    j.by_key(again.selectbox, j.design_key("open_name", root)).select("seven").run()
    j.by_key(again.button, f"riseup.design.do.open.{root}").click().run()
    j.go(j.ok(again), "Models")
    assert _read_only(again)[models_view.SEED_ROW] == "7"
    assert j.by_key(again.text_input, j.models_key("name", root)).value == "seven"
    # The page composes the file as it is saved, its seed included: nothing to save, and no tick asked.
    assert models_view.saved_words("seven") in [s.value for s in j.launch_step(again, root).success], j.texts(again)
    assert not [c for c in again.checkbox if c.label == models_view.REPLACE_LABEL]
    assert specs.read_experiment(root, "seven")[0]["seed"] == 7
    # Another study (results per person, not per session): the page's own seed again.
    j.go(j.ok(again), "Study design")
    j.design_step(again, root, 4)
    j.by_key(again.radio, j.design_key("level", root)).set_value("participant").run()
    j.go(j.ok(again), "Models")
    assert _read_only(again)[models_view.SEED_ROW] == "0"
    j.by_key(again.text_input, j.models_key("name", root)).set_value("per_person").run()
    j.save(again, root)
    assert specs.read_experiment(root, "per_person")[0]["seed"] == models_view.EXPERIMENT_SEED


def test_the_floor_is_listed_by_default_and_the_selection_says_what_is_reported(tmp_path):
    from riseup.viz.views import model as model_view
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = _designed(root)
    texts = j.texts(app) + j.texts(j.models_step(app, root, 2))  # ③, then ②
    assert ("**Frequency of each group** (`dummy_prior`), a trivial baseline: reads neither the wearable data nor "
            "any other table") in texts
    assert models_view.reported_words(asked=True) in texts
    # One paragraph: the glossary's line on model selection is no longer said apart.
    assert model_view.GLOSSARY["model selection"] not in texts


def _set(model: str, name: str, root) -> str:
    return f"riseup.models.set.{model}.{name}.{root}"


# --- where the cut-off between the two groups comes from ----------------------------------------------------------


def _check_and_save(app, root, name: str) -> dict:
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input(name).run()
    j.checks_pass(app, root)
    j.save(app, root)
    experiment, _ = specs.read_experiment(root, name)
    return experiment


def test_where_the_cut_off_comes_from_is_asked_beside_the_selection_score_with_nothing_chosen(tmp_path):
    """A classification of two groups is asked where the cut-off comes from, nothing chosen, and until answered it is
    one more thing still to choose; a stated cut-off asks its number; the spec saved holds the policy and reports the
    scores at it; opened again, the answer and its number are where they were."""
    from riseup.experiments import compose
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = _designed(root, cutoff=None)
    question = j.by_key(app.radio, j.models_key("classification.cutoff", root))
    assert question.label == models_view.CUTOFF_QUESTION and question.value is None
    assert list(question.options) == [
        "None: report only the scores that need no cut-off", "A number you give",
        "The share of *b* among the recording sessions each model learned from", "Chosen on the model-selection set"]
    texts = j.texts(app)
    # The study's unit and both its groups named: results per recording session, *b* and *a*.
    assert models_view.cutoff_intro("b", negative="a", level="session") in texts
    assert "For each recording session, a model gives a score" in models_view.cutoff_intro("b", negative="a",
                                                                                           level="session")
    assert "Still to choose: where the cut-off between groups comes from." in texts
    question.set_value("fixed").run()
    assert "Still to choose: the cut-off's number." in j.texts(j.ok(app))
    assert j.by_key(app.number_input, j.models_key("classification.cutoff_value", root)).value is None
    j.choose_cutoff(app, root, "fixed", value=0.4)
    added = next(c.value for c in app.caption if c.value.startswith("With this cut-off, also reported:"))
    assert "sensitivity (recall)" in added and "specificity" in added and "F1" not in added
    experiment = _check_and_save(app, root, "cut")
    assert experiment["metrics"]["threshold_policy"] == {"policy": "fixed", "value": 0.4}
    task = specs.read_experiment(root, "cut")[1]
    assert experiment["metrics"]["report"] == compose.reported_metrics(
        task, experiment["rungs"], threshold_policy={"policy": "fixed", "value": 0.4})
    assert {"recall", "specificity", "balanced_accuracy"} <= set(experiment["metrics"]["report"])
    # Opened again from the saved specs, in a new session: the answer and its number restored.
    again = j.run(root, "Study design")
    j.by_key(again.selectbox, j.design_key("open_name", root)).select("cut").run()
    j.by_key(again.button, f"riseup.design.do.open.{root}").click().run()
    j.go(j.ok(again), "Models")
    j.models_step(again, root, 3)  # an opened experiment opens on ⑤, nothing being still to choose
    assert j.by_key(again.radio, j.models_key("classification.cutoff", root)).value == "fixed"
    assert j.by_key(again.number_input, j.models_key("classification.cutoff_value", root)).value == 0.4
    j.models_step(again, root, 5)
    j.checks_pass(again, root)


def test_none_is_a_deliberate_answer_and_reports_only_the_scores_that_need_no_cut_off(tmp_path):
    root = j.labelled_root(tmp_path)
    experiment = _check_and_save(_designed(root), root, "plain")
    assert experiment["metrics"] == {"report": ["auroc"], "threshold_policy": None}


def test_under_hold_out_a_cut_off_chosen_on_the_model_selection_set_says_the_model_does_not_learn_again(tmp_path):
    """Under Hold-out a tuned cut-off switches the refit off: said where it is chosen; what it makes
    largest is asked from the objectives the gate allows for this study (a number chosen for each group: Youden's J and
    balanced accuracy, said to choose the same cut-off, with why the others are missing, those never offered on any
    design among them); the saved spec writes no refit, which the loader
    resolves to false."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = _designed(root, cutoff=None)
    question = j.by_key(app.radio, j.models_key("classification.cutoff", root))
    tuned = question.options.index("Chosen on the model-selection set")
    assert "does not learn again from the model-selection set" in question.captions[tuned]
    question.set_value("tuned").run()
    assert "Still to choose: what the cut-off makes largest." in j.texts(j.ok(app))
    objectives = j.by_key(app.selectbox, j.models_key("classification.cutoff_objective", root))
    assert objectives.options == [models_view.objective_words(n, prevalence_dependent=False)
                                  for n in ("youden", "balanced_accuracy")]
    assert objectives.value is None
    shown = j.texts(app)
    assert "Accuracy and F1 are not offered: they depend on how common each group is" in shown
    assert "Sensitivity (recall), specificity and precision are never offered" in shown
    assert models_view.SAME_CUTOFF_WORDS in shown
    j.choose_cutoff(app, root, "tuned", objective="youden")
    experiment = _check_and_save(app, root, "tuned")
    assert experiment["metrics"]["threshold_policy"] == {"policy": "tuned", "objective": "youden"}
    assert "refit" not in experiment
    written, task = specs.read_experiment(root, "tuned")
    assert specs.check_specs(task, written).refit is False


def test_under_nested_cross_validation_on_the_next_fold_a_chosen_cut_off_is_shown_unavailable(tmp_path):
    """The loader refuses a tuned cut-off under ``nested_cv`` with ``inner: "holdout"``: the answer is
    marked unavailable with why, and chosen it is still to choose; over the remaining folds it is offered."""
    from riseup.models import schema as models_schema
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    j.by_key(app.radio, j.models_key("classification.inner", root)).set_value("holdout").run()
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    question = j.by_key(j.ok(app).radio, j.models_key("classification.cutoff", root))
    tuned = models_view.cutoff_answer_keys(dict.fromkeys(models_schema.THRESHOLD_POLICIES)).index("tuned")
    assert question.options[tuned] == "Chosen on the model-selection set (not available with this design)"
    assert question.captions[tuned].startswith("Not available while each round chooses on the next fold")
    assert question.captions[tuned].endswith("Choose cross-validation in ① to use it.")
    question.set_value("tuned").run()
    assert ("Still to choose: an answer to where the cut-off comes from that this design allows."
            in j.texts(j.ok(app)))
    assert not j.has_key(app.selectbox, j.models_key("classification.cutoff_objective", root))
    j.by_key(j.models_step(app, root, 1).radio, j.models_key("classification.inner", root)).set_value("cv").run()
    question = j.by_key(j.models_step(app, root, 3).radio, j.models_key("classification.cutoff", root))
    assert question.options[tuned] == "Chosen on the model-selection set"
    assert "cross-validation over the remaining folds" in question.captions[tuned]
    j.choose_cutoff(app, root, "tuned", objective="balanced_accuracy")
    experiment = _check_and_save(app, root, "nested_tuned")
    assert (experiment["inner"], experiment["metrics"]["threshold_policy"]) == (
        "cv", {"policy": "tuned", "objective": "balanced_accuracy"})


def test_under_nested_cross_validation_the_models_wait_for_model_selection_and_not_for_the_score(tmp_path):
    """A model is never refused for the answer ① still owes (the loader refuses ``nested_cv`` with no ``inner``):
    ② opens only once ① is answered, and ① says what it still needs, in the page's words. The model's check does not
    wait for ③'s score."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    a = lambda name: f"riseup.models.add.{name}.{root}"  # noqa: E731
    assert f"Still to choose: {models_view.WAIT_INNER}." in j.texts(app)
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 2)).disabled
    assert j.has_key(app.radio, j.models_key("classification.inner", root)) and not j.has_key(app.radio, a("kind"))
    j.by_key(app.radio, j.models_key("classification.inner", root)).set_value("holdout").run()
    j.choose_model(app, root, "table", "hgb")
    j.by_key(app.selectbox, a("sex.hgb")).select("geschlecht").run()
    j.ok(app)
    assert not app.error, [e.value for e in app.error]
    assert models_view.CHECK_WAITS_INNER not in j.texts(app)
    assert not j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled  # ③'s score still unchosen


def test_a_value_outside_its_domain_is_refused_in_the_gates_words_and_nothing_is_written(tmp_path):
    """The settings go through the experiment's own gate on every edit, its refusal shown in its
    words, and a refused model cannot be added."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    a = lambda name: f"riseup.models.add.{name}.{root}"  # noqa: E731
    j.choose_model(app, root, "table", "hgb")
    j.by_key(app.selectbox, a("sex.hgb")).select("geschlecht").run()
    j.by_key(app.selectbox, _set("hgb", "how.max_depth", root)).select("fixed").run()
    j.by_key(app.number_input, _set("hgb", "value.max_depth", root)).set_value(-3).run()
    j.ok(app)
    refusal = next(e.value for e in app.error if models_view.REFUSED_LEAD in e.value)
    assert "max_depth" in refusal
    assert j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    j.by_key(app.number_input, _set("hgb", "value.max_depth", root)).set_value(3).run()
    assert not any(models_view.REFUSED_LEAD in e.value for e in j.ok(app).error)
    assert not j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    assert not (root / "specs").exists()


def test_a_random_search_is_composed_through_the_form_and_its_yaml_view_reads_the_same(tmp_path):
    """Each hyperparameter is given one value until a search is asked for;
    then the method, nothing preselected, and the trials, a list and a range; the search's seed is the page's,
    never asked. The question's third answer, Write them in YAML, opens on the same search, and both reach the gate.
    The heading and the explanation under it say the search, and the score it is chosen by is ③'s."""
    from riseup.experiments import compose
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    a = lambda name: f"riseup.models.add.{name}.{root}"  # noqa: E731
    j.choose_model(app, root, "table", "hgb")
    j.by_key(app.selectbox, a("sex.hgb")).select("geschlecht").run()
    how = j.by_key(app.radio, _set("hgb", "search", root))
    assert how.label == models_view.SEARCH_QUESTION and how.value == "as_given"
    assert list(how.options) == list(models_view.SEARCH_CHOICES.values())
    texts = j.texts(app)
    assert models_view.settings_heading("single_split") in texts
    assert models_view.settings_explanation("single_split", None, asked=True) in texts
    assert not j.has_key(app.toggle, _set("hgb", "as_yaml", root))  # YAML is the question's third answer
    assert not j.has_key(app.selectbox, _set("hgb", "method", root))
    assert j.by_key(app.selectbox, _set("hgb", "how.max_depth", root)).options == ["its default", "one value"]
    how.set_value("search").run()
    method = j.by_key(j.ok(app).selectbox, _set("hgb", "method", root))
    assert method.value is None and list(method.options) == list(models_view.METHOD_WORDS.values())
    assert "the search method" in j.texts(app)
    method.select("random").run()
    assert "the number of combinations to try" in j.texts(app)
    j.by_key(app.number_input, _set("hgb", "trials", root)).set_value(4).run()
    assert not j.has_key(app.number_input, _set("hgb", "seed", root))  # the search's seed is never asked
    j.by_key(app.selectbox, _set("hgb", "how.max_depth", root)).select("values").run()
    j.by_key(app.text_input, _set("hgb", "values.max_depth", root)).input("2, 3").run()
    j.by_key(app.selectbox, _set("hgb", "how.learning_rate", root)).select("range").run()
    j.by_key(app.number_input, _set("hgb", "low.learning_rate", root)).set_value(0.01).run()
    j.by_key(app.number_input, _set("hgb", "high.learning_rate", root)).set_value(0.3).run()
    j.by_key(app.checkbox, _set("hgb", "log.learning_rate", root)).check().run()
    j.ok(app)
    assert not any("The checks refuse" in e.value for e in app.error), [e.value for e in app.error]
    j.by_key(app.radio, _set("hgb", "search", root)).set_value(models_view.WRITE_YAML).run()
    area = j.by_key(j.ok(app).text_area, _set("hgb", "yaml_text", root))
    assert area.label == models_view.YAML_LABEL and models_view.YAML_CAPTION in j.texts(app)
    # The form's rows and its search method are not drawn beside the YAML.
    assert not j.has_key(app.selectbox, _set("hgb", "method", root))
    assert not j.has_key(app.selectbox, _set("hgb", "how.max_depth", root))
    text = area.value
    search, params, refusal = compose.read_search("hgb", text)
    assert refusal is None and search["method"] == "random" and search["seed"] == models_view.SEARCH_SEED
    assert search["n_trials"] == 4
    assert {n for alternative in search["space"] for n in alternative} == {"max_depth", "learning_rate"}
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    line = next(m.value for m in j.ok(app).markdown if m.value.startswith("**Gradient boosting** (`hgb`):"))
    assert "a random search, 4 combinations over" in line and "max_depth" in line and "learning_rate" in line


def test_a_networks_settings_show_a_choices_own_settings_only_while_it_reads_them(tmp_path):
    """A setting read under one choice only (``read_when``) is shown while that choice reads it, so the
    form never sends one the gate would refuse; a network asks what its early stopping watches."""
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    j.choose_model(app, root, "array", "mlp")
    assert not j.has_key(app.selectbox, _set("mlp", "how.momentum", root))
    assert j.has_key(app.selectbox, _set("mlp", "how.beta1", root))
    j.by_key(app.selectbox, _set("mlp", "how.optimiser", root)).select("fixed").run()
    j.by_key(app.selectbox, _set("mlp", "value.optimiser", root)).select("sgd").run()
    assert j.has_key(j.ok(app).selectbox, _set("mlp", "how.momentum", root))
    assert not j.has_key(app.selectbox, _set("mlp", "how.beta1", root))
    assert list(j.by_key(app.radio, _set("mlp", "early_stopping_on", root)).options) == [
        "the selection metric, on the model-selection set (the default)",
        "the training loss, on the model-selection set"]


def test_a_governed_root_shows_the_command_and_no_launch_button(tmp_path, monkeypatch):
    """``guards.is_governed_root`` keys on a bucket root, which the app reaches through a filesystem this
    environment does not have; the rule the tab follows is that function's answer, so it is set here."""
    root = j.labelled_root(tmp_path)
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    app = _designed(root)
    j.choose_model(app, root, "none", "dummy_random")
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input("governed").run()
    j.ok(app)
    assert not j.has_key(app.button, f"riseup.models.do.save.{root}")
    assert "started from a terminal" in j.texts(app)
    commands = [c.value for c in app.code if "riseup.run.experiment" in c.value]
    assert commands and "governed.json" in commands[-1]
    assert not any(b.label == "Launch" for b in app.button)
    assert not (root / "specs").exists()


def test_a_permutation_control_is_added_from_its_own_pane(tmp_path):
    from riseup.viz.views import model as model_view
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    # Only a model that reads something is offered a control: a floor reads nothing to shuffle against.
    assert not j.has_key(j.models_step(app, root, 4).selectbox, j.models_key("control.of", root))
    j.choose_model(app, root, "table", "logreg")
    j.by_key(app.selectbox, f"riseup.models.add.sex.logreg.{root}").select("geschlecht").run()
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    j.models_step(app, root, 4)
    assert j.by_key(app.selectbox, j.models_key("control.of", root)).options == ["logreg"]
    j.by_key(app.selectbox, j.models_key("control.of", root)).select("logreg").run()
    j.by_key(app.number_input, j.models_key("control.draws", root)).set_value(3).run()
    j.by_key(app.button, f"riseup.models.do.control.add.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert ("**Logistic regression** (`logreg`), a permutation control named `logreg_permuted`: reads sex "
            "(`geschlecht`) (3 draws)") in texts
    # Said for this study (two groups, results per recording session), with the draws under their field.
    control = model_view.permutation_control_words("binary", level="session")
    assert texts.count(control) == 1 and "(an AUROC of 0.5)" in control  # once, where it first appears
    assert model_view.GLOSSARY["permutation control"] not in texts
    assert models_view.DRAWS_WORDS in texts


# --- the cards, and the check on every redraw -----------------------------------------------------------------------


def test_each_model_is_a_card_with_its_state_and_the_model_being_added_says_what_it_still_needs(tmp_path):
    """A model of the experiment says *Ready* and its kind under its line; the card adding a model says what is
    still to choose at its top, down to *Ready to add*; a model added, the form is back at its first question."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = j.models_step(_designed(root), root, 2)
    captions = lambda: [c.value for c in app.caption]  # noqa: E731
    assert models_view.card_state_words("none", ready=True) in captions()
    assert models_view.card_state_words("none", ready=True).endswith("**Ready**] · trivial baseline")
    assert f"**{models_view.ADD_CARD_TITLE}**" in [m.value for m in app.markdown]
    assert models_view.add_card_state_words([models_view.ADD_WAIT_KIND]) in captions()
    j.by_key(app.radio, j.models_key("add.kind", root)).set_value("table").run()
    assert models_view.add_card_state_words([models_view.ADD_WAIT_MODEL]) in [c.value for c in j.ok(app).caption]
    j.choose_model(app, root, "table", "logreg")
    assert models_view.add_card_state_words([models_view.INPUTS_MISSING]) in captions()
    j.by_key(app.selectbox, f"riseup.models.add.sex.logreg.{root}").select("geschlecht").run()
    assert models_view.ADD_CARD_READY in [c.value for c in j.ok(app).caption]
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    assert models_view.card_state_words("table", ready=True) in [c.value for c in j.ok(app).caption]
    assert j.by_key(app.radio, j.models_key("add.kind", root)).value is None  # back at its first question
    assert "2 models" in captions()


def test_a_model_the_checks_refuse_is_blamed_on_its_own_card_and_two_is_to_choose_again(tmp_path):
    """Once the experiment composes, the loaders' check runs on every redraw. A model whose own experiment is
    refused says so on its card, in plain words with the library's under them; the other cards stay ready; ② is to
    choose again, so ⑤ cannot be opened; the model removed, everything is ready again."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import models_view
    from riseup.viz.views import refusals

    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    five = lambda: j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 5))  # noqa: E731
    assert not five().disabled
    # A model as an opened file might hold it: a depth no tree can have. The form itself never adds one.
    rungs = app.session_state[f"riseup.models::rungs.classification.{root}"]
    rungs["deep"] = {"model": "hgb", "sources": ["demographics[sex=geschlecht]"], "params": {"max_depth": -3}}
    j.models_step(app, root, 2)
    assert five().disabled
    captions = [c.value for c in app.caption]
    assert models_view.card_state_words("table", ready=False) in captions
    assert models_view.card_state_words("none", ready=True) in captions  # the baseline's card is not blamed
    assert models_view.cards_problem_words(["deep"]) in [w.value for w in app.warning]
    (error,) = [e.value for e in app.error]
    assert error.startswith("**Where:**") and "**What happened:**" in error
    assert any("max_depth" in c.value for c in app.code)  # the library's own words, under Details
    assert [e.label for e in app.expander if e.label == refusals.DETAILS_LABEL]
    j.by_key(app.button, f"riseup.models.do.remove.deep.{root}").click().run()
    assert not j.ok(app).error and not app.warning and not five().disabled


def test_nights_the_study_cannot_give_are_said_on_the_card_of_the_model_reading_them(tmp_path):
    """A model already in the experiment (an opened file, or windows changed after it was added) whose night set
    asks the standard deviation and two nights of one-day windows: its card says so, and ② is to choose again."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    app.session_state[f"riseup.models::rungs.classification.{root}"]["forest"] = {
        "model": "random_forest", "sources": ["nights:forest_nights"]}
    app.session_state[f"riseup.models::night_sets.classification.{root}"]["forest_nights"] = {
        "columns": ["TST"], "statistics": ["mean", "sd"], "min_nights": 2}
    j.models_step(app, root, 2)
    (said,) = [w.value for w in app.warning if w.value.startswith("The nights of sleep this model reads")]
    assert "their standard deviation" in said and "at least 2 nights in a window" in said
    assert said.endswith("Remove it, and add it again with what the study allows.")
    assert models_view.card_state_words("table", ready=False) in [c.value for c in app.caption]
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 3)).disabled
    # ② with its card's problem; ③, answered, is on hold behind it (never Done while locked); so ⑤ waits.
    assert [":orange[:material/radio_button_unchecked: To choose]",
            ":orange[:material/radio_button_unchecked: On hold]",
            ":orange[:material/radio_button_unchecked: Not yet]"] == [
        c.value for c in app.caption if c.value.startswith(":orange[")][:3]


# --- clustering -----------------------------------------------------------------------------------------


def test_a_clustering_of_everyone_is_composed_checked_saved_and_opened_again(tmp_path):
    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    assert j.by_key(app.radio, d("cl.who")).value is None  # asked with nothing chosen
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    # Every state label file of the dataset is offered as a grouping; none is named by the page.
    groupings = j.by_key(app.multiselect, d("cl.groupings"))
    assert list(groupings.options) == ["z"] and groupings.value == []
    groupings.select("z").run()
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    # Clustering is offered Describe; the dataset's one split reserves nobody for pre-training, so it is taken.
    from riseup.viz.views import split_use

    j.design_step(app, root, 5)
    assert list(j.by_key(app.radio, d("used")).options) == list(split_use.DESIGN_WORDS.values())
    j.use_dataset(app, root, "describe")
    assert "Everyone in the split `mine_v1` is put in clusters" in j.texts(app)
    assert not j.has_key(app.radio, d("representative"))  # no label file is read: nothing asked of recruitment
    j.go(app, "Models")
    assert j.summary_lines(app) == [
        "**Analysis**: Clustering",
        "**Labels**: no label file (everyone with recordings); the clusters are compared with the label file `z`",
        "**Windows**: a window per day, at 1-minute resolution; gaps are not bridged",
        "**Results**: one result per recording session",
        "**Split**: Describe on `mine_v1`, which holds 12 people, all put in clusters at once"]
    from riseup.viz.views import models_view

    # ① under Describe: nothing is chosen, which the bar says of a step not needed; the tab opens on ②.
    assert ":gray[:material/do_not_disturb_on: Not needed]\nnothing is chosen" in j.texts(app)  # ① on the bar
    assert not j.has_key(app.radio, k("clustering.inner"))
    assert "how many clusters the trivial baseline draws among" in j.texts(app)
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    # Ward is offered under Describe (descriptive), the trivial baseline never as a model to add; each by its name.
    model = j.by_key(app.selectbox, f"riseup.models.add.cl.model.{root}")
    assert "Ward's hierarchical clustering (ward)" in model.options
    assert not any("dummy_cluster" in option for option in model.options)
    model.select("kmeans").run()
    j.by_key(app.selectbox, f"riseup.models.add.sex.kmeans.{root}").select("zustand").run()
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(3).run()
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    j.ok(app)
    j.models_step(app, root, 5)
    j.by_key(app.text_input, k("name")).input("everyone").run()
    j.checks_pass(app, root)
    j.save(app, root)
    j.ok(app)
    experiment, task = specs.read_experiment(root, "everyone")
    assert task["task"] == "trait_unsupervised" and task["labelling"] is None and task["split"] == "mine_v1"
    assert experiment["protocol"] == "descriptive" and experiment["groupings"] == ["z"]
    assert "selection" not in experiment
    assert experiment["rungs"] == {
        "dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}},
        "kmeans": {"model": "kmeans", "sources": ["demographics[sex=zustand]"], "pool": "mean",
                   "params": {"n_clusters": 3}}}
    # Opened again from the saved specs, in a new session: every choice where it was, the same two specs checked.
    again = j.run(root, "Study design")
    j.by_key(again.selectbox, d("open_name")).select("everyone").run()
    j.by_key(again.button, f"riseup.design.do.open.{root}").click().run()
    j.ok(again)
    assert any("`everyone` is open here and on the **Models** tab" in s.value for s in again.success)
    j.design_step(again, root, 1)
    assert j.by_key(again.radio, d("analysis.unlabelled")).value == "clustering"
    assert j.by_key(again.radio, d("analysis")).value is None
    j.design_step(again, root, 2)
    assert j.by_key(again.multiselect, d("cl.groupings")).value == ["z"]
    j.design_step(again, root, 5)
    assert j.by_key(again.radio, d("used")).value == "describe"
    j.go(again, "Models")  # opened: on ⑤, nothing being still to choose
    assert ":gray[:material/do_not_disturb_on: Not needed]\nnothing is chosen" in j.texts(again)
    assert j.by_key(j.models_step(again, root, 2).number_input, k("cl.floor_k")).value == 2
    j.models_step(again, root, 5)
    j.checks_pass(again, root)


def test_a_clustering_under_nested_cross_validation_is_told_what_each_answer_refuses_of_clusters(tmp_path):
    """Models ① for a clustering: no network is a clustering model, so neither
    answer speaks of one; under cross-validation over the remaining folds, a model choosing its own setting by a
    label-free score is not available (``models.experiment._check_clustering``)."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "nested_cross_validation", split="mine_v1")
    j.go(app, "Models")
    inner = j.by_key(app.radio, j.models_key("clustering.inner", root))
    assert inner.label == models_view.INNER_QUESTION and inner.value is None
    captions = list(inner.proto.captions)
    assert captions == models_view.inner_captions(clustering=True, tuned_cutoff_refused=False)
    assert not [c for c in captions if "deep-learning" in c.lower() or "cut-off" in c]
    assert captions[1].endswith("A model choosing its own hyperparameters by a score that reads no label is not "
                                "available with it: it needs the first answer, on the next fold.")
    # One fold's people, with no groups and none of the advice, which speaks of groups and deep-learning models.
    texts = j.texts(app)
    assert models_view.INNER_ADVICE not in texts
    assert "Here, one fold holds 4 people." in [m.value for m in app.markdown]
    assert models_view.CANDIDATES_LATER in [c.value for c in app.caption]


def test_under_describe_one_learner_is_added_once_per_number_of_clusters_typed(tmp_path):
    """Describe chooses nothing: the page says the number of clusters is
    the one typed and how several are compared, offers no search, and adds k-means once per number, the second under
    a free name carrying its number; both are saved, each with its own number."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    k = lambda name: j.models_key(name, root)  # noqa: E731
    add = lambda name: f"riseup.models.add.{name}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "describe")
    j.go(app, "Models")
    assert models_view.DESCRIBE_CLUSTERS_WORDS in j.texts(app)
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    j.by_key(app.selectbox, add("cl.model")).select("kmeans").run()
    j.by_key(app.selectbox, add("sex.kmeans")).select("zustand").run()
    # No search under Describe: each hyperparameter is typed, the heading names them alone with what they are, no
    # choice is drawn, and the YAML is a toggle beside the form.
    assert not j.has_key(app.radio, _set("kmeans", "search", root))
    assert not j.has_key(app.selectbox, _set("kmeans", "method", root))
    texts = j.texts(app)
    assert models_view.no_search_words("descriptive") in texts
    assert "**Its hyperparameters**" in texts and models_view.settings_heading("single_split") not in texts
    # Nobody is held out under Describe: a model learns from everyone.
    assert models_view.hyperparameter_words("descriptive") in texts and "the training set" not in texts
    assert models_view.SEARCH_METHODS_WORDS not in texts
    assert j.by_key(app.toggle, _set("kmeans", "as_yaml", root)).label == models_view.YAML_TOGGLE
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(2).run()
    assert j.by_key(app.text_input, add("cl.name.kmeans.kmeans")).value == "kmeans"
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    j.ok(app)
    # The same learner again, with three clusters: the name suggested is free and carries the number.
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(3).run()
    assert j.by_key(app.text_input, add("cl.name.kmeans.kmeans_k3")).value == "kmeans_k3"
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert not [e.value for e in app.error], [e.value for e in app.error]
    assert "**k-means** (`kmeans`): reads sex (`zustand`) (fixed n_clusters=2)" in texts
    assert "**k-means** (`kmeans`), named `kmeans_k3`: reads sex (`zustand`) (fixed n_clusters=3)" in texts
    j.models_step(app, root, 5)
    j.by_key(app.text_input, k("name")).input("two_numbers").run()
    j.checks_pass(app, root)
    j.save(app, root)
    j.ok(app)
    experiment, _ = specs.read_experiment(root, "two_numbers")
    assert experiment["protocol"] == "descriptive"
    assert {name: body["params"]["n_clusters"] for name, body in experiment["rungs"].items()} == {
        "dummy": 2, "kmeans": 2, "kmeans_k3": 3}
    assert not any("search" in body for body in experiment["rungs"].values())


def test_under_describe_no_permutation_control_is_offered_and_under_hold_out_one_is(tmp_path):
    """The page never offers what the loader refuses: a clustering compared with a label file,
    a model added, offers a permutation control under Hold-out, and under Describe says why it offers none
    (``models_view.controls_offered``, held to ``models.experiment._check_descriptive`` in
    ``tests/viz/test_models_view.py``)."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value("states").run()
    j.by_key(j.ok(app).selectbox, d("labelling")).select("z").run()
    j.pick_groups(app, root, "z", ["a", "b"], positive="b")
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "describe", recruitment="all")  # Describe takes the split itself
    j.go(app, "Models")
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    j.by_key(app.selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    j.by_key(app.selectbox, f"riseup.models.add.sex.kmeans.{root}").select("zustand").run()
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(2).run()
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert "**k-means** (`kmeans`): reads sex (`zustand`) (fixed n_clusters=2)" in texts
    # ④ is not needed under Describe, and the bar says why; it cannot be opened.
    assert ":gray[:material/do_not_disturb_on: Not needed]\nnobody held out" in texts
    assert j.by_key(app.button, f"riseup.models.do.step.4.{root}").help == models_view.CONTROLS_NEED_HELD_OUT
    from riseup.dashboard import steps as steps_ui

    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 4)).disabled
    assert not j.has_key(app.selectbox, k("control.of")) and models_view.DRAWS_WORDS not in texts
    j.go(app, "Study design")
    j.use_dataset(app, root, "hold_out", split="mine_v1")
    j.go(app, "Models")
    assert models_view.CONTROLS_NEED_HELD_OUT not in j.texts(app)
    # ③, now asked, comes before ④.
    j.by_key(j.models_step(app, root, 3).selectbox, k("clustering.metric")).select("ami").run()
    assert j.by_key(j.models_step(app, root, 4).selectbox, k("control.of")).options == ["kmeans"]


def _clustering_designed(root, who: str, design: str):
    """Study design: a clustering of everyone (``who`` ``"everyone"``) or of the people holding ``z``'s two
    categories (``"states"``), under ``design``; then Models."""
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value(who).run()
    if who == "states":
        j.by_key(j.ok(app).selectbox, d("labelling")).select("z").run()
        j.pick_groups(app, root, "z", ["a", "b"], positive="b")
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, design, split="mine_v1", **({"recruitment": "all"} if who == "states" else {}))
    return j.go(app, "Models")


def _add_kmeans(app, root, n_clusters: int = 2):
    j.models_step(app, root, 2)
    j.by_key(app.selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    j.by_key(app.selectbox, f"riseup.models.add.sex.kmeans.{root}").select("zustand").run()
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(n_clusters).run()
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    return j.ok(app)


def test_a_baseline_the_score_cannot_score_stays_and_says_it_won_t_compete(tmp_path):
    """A clustering reading no label is chosen by a score its models give, and the trivial baseline
    gives none. Whichever way each round chooses, the baseline stays in the experiment: under its tick, and under
    the score in ③, the page says it won't compete; nothing is blocked, and the experiment saved holds it."""
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = _clustering_designed(root, "everyone", "nested_cross_validation")
    j.by_key(app.radio, k("clustering.inner")).set_value("holdout").run()
    j.models_step(app, root, 2)
    assert j.by_key(app.checkbox, k("cl.floor")).value is True
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    _add_kmeans(app, root)
    note = models_view.card_wont_compete_words("silhouette", baseline=True)
    assert note not in j.texts(app)  # no score chosen yet
    j.by_key(j.models_step(app, root, 3).selectbox, k("clustering.metric")).select("silhouette").run()
    said = models_view.wont_compete_words("silhouette", ["dummy"], baseline="dummy")
    assert said in j.texts(j.ok(app)) and said.startswith("The trivial baseline won't compete: it gives no silhouette")
    assert not app.warning and not app.error
    for inner in ("cv", "holdout"):
        j.by_key(j.models_step(app, root, 1).radio, k("clustering.inner")).set_value(inner).run()
        j.models_step(app, root, 2)
        box = j.by_key(app.checkbox, k("cl.floor"))
        assert box.value is True and not box.disabled
        assert note in [c.value for c in app.caption] and not app.warning and not app.error
        assert models_view.card_wont_compete_words("silhouette") not in j.texts(app)  # k-means competes
    j.by_key(j.models_step(app, root, 1).radio, k("clustering.inner")).set_value("cv").run()
    experiment = _check_and_save(app, root, "baseline_kept")
    assert set(experiment["rungs"]) == {"dummy", "kmeans"} and experiment["selection"]["metric"] == "silhouette"
    assert experiment["inner"] == "cv"


def test_a_score_no_model_gives_is_refused_on_the_score_and_a_search_by_it_on_its_card(tmp_path):
    """Two refusals, each where the reader acts. A score none of the models compared gives is the loaders' refusal of
    the experiment, shown on ③ in plain words and never on a card (each model checked alone is refused the same way,
    which is no fault of its own). A model with one value for each hyperparameter that the score cannot score runs
    and says on its card that it won't compete. One whose hyperparameters are searched by that score is refused on
    its card. A score read from the labels scores every model: nothing is said."""
    from riseup.dashboard import steps as steps_ui
    from riseup.experiments import compose, gate
    from riseup.viz.views import models_view, refusals

    root = j.labelled_root(tmp_path)
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = _clustering_designed(root, "states", "nested_cross_validation")
    j.by_key(app.radio, k("clustering.inner")).set_value("cv").run()
    j.models_step(app, root, 2)
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    _add_kmeans(app, root)
    score = j.by_key(j.models_step(app, root, 3).selectbox, k("clustering.metric"))
    assert list(score.options) == [models_view.metric_option(m) for m in compose.clustering_selection_metrics(
        labelled=True)]  # no score is marked: what is refused is said once it is chosen
    # The log-likelihood: neither the baseline nor k-means gives it. Refused on ③, in plain words.
    score.select("log_likelihood").run()
    (box,) = j.ok(app).error
    assert "the score the best model is chosen by (Models ③)" in box.value and "mean log-likelihood" in box.value
    (details,) = [c.value for c in app.code]
    assert refusals.which(details) == "no_competing_scored"
    assert gate.NO_COMPETING_SCORED.split("{")[0] in details
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 4)).disabled  # ③ is still to choose
    j.models_step(app, root, 2)
    assert not app.error and models_view.CARD_TO_FIX not in j.texts(app)  # no card is blamed
    # The silhouette: k-means gives it; the baseline does not, runs, and won't compete.
    j.by_key(j.models_step(app, root, 3).selectbox, k("clustering.metric")).select("silhouette").run()
    assert not j.ok(app).error and not app.warning
    assert models_view.wont_compete_words("silhouette", ["dummy"], baseline="dummy") in j.texts(app)
    assert not j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 4)).disabled
    # A score read from the labels scores every model.
    j.by_key(app.selectbox, k("clustering.metric")).select("ami").run()
    assert "won't compete" not in j.texts(j.ok(app)) and not app.error
    # A Gaussian mixture gives the log-likelihood: the experiment passes, and k-means, with its one number of
    # clusters, says on its card that it won't compete.
    rungs = app.session_state[f"riseup.models::rungs.clustering.{root}"]
    rungs["mixture"] = compose.clustering_rung_body("gaussian_mixture", sources=rungs["kmeans"]["sources"],
                                                    values={"n_clusters": [2]})
    j.by_key(app.selectbox, k("clustering.metric")).select("log_likelihood").run()
    assert not j.ok(app).error
    assert models_view.wont_compete_words("log_likelihood", ["dummy", "kmeans"], baseline="dummy") in j.texts(app)
    j.models_step(app, root, 2)
    captions = [c.value for c in app.caption]
    assert captions.count(models_view.card_wont_compete_words("log_likelihood")) == 1  # k-means' card, not the mixture's
    assert models_view.card_wont_compete_words("log_likelihood", baseline=True) in captions and not app.error
    # k-means searching its number of clusters by the experiment's score, which it does not give: its card is refused.
    rungs = app.session_state[f"riseup.models::rungs.clustering.{root}"]
    rungs["kmeans"] = compose.clustering_rung_body("kmeans", sources=rungs["kmeans"]["sources"],
                                                   values={"n_clusters": [2, 3]})
    j.models_step(app, root, 2)
    (box,) = j.ok(app).error
    assert "the hyperparameters of the model 'kmeans'" in box.value
    assert refusals.which([c.value for c in app.code][0]) == "unreported_search_target"
    assert models_view.card_wont_compete_words("log_likelihood") not in [c.value for c in app.caption]
    assert models_view.cards_problem_words(["kmeans"]) in j.texts(app)


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> ar.ClusteringRoot:
    found = ar.clustering_root(tmp_path_factory.mktemp("reuse"))
    ar.write_sex_labels(found.root, name="sex_again")  # a grouping the recorded experiment never named
    return found


def test_a_recorded_clustering_opens_in_both_tabs_and_is_saved_with_another_grouping(made):
    root = made.root
    d = lambda name: j.design_key(name, root)  # noqa: E731
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = j.ok(j.run(root, "Models"))
    j.by_key(app.selectbox, f"riseup.models.runs.record.{root}").select(made.descriptive).run()
    j.by_key(app.button, f"riseup.models.runs.do.reuse.{root}").click().run()
    j.ok(app)
    assert any("is open, as it ran, on the **Study design** and **Models** tabs" in s.value for s in app.success), \
        j.texts(app)
    # The reader opens Study design: it holds the question as it ran.
    j.go(app, "Study design")
    j.design_step(app, root, 1)
    assert j.by_key(app.radio, d("analysis.unlabelled")).value == "clustering"
    j.design_step(app, root, 2)
    assert j.by_key(app.radio, d("cl.who")).value == "states"
    assert j.by_key(app.selectbox, d("labelling")).value == kr.LABELLING
    assert j.by_key(app.multiselect, d("cl.groupings")).value == ["sex"]
    j.design_step(app, root, 5)
    assert j.by_key(app.radio, d("used")).value == "describe"
    j.design_step(app, root, 2)
    j.by_key(app.multiselect, d("cl.groupings")).select("sex_again").run()
    j.ok(app)
    # Then Models: the experiment as it ran.
    j.go(app, "Models")
    from riseup.viz.views import models_view

    # ①, whose tooltip says why in full
    assert ":gray[:material/do_not_disturb_on: Not needed]\nnothing is chosen" in j.texts(app)
    assert j.by_key(app.button, f"riseup.models.do.step.1.{root}").help == \
        models_view.DESCRIBE_SELECTION_WORDS.rstrip(".")
    # Compared with a label file, with models to copy, and still no control: Describe holds nobody out (④).
    assert ":gray[:material/do_not_disturb_on: Not needed]\nnobody held out" in j.texts(app)
    assert not j.has_key(app.selectbox, k("control.of"))
    assert j.by_key(j.models_step(app, root, 2).number_input, k("cl.floor_k")).value == 2
    j.models_step(app, root, 5)
    assert j.by_key(app.text_input, k("name")).value == f"from_{made.descriptive}"
    j.by_key(app.text_input, k("name")).set_value("mood_again").run()
    j.save(app, root)
    j.ok(app)
    experiment, task = specs.read_experiment(root, "mood_again")
    assert task["labelling"] == kr.LABELLING and experiment["groupings"] == ["sex", "sex_again"]
    assert set(experiment["rungs"]) == {"dummy", "kmeans2", "ward"}
    recorded = json.loads((root / "analysis" / made.descriptive / "record.json").read_text(encoding="utf-8"))["spec"]["rungs"]
    assert experiment["rungs"]["ward"] == recorded["ward"] and experiment["rungs"]["kmeans2"] == recorded["kmeans2"]
    # Planned by the runner's own dry run, in words.
    assert j.plan_of(app, root) is not None
    j.ok(app)
    assert "one round fitted and read on everyone at once" in j.texts(app), j.texts(app)
