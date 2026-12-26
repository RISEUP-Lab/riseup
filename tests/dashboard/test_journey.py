"""The journey end to end, headless: Study design, then Models, then a launched experiment read on Results.

Through Streamlit's ``AppTest`` (:mod:`tests.dashboard._journey`):

- on a root whose labels describe periods of dates (:func:`tests.dashboard.model_root.build_span_root`: the demo
  generator's hourly store, eight weeks per person, under a participants file of one span per person and no
  recording session), a label file is made from a column (a made-up score in bands) and a split drawn and saved,
  both on Study design; then a **classification** (a floor, ``logreg`` and ``hgb`` on a feature set, and ``hgb`` under a
  **random** and a **Bayesian search** set in the settings form; its **cut-off** between the two groups the share
  of the group a high score points to among the people each model learned from) and a **clustering** (a floor and
  k-means, everyone's recordings) are composed on Models, checked, saved, planned, launched and finished, and the
  specs the page wrote run unchanged from the command line with the same ``analysis_id``;
- the classification's kept ``hgb`` is **explained**, its cut-off kept with it (testing a kept model on another
  dataset is the command line's, not the dashboard's);
- on an E4-shaped root (:func:`tests.dashboard._journey.e4_shaped_root`: two recording sessions per person, a score
  taken at each), since a value is placed on a recording session and the span root's labels describe none: a
  **regression** of the score's numbers (a floor and ``ridge``), and a **network** (an MLP on the steps channel trained with SGD, a step
  decay and the focal loss) on the score cut into two bands, scored per recording session, where people holding two
  labels are kept; **the count of them shown before the run equals the record's after it**;
- every cohort: results per recording session are offered on the E4-shaped root where labels describe sessions
  and not on the span root, which is told why instead of asked, and no table on either tab lists a record day by
  day.

Each launched experiment is then read on **Results**: the classification's leaderboards (the scores at its cut-off
among them, with where the cut-off came from), ROC and kept model, the clustering's clusters, the regression's
predicted against observed.
"""

from __future__ import annotations

import json
import os

import pytest

from riseup.dashboard import jobs
from riseup.run import _entry
from riseup.run import experiment as experiment_runner
from riseup.viz.views import results as results_view
from tests.dashboard import _journey as j
from tests.dashboard.model_root import FEATURE_SET, build_span_root
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

#: How long a launched experiment may take before the test gives up on it (seconds).
LAUNCH_WAIT = 600


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    path = tmp_path_factory.mktemp("home")
    os.environ[jobs.HOME_ENV] = str(path)
    return path


@pytest.fixture(autouse=True)
def _home(home, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(home))


#: The span root's people (:func:`build_span_root`): no table may list more rows than this.
N_PEOPLE = 120


@pytest.fixture(scope="module")
def span(tmp_path_factory, home):
    return build_span_root(tmp_path_factory.mktemp("journey"), n_persons=N_PEOPLE)


@pytest.fixture(scope="module")
def e4(tmp_path_factory, home):
    return j.e4_shaped_root(tmp_path_factory.mktemp("journey_e4"))


def _labels(root, name: str, *, column: str, kind: str, describes: str, bands: str | None = None):
    """Study design ▸ the labels ▸ a label file made from a column, top-down (the column, the kind of label, what
    each label describes, the name): checked by the runner's dry run, then written. Each root here allows one mode,
    said in a sentence."""
    k = lambda key: f"riseup.design.labels.{key}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.design_step(app, root, 2)  # the labels, where a label file is made
    j.by_key(app.selectbox, k("column")).select(column).run()
    if j.has_key(j.ok(app).radio, k("kind")):
        j.by_key(app.radio, k("kind")).set_value(kind).run()
    else:  # one kind only (labels of periods of dates place none on a recording session: a number is cut into ranges)
        from riseup.viz.views import model as model_view

        assert model_view.LABEL_KIND_WORDS[kind] in j.texts(app)
    if bands:
        j.by_key(app.text_input, k("bands")).input(bands).run()
    assert describes in j.texts(j.ok(app)) and not j.has_key(app.radio, k("mode"))
    j.by_key(app.text_input, k("name")).input(name).run()
    j.ok(app)
    assert j.by_key(app.button, f"riseup.design.labels.do.write.{root}").disabled  # not before it is checked
    j.by_key(app.button, f"riseup.design.labels.do.check.{root}").click().run()
    checked = j.texts(j.ok(app))
    j.by_key(app.button, f"riseup.design.labels.do.write.{root}").click().run()
    listed = j.run(root, "Study design")
    j.by_key(listed.radio, j.design_key("analysis", root)).set_value("classification").run()
    return checked, j.texts(j.design_step(j.ok(listed), root, 2))


@pytest.fixture(scope="module")
def labelled(span):
    return (span, *_labels(span, "punkte_bands", column="punkte", kind="ranges",
                          describes="Each label describes a period of dates", bands="niedrig=:10,hoch=20:"))


@pytest.fixture(scope="module")
def split(labelled):
    """Study design ⑤ ▸ a new split: three folds, balanced on the label file, checked, then saved."""
    root = labelled[0]
    k = lambda key: f"riseup.design.split.{key}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    # ⑤, where a split is made, opens once ② to ④ are answered (④ states its one level here).
    j.by_key(j.design_step(app, root, 2).selectbox, j.design_key("labelling", root)).select("punkte_bands").run()
    j.pick_groups(app, root, "punkte_bands", ["niedrig", "hoch"], positive="hoch")
    j.use_feature_set(app, root, FEATURE_SET)
    j.design_step(app, root, 5)
    j.by_key(app.text_input, k("name")).input("c3_v1").run()
    j.by_key(app.number_input, k("n_folds")).set_value(3).run()
    j.by_key(app.selectbox, k("labelling")).select("punkte_bands").run()
    j.by_key(app.button, f"riseup.design.split.do.check.{root}").click().run()
    checked = j.texts(j.ok(app))
    balance = [d.value for d in app.dataframe]
    j.by_key(app.button, f"riseup.design.split.do.freeze.{root}").click().run()
    j.ok(app)
    return root, checked, balance


def _launch(app, root, name: str):
    """Models ⑤: the checks made by themselves (the loaders' and the plan), saved, then launched; wait until the
    run's process is gone. The texts at each step."""
    listed = j.texts(j.models_step(app, root, 2))  # the models, each on its card
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input(name).run()
    composed = listed + "\n" + j.texts(j.checks_pass(app, root))
    assert not (root / "specs" / "experiments" / f"{name}.json").exists()  # checked and planned, nothing saved yet
    assert j.plan_of(app, root) is not None
    planned = j.texts(j.ok(app))
    tables = [d.value for d in app.dataframe]
    saved = j.texts(j.save(app, root))
    j.launch(app, root)
    record = jobs.latest_for(str(root), "experiment")
    jobs.wait(record, timeout=LAUNCH_WAIT)  # until the process is gone, not only its outcome written
    return {"record": record, "composed": composed, "saved": saved, "planned": planned, "tables": tables}


def _add_table_model(app, root, model: str, store: str) -> None:
    j.choose_model(app, root, "table", model)
    j.pick_features(app, root, model, store)
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    j.ok(app)


@pytest.fixture(scope="module")
def classification(split):
    """Study design: two groups, the two ranges, results per person, the feature set's windows, the split. Models:
    one round, chosen on AUROC, its cut-off the share of ``hoch`` among the people each model learned from, the floor
    with logreg and hgb on the feature set, and hgb twice more, under a random and a Bayesian search (two trials each
    over a depth listed and a learning rate drawn on a log scale)."""
    root = split[0]
    d = lambda key: j.design_key(key, root)  # noqa: E731
    lab = "punkte_bands"
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("classification").run()
    j.by_key(j.design_step(app, root, 2).selectbox, d("labelling")).select(lab).run()
    j.pick_groups(app, root, lab, ["niedrig", "hoch"], positive="hoch")
    j.use_feature_set(app, root, FEATURE_SET)
    levels = j.levels_asked(app, root)
    stated = j.texts(app)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "hold_out", split="c3_v1", recruitment="none")
    design_tables = [frame.value for frame in j.design_step(app, root, 5).dataframe]
    used = j.texts(app)
    j.go(app, "Models")
    j.models_step(app, root, 2)  # the models; the tab opens on ①
    kinds = {"captions": list(j.by_key(app.radio, j.models_key("add.kind", root)).proto.captions),
             "said": [c.value for c in app.caption]}
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "train_prevalence")
    for model in ("logreg", "hgb"):
        _add_table_model(app, root, model, FEATURE_SET)
    for method in ("random", "bayes"):
        _add_searched_hgb(app, root, method)
    return {"root": root, "levels": levels, "stated": stated, "design_tables": design_tables, "used": used,
            "kinds": kinds, **_launch(app, root, "punkte")}


def _set(model: str, name: str, root) -> str:
    return f"riseup.models.set.{model}.{name}.{root}"


def _add_searched_hgb(app, root, method: str) -> None:
    """hgb added again as ``hgb_<method>``, searching through the settings form."""
    a = lambda key: f"riseup.models.add.{key}.{root}"  # noqa: E731
    j.choose_model(app, root, "table", "hgb")
    j.pick_features(app, root, "hgb", FEATURE_SET)
    j.by_key(app.text_input, a("name.hgb")).input(f"hgb_{method}").run()
    j.by_key(app.radio, _set("hgb", "search", root)).set_value("search").run()
    j.by_key(j.ok(app).selectbox, _set("hgb", "method", root)).select(method).run()
    j.by_key(app.number_input, _set("hgb", "trials", root)).set_value(2).run()
    j.by_key(app.selectbox, _set("hgb", "how.max_depth", root)).select("values").run()
    j.by_key(app.text_input, _set("hgb", "values.max_depth", root)).input("2, 3").run()
    j.by_key(app.selectbox, _set("hgb", "how.learning_rate", root)).select("range").run()
    j.by_key(app.number_input, _set("hgb", "low.learning_rate", root)).set_value(0.05).run()
    j.by_key(app.number_input, _set("hgb", "high.learning_rate", root)).set_value(0.3).run()
    j.by_key(app.checkbox, _set("hgb", "log.learning_rate", root)).check().run()
    assert not any("The checks refuse" in e.value for e in j.ok(app).error), [e.value for e in app.error]
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    j.ok(app)


@pytest.fixture(scope="module")
def clustering(classification):
    """Study design: a clustering of everyone, results per person. Models: everyone at once, a floor among two
    clusters and k-means (two clusters) on the feature set."""
    root = classification["root"]
    d = lambda key: j.design_key(key, root)  # noqa: E731
    k = lambda key: j.models_key(key, root)  # noqa: E731
    a = lambda key: f"riseup.models.add.{key}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.by_key(j.design_step(app, root, 2).radio, d("cl.who")).set_value("everyone").run()
    j.use_feature_set(app, root, FEATURE_SET)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "describe")
    j.go(app, "Models")
    j.by_key(app.number_input, k("cl.floor_k")).set_value(2).run()
    j.by_key(app.selectbox, a("cl.model")).select("kmeans").run()
    j.pick_features(app, root, "kmeans", FEATURE_SET)
    j.by_key(app.number_input, _set("kmeans", "value.n_clusters", root)).set_value(2).run()
    j.by_key(app.button, f"riseup.models.add.do.cl.go.{root}").click().run()
    j.ok(app)
    return {"root": root, **_launch(app, root, "everyone")}


@pytest.fixture(scope="module")
def regression(e4):
    """On the E4-shaped root: a value label file from the score taken at each recording session; Study design: a
    regression of it, results per recording session, the feature set's windows, the root's split. Models: one
    round, chosen on MAE, the floor and ridge on the feature set."""
    root = e4
    _labels(root, "punkte_values", column="punkte", kind="values",
            describes="Each label describes one recording session.")
    d = lambda key: j.design_key(key, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("regression").run()
    j.by_key(j.design_step(app, root, 2).selectbox, d("labelling")).select("punkte_values").run()
    j.use_feature_set(app, root, kr.STORE)
    levels = j.levels_asked(app, root)
    stated = j.texts(app)
    j.set_level(app, root, "session")
    j.use_dataset(app, root, "hold_out", split=kr.SPLIT, recruitment="none")
    recruited = list(j.by_key(app.radio, d("representative")).options)
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("regression.metric", root)).select("mae").run()
    _add_table_model(app, root, "ridge", kr.STORE)
    return {"root": root, "levels": levels, "stated": stated, "recruited": recruited,
            **_launch(app, root, "punkte_values")}


@pytest.fixture(scope="module")
def network(regression):
    """On the E4-shaped root: the per-visit score cut into two bands (some people hold both), results per recording
    session, so the people holding two labels are kept and counted before the run; Models: the floor and an MLP on
    the steps channel, trained with SGD, a step decay and the focal loss, two epochs."""
    root = regression["root"]
    _labels(root, "bands", column="punkte", kind="ranges", describes="Each label describes one recording session.",
            bands="lo=:15,hi=15:")
    d = lambda key: j.design_key(key, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("classification").run()
    j.by_key(j.design_step(app, root, 2).selectbox, d("labelling")).select("bands").run()
    j.pick_groups(app, root, "bands", ["lo", "hi"], positive="hi")
    j.use_feature_set(app, root, kr.STORE)
    j.by_key(j.design_step(app, root, 4).radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "hold_out", split=kr.SPLIT, recruitment="none")
    shown = next(m.value for m in j.design_step(j.ok(app), root, j.DESIGN_END).markdown
                 if "people this study scores hold more than one label" in m.value)
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    a = lambda key: f"riseup.models.add.{key}.{root}"  # noqa: E731
    j.choose_model(app, root, "array", "mlp")
    j.by_key(app.multiselect, a("channels.mlp")).select("steps").run()
    j.by_key(app.number_input, _set("mlp", "value.max_epochs", root)).set_value(2).run()
    for choice, value in (("optimiser", "sgd"), ("scheduler", "step"), ("loss", "focal")):
        j.by_key(app.selectbox, _set("mlp", f"how.{choice}", root)).select("fixed").run()
        j.by_key(app.selectbox, _set("mlp", f"value.{choice}", root)).select(value).run()
    assert j.has_key(app.selectbox, _set("mlp", "how.momentum", root))  # SGD's own setting, shown under SGD
    assert not any("The checks refuse" in e.value for e in j.ok(app).error), [e.value for e in app.error]
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    return {"root": root, "shown": shown, **_launch(j.ok(app), root, "bands_mlp")}


# --- Study design --------------------------------------------------------------------------------------


def test_a_label_file_is_made_from_a_column_in_bands(labelled):
    _, checked, listed = labelled
    assert "**What it would write:**" in checked and "have a value in no range" in checked
    assert "`punkte_bands`" in listed and "cut into ranges: niedrig = punkte < 10; hoch = punkte ≥ 20" in listed


def test_a_split_is_drawn_balanced_and_saved(split):
    root, checked, balance = split
    assert "**What it would save:**" in checked and "People per fold" in checked and "People per set" in checked
    assert any("niedrig" in str(frame.index.tolist()) for frame in balance)
    assert (root / "splits" / "c3_v1.frozen.json").exists()


def test_every_cohort_is_asked_only_what_it_can_answer(classification, regression):
    """A level offered alone is stated, with why, never asked: results per person on the span root, whose label file
    covers periods of dates; results per recording session for a number, which describes one (E4-shaped)."""
    from riseup.viz.views import study_design as view

    assert classification["levels"] == [] and regression["levels"] == []
    assert view.single_level_words("participant", label_mode="span") in classification["stated"]
    assert view.single_level_words("session", label_mode="session") in regression["stated"]


def test_the_split_is_said_with_its_three_sets_and_the_groups_spread_over_them(classification):
    """⑤ on the span root: the split drawn on the page, in a sentence with its exact counts, and how ②'s two groups
    spread over its training, model-selection and evaluation sets."""
    from riseup.viz.views import split_use

    assert "`c3_v1` splits " in classification["used"] and " into the model-selection set, " in classification[
        "used"]
    # which folds became which set, and what the split drawn on the page is balanced on
    assert (" into the evaluation set (fold 0 the evaluation set, fold 1 the model-selection set, the rest the "
            "training set). Balanced on `punkte_bands`.") in classification["used"]
    assert split_use.SPREAD_HEADING in classification["used"]
    spread = next(t for t in classification["design_tables"] if list(t.columns) == [
        "Training set", "Model-selection set", "Evaluation set"])
    assert sorted(spread.index) == ["hoch", "niedrig"]


def test_a_regressions_people_are_asked_how_they_were_recruited_across_a_range_not_per_group(regression):
    """⑥ for a regression, which has no groups."""
    from riseup.viz.views import split_use

    assert regression["recruited"][0] == split_use.recruitment_answers("regression")["none"] == (
        "Across a chosen range of the number (for example, equal numbers of mild and severe cases)")
    # the others read the same for every analysis (``kept_v1`` has a column of its own: a marked part is offered)
    assert regression["recruited"][1:] == [split_use.RECRUITMENT_WORDS[k] for k in ("all", "column")]


def test_no_table_lists_a_record_day_by_day(classification):
    """A person with a long record is never listed day by day. The span root's people have eight weeks each: no
    table on Study design or Models holds more rows than there are people."""
    for frame in classification["design_tables"] + classification["tables"]:
        assert len(frame) <= N_PEOPLE


# --- Models, and the launched experiments ----------------------------------------------------------------


def test_the_classification_is_composed_with_its_floor_and_two_models(classification):
    for line in ("**Frequency of each group** (`dummy_prior`), a trivial baseline: reads neither the wearable data "
                 "nor any other table",
                 "**Logistic regression** (`logreg`): reads", "**Gradient boosting** (`hgb`): reads",
                 "**Gradient boosting** (`hgb`), named `hgb_random`: reads",
                 "**Gradient boosting** (`hgb`), named `hgb_bayes`: reads"):
        assert line in classification["composed"]
    assert "Saved as `specs/experiments/punkte.json`" in classification["saved"]
    assert "**The plan**: one round on the training, model-selection and evaluation sets" in classification["planned"]


@pytest.mark.parametrize("which", ["classification", "clustering", "regression"])
def test_each_launched_experiment_finishes_and_is_recorded(which, request):
    launched = request.getfixturevalue(which)
    root, record = launched["root"], launched["record"]
    outcome = jobs.outcome(record)
    assert outcome["exit_code"] == 0, jobs.tail(record)
    assert (root / "analysis" / outcome["analysis_id"] / "record.json").exists()
    app = j.run(root, "Models")
    assert f"finished: its results are on the **Results** tab (`{outcome['analysis_id']}`)" in j.texts(app)
    table = app.dataframe[0].value
    assert outcome["analysis_id"] in set(table["id"])
    # Named by the name it was saved under, never by its id (the id is the last column, the Results tab's key).
    record_json = json.loads((root / "analysis" / outcome["analysis_id"] / "record.json").read_text(encoding="utf-8"))
    assert results_view.recorded_name(record_json) in set(table["experiment"])
    assert not set(table["experiment"]) & set(table["id"])


def test_the_runs_list_says_each_step_the_page_started(clustering):
    app = j.run(clustering["root"], "Models")
    labels = [e.label for e in app.expander]
    for step in ("label file · done", "split · done", "experiment · done"):
        assert any(step in label for label in labels), labels


def test_the_specs_run_unchanged_from_the_command_line_with_the_same_analysis_id(classification, tmp_path,
                                                                                 monkeypatch):
    root, record = classification["root"], classification["record"]
    spec = root / "specs" / "experiments" / "punkte.json"
    assert json.loads(spec.read_text(encoding="utf-8"))["task"] == "../tasks/punkte.json"
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert experiment_runner.main(["--data-root", str(root), "--experiment", str(spec), "--rescore"]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["analysis_id"] == jobs.outcome(record)["analysis_id"]


def _results(launched):
    """Results with the launched experiment's question open (the question whose experiment it recorded)."""
    root, analysis_id = launched["root"], jobs.outcome(launched["record"])["analysis_id"]
    name = results_view.recorded_name(json.loads((root / "analysis" / analysis_id / "record.json")
                                                 .read_text(encoding="utf-8")))
    app = j.run(root, "Results")
    question = j.by_key(app.selectbox, f"riseup.results.node.{root}")
    for i in range(len(question.options)):
        question.select_index(i).run()
        key = f"riseup.results.experiment.{root}"
        if not j.has_key(j.ok(app).selectbox, key):
            continue
        experiment = j.by_key(app.selectbox, key)
        mine = [n for n, label in enumerate(experiment.options) if label.startswith(f"{name}:")]
        if mine:
            experiment.select_index(mine[0]).run()
            return j.ok(app), analysis_id
    raise AssertionError(f"{analysis_id} is on no question of the Results tab")


def test_the_classification_is_read_on_results_with_its_leaderboards_roc_and_kept_model(classification):
    app, analysis_id = _results(classification)
    root = classification["root"]
    assert [s.value for s in app.subheader][:3] == ["Every model tried on this question", "What this experiment found",
                                                    "Each model in detail"]
    texts = j.texts(app)
    assert "**The choice**" in texts and "**Results on area under the ROC curve (AUROC)**" in texts and "**ROC curve**" in texts
    assert "**The kept model**" in texts
    task_view = app.dataframe[0].value
    results = next(d.value for d in app.dataframe if "interval from" in d.value.columns)
    # Each model named as in its experiment: hgb, hgb_random and hgb_bayes are one kind of model on the same data,
    # so one row, named by the rung its best came from, the other two said beside it.
    from riseup.viz.views import results as results_view

    assert {"dummy_prior", "logreg"} <= set(task_view["model"])
    hgb = task_view.loc[task_view["model"].isin({"hgb", "hgb_random", "hgb_bayes"})]
    assert len(hgb) == 1
    also = {name.split(" (")[0] for name in hgb[results_view.ALSO_TRIED_COLUMN].iloc[0].split(", ")}
    assert also == {"hgb", "hgb_random", "hgb_bayes"} - {hgb["model"].iloc[0]}
    assert set(results["model"]) == {"dummy_prior", "logreg", "hgb", "hgb_random", "hgb_bayes"}
    assert set(results["is"]) == {"trivial baseline", "model"}
    # Its cut-off was asked on Models: the scores at it are read, named in words, with where
    # the cut-off came from and the one each model was scored at.
    for heading in ("**Results on sensitivity (recall)**", "**Results on specificity**",
                    "**Results on balanced accuracy**"):
        assert heading in texts, heading
    assert "the share of *hoch* among the people each model learned from" in texts
    assert "for every metric the experiment reports. The model-selection set is where" in texts
    assert "task_select" not in texts and "task_evaluate" not in texts  # every set in words, never its code name
    cutoffs = next(d.value for d in app.dataframe if "cut-off" in d.value.columns)
    assert set(cutoffs["model"]) == set(results["model"]) and cutoffs["cut-off"].between(0, 1).all()
    for rung in ("logreg", "hgb"):
        j.by_key(app.selectbox, f"riseup.results.rung.{analysis_id}.{root}").select(rung).run()
        assert f"Fitted as **{rung}**" in j.texts(j.ok(app))


def test_the_clustering_is_read_on_results_as_its_clusters(clustering):
    app, _ = _results(clustering)
    texts = j.texts(app)
    assert "The clusters" in [s.value for s in app.subheader]
    assert "**How many people each model put in each cluster**" in texts
    assert "**How well separated the clusters are**" in texts


def test_the_regression_is_read_on_results_as_predicted_against_observed(regression):
    app, _ = _results(regression)
    texts = j.texts(app)
    assert "**Results on mean absolute error**" in texts and "**Predicted against observed**" in texts


# --- searches, a network, a kept model explained, and the count before and after ---------------------------


def test_the_trainings_models_counts_before_launch_bound_the_folders_results_finds_after(classification):
    """Models ⑤ says the plan's count, every try of a search included, as "up to" it where a search may try a setting
    twice (a random and a Bayesian one here), and Results the folders it finds: never more."""
    import re

    before = re.search(r"\*\*The trained models\*\*: up to ([\d,]+) trainings, each in a folder",
                       classification["planned"])
    app, _ = _results(classification)
    after = re.search(r"\*\*The trained models\*\*: ([\d,]+) trainings, one folder each", j.texts(app))
    assert before and after, (before, after)
    assert 0 < int(after.group(1).replace(",", "")) <= int(before.group(1).replace(",", ""))
    assert "**What launching will write**" in classification["planned"]
    assert "rounds are already fitted" not in classification["planned"]


def test_a_random_and_a_bayesian_search_on_a_table_model_ran_from_the_page(classification):
    spec = classification["root"] / "specs" / "experiments" / "punkte.json"
    rungs = json.loads(spec.read_text(encoding="utf-8"))["rungs"]
    assert rungs["hgb_random"]["search"]["method"] == "random" and rungs["hgb_bayes"]["search"]["method"] == "bayes"
    for rung in ("hgb_random", "hgb_bayes"):
        assert rungs[rung]["search"]["n_trials"] == 2
    assert "2 combinations per round (random)" in str(classification["tables"])
    assert "2 combinations per round (bayes)" in str(classification["tables"])


def test_a_network_is_trained_from_the_page_under_another_optimiser_scheduler_and_loss(network):
    outcome = jobs.outcome(network["record"])
    assert outcome["exit_code"] == 0, jobs.tail(network["record"])
    rung = json.loads((network["root"] / "specs" / "experiments" / "bands_mlp.json").read_text(encoding="utf-8"))["rungs"]["mlp"]
    assert {k: rung["params"][k] for k in ("optimiser", "scheduler", "loss", "max_epochs")} == {
        "optimiser": "sgd", "scheduler": "step", "loss": "focal", "max_epochs": 2}


def test_the_count_of_people_with_two_labels_before_the_run_is_the_records_after_it(network):
    """Counted on the task's units by the library's one definition before the run, so it is the record's."""
    record = json.loads((network["root"] / "analysis" / jobs.outcome(network["record"])["analysis_id"]
                         / "record.json").read_text(encoding="utf-8"))
    several = record["several_states"]
    assert several and several["n_in_several_states"] > 0
    assert network["shown"].startswith(f"{several['n_in_several_states']:,} of the {several['n_people']:,} people")


def test_on_an_hourly_store_the_kinds_of_model_say_the_studys_own_resolution_and_what_is_planned(classification):
    """Models ② by kind on the span root, whose store is hourly: deep learning
    is said at the study's resolution, read from its windows, never the demo's minute; the kinds planned are said."""
    from riseup.viz.views import models_view

    captions = classification["kinds"]["captions"]
    assert captions[0] == "" and captions[1] == models_view.kind_captions(["table"], epoch_length_s=3600)[0]
    assert captions[2].endswith("at the study's 1-hour resolution.")
    assert models_view.PLANNED_KINDS_WORDS in classification["kinds"]["said"]


def test_a_kept_model_of_a_study_with_a_cut_off_keeps_it_and_is_explained(classification):
    """The kept hgb decides at its own round's cut-off (``kept.json``'s decision rule) and is explained as any kept
    model is: on its selection score, which needs no cut-off."""
    from riseup.models import kept
    from riseup.run import explain as runner

    root, analysis_id = classification["root"], jobs.outcome(classification["record"])["analysis_id"]
    rule = kept.resolve(f"{analysis_id}/hgb", target_root=root).record["decision_rule"]
    assert rule["threshold"]["policy"] == "train_prevalence" and 0 <= rule["threshold"]["value"] <= 1
    assert runner.main(["--data-root", str(root), "--kept", f"{analysis_id}/hgb", "--methods", "permutation",
                        "--n-repeats", "10", "--n-draws", "20", "--no-figures"]) == 0
