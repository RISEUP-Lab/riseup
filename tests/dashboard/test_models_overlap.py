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

On a small longitudinal demo root whose three experiments the page itself saved (:func:`walk_root`, built once a
session; each test works on its own copy): mean and sd against all features through the form, saved, opened again
and unchanged; the add form refusing a clashing number of nights; each saved experiment restored on its cards and
composed byte for byte as saved; and the one already recorded, launched again: *already recorded*.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest
import streamlit as st

from riseup.dashboard import jobs
from riseup.dashboard import steps as steps_ui
from riseup.viz.views import models_view
from riseup.viz.views import steps as steps_view
from tests.dashboard import _journey as j
from tests.dashboard.test_models_tab import _designed

pytest.importorskip("sklearn")

ONE_DAY = "E60_L1_S1_enmo"
#: The walk root's feature set: hourly steps, seven-day windows every seven days (``tests.demo._effects.WINDOWING``).
WEEK = "E3600_L7_S7_steps"
#: Every family a seven-day feature set offers; every model of the walk root's saved experiments reads all three.
FAMILIES = ("cosinor", "descriptive", "nonparametric")
#: The walk root's people and days: few enough to build in seconds, enough for the hold-out split's three sets to
#: each hold both groups (the generator takes a multiple of four people), and the fewest days it makes (two of its
#: four-week sessions).
WALK_PEOPLE, WALK_DAYS = 12, 56
#: The saved permutation control's draws: one, the fewest the page takes. Its reading is never asked for here.
WALK_DRAWS = 1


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



# --- the walk root: a small demo root with experiments the page saved -----------------------------------------------


def _classification_designed(root) -> object:
    """Study design for a classification of ``group`` (case against control, results per person) on the feature
    set :data:`WEEK`, the hold-out split; then Models, chosen on AUROC with no cut-off, on ②."""
    from tests.demo import _effects

    app = j.design_up_to(j.run(root, "Study design"), root, 3, labelling="group", categories=("case", "control"),
                         positive="case")
    j.use_feature_set(app, root, WEEK)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "hold_out", split=_effects.HOLDOUT, recruitment="none")
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    return j.choose_cutoff(app, root, "none")


def _save_classifications(root) -> None:
    """``group_hold`` (``logreg`` and ``hgb`` on every family of :data:`WEEK`, and a permutation control of
    ``logreg``), then ``group_search``: the same with ``hgb`` again under a random search, each saved by the page."""
    app = _classification_designed(root)
    for model in ("logreg", "hgb"):
        _add(app, root, model, families=FAMILIES)
    j.by_key(j.models_step(app, root, 4).selectbox, j.models_key("control.of", root)).select("logreg").run()
    j.by_key(j.ok(app).number_input, j.models_key("control.draws", root)).set_value(WALK_DRAWS).run()
    j.by_key(j.ok(app).button, f"riseup.models.do.control.add.{root}").click().run()
    j.save(j.ok(app), root, "group_hold")
    _add(app, root, "hgb", name="hgb_search", families=FAMILIES, click=False)
    s = lambda key: f"riseup.models.set.hgb.{key}.{root}"  # noqa: E731
    j.by_key(app.radio, s("search")).set_value("search").run()
    j.by_key(j.ok(app).selectbox, s("method")).select("random").run()
    j.by_key(app.number_input, s("trials")).set_value(2).run()
    j.by_key(app.selectbox, s("how.max_depth")).select("values").run()
    j.by_key(app.text_input, s("values.max_depth")).input("2, 3").run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}").click().run()
    j.save(j.ok(app), root, "group_search")


def _save_clustering(root) -> None:
    """``clusters_hold``: a clustering of everyone, results per person, on the hold-out split; a floor among two
    clusters and k-means (two clusters) on every family of :data:`WEEK`, chosen by the silhouette, saved by the
    page."""
    from tests.demo import _effects

    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 3)
    j.use_feature_set(app, root, WEEK)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "hold_out", split=_effects.HOLDOUT)
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 2).number_input, j.models_key("cl.floor_k", root)).set_value(2).run()
    j.by_key(j.ok(app).selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    j.pick_features(app, root, "kmeans", WEEK, FAMILIES)
    j.by_key(app.number_input, f"riseup.models.set.kmeans.value.n_clusters.{root}").set_value(2).run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.cl.go.{root}").click().run()
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("clustering.metric", root)).select("silhouette").run()
    j.save(j.ok(app), root, "clusters_hold")


@pytest.fixture(scope="session")
def walk_root(tmp_path_factory) -> pathlib.Path:
    """A longitudinal demo root (seed 0, :data:`WALK_PEOPLE` people, :data:`WALK_DAYS` days) with what a user makes
    before a study and three experiments saved by the page, one of them recorded. Built once a session; each test
    works on a copy (:func:`walk`).

    Made as a user makes it: the demo writer; the feature sets, the ``group`` label file and the hold-out split, each
    by its runner (``tests.demo._effects.prepare``); ``group_hold``, ``group_search`` and ``clusters_hold`` composed
    and saved through the app, so each file is what the page writes; and ``group_hold`` run once by
    ``riseup.run.experiment``. The app's job records go to a folder of the session's own, never the user's home.
    """
    from riseup.demo import longitudinal, write
    from tests.demo import _effects

    root = tmp_path_factory.mktemp("walk") / "walk"
    demo = longitudinal.build(0, n_participants=WALK_PEOPLE, n_days=WALK_DAYS, progress=False)
    write.write_root(root, demo, command="pytest")
    _effects.prepare(root, states=("group",), score=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(jobs.HOME_ENV, str(tmp_path_factory.mktemp("walk-home")))
        st.cache_data.clear()
        _save_classifications(root)
        _save_clustering(root)
    st.cache_data.clear()
    result = _effects.runner("experiment", "--data-root", str(root), "--experiment",
                             str(root / "specs" / "experiments" / "group_hold.json"))
    assert result.returncode == 0, (result.stdout[-2000:], result.stderr[-3000:])
    return root


@pytest.fixture
def walk(walk_root, tmp_path):
    """A copy of :func:`walk_root`, for one test to change."""
    root = tmp_path / "walk"
    shutil.copytree(walk_root, root)
    return root


def _open(root, name: str):
    """A new session with the saved experiment ``name`` opened from Study design, on Models ②."""
    app = j.run(root, "Study design")
    j.by_key(app.selectbox, j.design_key("open_name", root)).select(name).run()
    j.by_key(app.button, f"riseup.design.do.open.{root}").click().run()
    assert any(f"`{name}` is open here and on the **Models** tab" in s.value for s in j.ok(app).success), j.texts(app)
    j.go(app, "Models")
    return j.models_step(j.ok(app), root, 2)


def _add(app, root, model: str, *, families=(), nights=None, min_nights=None, name=None, click=True):
    a = lambda key: j.models_key(f"add.{key}", root)  # noqa: E731
    j.choose_model(app, root, "table", model)
    if name:
        j.by_key(app.text_input, a(f"name.{model}")).input(name).run()
    if families:
        j.pick_features(app, root, model, WEEK, families)
    if nights:
        j.by_key(app.multiselect, a(f"nights.{model}")).set_value(nights[0]).run()
        j.by_key(app.multiselect, a(f"night_stats.{model}")).set_value(nights[1]).run()
        j.by_key(app.number_input, a(f"min_nights.{model}")).set_value(min_nights).run()
    button = j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}")
    if click:
        assert not button.disabled, j.texts(app)
        button.click().run()
        j.ok(app)
    return app


def _composes_as_saved(app, root, name: str) -> bool:
    """Whether ⑤ says the experiment on the page is the saved file ``name``, unchanged (it compares what it composes
    with the file, and asks to replace the file where they differ)."""
    j.checks_pass(app, root)
    return (models_view.saved_words(name) in [s.value for s in app.success]
            and not [c for c in app.checkbox if c.label == models_view.REPLACE_LABEL])


def _saved(root, name: str) -> dict:
    return json.loads((root / "specs" / "experiments" / f"{name}.json").read_text(encoding="utf-8"))


def test_mean_and_sd_against_all_features_is_checked_planned_saved_and_opened_unchanged(walk):
    root = walk
    app = _open(root, "group_hold")
    for name in ("logreg_permuted", "logreg", "hgb"):
        j.by_key(app.button, f"riseup.models.do.remove.{name}.{root}").click().run()
    _add(app, root, "logreg", families=("descriptive",))
    _add(app, root, "hgb", families=("descriptive", "cosinor"))
    assert not app.error and not app.warning, j.texts(app)
    assert _bar_words(app)[:3] == ["Done", "Done", "Done"]
    texts = j.texts(app)
    assert f"reads the feature set `{WEEK}` (descriptive)" in texts
    assert f"reads the feature set `{WEEK}` (cosinor and descriptive)" in texts
    j.checks_pass(app, root)
    assert j.plan_of(app, root) is not None, j.texts(app)  # the runner's own dry run plans it
    j.save(app, root, "overlap")
    saved = _saved(root, "overlap")
    assert saved["rungs"]["logreg"]["sources"] == [f"features:{WEEK}[descriptive]"]
    assert saved["rungs"]["hgb"]["sources"] == [f"features:{WEEK}[cosinor]", f"features:{WEEK}[descriptive]"]
    # Opened again: the broad model is one card with both families, and what the page composes is the saved file.
    again = _open(root, "overlap")
    assert f"reads the feature set `{WEEK}` (cosinor and descriptive)" in j.texts(again)
    assert not again.error and not again.warning
    assert _composes_as_saved(again, root, "overlap")


def test_the_add_form_refuses_a_number_of_nights_another_model_does_not_share_and_shares_what_they_ask_alike(walk):
    root = walk
    app = _open(root, "group_hold")
    j.by_key(app.button, f"riseup.models.do.remove.logreg_permuted.{root}").click().run()
    _add(app, root, "logreg", name="sleep_a", families=("descriptive",), nights=(["TST"], ["mean"]), min_nights=2)
    _add(app, root, "hgb", name="sleep_b", families=("descriptive",), nights=(["TST", "WASO"], ["mean"]),
         min_nights=3, click=False)
    (clash,) = [w.value for w in app.warning if w.value.startswith("This model would read")]
    assert "the mean of Total sleep (TST) from at least 3 nights, and `sleep_a` from at least 2" in clash
    assert "Give “from at least (nights)” the same number as the other model" in clash
    assert j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    assert f"Still to choose: {models_view.NIGHTS_CONFLICT_MISSING}." in j.texts(app)
    j.by_key(app.number_input, j.models_key("add.min_nights.hgb", root)).set_value(2).run()
    assert not [w for w in j.ok(app).warning if w.value.startswith("This model would read")]
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    assert not j.ok(app).error and not app.warning, j.texts(app)
    j.checks_pass(app, root)
    assert j.plan_of(app, root) is not None, j.texts(app)
    j.save(app, root, "nights")
    saved = _saved(root, "nights")
    features = f"features:{WEEK}[descriptive]"
    assert saved["rungs"]["sleep_a"]["sources"] == [features, "nights:TST.mean.min2"]
    assert saved["rungs"]["sleep_b"]["sources"] == [features, "nights:TST.mean.min2", "nights:WASO.mean.min2"]
    assert set(saved["night_sets"]) == {"TST.mean.min2", "WASO.mean.min2"}


@pytest.mark.parametrize("name", ["group_hold", "group_search", "clusters_hold"])
def test_a_saved_experiment_whose_models_do_not_collide_is_restored_on_its_cards_and_composed_as_saved(walk, name):
    """Opened again, each card names every family its model reads, and the page composes the saved file byte for
    byte, so the experiment keeps its id.

    The page rewrites models' inputs only where two models collide (``compose.disjoint_inputs``), so an experiment
    whose models do not collide composes byte for byte as it did before that rewrite existed. A spec the page saves
    now therefore stands in for one saved before it: what holds for these holds for an older file."""
    root = walk
    before = (root / "specs" / "experiments" / f"{name}.json").read_bytes()
    app = _open(root, name)
    assert not app.error and not app.warning, j.texts(app)
    texts = j.texts(app)
    for rung, body in json.loads(before)["rungs"].items():
        if body.get("sources") and not body.get("permute_targets"):
            assert f"reads the feature set `{WEEK}` (cosinor, descriptive and nonparametric)" in texts, rung
    assert _composes_as_saved(app, root, name)  # the same experiment, so the same id
    assert (root / "specs" / "experiments" / f"{name}.json").read_bytes() == before


def test_a_recorded_experiment_opened_and_launched_again_is_already_recorded(walk):
    from riseup.run import _entry

    root = walk
    app = _open(root, "group_hold")
    assert _composes_as_saved(app, root, "group_hold")
    j.launch(app, root)
    record = jobs.latest_for(str(root), "experiment")
    jobs.wait(record, timeout=600)
    assert jobs.outcome(record)["exit_code"] == _entry.EXIT_ALREADY_COMPLETE, jobs.tail(record, 40)
    app.run()  # the run is over: the tab draws its steps again, ⑤ still open
    assert any("was already recorded" in i.value for i in j.ok(app).info), j.texts(app)
