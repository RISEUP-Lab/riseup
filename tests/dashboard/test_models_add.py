"""Models ② in plain words, drawn through ``AppTest`` on the labelled
stranger root.

- the page says *trivial baseline*, never *floor* or *rung*: on the page as drawn, and in every sentence the
  Models and Results tabs and their words hold (a sweep of their string literals);
- which trivial baseline the study holds, and that the others are under *Add a model*;
- a model is chosen in two steps, its kind and then the model by its name, the kinds planned said under them
  and never offered; a feature set offers only
  the families it can compute, says why the others are not offered, and none picked is still to choose; the quality
  checkbox names what it adds;
- under the demographics, age and sex alone make a demographic baseline, and such a model composes, passes
  the experiment's checks and is planned by the runner's dry run; and, always, which column to choose and why not one
  recorded because of the illness.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re

import pandas as pd
import pytest
import streamlit as st

from riseup.dashboard import jobs
from riseup.experiments import compose
from riseup.experiments import specs
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from tests.dashboard import _journey as j

pytest.importorskip("sklearn")

#: Words the page never says; code identifiers (``floor``, ``rung``, ``cl.floor_k``) keep them.
RETIRED = re.compile(r"\b(floors?|rungs?)\b", flags=re.I)

#: The one-day feature set swept on the labelled root, matching the windows Study design sets by hand there.
ONE_DAY = "E60_L1_S1_enmo"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    st.cache_data.clear()


def _designed(root):
    """Study design filled in on the labelled root (Hold-out, one-day windows), then Models with a metric and no
    cut-off."""
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.models_step(app, root, 2)  # where the models are added
    return j.ok(app)


def _page_words(app) -> str:
    """Every word the page shows: its text, and the labels, options and captions of its widgets."""
    said = [j.texts(app)]
    for widget in [*app.radio, *app.selectbox, *app.multiselect, *app.checkbox, *app.button, *app.text_input,
                   *app.number_input]:
        said.append(str(widget.label))
        said += [str(o) for o in getattr(widget, "options", []) or []]
    for radio in app.radio:
        said += list(radio.proto.captions)
    return "\n".join(said)


def _sweep_one_day_set(root) -> None:
    import riseup.run.windowing as windowing

    assert windowing.main(["--data-root", str(root), "--epoch-length-s", "60", "--signal-column", "enmo",
                           "--window-length", "1", "--window-step-size", "1", "--max-gap-days", "0",
                           "--descriptive-gate", "observed", "--hourly-wear-rule", "flag",
                           "--max-signal-value", "none", "--cosinor-transform", "log_mg_plus_1"]) == 0


def test_the_trivial_baseline_is_named_and_the_others_are_under_add_a_model(tmp_path):
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    texts = j.texts(app)
    assert model_view.GLOSSARY["trivial baseline"] in texts
    assert ("**Frequency of each group** (`dummy_prior`), a trivial baseline: reads neither the wearable data nor "
            "any other table") in texts
    # Said of the study's unit (results per recording session here), never *result*.
    said = models_view.baseline_words(["dummy_prior", "dummy_random"], ["dummy_prior"], level="session")
    assert said in texts and "and so every recording session, the same score" in said
    assert not RETIRED.search(_page_words(app)), RETIRED.search(_page_words(app))
    # Removed, it is missed, and can be put back; the others are still said to be under Add a model.
    j.by_key(app.button, f"riseup.models.do.remove.dummy_prior.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert "No trivial baseline: nothing will say whether a model does better than a guess." in texts
    assert models_view.baseline_words(["dummy_prior", "dummy_random"], [], level="session") in texts
    j.by_key(app.button, f"riseup.models.do.add_floor.{root}").click().run()
    assert "**Frequency of each group** (`dummy_prior`), a trivial baseline" in j.texts(j.ok(app))


def test_a_model_is_chosen_in_two_steps_its_kind_then_its_name(tmp_path):
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    kind = j.by_key(app.radio, j.models_key("add.kind", root))
    assert kind.label == models_view.KIND_QUESTION == "Which kind of model?" and kind.value is None
    assert list(kind.options) == ["Trivial baseline", "Classical machine learning", "Deep learning",
                                  "Foundation models for time series"]
    assert kind.proto.captions[1] == models_view.kind_captions(["table"], epoch_length_s=60)[0]
    assert "at the study's 1-minute resolution" in kind.proto.captions[2]
    # The trivial baseline's answer has no caption: the glossary's line above the form says what it is.
    assert kind.proto.captions[0] == "" and model_view.GLOSSARY["trivial baseline"] in j.texts(app)
    assert not any(s.label == "Model" for s in app.selectbox)  # nothing listed before the first answer
    kind.set_value("none").run()
    model = j.by_key(j.ok(app).selectbox, j.models_key("add.model.none", root))
    assert list(model.options) == ["Frequency of each group (dummy_prior)", "Random scores (dummy_random)"]
    j.by_key(app.radio, j.models_key("add.kind", root)).set_value("array").run()
    model = j.by_key(j.ok(app).selectbox, j.models_key("add.model.array", root))
    assert "Multilayer perceptron (mlp)" in model.options
    assert not any("hgb" in option or "dummy" in option for option in model.options)
    j.choose_model(app, root, "table", "hgb")
    assert models_view.MODEL_WORDS["hgb"][1] in j.texts(app)
    assert models_view.TABLE_LOSS_WORDS in j.texts(app)
    # A trivial baseline added from the second step reads nothing, and is listed as one.
    j.choose_model(app, root, "none", "dummy_prior")
    texts = j.texts(app)
    assert models_view.NOTHING_READ_WORDS in texts and models_view.NO_HYPERPARAMETERS in texts
    j.choose_model(app, root, "none", "dummy_random")
    texts = j.texts(app)
    assert models_view.NOTHING_READ_WORDS == ("Nothing: a trivial baseline reads neither the wearable data nor any "
                                             "other table. It predicts from the labels of the training set alone, "
                                             "or at random.") and (
        models_view.NOTHING_READ_WORDS in texts)
    # Nothing a search may try: the heading names its hyperparameters alone, the question is not asked, and the YAML
    # is a toggle, opened on what the form holds.
    assert "**Its hyperparameters**" in texts and models_view.no_search_words("single_split") in texts
    assert not j.has_key(app.radio, f"riseup.models.set.dummy_random.search.{root}")
    toggle = j.by_key(app.toggle, f"riseup.models.set.dummy_random.as_yaml.{root}")
    assert toggle.label == models_view.YAML_TOGGLE
    toggle.set_value(True).run()
    area = j.by_key(j.ok(app).text_area, f"riseup.models.set.dummy_random.yaml_text.{root}")
    assert "draw" in area.value
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    assert ("**Random scores** (`dummy_random`), a trivial baseline: reads neither the wearable data nor any other "
            "table") in j.texts(j.ok(app))


def test_that_no_other_kind_is_built_is_a_caption_under_the_kinds_and_never_an_answer(tmp_path):
    """That no other kind is built is said under the kinds offered, and no radio, list or button of the form offers
    a language model or fine-tuning (foundation models are a kind of their own)."""
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    assert models_view.PLANNED_KINDS_WORDS in [c.value for c in app.caption]
    planned = re.compile(r"language model|fine-tun", flags=re.I)
    assert not [o for o in j.by_key(app.radio, j.models_key("add.kind", root)).options if planned.search(o)]
    for key in (models_view.KIND_BASELINE, "table", "array", "foundation"):
        j.by_key(app.radio, j.models_key("add.kind", root)).set_value(key).run()
        app = j.ok(app)
        offered = [o for w in (*app.radio, *app.selectbox, *app.multiselect) for o in w.options]
        assert not [o for o in offered if planned.search(str(o))], offered
        assert models_view.PLANNED_KINDS_WORDS in [c.value for c in app.caption]


def test_the_models_tabs_step_list_names_every_kind_the_form_offers():
    """The tab's docstring lists the kinds a model is added by, the foundation models among them."""
    from riseup.dashboard.tabs import models as models_tab

    step = " ".join(models_tab.__doc__.split()).split("2. **The models**")[1].split("3. ")[0]
    assert "classical machine learning, deep learning, or a foundation model for time series" in step


def test_a_feature_set_offers_only_the_families_it_can_compute_and_none_picked_is_still_to_choose(tmp_path):
    root = j.labelled_root(tmp_path)
    _sweep_one_day_set(root)
    app = _designed(root)
    j.choose_model(app, root, "table", "hgb")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    j.by_key(app.selectbox, a("store.hgb")).select(ONE_DAY).run()
    families = j.by_key(j.ok(app).multiselect, a(f"families.hgb.{ONE_DAY}"))
    assert list(families.options) == ["descriptive"] and families.value == []
    texts = j.texts(app)
    need = json.loads((root / "features" / ONE_DAY / "config.json").read_text(encoding="utf-8"))[
        "min_valid_days_per_window"]
    assert (f"they need windows of at least {need} days, and its windows are 1 day long. "
            f"{models_view.CIRCADIAN_TAIL}") in texts
    assert f"Still to choose: {models_view.FAMILIES_MISSING}." in texts
    assert j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    # The settings are still checked meanwhile, on the set named whole: no refusal for a family not yet picked.
    assert not any("The checks refuse" in e.value for e in app.error), [e.value for e in app.error]
    # The quality measures, named, with the set's own thresholds; the last one constant on this set.
    assert j.by_key(app.checkbox, a("qc.hgb")).label == models_view.QUALITY_LABEL
    assert "the days with at least 16 hours of wear" in texts and "never on this set" in texts
    j.pick_features(app, root, "hgb", ONE_DAY)
    texts = j.texts(app)
    assert f"Still to choose: {models_view.FAMILIES_MISSING}." not in texts
    assert not j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    assert f"**Gradient boosting** (`hgb`): reads the feature set `{ONE_DAY}` (descriptive)" in j.texts(j.ok(app))


def test_a_feature_set_from_an_earlier_build_is_listed_marked_and_refused_once_chosen(tmp_path):
    """Marked, not hidden (``compose.refused_feature_sets``): chosen, the set says why, adds nothing and leaves a
    feature set models can read still to choose."""
    from riseup.preprocessing.io import canonical
    from riseup.viz.views import study_design as study_design_view

    root = j.labelled_root(tmp_path)
    _sweep_one_day_set(root)
    path = root / "features" / ONE_DAY / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "canonical_build_id": "older"}),
                    encoding="utf-8", newline="\n")
    canonical.finish_build(root, canonical.start_build(root, command="test", overwrite=True))
    app = _designed(root)
    j.choose_model(app, root, "table", "hgb")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    picker = j.by_key(app.selectbox, a("store.hgb"))
    assert list(picker.options) == [models_view.store_option(ONE_DAY, compose.REFUSED_EARLIER_BUILD)]
    picker.select(ONE_DAY).run()
    assert j.by_key(j.ok(app).selectbox, a("store.hgb")).value == ONE_DAY
    assert study_design_view.refused_set_words(compose.REFUSED_EARLIER_BUILD) in [w.value for w in app.warning]
    still = [line for line in j.texts(app).splitlines() if line.startswith("Still to choose:")]
    assert still and models_view.REFUSED_SET_MISSING in still[0], still
    assert j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled


def test_age_and_sex_alone_make_a_demographic_baseline_that_composes_passes_the_checks_and_is_planned(tmp_path):
    """Said under the demographics; a table model reading age and sex alone, no feature set, is composed,
    passes the experiment's checks (``specs.check_specs``) and is planned by the runner's dry run."""
    root = j.labelled_root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")
    people["alter"] = [30.0 + i for i in range(len(people))]
    people["geschlecht"] = pd.array(["w", "m", "m", "w"] * (len(people) // 4), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    described = json.loads((root / "participants.json").read_text(encoding="utf-8"))
    described["geschlecht"] = {"Levels": {"w": "one", "m": "other"}}
    (root / "participants.json").write_text(json.dumps(described), encoding="utf-8", newline="\n")
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    assert models_view.DEMOGRAPHIC_BASELINE_WORDS in j.texts(app)
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    j.by_key(app.selectbox, a("age_role.logreg")).select("age").run()
    j.by_key(j.ok(app).selectbox, a("age.logreg.age")).select("alter").run()
    j.by_key(j.ok(app).selectbox, a("sex.logreg")).select("geschlecht").run()
    assert not [e.value for e in j.ok(app).error], [e.value for e in app.error]
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    assert "**Logistic regression** (`logreg`): reads age (`alter`) and sex (`geschlecht`)" in j.texts(j.ok(app))
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input("demographic").run()
    j.checks_pass(app, root)
    j.save(app, root)
    experiment, _ = specs.read_experiment(root, "demographic")
    assert experiment["rungs"]["logreg"]["sources"] == [
        compose.source_text("demographics", roles={"age": "alter", "sex": "geschlecht"})]
    assert j.plan_of(app, root) is not None
    planned = j.texts(j.ok(app))
    assert "**The plan**" in planned, planned


# --- the cold read's fixes ----------------------------------------------------------------------------------------


def _refusals(app) -> list[str]:
    return [e.value for e in app.error if "The checks refuse" in e.value]


def test_a_model_with_nothing_to_read_yet_is_still_to_choose_and_never_refused(tmp_path):
    """A table model, a network and a clustering model with no input chosen say "Still to choose: what it
    reads" and run no check; a trivial baseline, which reads nothing, is checked at once and may be added."""
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    still = f"Still to choose: {models_view.INPUTS_MISSING}."
    for reads, model in (("table", "random_forest"), ("array", "mlp")):
        j.choose_model(app, root, reads, model)
        assert still in j.texts(app) and not _refusals(app), _refusals(app)
        assert j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    j.choose_model(app, root, "none", "dummy_random")
    assert still not in j.texts(app) and not _refusals(app)
    assert not j.by_key(app.button, f"riseup.models.add.do.go.{root}").disabled
    # An input chosen, the check runs, and a real refusal keeps the library's words (``max_depth`` out of range).
    j.choose_model(app, root, "table", "random_forest")
    j.by_key(app.selectbox, j.models_key("add.sex.random_forest", root)).select("geschlecht").run()
    assert still not in j.texts(j.ok(app)) and not _refusals(app)
    j.by_key(app.selectbox, _set("random_forest", "how.max_depth", root)).select("fixed").run()
    j.by_key(app.number_input, _set("random_forest", "value.max_depth", root)).set_value(-3).run()
    assert any("max_depth" in r for r in _refusals(j.ok(app)))


@pytest.mark.parametrize("design", ["everyone", "describe"])
def test_a_clustering_model_with_nothing_to_read_yet_is_still_to_choose(tmp_path, design):
    """A clustering model with no input chosen is still to choose too, under nested cross-validation and under
    Describe; under nested cross-validation ② opens once ① is answered, so the form never waits for it."""
    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    d = lambda name: j.design_key(name, root)  # noqa: E731
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    if design == "describe":
        j.use_dataset(app, root, "describe")  # the dataset's one split is taken
    else:
        j.use_dataset(app, root, "nested_cross_validation", split="mine_v1")
    j.go(app, "Models")
    if design != "describe":
        j.by_key(app.radio, j.models_key("clustering.inner", root)).set_value("holdout").run()
        j.models_step(app, root, 2)
    j.by_key(app.selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    assert f"Still to choose: {models_view.INPUTS_MISSING}." in j.texts(j.ok(app))
    assert not _refusals(app), _refusals(app)
    j.by_key(app.selectbox, f"riseup.models.add.sex.kmeans.{root}").select("zustand").run()
    assert models_view.INPUTS_MISSING not in j.texts(j.ok(app)).split("Still to choose:")[-1]
    assert not _refusals(app), _refusals(app)


def test_demographics_offer_only_the_columns_of_a_kind_each_role_reads(tmp_path):
    """Age numbers; year of birth numbers or dates; sex categories, true/false or text; the columns saying
    who and when (``participant_id``, ``session_id``) never; the likeliest first."""
    root = j.labelled_root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")
    n = len(people)
    people["punkte"] = [float(i) for i in range(n)]
    people["age"] = [30.0 + i for i in range(n)]
    people["geboren"] = pd.to_datetime(["1990-01-01"] * n)
    people["raucher"] = [True, False] * (n // 2)
    people.to_parquet(root / "participants.parquet", index=False)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    sex = j.by_key(app.selectbox, a("sex.logreg"))
    assert list(sex.options) == ["raucher"]  # ``zustand`` made the study's label file
    assert sex.help == models_view.demographic_help(compose.demographics_roles())
    j.by_key(app.selectbox, a("age_role.logreg")).select("age").run()
    assert list(j.by_key(j.ok(app).selectbox, a("age.logreg.age")).options) == ["age", "punkte"]
    j.by_key(app.selectbox, a("age_role.logreg")).select("birth_year").run()
    assert list(j.by_key(j.ok(app).selectbox, a("age.logreg.birth_year")).options) == ["punkte", "age", "geboren"]
    # Always under the pickers, whatever is chosen.
    assert models_view.DEMOGRAPHIC_PROXY_WORDS in [c.value for c in app.caption]


def test_the_label_files_own_column_is_not_offered_and_the_form_says_so_under_its_heading(tmp_path):
    """On ``labelled_root`` the only column ``Sex from`` could read made the label file, so its
    list is empty and says why; the trivial baseline, with nothing to select, keeps a heading that does not ask."""
    root = j.labelled_root(tmp_path)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    sex = j.by_key(app.selectbox, j.models_key("add.sex.logreg", root))
    assert list(sex.options) == []
    assert sex.proto.placeholder == "No other column of categories, true/false or text"
    texts = j.texts(app)
    assert models_view.demographic_words(("zustand",)) in texts and models_view.INPUTS_HEADING in texts
    assert models_view.DEMOGRAPHIC_PROXY_WORDS in texts  # with nothing to choose from too
    assert models_view.NOTHING_READ_HEADING not in texts
    j.choose_model(app, root, "none", "dummy_random")
    texts = j.texts(j.ok(app))
    assert models_view.NOTHING_READ_HEADING in texts and models_view.INPUTS_HEADING not in texts


def test_a_night_sets_measures_and_summaries_are_offered_by_name_and_n_jobs_is_never_asked(tmp_path):
    """The measures as Explore names them, with their keys; the summaries in full; a random forest's
    processor cores (``n_jobs``) are not a row of its form, so the model added holds none and runs at its default."""
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    j.choose_model(app, root, "table", "random_forest")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    measures = j.by_key(app.multiselect, a("nights.random_forest"))
    assert "Total sleep (TST)" in measures.options and "Fell asleep (sleep_onset)" in measures.options
    measures.set_value(["TST"]).run()
    statistics = j.by_key(j.ok(app).multiselect, a("night_stats.random_forest"))
    # The study's windows are one day long, so the standard deviation is left out, with the reason under it.
    assert list(statistics.options) == ["mean", "number of nights"]
    assert models_view.night_statistics_left_out_words(compose.night_set_limits(1).refused_statistics) in j.texts(app)
    assert not j.has_key(app.selectbox, _set("random_forest", "how.n_jobs", root))
    assert j.has_key(app.selectbox, _set("random_forest", "how.n_estimators", root))
    j.by_key(app.selectbox, a("sex.random_forest")).select("geschlecht").run()
    # The measure picked makes its summary and *from at least* still to choose: the nights are never dropped.
    assert j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}").disabled
    statistics.set_value(["mean"]).run()
    j.by_key(j.ok(app).number_input, a("min_nights.random_forest")).set_value(1).run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}").click().run()
    assert ("**Random forest** (`random_forest`): reads sex (`geschlecht`); a summary of their nights "
            "(`random_forest_nights`)") in j.texts(j.ok(app))


def test_a_night_set_is_offered_only_what_the_windows_and_the_dataset_allow(tmp_path):
    """On one-day windows the number of nights asked stops at 1 and says why; a measure the dataset declares
    unusable is left out with the dataset's reason; a summary and a number chosen before the windows changed are
    cut before their widgets are drawn (``models_add.trim_nights``, in the tab's answer phase)."""
    root = j.labelled_root(tmp_path, sex_column=True)
    description = root / "dataset_description.json"
    described = json.loads(description.read_text(encoding="utf-8"))
    described["UnusableColumns"] = {"intervals": {"sleep_latency": "the device does not measure it."}}
    description.write_text(json.dumps(described), encoding="utf-8", newline="\n")
    app = _designed(root)
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    # A number of nights kept from longer windows, before its box is first drawn (as an opened session holds it).
    app.session_state["riseup.models::choices"] = {*app.session_state["riseup.models::choices"],
                                                   a("min_nights.random_forest")}
    app.session_state[a("min_nights.random_forest")] = 5
    j.choose_model(app, root, "table", "random_forest")
    measures = j.by_key(app.multiselect, a("nights.random_forest"))
    assert not [o for o in measures.options if "sleep_latency" in o] and "Total sleep (TST)" in measures.options
    assert models_view.night_columns_left_out_words({"sleep_latency": "the device does not measure it."}) in j.texts(app)
    assert "the device does not measure it" in j.texts(app)
    measures.set_value(["TST"]).run()
    least = j.by_key(j.ok(app).number_input, a("min_nights.random_forest"))
    assert least.max == 1 and least.help == models_view.night_min_help(1)
    assert least.value == 1  # the 5 kept from longer windows, lowered before the box was drawn
    # A summary and a measure chosen while the study allowed them: cut on the next run, before drawing.
    app.session_state[a("night_stats.random_forest")] = ["mean", "sd"]
    app.session_state[a("nights.random_forest")] = ["TST", "sleep_latency"]
    app.run()
    assert j.by_key(j.ok(app).multiselect, a("night_stats.random_forest")).value == ["mean"]
    assert j.by_key(app.multiselect, a("nights.random_forest")).value == ["TST"]


def test_a_model_reading_nights_alone_is_added_passes_the_checks_and_is_planned(tmp_path):
    """No feature set, no age or sex, one night set. The settings' check is given the form's own
    night set, so the model is added; the live check accepts the experiment and the dry run plans it."""
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    j.by_key(app.multiselect, a("nights.logreg")).set_value(["TST"]).run()
    j.by_key(j.ok(app).multiselect, a("night_stats.logreg")).set_value(["mean"]).run()
    j.by_key(j.ok(app).number_input, a("min_nights.logreg")).set_value(1).run()
    assert not [e.value for e in j.ok(app).error], [e.value for e in app.error]
    add = j.by_key(app.button, f"riseup.models.add.do.go.{root}")
    assert not add.disabled
    add.click().run()
    assert "**Logistic regression** (`logreg`): reads a summary of their nights (`logreg_nights`)" in j.texts(j.ok(app))
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input("nights_alone").run()
    j.checks_pass(app, root)
    j.save(app, root)
    experiment, _ = specs.read_experiment(root, "nights_alone")
    assert experiment["rungs"]["logreg"]["sources"] == [compose.source_text("nights", name="logreg_nights")]
    assert experiment["night_sets"] == {"logreg_nights": {"columns": ["TST"], "statistics": ["mean"], "min_nights": 1}}
    assert j.plan_of(app, root) is not None, [e.value for e in app.error]


def test_nights_half_chosen_are_still_to_choose_and_never_dropped(tmp_path):
    """A feature set chosen, a measure of the nights picked, and its summary or *from at least* left
    empty. The model cannot be added, the form says what is missing, and nothing is added without the nights."""
    root = j.labelled_root(tmp_path, sex_column=True)
    _sweep_one_day_set(root)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    add = lambda: j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}")  # noqa: E731
    still = lambda: [c.value for c in app.caption if c.value.startswith("Still to choose: ")]  # noqa: E731
    j.by_key(app.selectbox, a("store.logreg")).select(ONE_DAY).run()
    j.by_key(j.ok(app).multiselect, a(f"families.logreg.{ONE_DAY}")).set_value(["descriptive"]).run()
    assert not add().disabled and not still()
    j.by_key(app.multiselect, a("nights.logreg")).set_value(["TST"]).run()
    assert add().disabled
    assert still() == [f"Still to choose: {models_view.NIGHT_STATISTICS_MISSING}, {models_view.NIGHT_MIN_MISSING}."]
    j.by_key(app.multiselect, a("night_stats.logreg")).set_value(["mean"]).run()
    assert add().disabled and still() == [f"Still to choose: {models_view.NIGHT_MIN_MISSING}."]
    j.by_key(app.number_input, a("min_nights.logreg")).set_value(1).run()
    assert not add().disabled and not still()
    add().click().run()
    assert (f"**Logistic regression** (`logreg`): reads the feature set `{ONE_DAY}` (descriptive); a summary of their "
            "nights (`logreg_nights`)") in j.texts(j.ok(app))


def test_nights_alone_half_chosen_ask_for_their_missing_half_and_not_for_an_input(tmp_path):
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    j.by_key(app.multiselect, j.models_key("add.nights.logreg", root)).set_value(["TST"]).run()
    assert j.by_key(j.ok(app).button, f"riseup.models.add.do.go.{root}").disabled
    assert [c.value for c in app.caption if c.value.startswith("Still to choose: ")] == [
        f"Still to choose: {models_view.NIGHT_STATISTICS_MISSING}, {models_view.NIGHT_MIN_MISSING}."]
    assert not [e.value for e in app.error]


def test_a_measure_the_datasets_nights_hold_no_value_of_is_not_offered_and_the_form_says_so(tmp_path):
    """The root's device gives no pulse (and no sleep latency), so every night's PRV is empty.
    Measured on the table: PRV is
    left out of the list with the reason under it, a PRV kept from before is cut before its widget is drawn, and a
    model already reading it says so on its card."""
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    j.choose_model(app, root, "table", "random_forest")
    a = lambda name: j.models_key(f"add.{name}", root)  # noqa: E731
    measures = j.by_key(app.multiselect, a("nights.random_forest"))
    assert not [o for o in measures.options if o.startswith("PRV")] and "Total sleep (TST)" in measures.options
    assert models_view.night_columns_empty_words(["sleep_latency", "prv_rmssd_mean", "prv_sdnn_mean"]) in j.texts(app)
    app.session_state[a("nights.random_forest")] = ["TST", "prv_rmssd_mean"]
    app.run()
    assert j.by_key(j.ok(app).multiselect, a("nights.random_forest")).value == ["TST"]
    app.session_state[f"riseup.models::rungs.classification.{root}"]["forest"] = {
        "model": "random_forest", "sources": ["nights:forest_nights"]}
    app.session_state[f"riseup.models::night_sets.classification.{root}"]["forest_nights"] = {
        "columns": ["prv_rmssd_mean"], "statistics": ["mean"], "min_nights": 1}
    app.run()
    (said,) = [w.value for w in j.ok(app).warning if w.value.startswith("The nights of sleep this model reads")]
    assert "this dataset's nights hold no value of it" in said


def _set(model: str, name: str, root) -> str:
    return f"riseup.models.set.{model}.{name}.{root}"


# --- no page sentence says floor or rung ----------------------------------------------------------------------

_ROOT = pathlib.Path(__file__).resolve().parents[2] / "riseup"

#: The tabs the Models, Results and Explain pages are drawn by, and the viz modules holding their words.
_TABS = ("models.py", "models_add.py", "models_launch.py", "models_runs.py", "models_settings.py", "results.py",
         "results_clusters.py", "explain.py")
_WORDS = ("models_view.py", "results.py", "model.py", "explain.py")


def _sentences(path: pathlib.Path) -> list[str]:
    """Every string literal of a module that reads as page text (it holds a space), docstrings left out, and so are
    the patterns a page matches the library's own sentences with (``re.compile``'s arguments: the record's words, which
    the page says in its own, ``viz.views.results.choice_says``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    patterns = {id(inner) for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "compile"
                for arg in node.args for inner in ast.walk(arg)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value
            and id(node) not in docstrings | patterns]


@pytest.mark.parametrize("path", [_ROOT / "dashboard" / "tabs" / name for name in _TABS]
                         + [_ROOT / "viz" / "views" / name for name in _WORDS], ids=lambda p: p.name)
def test_no_sentence_of_the_models_or_results_pages_says_floor_or_rung(path):
    # The glossary's entry for a model names the spec file's word for it; no page draws that entry. The library's
    # reasons a model could not be scored are matched, never said: the page says each in its own words
    # (``viz.views.results.reason_words``).
    from riseup.viz.views import results as results_view

    unsaid = {model_view.GLOSSARY["rung"]} if path.name == "model.py" else set()
    if path.parent.name == "views" and path.name == "results.py":
        unsaid |= set(results_view.REASON_TEMPLATES.values())
    found = [s for s in _sentences(path) if RETIRED.search(s) and not any(s in u for u in unsaid)]
    assert not found, found


# --- a widget's start is its state's, never also its default (Streamlit's duplication warning) -----------------------


@pytest.fixture
def duplication_warning(monkeypatch):
    """Streamlit's warning of a widget "created with a default value but also had its value set via the Session State
    API" (``streamlit.elements.lib.policies``), logged once per server: armed afresh, and read back after the test."""
    from streamlit.elements.lib import policies

    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    return lambda: policies._shown_default_value_warning


def test_the_add_form_starts_its_widgets_from_their_state_alone(tmp_path, duplication_warning):
    """A widget given a default while ``pane.keep`` sets its value through the Session State API on every run is
    warned of in the server log (the name of a model being added, ``render_add``'s "Its name in the experiment", is
    one). Each widget of the Models form that starts at a value (the name, a setting's default, the permutation
    control's draws) takes it from its state alone (``pane.start``), and starts where it did."""
    root = j.labelled_root(tmp_path, sex_column=True)
    app = _designed(root)
    j.choose_model(app, root, "table", "logreg")
    app.run()  # a run that draws the form again: pane.keep sets every choice through the Session State API
    assert j.by_key(j.ok(app).text_input, j.models_key("add.name.logreg", root)).value == "logreg"
    # Every setting given one value: each value's widget starts at the setting's default (a number, a choice, a
    # true-or-false, a JSON text), from its state alone.
    hows = [w.key for w in app.selectbox if w.key and w.key.startswith("riseup.models.set.logreg.how.")]
    assert hows
    for key in hows:
        j.by_key(j.ok(app).selectbox, key).select("fixed").run()
    app.run()
    started = {w.key.split(".value.")[1].removesuffix(f".{root}"): w.value
               for w in [*j.ok(app).number_input, *app.selectbox, *app.text_input]
               if w.key and w.key.startswith("riseup.models.set.logreg.value.")}
    assert started.get("C") == 1.0, started  # logreg's default C, as before
    assert len(started) == len(hows)
    j.by_key(app.selectbox, f"riseup.models.add.sex.logreg.{root}").select("geschlecht").run()
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    j.by_key(j.models_step(app, root, 4).selectbox, j.models_key("control.of", root)).select("logreg").run()
    app.run()
    assert j.by_key(j.ok(app).number_input, j.models_key("control.draws", root)).value == compose.CONTROL_DRAWS
    assert not duplication_warning(), "a widget was given a default and a value set through the Session State API"


def test_a_clusterings_trivial_baseline_is_said_to_be_a_check_and_its_absence_warned_in_those_words(tmp_path):
    """On a clustering's ②, the trivial baseline is random clusters, a check and never the reference a model must
    beat (AMI and ARI are already adjusted for chance, as Results says), so the glossary's words, a classification's
    and a regression's, are not said; unticked, the warning says what the check loses."""
    root = j.labelled_root(tmp_path)
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5, level="session")
    j.use_dataset(app, root, "describe")
    j.go(app, "Models")
    texts = j.texts(j.models_step(app, root, 2))
    assert model_view.CLUSTERING_BASELINE_TERM in texts
    assert model_view.GLOSSARY["trivial baseline"] not in texts
    assert "judged against" not in texts and "guesses from the labels" not in texts
    j.by_key(app.checkbox, j.models_key("cl.floor", root)).uncheck().run()
    warned = [w.value for w in j.ok(app).warning]
    assert model_view.no_baseline_words(clustering=True) in warned
    assert model_view.no_baseline_words(clustering=False) not in warned


def test_a_clusterings_baseline_and_name_start_from_their_state_alone(tmp_path, duplication_warning):
    """The clustering form's two widgets that start at a value: its trivial baseline ticked, and the suggested name of
    the model being added."""
    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.design_step(app, root, 2)
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    j.set_windows_by_hand(app, root)
    j.design_step(app, root, 4)
    j.by_key(app.radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "describe")
    j.go(app, "Models")
    app.run()
    assert j.by_key(j.ok(app).checkbox, j.models_key("cl.floor", root)).value is True
    j.by_key(app.selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    j.by_key(j.ok(app).number_input, f"riseup.models.set.kmeans.value.n_clusters.{root}").set_value(3).run()
    app.run()
    names = [t for t in j.ok(app).text_input if t.key.startswith(f"riseup.models.add.cl.name.kmeans.")]
    assert [t.value for t in names] == ["kmeans"]
    assert not duplication_warning(), "a widget was given a default and a value set through the Session State API"
