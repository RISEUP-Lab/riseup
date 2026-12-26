"""Models ② in plain words: the trivial baseline, the two-step choice
of a model (its kind, then its name), the kinds planned and never offered, the families a feature set can compute, its
windows' quality measures, the demographic baseline and the sentence under the demographics pickers.

``riseup.viz.views.models_view`` holds the words and the judgements; the lists they word are the library's
(``compose.models_for``, ``compose.clustering_models``, ``compose.floors_for``, ``tabular.WINDOW_QC_FEATURES``), so
each test ties the words to the list they must cover.
"""

from __future__ import annotations

import re

import pytest

from riseup.experiments import compose
from riseup.experiments import design
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view as view

#: A one-day feature set as ``config.json`` holds it (``E60_L1_S1_enmo``, say): too short for the rhythm.
ONE_DAY = {"epoch_length_s": 60, "length": 1, "step_size": 1, "min_valid_days_per_window": 5,
           "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16}
SEVEN_DAYS = {**ONE_DAY, "length": 7}

#: Words a page never says (the page vocabulary: floor and rung leave every page).
FORBIDDEN = re.compile(r"\b(outcomes?|targets?|class|classes|predict\w*|floors?|rungs?)\b", flags=re.I)


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_every_model_a_study_may_add_is_named_in_plain_words_and_sorted_by_its_kind(kind):
    models = compose.models_for(kind)
    assert set(models) <= set(view.MODEL_WORDS)
    for key, described in models.items():
        assert view.model_option(key) == f"{view.MODEL_WORDS[key][0]} ({key})"
        line = view.model_line(key, level="session")
        assert line == view.MODEL_WORDS[key][1].replace("{units}", "recording sessions").replace(
            "{unit}", "recording session")
        assert "{" not in line and "}" not in line
        assert view.model_kind(described) == (view.KIND_BASELINE if described["floor"] else described["input_kind"])
    # Every answer is given by some model, in the page's order: the trivial baseline,
    # classical machine learning (a table), deep learning (the recording).
    assert view.kinds_offered(models) == (view.KIND_BASELINE, "table", "array")
    nothing = [k for k, d in models.items() if view.model_kind(d) == view.KIND_BASELINE]
    assert sorted(nothing) == sorted(compose.floors_for(kind))


def test_the_kinds_are_named_in_plain_words_in_the_pages_order():
    assert view.KIND_QUESTION == "Which kind of model?"
    assert list(view.KIND_WORDS.items()) == [(view.KIND_BASELINE, "Trivial baseline"),
                                             ("table", "Classical machine learning"), ("array", "Deep learning"),
                                             ("foundation", "Foundation models for time series")]


def test_that_no_other_kind_is_built_is_said_under_the_kinds_and_is_never_an_answer():
    """A caption, never an option, so nothing unbuilt can be chosen, and no promise of more. Foundation models for
    time series are a kind of their own."""
    assert view.PLANNED_KINDS_WORDS == "No other kind of model is built for this analysis."
    for kind in ("binary", "multiclass", "regression"):
        offered = [view.KIND_WORDS.get(k, k) for k in view.kinds_offered(compose.models_for(kind), foundation=True)]
        assert not [w for w in offered if re.search(r"language model|fine-tun", w, flags=re.I)], offered


def test_every_clustering_model_is_named_and_a_model_nobody_named_keeps_its_key():
    assert set(compose.clustering_models("descriptive")) <= set(view.MODEL_WORDS)
    assert view.model_option("some_new_model") == "some_new_model" and view.model_line("some_new_model") is None


def test_what_a_network_reads_is_said_at_the_studys_resolution_from_the_design():
    """A network reads the canonical ``epochs`` channels at the windows' resolution (``models.data.reader``), never
    raw signal: the caption names the resolution the design gives, never a constant, and says nothing of the raw
    signal (the dashboard serves every dataset)."""
    minute = dict(zip(view.KIND_WORDS, view.kind_captions(list(view.KIND_WORDS), epoch_length_s=60)))
    hour = dict(zip(view.KIND_WORDS, view.kind_captions(list(view.KIND_WORDS), epoch_length_s=3600)))
    thirty = dict(zip(view.KIND_WORDS, view.kind_captions(list(view.KIND_WORDS), epoch_length_s=30)))
    assert minute["array"] == ("Networks trained on the recording itself, on the measures you choose, at the study's "
                               "1-minute resolution.")
    assert "at the study's 1-hour resolution" in hour["array"]
    assert "at the study's 30-second resolution" in thirty["array"]
    assert not re.search(r"\braw\b|minute by minute|signal itself", minute["array"], flags=re.I)
    assert "age and sex" in minute["table"] and "nights of sleep" in minute["table"]


def test_classical_machine_learning_is_said_to_be_trained_on_a_table_for_each_window():
    """The caption under classical machine learning, among the kinds offered."""
    caption = dict(zip(view.KIND_WORDS, view.kind_captions(list(view.KIND_WORDS), epoch_length_s=60)))["table"]
    assert caption == ("Trained on a table for each window: the features a feature set computed, the person's age and "
                       "sex, a summary of their nights of sleep, or several of these.")


def test_the_two_baselines_of_a_classification_say_what_each_gives():
    """``dummy_prior`` is ``DummyClassifier(strategy="prior")`` fitted with per-person weights
    (``registry``: "every row scores the share of cases it was fitted on, weighted as the fit is"), the same score for
    every window and so for everyone; ``dummy_random`` a uniform draw in (0, 1) per window
    (``tabular.models.dummy_random``, keyed by the window: ``unit_uniforms``), a person's score the mean of their
    windows' (``analysis.aggregate``'s ``mean_probability``, the study's aggregation). Both are said of windows, then
    of the study's unit, never *result*."""
    import pandas as pd

    from riseup.models import schema
    from riseup.models.tabular import models as tabular

    assert view.model_line("dummy_prior", level="participant") == (
        "Gives every window, and so every person, the same score, drawing nothing at random: the frequency of each "
        "group among the people it learned from, each person counted once. As everyone gets the same score, it tells "
        "no one apart.")
    assert view.model_line("dummy_random", level="participant") == (
        "Gives every window a random score between 0 and 1, whatever its group; people are scored by the mean of "
        "their windows' scores.")
    assert view.model_line("dummy_random", level="session").endswith(
        "recording sessions are scored by the mean of their windows' scores.")
    assert view.model_line("dummy_mean", level="occasion") == (
        "Gives every window, and so every visit, the same number: the mean of the numbers it learned from.")
    # What the words say is what the library does: one draw per window, each window's own...
    assert schema.UNIT_KEY == ("participant_id", "window_start", "window_end")
    keys = pd.DataFrame({"participant_id": ["p1", "p1", "p2"],
                         "window_start": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"]),
                         "window_end": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-02"])})
    draws = tabular.unit_uniforms(keys, seed=0, class_index=1)
    assert len(set(draws)) == 3 and ((draws > 0) & (draws < 1)).all()
    # ...and a unit's score the mean of its windows'.
    assert compose.FIXED_FIELDS["classes"]["level_aggregation"]["units"] == "mean_probability"
    assert compose.FIXED_FIELDS["value"]["level_aggregation"]["units"] == "mean_value"
    for key in ("dummy_prior", "dummy_random", "dummy_mean", "dummy_median"):
        for level in ("participant", "session", "occasion"):
            assert not re.search(r"\bresults?\b", view.model_line(key, level=level)), (key, level)


def test_the_chance_baselines_answer_does_not_repeat_the_glossary_line_above_it():
    """② draws the glossary's line on a trivial baseline above the form, so the answer
    *Trivial baseline* has no caption of its own; the glossary names a clustering's baseline in full."""
    captions = dict(zip(view.KIND_WORDS, view.kind_captions(list(view.KIND_WORDS), epoch_length_s=60)))
    assert captions[view.KIND_BASELINE] == ""
    entry = model_view.GLOSSARY["trivial baseline"]
    assert "(a clustering's trivial baseline puts people in clusters at random)" in entry
    assert "a clustering's puts" not in entry
    # It reads no input (registry.NO_INPUT_MODELS: neither the wearable data nor any other table), never "no data":
    # dummy_prior, dummy_mean and dummy_median read the labels of the people they learned from, which are what a model
    # predicts, not an input.
    assert entry.startswith(
        "A **trivial baseline** is a model that reads neither the wearable data nor any other table. It guesses from "
        "the labels alone: the frequency of each group (classification), or the mean or median of the label "
        "(regression), among the people it learned from; or at random (a clustering's trivial baseline puts people in "
        "clusters at random). Including one is standard practice in machine learning")
    assert "no data" not in entry and "no data" not in view.NOTHING_READ_WORDS


def test_a_clusterings_trivial_baseline_is_a_check_never_the_reference_a_model_must_beat():
    """Random clusters are a check, not the chance reference, since AMI and ARI are already adjusted for chance (as
    Results says of a comparison, ``results.BASELINE_CHECK_WORDS``). A clustering's pages say so in place of the
    glossary's entry, whose words are a classification's and a regression's; those stay as they are."""
    entry = model_view.GLOSSARY["trivial baseline"]
    assert model_view.trivial_baseline_term(clustering=False) == entry
    said = model_view.trivial_baseline_term(clustering=True)
    assert said == model_view.CLUSTERING_BASELINE_TERM and said != entry
    assert "puts people in clusters at random" in said and "It is a check, not a reference a model must beat" in said
    assert "AMI and ARI" in said and "close to 0" in said
    # nothing of a classification's: no guess from the labels, nothing judged against it, no group
    for words in ("guesses from the labels", "judged against", "does not clearly beat", "group"):
        assert words not in said, words
    assert not FORBIDDEN.search(said), FORBIDDEN.search(said)
    # Left out: a classification's or a regression's models have no guess to beat; a clustering's comparisons have
    # no random clusters to check them with, never a reference.
    assert model_view.no_baseline_words(clustering=False) == (
        "No trivial baseline: nothing will say whether a model does better than a guess.")
    unticked = model_view.no_baseline_words(clustering=True)
    assert unticked.startswith("No trivial baseline: ") and "check" in unticked
    assert "do better" not in unticked and "beat" not in unticked


def test_the_baseline_words_name_the_one_this_study_holds_and_where_the_others_are():
    """The trivial baseline added for the study (``compose.floors_for``' first, ``DEFAULT_FLOORS``), in words,
    and the others under Add a model; with none held, all of them there."""
    floors = compose.floors_for("binary")
    assert floors == ["dummy_prior", "dummy_random"]
    words = view.baseline_words(floors, ["dummy_prior", "hgb"], level="participant")
    assert words == (
        "This study's trivial baseline: **Frequency of each group** (`dummy_prior`), which gives every window, and so "
        "every person, the same score, drawing nothing at random: the frequency of each group among the people it "
        "learned from, each person counted once. As everyone gets the same score, it tells no one apart. Also under "
        "**Add a model** ▸ *Trivial baseline*: **Random scores** (`dummy_random`), which gives every window "
        "a random score between 0 and 1, whatever its group; people are scored by the mean of their windows' scores.")
    assert "and so every recording session, the same score" in view.baseline_words(floors, ["dummy_prior"],
                                                                                    level="session")
    assert view.baseline_words(compose.floors_for("regression"), ["dummy_mean"]).startswith(
        "This study's trivial baseline: **Mean** (`dummy_mean`)")
    assert view.baseline_words(floors, []).startswith("Under **Add a model**")
    both = view.baseline_words(floors, floors)
    assert both.startswith("This study's trivial baselines:") and "Add a model" not in both
    assert view.baseline_words([], ["hgb"]) is None


def test_a_feature_set_offers_only_the_families_it_can_compute():
    """``classical.circadian_applies`` on the set's ``config.json``: a one-day set computes no daily rhythm, so
    its two families are left out, said in the sentence Explore says too, then where longer windows are chosen;
    a seven-day set offers all three; no config, all three."""
    families = list(compose.feature_families())
    circadian = design.circadian_families()
    assert set(circadian) == {"cosinor", "nonparametric"} and set(circadian) < set(families)
    offered, why = view.families_offered(families, circadian, ONE_DAY)
    assert offered == ["descriptive"]
    assert why == (
        "This feature set has no circadian features (stability, variability, amplitude, cosinor): they need windows of "
        "at least 5 days, and its windows are 1 day long. To use them, choose longer windows in step ③ of the Study "
        "design tab and compute their feature set on **Preprocess ▸ Features**.")
    assert view.families_offered(families, circadian, SEVEN_DAYS) == (families, None)
    assert view.families_offered(families, circadian, None) == (families, None)
    assert view.FAMILIES_MISSING == "which families of the feature set it reads"


def test_the_quality_measures_are_named_one_by_one_with_the_sets_own_thresholds():
    """Each column a ``window_qc`` source adds (``tabular.WINDOW_QC_FEATURES``, in its order) has its words; the
    thresholds are the set's; on a set too short for the rhythm, the last measure is the same for every window."""
    from riseup.models.data import tabular

    assert list(view.QUALITY_WORDS) == list(tabular.WINDOW_QC_FEATURES)
    assert view.QUALITY_LABEL == "Also each window's quality measures"
    words = view.quality_words(SEVEN_DAYS)
    assert words == (  # a short list, one measure per line
        "Adds these five measures to the features the model reads, each saying how much of the window was recorded "
        "and worn:\n"
        "- the hours worn for at least 50% of the hour\n"
        "- those hours as a share of the window's hours\n"
        "- the days with at least 16 hours of wear\n"
        "- how many of the day's 24 hours hold a value on at least one of those days\n"
        "- whether the window passed the checks its daily-rhythm features need")
    assert len(words.splitlines()) == 1 + len(view.QUALITY_WORDS)
    assert view.quality_words(ONE_DAY).endswith(
        "(never on this set, whose windows are too short for them, so the same for every window)")
    assert "the set's share" in view.quality_words(None)


def test_every_new_word_speaks_the_agreed_vocabulary():
    said = [view.KIND_QUESTION, *view.KIND_WORDS.values(),
            *view.kind_captions(list(view.KIND_WORDS), epoch_length_s=60), view.PLANNED_KINDS_WORDS,
            view.DEMOGRAPHIC_PROXY_WORDS,
            *(w for pair in view.MODEL_WORDS.values() for w in pair), view.QUALITY_LABEL,
            view.quality_words(ONE_DAY), view.DEMOGRAPHIC_BASELINE_WORDS, view.FAMILIES_MISSING,
            view.INPUTS_MISSING, view.TABLE_LOSS_WORDS, view.EARLY_STOPPING_HELP, *view.EARLY_STOPPING_WORDS.values(),
            view.demographic_help(compose.demographics_roles()), *view.NIGHT_STATISTIC_WORDS.values(),
            *(view.night_option(c) for c in compose.night_choices()[0]),
            view.baseline_words(compose.floors_for("binary"), []), model_view.GLOSSARY["trivial baseline"],
            *view.ROLE_WORDS.values()]
    for words in said:
        assert not FORBIDDEN.search(words), words
        assert "—" not in words, words
    assert view.ROLE_WORDS["reference"] == "trivial baseline"
    assert "standard practice in machine learning" in model_view.GLOSSARY["trivial baseline"]
    assert "**demographic baseline**" in view.DEMOGRAPHIC_BASELINE_WORDS


def test_a_model_with_nothing_to_read_yet_is_still_to_choose_and_a_chance_baseline_never_is():
    """No check runs before a model's input is chosen; the page says what is still to
    choose instead of the loader's refusal of a model reading nothing."""
    assert view.INPUTS_MISSING == "what it reads"
    assert view.inputs_missing("table", []) == view.INPUTS_MISSING
    assert view.inputs_missing("array", []) == view.INPUTS_MISSING
    assert view.inputs_missing("table", ["features:S"]) is None
    assert view.inputs_missing("array", ["enmo"]) is None
    assert view.inputs_missing(view.KIND_BASELINE, []) is None


def test_the_words_of_a_networks_early_stopping_and_a_table_models_training_say_the_model_selection_set():
    """The page says "the model-selection set", never "the selection data"; a table model's
    training said without "loss", which the page never introduces."""
    assert view.EARLY_STOPPING_WORDS == {"selection": "the selection metric, on the model-selection set (the default)",
                                         "loss": "the training loss, on the model-selection set"}
    assert "the model-selection set" in view.EARLY_STOPPING_HELP
    for words in (*view.EARLY_STOPPING_WORDS.values(), view.EARLY_STOPPING_HELP):
        assert "selection data" not in words
    assert view.TABLE_LOSS_WORDS == ("This model is trained the way its library trains it; a network's training "
                                     "options do not apply.")
    assert "loss" not in view.TABLE_LOSS_WORDS
    assert set(view.EARLY_STOPPING_WORDS) == set(design.early_stopping_choices())


def test_each_demographics_role_offers_only_the_columns_of_a_kind_it_reads_likely_ones_first():
    """The kinds are the participants file's own (``participant_column_kinds``), each role's kinds the
    library's (``compose.demographics_roles``, which the experiment's check holds); ``participant_id`` is never one."""
    roles = compose.demographics_roles()
    assert set(view.DEMOGRAPHIC_ROLE_WORDS) == set(roles) == set(view.DEMOGRAPHIC_HINTS)
    kinds = {"visit": "numeric", "age_at_onset": "numeric", "age": "numeric", "stage": "numeric",
             "visit_date": "datetime", "YearOfBirth": "numeric", "diagnosis": "categorical", "Gender": "text",
             "sex": "categorical", "smoker": "boolean"}
    offered = view.demographic_columns(kinds, roles, made_from=())
    assert offered["age"] == ["age", "age_at_onset", "visit", "stage", "YearOfBirth"]
    assert offered["birth_year"] == ["YearOfBirth", "visit", "age_at_onset", "age", "stage", "visit_date"]
    assert offered["sex"] == ["sex", "Gender", "diagnosis", "smoker"]
    assert view.demographic_columns({}, roles, made_from=()) == {role: [] for role in roles}
    assert view.demographic_help(roles) == (
        "Only columns of a kind each can be read from are offered, as the participants file describes them: age from "
        "numbers; year of birth from numbers or dates; sex from categories, true/false or text. The likeliest come "
        "first.")
    assert view.demographic_none_words("age", roles, kinds={}, made_from=()) == "No column of numbers"
    assert view.demographic_none_words("sex", roles, kinds={}, made_from=()) == (
        "No column of categories, true/false or text")


def test_the_column_a_label_file_was_made_from_is_offered_by_no_role_every_other_stays_and_the_page_says_so():
    """What the experiment's check would refuse is not offered. Removing it leaves the other
    columns, likely ones first; a list it empties says *other*; and the sentence is said only where something is
    withheld (a clustering's fit reads no label; a supplied file records no column)."""
    roles = compose.demographics_roles()
    kinds = {"age": "numeric", "visit": "numeric", "sex": "categorical", "site": "text"}
    offered = view.demographic_columns(kinds, roles, made_from=("sex",))
    assert offered["sex"] == ["site"] and offered["age"] == ["age", "visit"]
    assert view.demographic_columns(kinds, roles, made_from=("age",))["age"] == ["visit"]
    only = {"sex": "categorical"}
    assert view.demographic_columns(only, roles, made_from=("sex",))["sex"] == []
    assert view.demographic_none_words("sex", roles, kinds=only, made_from=("sex",)) == (
        "No other column of categories, true/false or text")
    assert view.demographic_none_words("age", roles, kinds=only, made_from=("sex",)) == "No column of numbers"
    assert view.demographic_words(("sex",)) == (
        "Age, sex or both. A model never reads the column its label file was made from, so that column is not listed: "
        "if the label was made from sex, the sex column is left out.")
    assert view.demographic_words(()) == "Age, sex or both."


def test_the_participant_column_kinds_are_the_files_own_and_never_say_who_or_when(tmp_path):
    """``participant_column_kinds`` reads the file and its dictionary as the check does (``column_kind``), leaving
    out the columns that say who and when."""
    import json

    import pandas as pd

    people = pd.DataFrame({"participant_id": ["sub-1", "sub-2"], "session_id": ["ses-1", "ses-1"],
                           "alter": [30.0, 40.0], "geschlecht": ["w", "m"], "born": pd.to_datetime(["1990-01-01"] * 2),
                           "raucher": [True, False], "ort": ["a", "b"]})
    people.to_parquet(tmp_path / "participants.parquet", index=False)
    (tmp_path / "participants.json").write_text(json.dumps({"geschlecht": {"Levels": {"w": "w", "m": "m"}}}),
                                                encoding="utf-8", newline="\n")
    assert model_view.participant_column_kinds(tmp_path) == {
        "alter": "numeric", "geschlecht": "categorical", "born": "datetime", "raucher": "boolean", "ort": "text"}
    assert model_view.participant_column_kinds(tmp_path / "nowhere") == {}


def test_a_night_sets_measures_and_summaries_are_named_in_words():
    """Each measure by its name in Explore's table of nights (``sleep.TABLE_COLUMNS``), without its unit,
    with its key; each summary in full (``windowing.nights.NIGHT_STATISTICS``)."""
    columns, statistics = compose.night_choices()
    assert set(view.NIGHT_STATISTIC_WORDS) == set(statistics)
    assert view.NIGHT_STATISTIC_WORDS == {"mean": "mean", "sd": "standard deviation", "n": "number of nights"}
    assert view.night_option("TST") == "Total sleep (TST)"
    assert view.night_option("WASO") == "Awake after falling asleep (WASO)"
    assert view.night_option("sleep_onset") == "Fell asleep (sleep_onset)"
    for column in columns:
        option = view.night_option(column)
        assert option.endswith(f" ({column})") and "(min" not in option and "(%" not in option, option


def test_a_setting_of_the_computer_is_never_asked_by_the_form():
    """``n_jobs`` sets how many processor cores a model uses; the form leaves it at its default."""
    import dataclasses

    assert view.COMPUTE_ONLY_SETTINGS == ("n_jobs",)
    rows = [{"name": "n_estimators"}, {"name": "n_jobs"}, {"name": "max_depth"}]
    assert [r["name"] for r in view.asked_settings(rows)] == ["n_estimators", "max_depth"]

    forest = [dataclasses.asdict(s) for s in design.settings("random_forest")]
    assert "n_jobs" in [r["name"] for r in forest]
    assert "n_jobs" not in [r["name"] for r in view.asked_settings(forest)]


def test_a_model_choosing_its_own_setting_names_the_score_in_full():
    """A clustering model choosing its hyperparameters by a label-free score says the score by its name."""
    from riseup.viz.views import models_view as view

    line = view.rung_line("kmeans", {"model": "kmeans", "sources": [], "selection": {"metric": "silhouette"}},
                          "learner")
    assert "its hyperparameters chosen by the silhouette" in line
    assert view.metric_option("silhouette") == "Silhouette"


def test_scores_depending_on_the_mix_of_groups_are_said_not_reported_but_may_still_choose():
    """A number chosen for each group: AUPRC, the Brier score and log loss can choose, never reported,
    with why: the study's share of each group is not a clinic's, and they change with it."""
    from riseup.experiments import design
    from riseup.viz.views import models_view as view

    flags = design.selection_prevalence("binary")
    assert flags["auroc"] is False and flags["auprc"] and flags["brier"] and flags["log_loss"]
    words = view.chosen_numbers_words(flags, representative=False, positive="patients")
    assert words == (
        "This study chose how many people to recruit in each group, so the share of *patients* in it is not their "
        "share in a clinic or the population. Area under the precision-recall curve (AUPRC), Brier score and log loss "
        "change with that share even when the model does not: a model guessing at random has an AUPRC close to the "
        "share of *patients* among the people evaluated. So these scores are not reported. They can still choose the "
        "best model, since every model is judged on the same mix.")
    assert "ROC" not in words.replace("AUPRC", "")
    assert view.chosen_numbers_words(flags, representative=True, positive="patients") is None
    assert view.chosen_numbers_words(design.selection_prevalence("regression"), representative=False,
                                     positive=None) is None
    # Without AUPRC among them, no example; with more than two groups, every group's share.
    no_auprc = view.chosen_numbers_words({"brier": True, "auroc": False}, representative=False, positive="patients")
    assert "guessing" not in no_auprc and no_auprc.endswith(
        "Brier score changes with that share even when the model does not. So this score is not reported. It can "
        "still choose the best model, since every model is judged on the same mix.")
    many = view.chosen_numbers_words(design.selection_prevalence("multiclass"), representative=False, positive=None)
    assert many == (
        "This study chose how many people to recruit in each group, so the share of each group in it is not its share "
        "in a clinic or the population. Log loss changes with those shares even when the model does not. So this "
        "score is not reported. It can still choose the best model, since every model is judged on the same mix.")


def test_times_of_day_in_a_night_set_say_how_they_are_averaged():
    """Bedtime, wake time and the midpoint are averaged as hours after noon (``windowing.nights.clock_hours``)."""
    from riseup.viz.views import models_view as view

    words = view.night_clock_words(["TST", "sleep_onset", "wake_time"])
    assert words.startswith("Times of day (") and "hours after noon of the night's date" in words
    assert "23:30 counts as 11.5 and 07:00 the next morning as 19" in words
    assert view.night_clock_words(["TST", "WASO"]) is None


def test_the_demographics_pickers_always_say_which_column_to_choose_and_why_not_one_recorded_for_the_illness():
    """One sentence under the pickers, on every dataset and whatever the label,
    naming no column of any dataset (the page cannot tell such a column by its name, so it refuses nothing)."""
    assert view.DEMOGRAPHIC_PROXY_WORDS == (
        "Choose the column that records the person's sex (or age). A column recorded because of the illness, such as "
        "a diagnosis, a rating-scale score or the care setting, can give the label away, and the model would then "
        "look better than it is.")
    assert "`" not in view.DEMOGRAPHIC_PROXY_WORDS and "\u2014" not in view.DEMOGRAPHIC_PROXY_WORDS
