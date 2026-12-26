"""``riseup.viz.views.foundation``: every sentence, refusal and card line of a foundation model, from its facts.

On the catalogue's real cards and facts (``foundation.catalogue``, ``foundation.base.facts``: no torch, no weights),
at the window shapes a study can take (the dashboard serves every dataset), on invented measures: a week of hours,
168 values per measure (every model but PAT reads it: PAT reads one value a minute only), a day of minutes, 1,440
(Chronos-2 reads it, MantisV2 resamples it, MOMENT is not offered, and PAT reads it where the dataset holds a
movement measure), and a week of minutes, 10,080 (where MantisV2 and PAT are offered).

What PAT is offered on is decided by the root's resolution and measures alone, never its name: pinned on an hourly
root (``data/AoU``, where present) and on the synthetic stranger root, minute recordings without movement
(``tests/viz/_fixtures.py``).
"""

from __future__ import annotations

import dataclasses
import pathlib
import re

import pytest

from riseup.experiments import compose
from riseup.models.foundation import base, catalogue
from riseup.viz.views import foundation as view
from riseup.viz.views import models_view

HOURLY_WEEK, MINUTE_DAY, MINUTE_WEEK = 168, 1440, 10080
#: The measures a dataset holds in these tests (what the page measures with ``sweepable_signals``).
MEASURES = ("steps", "hr_avg")
#: Each study shape's resolution: an hourly week, or a day or a week of minutes.
EPOCH_OF = {HOURLY_WEEK: 3600, MINUTE_DAY: 60, MINUTE_WEEK: 60}
#: Each target kind's readout learner, as the page hands them in (``compose.READOUT_FIXED``).
READOUTS = {kind: fixed[0] for kind, fixed in compose.READOUT_FIXED.items()}
FORBIDDEN = re.compile(r"\b(outcomes?|targets?|class|classes|predict\w*|rungs?|floors?|embeddings?)\b", flags=re.I)


def _models() -> dict[str, view.Model]:
    return {key: view.model_from(key, dataclasses.asdict(catalogue.card_for(key)), base.facts(key),
                                 dataclasses.asdict(catalogue.weights_for(key)), by_hand=catalogue.BY_HAND.get(key))
            for key in catalogue.EMBEDDERS.keys()}


def _too_long(key: str, slots: int) -> bool:
    """The library's one rule, as the dashboard asks it (``cache.foundation_too_long``)."""
    days, per_day = (7, 24) if slots == HOURLY_WEEK else (1, 1440) if slots == MINUTE_DAY else (7, 1440)
    return base.series_length_problem(key, base.max_series_length(key), window_len=days,
                                      epochs_per_day=per_day) is not None


MODELS = _models()


def test_a_model_is_its_card_its_facts_and_its_weights_restated_nowhere():
    for key, model in MODELS.items():
        card, facts, weights = catalogue.card_for(key), base.facts(key), catalogue.weights_for(key)
        assert (model.name, model.maker, model.parameters, model.trained_to) == (card.name, card.maker,
                                                                                 card.parameters, card.trained_to)
        assert (model.width, model.max_series_length, model.resamples_to, model.gaps, model.gap_edges, model.channels,
                model.rescales, model.rescales_by) == (facts["width"], facts["max_series_length"],
                                                       facts["resamples_to"], facts["gaps"], facts["gap_edges"],
                                                       facts["channels"], facts["rescales"], facts["rescales_by"])
        assert (model.size_bytes, model.licence, model.code_licence) == (weights.size_bytes, weights.licence,
                                                                         weights.code_licence)
        assert view.option(model) == f"{card.name} ({key})"


def test_the_slots_are_the_studys_days_times_the_slots_of_a_day():
    assert view.slots_of(3600, 7) == HOURLY_WEEK and view.slots_of(60, 1) == MINUTE_DAY
    assert view.slots_of(30, 1) == 2880 and view.slots_of(60, 7) == MINUTE_WEEK


PATS = {"pat_small", "pat_medium", "pat_large"}
CHRONOS3 = {"chronos3_small", "chronos3_tiny"}
TIMESFM = {"timesfm_2p5"}


@pytest.mark.parametrize("slots, offered", [
    (HOURLY_WEEK, {"chronos2", *CHRONOS3, "mantis_v2", "moment_small", "moment_base", "moment_large", *TIMESFM}),
    (MINUTE_DAY, {"chronos2", *CHRONOS3, "mantis_v2", *PATS, *TIMESFM}),
    (MINUTE_WEEK, {*CHRONOS3, "mantis_v2", *PATS, *TIMESFM}),
])
def test_what_is_offered_follows_the_windows_and_says_what_would_unlock_the_rest(slots, offered):
    said = {key: view.not_offered_words(model, slots=slots, epoch_length_s=EPOCH_OF[slots],
                                        too_long=_too_long(key, slots), library_missing=False, measures=MEASURES, design_refusal=None)
            for key, model in MODELS.items()}
    assert {key for key, words in said.items() if words is None} == offered
    for key, words in said.items():
        if words is None:
            continue
        if MODELS[key].epochs_per_day not in (None, 86_400 // EPOCH_OF[slots]):  # PAT on hours: the resolution
            assert words == ("Not offered for these windows: it reads one value a minute, the resolution it was "
                             "trained on, and these windows have one value an hour. Build the tables at one value a "
                             "minute on **Preprocess**, from recordings that have it, and choose that resolution in "
                             "step ③ of the Study design tab."), key
            continue
        limit = f"{MODELS[key].max_series_length:,}"
        assert words == (f"Not offered for these windows: it reads at most {limit} values per measure and these "
                         f"have {slots:,}. Choose shorter windows in step ③ of the Study design tab, or build the "
                         "tables at a coarser resolution on **Preprocess**.")


def test_a_week_of_minutes_is_too_long_for_chronos_too():
    """Batch 2's note: 10,080 values exceed Chronos-2's 8,192, so the unlock covers it as it covers MOMENT."""
    assert "at most 8,192 values per measure and these have 10,080" in view.not_offered_words(
        MODELS["chronos2"], slots=MINUTE_WEEK, epoch_length_s=EPOCH_OF[MINUTE_WEEK], too_long=True, library_missing=False, measures=MEASURES, design_refusal=None)


def test_a_missing_library_is_said_with_its_unlock_after_the_windows():
    model = MODELS["chronos2"]
    assert view.not_offered_words(model, slots=HOURLY_WEEK, epoch_length_s=3600, too_long=False, library_missing=True,
                                  measures=MEASURES, design_refusal=None) == (
        "Chronos-2's library is not installed: add `riseup[foundation]` and restart the app.")
    assert view.not_offered_words(MODELS["moment_small"], slots=MINUTE_DAY, epoch_length_s=EPOCH_OF[MINUTE_DAY], too_long=True,
                                  library_missing=True, measures=MEASURES, design_refusal=None).startswith("Not offered for these windows")


def test_weights_not_here_are_downloaded_on_asking_or_left_to_the_data_owner():
    model = MODELS["mantis_v2"]
    local, governed = view.weights_words(model, governed=False), view.weights_words(model, governed=True)
    size = view._size(model.size_bytes)
    assert local.startswith(f"MantisV2's weights ({size}, on Hugging Face) are not on this computer.")
    # ⑤ has no Plan button: its checklist offers the download, and reading comes before the launch.
    assert "Step ⑤, *Check and launch*, offers to download them" in local and "planned" not in local
    assert local.endswith("MantisV2 then reads the windows, before the experiment is launched.")
    assert "published" not in local + governed  # a copy kept by RISE UP (PAT's) is not called published
    assert governed.endswith("RISE UP downloads nothing here; whether these weights may be fetched is the data "
                             "owner's decision.")
    assert view.download_label(model) == f"Download MantisV2 ({size})"


@pytest.mark.parametrize("target_kind, readout", [("classes", "logistic regression"), ("value", "ridge regression")])
def test_what_a_model_gives_and_what_is_trained_on_it(target_kind, readout):
    assert view.gives_words(MODELS["chronos2"], learner=READOUTS[target_kind]) == (
        f"Chronos-2 reads each window's measures and gives 768 numbers per measure. RISE UP then trains a {readout} "
        "on those numbers. Chronos-2 itself is not changed.")


def test_one_definition_of_the_readouts_words_and_one_name_for_a_readout():
    """The learners' words keyed by the learner (``compose.READOUT_FIXED``'s), read by every sentence; a readout's one
    name, which the list and the plan both give (``readout_line``, ``readout_what``)."""
    assert set(view.READOUT_WORDS) == set(READOUTS.values()) == {"logreg", "ridge"}
    assert view.readout_label("Chronos-2", "logreg") == "Chronos-2 with a logistic regression readout"
    assert view.readout_label("Chronos-2 and MantisV2", "ridge") == "Chronos-2 and MantisV2 with a ridge regression readout"
    assert view.readout_label("Chronos-2", None) == "Chronos-2 with a readout"


def test_the_group_is_offered_where_a_readout_reads_the_label():
    assert view.offered("classes", tuple(compose.READOUT_FIXED)) and view.offered("value", tuple(compose.READOUT_FIXED))
    assert not view.offered("none", tuple(compose.READOUT_FIXED))  # a clustering with no label: no readout
    assert not view.offered("classes", ())


def test_the_form_says_what_happens_to_the_measures_from_each_models_facts():
    chronos, mantis, moment = MODELS["chronos2"], MODELS["mantis_v2"], MODELS["moment_small"]
    assert view.unscored_window_words(chronos) == (
        "Chronos-2 gives no numbers for a window where a chosen measure was never recorded; that window is not "
        "scored, and Results says how many people this leaves without a score.")
    assert view.unscored_window_words(moment) == (
        "MOMENT-1-small gives no numbers for a window where a chosen measure was never recorded, or where no block of "
        "values it reads was recorded whole for one of them; that window is not scored, and Results says how many "
        "people this leaves without a score.")
    assert view.as_recorded_words(moment) == "Each measure goes to MOMENT-1-small as recorded; MOMENT-1-small rescales it itself."
    # MantisV2 reads each patch's raw level and spread as well, Chronos-3 each series' (RESCALES_INPUT False, from
    # their code).
    assert view.as_recorded_words(mantis) == (
        "Each measure goes to MantisV2 as recorded. Besides its shape, MantisV2 reads its level and spread, so the "
        "unit a measure is recorded in matters.")
    assert view.as_recorded_words(MODELS["chronos3_small"]) == (
        "Each measure goes to Chronos-3-small as recorded. Besides its shape, Chronos-3-small reads its level and "
        "spread, so the unit a measure is recorded in matters.")
    # TimesFM 2.5 is fed each measure less its first recorded value in the window (``facts["shifts_by"]``), so the
    # form says so rather than "as recorded"; no other model is.
    assert view.as_recorded_words(MODELS["timesfm_2p5"]) == (
        "Each measure goes to TimesFM 2.5 with its first recorded value in the window subtracted from all its values, "
        "so a measure that holds one value from the start is read as constant; TimesFM 2.5 rescales it itself.")
    assert {k for k, m in MODELS.items() if m.shifts_by is not None} == {"timesfm_2p5"}
    assert set(view.SHIFT_WORDS) == set(base.SHIFTS)
    # Of those not rescaling a series themselves, MantisV2 and Chronos-3 read it as recorded; PAT reads it standardised
    # across people.
    assert {k for k, m in MODELS.items() if not m.rescales and m.fitted_input is None} == {"mantis_v2", *CHRONOS3}
    assert {k for k, m in MODELS.items() if m.fitted_input is not None} == PATS
    assert view.gap_words(chronos) is None and view.gap_words(moment) is None  # told where values are missing
    # A model whose gaps are filled is said by its adapter's rule at a window's edges (``facts["gap_edges"]``), never
    # its name: MantisV2's holds both ends flat; TimesFM 2.5's leaves out the stretch before the first recorded value,
    # as padding its model reads as absent, and holds the end flat.
    assert view.gap_words(mantis) == (
        "MantisV2 cannot be told where values are missing, so RISE UP fills each gap first: a straight line between "
        "the recorded values on either side, the first recorded value held flat back to the window's start and the "
        "last held flat to its end.")
    assert view.gap_words(MODELS["timesfm_2p5"]) == (
        "TimesFM 2.5 can be told only that a series starts late, not where it has gaps, so RISE UP leaves out the "
        "stretch before the first recorded value, as if the series started there, and fills each later gap first: a "
        "straight line between the recorded values on either side, the last recorded value held flat to the "
        "window's end.")
    assert {k: m.gap_edges for k, m in MODELS.items() if m.gaps == "filled"} == {"mantis_v2": "held",
                                                                                 "timesfm_2p5": "start_left_out"}
    assert set(view.FILLED_GAP_WORDS) == set(base.GAP_EDGE_RULES)
    # The words say a straight line, the one rule the page sets (``compose.EMBEDDING_FIXED``): a second rule offered
    # there must change the words too, so it cannot leave the tab wrong without this failing.
    filled = [key for key, model in MODELS.items() if model.gaps == "filled"]
    assert filled and all(compose.EMBEDDING_FIXED[key]["gap_fill"] == "linear" for key in filled), filled
    assert "straight line across it" not in " ".join(view.FILLED_GAP_WORDS.values())
    assert view.measure_option("hr_avg") == "pulse rate (hr_avg)" and view.measure_option("odd_column") == "odd_column"


@pytest.mark.parametrize("slots, expected", [
    (HOURLY_WEEK, "These windows have 168 values per measure; MantisV2 reads 512, so RISE UP resamples each to 512 "
                  "first, as its authors do."),
    (MINUTE_DAY, "These windows have 1,440 values per measure; MantisV2 reads 512, so RISE UP resamples each to 512 "
                 "first, as its authors do: it keeps about one value in 3."),
    (MINUTE_WEEK, "These windows have 10,080 values per measure; MantisV2 reads 512, so RISE UP resamples each to 512 "
                  "first, as its authors do: it keeps about one value in 20."),
    (512, None),
])
def test_the_resample_is_said_with_how_far_the_studys_windows_shrink(slots, expected):
    assert view.resample_words(MODELS["mantis_v2"], slots=slots) == expected
    assert view.resample_words(MODELS["chronos2"], slots=slots) is None


@pytest.mark.parametrize("target_kind", ["classes", "value"])
def test_the_regularisation_is_said_read_only_with_its_six_values(target_kind):
    (setting, values), = compose.READOUT_FIXED[target_kind][1].items()
    said = view.regularisation_words(MODELS["chronos2"], setting=setting, values=values)
    assert said.startswith("The readout's regularisation strength is chosen from six values on the model-selection "
                           "set (")
    assert all(f"{v:g}" in said for v in values) and "memorising 768 numbers per measure" in said
    assert ("a smaller C regularises more" if setting == "C" else "a larger alpha regularises more") in said
    assert set(view.STRONGER) == {s for _, grid in compose.READOUT_FIXED.values() for s in grid}


@pytest.mark.parametrize("slots", [HOURLY_WEEK, MINUTE_DAY, None])
def test_every_model_has_a_complete_card(slots):
    labels = ["Made by", "Size", "Trained on", "Trained to", "Reads", "How RISE UP uses it here", "Licence"]
    assert set(view.TRAINED_TO_WORDS) == set(catalogue.TRAINED_TO)
    for key, model in MODELS.items():
        lines = view.card_lines(model, slots=slots, readouts=READOUTS)
        assert [label for label, _ in lines][:len(labels)] == labels
        assert all(text.strip() for _, text in lines)
        said = dict(lines)
        assert said["Trained to"] == view.TRAINED_TO_WORDS[model.trained_to]
        assert said["Trained on"] == model.trained_on and model.url in said["Made by"]
        assert f"{model.licence}" in said["Licence"] and "parameters" in said["Size"]
        assert ("This study's windows have" in said["Reads"]) == (slots is not None)
        assert ("Worth knowing" in said) == bool(model.worth_knowing)
        markdown = view.card_markdown(model, slots=slots, readouts=READOUTS)
        assert f"]({model.url})" in markdown and markdown.count("\n- **") == len(lines) - 1
    reads = dict(view.card_lines(MODELS["chronos2"], slots=MINUTE_DAY, readouts=READOUTS))["Reads"]
    assert reads == ("The chosen measures together, as one series of several measures; at most 8,192 values per "
                     "measure; it is told where values are missing; it rescales each series by its own mean and "
                     "spread, so a measure's unit changes nothing. This study's windows have 1,440 values per "
                     "measure.")
    assert dict(view.card_lines(MODELS["mantis_v2"], slots=None, readouts=READOUTS))["Reads"] == (
        "One measure at a time; any number of values per measure, each resampled to 512 first; it cannot be told "
        "where values are missing, so RISE UP fills each gap first: a straight line between the recorded values on "
        "either side, the first recorded value held flat back to the window's start and the last held flat to its "
        "end; besides the shape, it reads the level and spread as recorded, so a measure's unit matters.")
    # TimesFM 2.5: its gaps by its adapter's edge rule, and its rescaling patch by patch, by the running mean and
    # spread (``facts["rescales_by"]``), never "each series by its own mean and spread".
    assert dict(view.card_lines(MODELS["timesfm_2p5"], slots=None, readouts=READOUTS))["Reads"] == (
        "One measure at a time; at most 16,384 values per measure; it can be told only that a series starts late, "
        "not where it has gaps, so RISE UP leaves out the stretch before the first recorded value, as if the series "
        "started there, and fills each later gap first: a straight line between the recorded values on either side, "
        "the last recorded value held flat to the window's end; it rescales each block of values as it reads it, by "
        "the mean and spread of the values from the series' start to the block's end, so a measure's unit changes "
        "nothing.")
    assert {k for k, m in MODELS.items() if m.rescales_by == "running"} == {"timesfm_2p5"}
    assert {k for k, m in MODELS.items() if m.rescales_by == "series"} == {"chronos2", "moment_small", "moment_base",
                                                                           "moment_large"}
    assert set(view.RESCALE_WORDS) == set(base.RESCALINGS)
    assert dict(view.card_lines(MODELS["moment_large"], slots=None, readouts=READOUTS))["Size"].startswith(
        "385 million parameters")
    assert dict(view.card_lines(MODELS["mantis_v2"], slots=None, readouts=READOUTS))["Size"].startswith(
        "4.2 million parameters")
    assert dict(view.card_lines(MODELS["chronos2"], slots=None, readouts=READOUTS))["How RISE UP uses it here"] == (
        "Unchanged (frozen): RISE UP trains only a small model on the numbers it gives for each window, a logistic "
        "regression for groups or a ridge regression for a number. It is not fine-tuned on your data.")


def test_a_readout_in_the_list_and_the_plan_is_named_by_its_model():
    chronos = MODELS["chronos2"]
    assert view.readout_line(chronos, readout="logreg", channels=["steps", "hr_avg"]) == (
        "**Chronos-2 with a logistic regression readout** (`chronos2`): the numbers it gives for steps and pulse rate")
    assert view.readout_line(chronos, readout="ridge", channels=["hr_avg"], role_words="a permutation control",
                             key="chronos2_permuted") == (
        "**Chronos-2 with a ridge regression readout** (`chronos2_permuted`), a permutation control: the numbers it "
        "gives for pulse rate")
    plan = {"embeddings": {"chronos2": {"embedder": "chronos2"}},
            "rungs": [{"rung": "chronos2", "model": "logreg", "role": "learner", "inputs": ["embeddings:chronos2"],
                       "n_fits": 7, "search": "grid", "n_trials": 6},
                      {"rung": "dummy_prior", "model": "dummy_prior", "role": "reference", "inputs": [], "n_fits": 2,
                       "search": None, "n_trials": None}]}
    rows = models_view.plan_rungs(plan, MODELS)
    assert rows[0]["what it is"] == "Chronos-2 with a logistic regression readout (chronos2)"
    assert rows[1]["what it is"] == "Frequency of each group (dummy_prior), a trivial baseline"
    assert models_view.plan_rungs(plan)[0]["what it is"] == "Logistic regression (logreg)"  # no models given


def test_the_reading_step_says_what_must_be_read_and_what_could_not_be():
    chronos = MODELS["chronos2"]
    assert view.reading_needed_words(chronos, n_windows=1200, n_bytes=7_420_000, n_runs=1, n_runs_done=0) == (
        f"Chronos-2 must first read 1,200 windows (about {view._size(7_420_000)}; once only).")
    assert view.read_label(chronos) == "Let Chronos-2 read the windows"
    assert view.read_words(chronos, n_windows=36, n_runs=1) == "Chronos-2 has read the 36 windows."
    assert view.unscored_words(chronos, n_windows=36, n_not_read=0, by_measure={"hr_avg": 0}) is None
    some = view.unscored_words(chronos, n_windows=36, n_not_read=5, by_measure={"steps": 0, "hr_avg": 5})
    assert some == ("Chronos-2 could not read 5 of the 36 windows: a measure chosen for it was never recorded in them "
                    "(never recorded: pulse rate in 5). This model does not score them, and Results says how many "
                    "people this leaves without a score.")
    # MOMENT reads blocks of values: a window with no block of a measure recorded whole is unread too
    moment = view.unscored_words(MODELS["moment_small"], n_windows=36, n_not_read=5, by_measure={"hr_avg": 2})
    assert moment == ("MOMENT-1-small could not read 5 of the 36 windows: a measure chosen for it was never recorded "
                      "in them, or no block of values it reads was recorded whole (never recorded: pulse rate in 2). "
                      "This model does not score them, and Results says how many people this leaves without a score.")
    assert "block" not in some
    every = view.unscored_words(chronos, n_windows=36, n_not_read=36, by_measure={"hr_avg": 36})
    assert every.startswith("Chronos-2 could read none of the 36 windows") and "Remove that measure" in every
    assert view.governed_reading_words([chronos, MODELS["mantis_v2"]]).startswith(
        "Before the experiment, Chronos-2 and MantisV2 must read the windows, from a terminal")


def test_the_fourth_kind_is_offered_only_where_a_readout_reads_the_label():
    models = compose.models_for("binary")
    assert models_view.kinds_offered(models) == (models_view.KIND_BASELINE, "table", "array")
    with_fm = models_view.kinds_offered(models, foundation=True)
    assert with_fm == (models_view.KIND_BASELINE, "table", "array", view.KIND)
    assert models_view.KIND_WORDS[view.KIND] == "Foundation models for time series"
    captions = dict(zip(with_fm, models_view.kind_captions(with_fm, epoch_length_s=3600)))
    assert captions[view.KIND] == ("Networks already trained by others on many series, used unchanged. RISE UP trains "
                                   "only a small model, the *readout*, on what they produce for each window.")
    assert models_view.PLANNED_KINDS_WORDS == "No other kind of model is built for this analysis."
    assert models_view.STEP_WORDS["embed"] == "foundation models reading the windows"


def test_after_a_reading_the_page_says_the_experiment_is_still_to_launch():
    assert view.launch_now_words(["PAT-S"]) == "PAT-S has read the windows. Now press **Launch** to run the experiment."
    assert view.launch_now_words(["PAT-S", "Chronos-2"]).startswith("PAT-S and Chronos-2 have read the windows.")
    assert "Now press **Launch**" in view.launch_now_words([])


def test_a_reading_that_ran_out_of_memory_or_left_no_outcome_is_said_with_memory_first():
    from riseup.viz.views import machine as machine_view

    said = view.reading_out_of_memory_words(["Chronos-2"])
    assert said.startswith("The last reading of the windows (Chronos-2) stopped: ")
    assert machine_view.OUT_OF_MEMORY in said and said.endswith(view.READING_MEMORY_NEXT_STEP)
    assert view.reading_out_of_memory_words([]).startswith("The last reading of the windows stopped: ")
    vanished = view.reading_no_outcome_words()
    assert "ended without reporting how" in vanished and machine_view.NO_OUTCOME_CAUSES in vanished
    assert "close other programs" in view.READING_MEMORY_NEXT_STEP


def test_a_tiny_read_is_said_under_a_tenth_of_a_mebibyte():
    model = next(iter(MODELS.values()))
    said = view.reading_needed_words(model, n_windows=10, n_bytes=1_000, n_runs=1, n_runs_done=0)
    assert "(under 0.1 MB; once only)" in said and "0.0 MB" not in said


def test_every_sentence_speaks_the_page_vocabulary():
    said = [view.KIND_WORDS, view.KIND_CAPTION, view.LIBRARY_WORDS, *map(view.library_words, MODELS.values()),
            view.MEASURES_LABEL, view.READING_NOT_LAUNCH_WORDS,
            view.READING_HEADING, view.READING_LIVE_HEADING, view.READING_LIVE_WORDS, view.READING_STOP_WORDS,
            *view.TRAINED_TO_WORDS.values(), view.reading_failed_words(["Chronos-2"]),
            view.reading_out_of_memory_words(["Chronos-2"]), view.reading_no_outcome_words(),
            view.launch_now_words(["Chronos-2"])]
    for key, model in MODELS.items():
        for slots in (HOURLY_WEEK, MINUTE_DAY):
            said += [view.gives_words(model, learner="logreg"), view.unscored_window_words(model),
                     view.as_recorded_words(model), view.gap_words(model) or "", view.resample_words(model, slots=slots)
                     or "", view.weights_words(model, governed=False), view.weights_words(model, governed=True),
                     view.not_offered_words(model, slots=slots, epoch_length_s=EPOCH_OF[slots], too_long=model.max_series_length is not None,
                                            library_missing=True, measures=MEASURES, design_refusal=None),
                     view.reading_needed_words(model, n_windows=10, n_bytes=10, n_runs=1, n_runs_done=0),
                     view.unscored_words(model, n_windows=10, n_not_read=3, by_measure={"steps": 3}),
                     *[text for label, text in view.card_lines(model, slots=slots, readouts=READOUTS)
                       if label != "Made by"], view.readout_label(model.name, "logreg")]
    pat = MODELS["pat_small"]  # a model standardised across people, of one resolution and some measures
    said += [view.as_recorded_words(pat), view.not_offered_words(pat, slots=HOURLY_WEEK, epoch_length_s=3600,
                                                                 too_long=False, library_missing=False, measures=[], design_refusal=None),
             view.not_offered_words(pat, slots=MINUTE_DAY, epoch_length_s=60, too_long=False, library_missing=False,
                                    measures=["hr_avg"], design_refusal=None),
             view.reading_needed_words(pat, n_windows=10, n_bytes=10, n_runs=3, n_runs_done=1),
             view.read_words(pat, n_windows=10, n_runs=3),
             *[text for label, text in view.card_lines(pat, slots=MINUTE_DAY, readouts=READOUTS) if label == "Reads"]]
    for words in said:
        assert "\u2014" not in words, words
        # The models' own cards are the makers' words, kept; every sentence of RISE UP's avoids the retired words.
        if words not in {m.trained_on for m in MODELS.values()} | {m.worth_knowing for m in MODELS.values()}:
            assert not FORBIDDEN.search(words), words


def test_a_model_no_extra_can_bring_is_said_with_the_command_that_installs_it_by_hand():
    """MOMENT's library cannot come with ``riseup[foundation]`` (``catalogue.MOMENT_INSTALL``): the page names the
    command; every other model's library comes with the extra."""
    moment = MODELS["moment_small"]
    assert moment.by_hand == catalogue.MOMENT_INSTALL
    assert view.library_words(moment) == view.LIBRARY_BY_HAND_WORDS.format(name=moment.name,
                                                                           command=catalogue.MOMENT_INSTALL)
    chronos = MODELS["chronos2"]
    assert chronos.by_hand is None
    assert view.library_words(chronos) == view.LIBRARY_WORDS.format(name=chronos.name)


REPO = pathlib.Path(__file__).resolve().parents[2]


def _on_root(root, *, epoch_length_s: int, length: int) -> dict[str, str | None]:
    """What the Models tab says of each model on ``root``'s windows (``length`` days at ``epoch_length_s``), as
    ``render_add_foundation`` asks it: the measures measured on the root (``sweepable_signals``, what the page offers)
    and the library's one length rule; ``None`` where a model is offered. Nothing names the dataset."""
    from riseup.viz.views import preprocess as preprocess_view

    measures = list(preprocess_view.sweepable_signals(root, epoch_length_s=epoch_length_s))
    slots = view.slots_of(epoch_length_s, length)
    per_day = 86_400 // epoch_length_s
    return {key: view.not_offered_words(
        model, slots=slots, epoch_length_s=epoch_length_s, library_missing=False, measures=measures,
        too_long=base.series_length_problem(key, base.max_series_length(key), window_len=length,
                                            epochs_per_day=per_day) is not None, design_refusal=None)
        for key, model in MODELS.items()}


#: PAT on a dataset of another resolution: what would unlock it, in the page's words.
PAT_ON_HOURS = ("Not offered for these windows: it reads one value a minute, the resolution it was trained on, and "
                "these windows have one value an hour. Build the tables at one value a minute on **Preprocess**, from "
                "recordings that have it, and choose that resolution in step ③ of the Study design tab.")
#: PAT on a dataset holding none of the measures it reads.
PAT_WITHOUT_MOVEMENT = ("Not offered on this dataset: it reads only movement (enmo), steps, and this dataset holds "
                        "none of them at this resolution. It is offered on a dataset that does.")


def test_on_the_synthetic_all_of_us_root_every_model_but_pat_reads_its_weeks_of_steps_and_pulse_rate():
    """data/AoU, measured: hourly windows of a week, 168 values per measure, with steps and pulse rate. Every model
    reading any resolution is offered; PAT, reading one value a minute only, is listed with how to get minutes."""
    from riseup.viz.views import preprocess as preprocess_view

    root = REPO / "data" / "AoU"
    if not (root / "features" / "E3600_L7_S7_steps").exists():
        pytest.skip("needs the synthetic All of Us root, which the public tree leaves out")
    assert {"steps", "hr_avg"} <= set(preprocess_view.sweepable_signals(root, epoch_length_s=3600))
    said = _on_root(root, epoch_length_s=3600, length=7)
    assert {key for key, words in said.items() if words is None} == set(MODELS) - PATS
    assert {said[key] for key in PATS} == {PAT_ON_HOURS}  # steps are movement it reads: the resolution alone bars it


def test_on_the_stranger_root_pat_is_listed_with_the_measures_it_reads(tmp_path):
    """The synthetic stranger root (``tests/viz/_fixtures.py``): minutes of pulse rate and temperature, no
    accelerometer. PAT reads minutes but none of its measures is there; the others read pulse rate."""
    from tests.viz import _fixtures as fx

    root = fx.write_root(tmp_path / "stranger")
    said = _on_root(root, epoch_length_s=60, length=1)
    assert {key for key, words in said.items() if words is None} == {"chronos2", *CHRONOS3, "mantis_v2", *TIMESFM}
    assert {said[key] for key in PATS} == {PAT_WITHOUT_MOVEMENT}
    # Hourly epochs of the same stranger: the resolution is said first, before its measures.
    hourly = fx.write_root(tmp_path / "stranger_hours", epoch_length_s=3600)
    assert {_on_root(hourly, epoch_length_s=3600, length=7)[key] for key in PATS} == {PAT_ON_HOURS}


#: PAT under nested cross-validation choosing by cross-validation over the remaining folds: why, and what unlocks it.
PAT_UNDER_INNER_CV = ("Not offered while each round chooses its best model by cross-validation over the remaining "
                      "folds: PAT-S compares each value with the people in the training set, never with people a "
                      "choice is made on, and with this answer every person in the training set is one a choice is "
                      "made on in some round. Choose “On the next fold, as its model-selection set” in ①, or Hold-out "
                      "in step ⑤ of the Study design tab, to use it.")


def _design_refusal(key: str, protocol: str, inner: str | None) -> str | None:
    """The loader's one rule, as the dashboard asks it (``cache.foundation_design_refusals``)."""
    from riseup.models import experiment

    return experiment.fitted_input_refusal(base.facts(key)["fitted_input"], protocol=protocol, inner=inner,
                                           search_method=compose.readout_body("classes", key)["search"]["method"])


@pytest.mark.parametrize("protocol, inner, refused", [("nested_cv", "cv", PATS), ("nested_cv", "holdout", set()),
                                                      ("single_split", None, set())])
def test_a_design_refusing_a_model_fitted_on_people_is_said_by_the_loaders_rule(protocol, inner, refused):
    """Under cross-validation over the remaining folds every model standardised across people (PAT's three sizes, by
    their declared fitted input, never by name) is listed with its reason and the answer that unlocks it; on the next
    fold and under Hold-out it is offered. The rule is the loader's (``models.experiment.fitted_input_refusal``)."""
    from riseup.models import experiment

    assert set(view.DESIGN_REFUSAL_WORDS) == set(experiment.FITTED_INPUT_REFUSALS)
    said = {key: view.not_offered_words(model, slots=MINUTE_DAY, epoch_length_s=60, too_long=_too_long(key, MINUTE_DAY),
                                        library_missing=False, measures=["enmo", "hr_avg"],
                                        design_refusal=_design_refusal(key, protocol, inner))
            for key, model in MODELS.items()}
    offered = {"chronos2", *CHRONOS3, "mantis_v2", *PATS, *TIMESFM} - refused
    assert {key for key, words in said.items() if words is None} == offered
    assert {key for key in MODELS if MODELS[key].fitted_input is not None} == PATS
    if refused:
        assert said["pat_small"] == PAT_UNDER_INNER_CV
        assert {said[k] for k in PATS} == {PAT_UNDER_INNER_CV.replace("PAT-S", MODELS[k].name) for k in PATS}
    # The dataset's facts are said before the design: on hours, the resolution, whatever the answer in ①.
    assert view.not_offered_words(MODELS["pat_small"], slots=HOURLY_WEEK, epoch_length_s=3600, too_long=False,
                                  library_missing=False, measures=["steps"],
                                  design_refusal=experiment.FITTED_INPUT_INNER_CV) == PAT_ON_HOURS
    assert not FORBIDDEN.search(PAT_UNDER_INNER_CV) and "\u2014" not in PAT_UNDER_INNER_CV
    bayes = view.not_offered_words(MODELS["pat_small"], slots=MINUTE_DAY, epoch_length_s=60, too_long=False,
                                   library_missing=False, measures=["enmo"],
                                   design_refusal=experiment.FITTED_INPUT_NESTED_BAYES)
    assert bayes.startswith("Not offered with a Bayesian search under nested cross-validation") \
        and not FORBIDDEN.search(bayes)


def test_windows_longer_than_a_week_of_minutes_say_only_what_unlocks_them():
    """Fourteen days of minutes (20,160 values per measure): PAT, which reads one resolution, is told only to take
    shorter windows (a coarser resolution would refuse it on resolution instead); Chronos-2, which reads any, keeps
    both ways out."""
    slots = view.slots_of(60, 14)
    assert slots == 20_160
    pat = view.not_offered_words(MODELS["pat_small"], slots=slots, epoch_length_s=60, measures=["enmo"],
                                 too_long=_too_long_at("pat_small", 14, 1440), library_missing=False,
                                 design_refusal=None)
    assert pat == ("Not offered for these windows: it reads at most 10,080 values per measure and these have 20,160. "
                   "Choose shorter windows in step ③ of the Study design tab.")
    chronos = view.not_offered_words(MODELS["chronos2"], slots=slots, epoch_length_s=60, measures=["enmo"],
                                     too_long=_too_long_at("chronos2", 14, 1440), library_missing=False,
                                     design_refusal=None)
    assert chronos.endswith("Choose shorter windows in step ③ of the Study design tab, or build the tables at a "
                            "coarser resolution on **Preprocess**.")


def _too_long_at(key: str, days: int, per_day: int) -> bool:
    return base.series_length_problem(key, base.max_series_length(key), window_len=days,
                                      epochs_per_day=per_day) is not None


def test_a_model_already_in_the_experiment_that_the_design_refuses_is_said_in_the_same_words():
    """``design_refusal_words``: the list's warning beside a model added before ① was answered, and the add form's
    not-offered line, one wording; the warning ends with removing it."""
    from riseup.models import experiment

    pat = MODELS["pat_medium"]
    listed = view.design_refusal_words(pat, experiment.FITTED_INPUT_INNER_CV, in_experiment=True)
    assert listed == ("PAT-M cannot run while each round chooses its best model by cross-validation over the "
                      "remaining folds: PAT-M compares each value with the people in the training set, never with "
                      "people a choice is made on, and with this answer every person in the training set is one a "
                      "choice is made on in some round. Choose “On the next fold, as its model-selection set” in ①, "
                      "or Hold-out in step ⑤ of the Study design tab, or remove it.")
    offered = view.design_refusal_words(pat, experiment.FITTED_INPUT_INNER_CV, in_experiment=False)
    assert offered == PAT_UNDER_INNER_CV.replace("PAT-S", "PAT-M") == view.not_offered_words(
        pat, slots=MINUTE_DAY, epoch_length_s=60, too_long=False, library_missing=False, measures=["enmo"],
        design_refusal=experiment.FITTED_INPUT_INNER_CV)
    for key in experiment.FITTED_INPUT_REFUSALS:
        for in_experiment in (True, False):
            words = view.design_refusal_words(pat, key, in_experiment=in_experiment)
            assert not FORBIDDEN.search(words) and "\u2014" not in words
            assert words.endswith(", or remove it." if in_experiment else ", to use it.")


def test_pats_card_says_its_resolution_its_length_and_its_measures_from_its_facts():
    reads = dict(view.card_lines(MODELS["pat_large"], slots=None, readouts=READOUTS))["Reads"]
    assert reads.startswith("One measure at a time; one value a minute only, the resolution it was trained on; at most "
                            "10,080 values per measure (7 days); it is told where values are missing; each value is "
                            "compared with the mean and spread, at the same moment of the window, of the people in "
                            "the training set")
    # MAD is among the columns PAT may read (READS) but never a measure the page offers (preprocess.sweepable).
    assert reads.endswith("It reads only movement (enmo), steps.") and "mad" in MODELS["pat_large"].reads
    # A model of any resolution says none (Chronos-2's line is pinned whole above).
    assert "the resolution it was trained on" not in dict(view.card_lines(MODELS["chronos2"], slots=None,
                                                                         readouts=READOUTS))["Reads"]


def test_a_model_standardised_across_people_says_so_and_is_offered_only_its_measures():
    pat = MODELS["pat_small"]
    assert pat.fitted_input == "per_position_zscore" and pat.reads == ("enmo", "mad", "steps")
    assert view.as_recorded_words(pat) == view.FITTED_INPUT_WORDS.format(name="PAT-S")
    assert "rescales it itself" not in view.as_recorded_words(pat)
    assert view.as_recorded_words(pat).startswith("Each measure goes to PAT-S compared with the people in the "
                                                  "training set at the same moment of the window")
    reads = dict(view.card_lines(pat, slots=MINUTE_DAY, readouts=READOUTS))["Reads"]
    assert "compared with the mean and spread, at the same moment of the window, of the people in the training set" \
        in reads and "(the final model of a cross-validated experiment: from everyone)" in reads
    assert view.as_recorded_words(pat).endswith("from that round's training set (the final model of a cross-validated "
                                                "experiment: from everyone), never from people that round chooses or "
                                                "scores on.")
    assert reads.endswith(f"It reads only {view.measure_option('enmo')}, {view.measure_option('steps')}. This "
                          "study's windows have 1,440 values per measure.")
    assert view.measures_for(pat, ["enmo", "hr_avg", "steps"]) == ["enmo", "steps"]
    assert view.measures_for(MODELS["chronos2"], ["enmo", "hr_avg"]) == ["enmo", "hr_avg"]
    assert view.not_offered_words(pat, slots=MINUTE_DAY, epoch_length_s=EPOCH_OF[MINUTE_DAY], too_long=False, library_missing=False,
                                  measures=["enmo", "hr_avg"], design_refusal=None) is None
    said = view.not_offered_words(pat, slots=MINUTE_DAY, epoch_length_s=EPOCH_OF[MINUTE_DAY], too_long=False, library_missing=True, measures=["hr_avg"], design_refusal=None)
    assert said.startswith("Not offered on this dataset: it reads only") and "holds none of them" in said
    assert view.not_offered_words(MODELS["chronos2"], slots=MINUTE_DAY, epoch_length_s=EPOCH_OF[MINUTE_DAY], too_long=False, library_missing=False,
                                  measures=[], design_refusal=None) == "Not offered: this dataset holds no measure at this resolution."


def test_the_reading_step_counts_one_reading_per_training_set():
    pat = MODELS["pat_medium"]
    assert view.reading_needed_words(pat, n_windows=700, n_bytes=2_000_000, n_runs=6, n_runs_done=2) == (
        "PAT-M must first read 700 windows 6 times, once for each round's training set (about 2.0 MB in all): 2 "
        "of 6 done.")
    assert view.read_words(pat, n_windows=700, n_runs=6) == (
        "PAT-M has read the 700 windows, once for each of 6 training sets.")
    # One reading (Hold-out: one training set) and no measured rate (``embed_estimate.EMBED_RATES`` holds no PAT):
    # the windows and the size, and no time rather than a guess.
    assert view.reading_needed_words(pat, n_windows=250, n_bytes=300_000, n_runs=1, n_runs_done=0, seconds=None) == (
        f"PAT-M must first read 250 windows (about {view._size(300_000)}; once only).")


def test_a_model_reading_one_resolution_is_not_offered_on_another_with_what_would_unlock_it():
    """``EPOCHS_PER_DAY`` (PAT: one value a minute) on an hourly study: not offered, before planning, saying how to get
    windows it reads; offered at one value a minute."""
    pat = MODELS["pat_large"]
    assert pat.epochs_per_day == 1440 and MODELS["chronos2"].epochs_per_day is None
    said = view.not_offered_words(pat, slots=HOURLY_WEEK, epoch_length_s=3600, too_long=False, library_missing=True,
                                  measures=["steps"], design_refusal=None)
    assert said == ("Not offered for these windows: it reads one value a minute, the resolution it was trained on, and "
                    "these windows have one value an hour. Build the tables at one value a minute on **Preprocess**, "
                    "from recordings that have it, and choose that resolution in step ③ of the Study design tab.")
    assert view.not_offered_words(pat, slots=MINUTE_DAY, epoch_length_s=60, too_long=False, library_missing=False,
                                  measures=["steps"], design_refusal=None) is None
    assert view.not_offered_words(MODELS["chronos2"], slots=HOURLY_WEEK, epoch_length_s=3600, too_long=False,
                                  library_missing=False, measures=["steps"], design_refusal=None) is None
    assert "one value every 5 minutes" in view.not_offered_words(
        pat, slots=288, epoch_length_s=300, too_long=False, library_missing=False, measures=["steps"], design_refusal=None)


def test_reading_the_windows_is_never_said_as_the_launch():
    """A finished reading is never said as a finished experiment: the step says it is not the experiment, and
    the reading button that it saves first and launches nothing."""
    assert "not the experiment itself" in view.READING_NOT_LAUNCH_WORDS
    assert view.READING_NOT_LAUNCH_WORDS.endswith("press **Launch** to run the experiment.")
    assert view.read_saves_words("mine") == ("The button first saves the experiment as `mine`, then starts the "
                                             "reading. It does not launch the experiment.")
    assert "give this one a name" in view.READ_WAITS_SAVE_WORDS
