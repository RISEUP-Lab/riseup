"""What the Results tab shows of a recorded experiment, and its words. **Pure.**

The Results tab (``riseup.dashboard.tabs.results`` and its panes) reads what an experiment
found. This module holds its words and
its layouts: each function takes plain data -- a record's dict, a frame the library returned --
and gives back a frame shaped for a reader, or a sentence. It reads no file and imports neither
``models``, ``analysis`` nor ``experiments`` (``tests/dashboard/test_import_purity.py``): the
dashboard calls those and hands their results here, and a judgement that needs one of them is
``riseup.experiments.results``'s. The terms the tab explains once, where they first appear, are
``riseup.viz.views.model.GLOSSARY``'s.

What it decides, and why it is decided here:

- **which classes a ROC curve draws** (:func:`roc_classes`): the positive class alone when the
  task names one, otherwise one curve per class, one against the rest;
- **how a calibration curve starts** (:data:`CALIBRATION_BINS`, :data:`CALIBRATION_STRATEGY`):
  ten bins of equal size, which the reader can change;
- **how a model is named**: by its name in its experiment (the rung), in every table and sentence, the
  table of every model tried included (:func:`task_table`: the task view's ``rung``, never its registry key, so a
  permutation control is never named as its model), and never by a name parsed out of a directory; a readout
  of frozen foundation models by the name ``riseup.viz.views.readouts.names`` gives it (``names=``, from what
  its record says it read). The task view gives a model one row across experiments, so the other names it
  was tried under are said beside it (:func:`tried_as`, :data:`ALSO_TRIED_COLUMN`);
- **how a permutation control is shown in the results tables** (:func:`without_draws`): one row, the mean
  over its draws the results already hold (``<base>@seeds``, :data:`SEED_SUMMARY_SUFFIX`), its draws left
  out; their spread is the controls' own table;
- **which intervals a score is shown with** (:func:`with_across_parts`): the people interval the results hold, and,
  where a model's scores are the mean over held-out parts (:func:`shows_across_parts`), the interval across the parts
  beside it, Nadeau and Bengio's corrected interval, which the tab has ``experiments.results`` compute from the
  parts' values when the record is read; the caption says what each counts (:data:`POOLED_INTERVAL_WORDS`);
- **how a trial is shown** (:func:`trials_rows`): the values it tried of the settings searched, from the
  record, its score and whether it was chosen or tied, never the stored table's identifiers; a tie at the
  best score is said with how it was settled (:data:`TIE_WORDS`);
- **how the people holding more than one label are counted beside the result**
  (:func:`several_labels_words`): the record's own count (``several_states``), never a new one;
- **where the cut-off of the scores that need one came from** (:func:`cutoff_words`, :func:`cutoff_table`): the
  record's spec's threshold policy and the per-round cut-offs the record keeps (``thresholds``), never recomputed; a
  model a score has no value for, being undefined there, is named under it with its folds (:func:`undefined_words`),
  never left out unsaid;
- **where a result was scored** (:func:`scored_on_words`): a task set by the glossary's term
  (``split_use.SET_TERMS``: *the evaluation set*), in every table, caption and sentence; never its identifier;
- **how a metric is named** (:func:`metric_name`): in full, in the page's words, wherever the tab says one (its
  heading, the tables, the choice and its ties, the trials, an explanation's context), a
  per-group AUROC with its group; never by the registry's name;
- **how the choice is said** (:func:`choice_words`, :func:`choice_says`): under nested cross-validation with the
  average it was made on as the average and the model each round chose (:func:`per_round_words`), and the record's
  sentences on it in the page's words, never as the runner prints them;
- **how a kept model is said** (:func:`kept_words`, :func:`kept_evaluation_words`): from its record's facts, in the
  page's words, never the code's (*final round*, *rung*, *leaderboard (b)*), and the choice of its setting only where
  one was chosen (:func:`setting_chosen`);
- **how a model that could not be scored is said** (:func:`unscored_rungs`, :func:`unscored_banner`,
  :func:`reason_words`): from the record alone, each model once with its rounds, its reasons in the page's words
  and what follows: no results over the rounds, no kept model. :data:`REASON_TEMPLATES` copies the library's reason
  constants (``models.fit``, ``models.search``, ``models.apply``) because ``viz`` may not import ``riseup.models``
  (``tests/dashboard/test_import_purity.py``, ``test_viz_does_not_import_analysis_or_models``); a test holds each
  copy equal to its constant;
- **how a Describe clustering's numbers of clusters are compared** (:func:`criteria_reading`):
  one row per model with the number of clusters typed for it (the spec's own, :func:`typed_clusters`)
  beside the label-free criteria its round recorded, since Describe chooses nothing;
- **why a clustering's instant table against a label file shows no AMI and ARI** (:func:`agreement_withheld_words`):
  the reader's note (``experiments.readers.overlap_with``) in the page's words, pointing to a comparison where one
  can be made; which file gets none is the reader's rule, never decided here;
- **how a clustering compared with a label file afterwards is said** (a *cluster comparison*, its record read
  through ``experiments.readers.cluster_comparisons``): its label in the list (:func:`comparison_label`), who
  could be read and who each model read (:func:`funnel_words`, :func:`reading_words`), its AMI and ARI with the
  experiment's own choice first and marked and no best model marked (:func:`comparison_table`), under case-control
  what is shown instead (:func:`case_control_words`, :func:`shares_table`, :func:`odds_ratio_table`), and what is
  said beneath (:func:`comparison_notes`), each worded from the record's facts, never from the engine's sentences:
  a table one to one, never a number equal to 1, is what the page says of an AMI of 1 (:func:`one_to_one`).

Every count is exact: the app shows its user every number.
"""

from __future__ import annotations

import dataclasses
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing.outcomes import splits
from riseup.viz.views import model as model_view
from riseup.viz.views import split_use
from riseup.viz.words import plural

__all__ = [
    "AGREEMENT_ACROSS_PARTS",
    "AGREEMENT_ACROSS_PARTS_WORDS",
    "agreement_across_parts_words",
    "BASELINE_CHECK_CASE_CONTROL_WORDS",
    "CLASS_MIX_WORDS",
    "beside_tables",
    "class_mix_words",
    "overlap_reference",
    "ALREADY_KEPT_WORDS",
    "ANSWER_FIRST_WORDS",
    "BUSY_WORDS",
    "CHECK_FIRST_WORDS",
    "CHECK_HELP",
    "CHECK_LABEL",
    "ENRICHMENT_HEADING",
    "KEPT_LABEL",
    "LAST_RUN_WORDS",
    "NUMBERS_AS_TEXT",
    "ODDS_RATIO_COUNT_COLUMNS",
    "ODDS_RATIO_HEADING",
    "PART_COLUMN",
    "POOLED_INTERVAL_WORDS",
    "POOLED_PART",
    "REFERENCE_HELP",
    "REFERENCE_LABEL",
    "RUNNING_HEADING",
    "RUNNING_WORDS",
    "SHARES_HEADING",
    "STOP_WORDS",
    "WHO_IS_WHERE_HEADING",
    "plan_words",
    "AGREEMENT_WITHHELD_WORDS",
    "BASELINE_CHECK_WORDS",
    "CASE_CONTROL_WORDS",
    "CHOICE_COLUMN",
    "CHOICE_MARK",
    "CHOOSES_NOTHING_WORDS",
    "COMPARE_BUTTON",
    "COMPARE_HEADING",
    "COMPARE_WORDS",
    "CONTROL_NOT_COMPARED_WORDS",
    "ENRICHMENT_WORDS",
    "FEW_PEOPLE_WORDS",
    "IN_SAMPLE_WORDS",
    "KEPT_HEADING",
    "LABEL_FILE_MARKS",
    "LABEL_FILE_WORDS",
    "NO_COMPARISONS_WORDS",
    "NO_INTERVAL_WORDS",
    "NO_REPRESENTATIVE_GROUPING",
    "ODDS_RATIO_WORDS",
    "ONE_TO_ONE_WORDS",
    "OWN_LABELLING_WORDS",
    "SAMPLING_WORDS",
    "SHARES_WORDS",
    "SPAN_WORDS",
    "UNNAMED_GROUPING",
    "WHOLLY_IN_ONE_WORDS",
    "agreement_withheld_words",
    "case_control_words",
    "read_per_part",
    "comparison_label",
    "comparison_notes",
    "comparison_table",
    "enrichment_table",
    "few_people_words",
    "funnel_words",
    "label_file_words",
    "no_interval_words",
    "odds_ratio_table",
    "one_to_one",
    "own_labelling",
    "reading_words",
    "readings_of",
    "reference_of",
    "sampling_words",
    "shares_table",
    "side_words",
    "ALSO_TRIED_COLUMN",
    "DRAWS_WORDS",
    "FINAL_ROUND_WORDS",
    "NOTHING_CHOSEN_WORDS",
    "ONE_SETTING",
    "SEED_SUMMARY_SUFFIX",
    "SEED_SUMMARY_WORDS",
    "SETTING_COLUMN",
    "TASK_TABLE_WORDS",
    "TIE_ROUNDS_WORDS",
    "TIE_WORDS",
    "TRIAL_STATUS_WORDS",
    "tried_as",
    "without_draws",
    "CALIBRATION_BINS",
    "CALIBRATION_BIN_RANGE",
    "CALIBRATION_STRATEGY",
    "CHOICE_WORDS",
    "CLUSTERS_COLUMN",
    "DEPENDS_ON_USE",
    "DESCRIBE_CRITERIA_WORDS",
    "AGGREGATION_WORDS",
    "AUROC_SCALE",
    "BEST_MARK",
    "DIRECTION_WORDS",
    "FAILED_AT_SELECTION",
    "INNER_WORDS",
    "INTRO",
    "LEVEL_PLURALS",
    "LEVEL_WORDS",
    "CLUSTERING_MARKS_WORDS",
    "BEST_MARKS_WORDS",
    "INTERVAL_COLUMNS",
    "MARKS_WORDS",
    "NO_EXPERIMENT",
    "ONE_VS_REST_SEPARATOR",
    "OVERALL_ROW",
    "ONE_SET_WORDS",
    "OVERALL_ROW_WHERE",
    "TASK_COMMON_WORDS",
    "OVERALL_ROW_WORDS",
    "PER_GROUP_NAMES",
    "PROCEDURE_NAME",
    "REASON_TEMPLATES",
    "RANKS_BETWEEN_CHANCE_AND_PERFECT",
    "RANKS_ONLY",
    "ROLE_WORDS",
    "ROW_ROLE_WORDS",
    "SCORED_ON_WORDS",
    "Unscored",
    "WHY_COLUMN",
    "METRIC_NAMES",
    "NESTED_SELECTION_WORDS",
    "SCALE_WORDS",
    "SCORE_NAMES",
    "SILHOUETTE_SCALE",
    "absent_words",
    "agreement_table",
    "baseline_rows",
    "best_rows",
    "choice_says",
    "choice_words",
    "controls_table",
    "criteria_caption",
    "criteria_reading",
    "criteria_table",
    "cutoff_table",
    "cutoff_words",
    "describes",
    "detail_first",
    "experiment_label",
    "recorded_name",
    "recorded_options",
    "found_caption",
    "has_intervals",
    "headline_table",
    "held_out_words",
    "APPLIED_SCORING_HEADING",
    "APPLY_EXTERNAL_CHECK",
    "APPLY_HELD_OUT",
    "applied_scoring_words",
    "interval_words",
    "ratio_words",
    "is_listed",
    "kept_evaluation_words",
    "kept_words",
    "left_out",
    "calibration_not_drawn_words",
    "calibration_words",
    "CALIBRATION_NOT_DRAWN",
    "VOTE_AGGREGATIONS",
    "VOTE_CALIBRATION_NOT_DRAWN",
    "vote_calibration_words",
    "level_noun",
    "level_plural",
    "marks_words",
    "listed",
    "metric_heading",
    "metric_name",
    "scale_words",
    "objective_name",
    "task_shown",
    "without_empty_intervals",
    "one_set",
    "overall_row_words",
    "per_round_words",
    "p_value_words",
    "point_words",
    "reason_words",
    "positive_class",
    "protocol_words",
    "roc_classes",
    "roc_words",
    "scored_on_words",
    "search_words",
    "score_name",
    "selection_metric",
    "setting_chosen",
    "several_labels_words",
    "sizes_caption",
    "sizes_table",
    "task_representative",
    "task_table",
    "trials_rows",
    "typed_clusters",
    "undefined_words",
    "unscored_banner",
    "unscored_rungs",
    "ACROSS_PARTS_COLUMNS",
    "ACROSS_PARTS_KEY",
    "CONTROL_MIN_DRAWS",
    "CORRECTED_HIGH",
    "CORRECTED_LOW",
    "HEADLINE_READING",
    "HEADLINE_STRATA",
    "has_across_parts",
    "shows_across_parts",
    "with_across_parts",
]

#: The tab's one-line introduction.
INTRO: str = ("Read what an experiment found: which model won on the model-selection set, how well it does on people "
              "it never saw, whether it beats its trivial baseline and its controls, and the evidence behind each "
              "number.")

#: Said on a dataset holding no experiment record yet.
NO_EXPERIMENT: str = ("No experiment is recorded on this dataset yet. Ask a question on **Study design** and choose "
                      "the models that answer it on **Models**; the results appear here when the experiment "
                      "finishes.")

#: Each rung's role in an experiment (``models.experiment``'s ``reference``, ``learner``, ``control``), in words: a
#: reference reads no input, the page's *trivial baseline* (``viz.views.model.GLOSSARY``).
ROLE_WORDS: dict[str, str] = {"reference": "trivial baseline", "learner": "model", "control": "permutation control"}

#: Whose score one row is (a task's level), in words: the one a result describes, and the scored unit the Models tab
#: names (a person, a recording session, a visit); :data:`LEVEL_PLURALS` the same in the plural.
LEVEL_WORDS: dict[str, str] = {"participant": "person", "session": "recording session", "occasion": "visit"}
LEVEL_PLURALS: dict[str, str] = {"participant": "people", "session": "recording sessions", "occasion": "visits"}

#: Which way a metric is better (``analysis.metrics.registry.Metric.greater_is_better``), in words.
DIRECTION_WORDS: dict[t.Any, str] = {
    True: "higher is better",
    False: "lower is better",
    None: "read it against its ideal value: neither direction is better",
}

#: How a calibration curve starts: how many bins, the slider's bounds, and how people are put in them.
CALIBRATION_BINS: int = 10
CALIBRATION_BIN_RANGE: tuple[int, int] = (3, 20)
CALIBRATION_STRATEGY: str = "quantile"


def level_noun(level: t.Any) -> str:
    """One scored row's noun at ``level`` (a person, a recording session, a visit)."""
    return LEVEL_WORDS.get(str(level), "key")


def level_plural(level: t.Any) -> str:
    """:func:`level_noun` in the plural (people, recording sessions, visits): people where the level is not given."""
    return LEVEL_PLURALS.get(str(level), "people")


# --- (a) every model tried on the question ------------------------------------------------------------


#: How a nested cross-validation's rounds chose (its ``inner`` scheme), as the picker of experiments says it, after
#: Models ①'s answers (``models_view.INNER_WORDS``: on the next fold, or by cross-validation over the remaining folds).
INNER_WORDS: dict[str, str] = {"holdout": "each round choosing on the next fold",
                               "cv": "each round choosing by cross-validation over the remaining folds"}


def protocol_words(protocol: t.Any) -> str:
    """A protocol by the name Study design gives its design (``split_use.DESIGN_WORDS``: *Nested cross-validation*);
    one no design names, as recorded. **Pure.**"""
    design = split_use.design_of(protocol)
    return split_use.DESIGN_WORDS[design] if design else str(protocol)


#: What the picker of experiments says of one that chose no model (``experiments_view``'s ``chosen`` empty): a
#: descriptive experiment chooses nothing by design; any other found no model scored in every round.
NOTHING_CHOSEN_WORDS: dict[bool, str] = {True: "choosing nothing: it describes", False: "no model chosen overall"}


def recorded_name(record: t.Mapping[str, t.Any]) -> str:
    """The name an experiment was saved under: its task file's name without the extension, the one name Study design
    gives both its files (``spec_source``'s ``task``, ``../tasks/<name>.json``: ``experiments.specs.task_reference``);
    its record's id where the task was given inline or not at all. **Pure.**"""
    task = (record.get("spec_source") or {}).get("task")
    if isinstance(task, str) and task:
        name = task.replace("\\", "/").rsplit("/", 1)[-1]
        return name[:-len(".json")] if name.endswith(".json") else name
    return str(record.get("analysis_id"))


def recorded_options(records: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, str]:
    """Each recorded experiment (by its id) as a picker lists it: its name (:func:`recorded_name`), with its id beside
    it only where another experiment has the same name (one saved over and run again). **Pure.**"""
    names = {analysis_id: recorded_name(record) for analysis_id, record in records.items()}
    counts: dict[str, int] = {}
    for name in names.values():
        counts[name] = counts.get(name, 0) + 1
    return {analysis_id: name if counts[name] == 1 or name == analysis_id else f"{name} ({analysis_id})"
            for analysis_id, name in names.items()}


def experiment_label(view: pd.DataFrame, analysis_id: str, *, name: str | None = None,
                     across_detectors: str | None = None) -> str:
    """One experiment as the picker lists it: its name (``name``, :func:`recorded_options`; its id where none is
    given), its design and how its rounds chose, in words (:func:`protocol_words`, :data:`INNER_WORDS`), and what it
    chose (:data:`NOTHING_CHOSEN_WORDS` where nothing), with ``across_detectors`` after it where given: the label of a
    choice across detectors, which the caller passes for a novelty experiment (:func:`choice_words`). **Pure.**"""
    row = view.loc[view["analysis_id"] == analysis_id].iloc[0]
    inner = f", {INNER_WORDS.get(row['inner'], row['inner'])}" if isinstance(row["inner"], str) else ""
    chosen = row["chosen"]
    if isinstance(chosen, str) and chosen:
        what = f"chose {chosen}" + (f" ({across_detectors})" if across_detectors else "")
    else:
        what = NOTHING_CHOSEN_WORDS[split_use.design_of(row["protocol"]) == split_use.DESCRIBE]
    return f"{name or analysis_id}: {protocol_words(row['protocol'])}{inner}, {what}"


def _named(metrics: pd.Series) -> pd.Series:
    """A column of registry names as the page says them (:func:`metric_name`), a missing one left missing."""
    return metrics.map(lambda m: metric_name(m) if isinstance(m, str) else m)


def _with_bases(names: t.Mapping[t.Any, str] | None) -> dict[t.Any, str]:
    """``names`` (by rung, or by ``(analysis_id, rung)``) with each seeded rung's model under its own name too: a
    readout's draws are named ``<label> (<rung>@seed<k>)`` (``riseup.viz.views.readouts.names``), so its summary row
    and its row in the table of every model tried, which carry the rung without a seed, are named ``<label>
    (<rung>)``."""
    out = dict(names or {})
    for key, name in (names or {}).items():
        rung = key[1] if isinstance(key, tuple) else key
        base = _base_rung(rung)
        if base != str(rung) and name.endswith(f" ({rung})"):
            out.setdefault((key[0], base) if isinstance(key, tuple) else base, f"{name[:-len(rung) - 3]} ({base})")
    return out


def _model_names(rungs: pd.Series, names: t.Mapping[t.Any, str] | None, keys: pd.Series | None = None) -> pd.Series:
    """A column naming each model: its readout name where ``names`` holds one (looked up by ``keys``, the rung by
    default), the procedure's row by :data:`PROCEDURE_NAME`, its own name otherwise."""
    names = names or {}
    looked = rungs if keys is None else keys
    return pd.Series([names.get(k, PROCEDURE_NAME if r == OVERALL_ROW else r) for k, r in zip(looked, rungs)],
                     index=rungs.index, dtype=object)


#: The column of :func:`task_table` naming the other experiments and names a row's model was tried under.
ALSO_TRIED_COLUMN: str = "also tried as"

#: Said under the table of every model tried: why one model is one row, whatever it was called.
TASK_TABLE_WORDS: str = ("A model is one row however many experiments tried it, and under whatever name: the same "
                         "kind of model reading the same data is the same model, so its row is its best, and every "
                         "setting it tried counts in *settings tried*. Where it was tried under other names, *"
                         f"{ALSO_TRIED_COLUMN}* says them.")


def tried_as(records: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, list[tuple[str, str]]]:
    """Each model of a question (its ``learner``, the run tree's learner node) -> every ``(analysis_id, rung)`` it was
    tried as, in the order the records are given: from each record's ``overall_choice`` and ``described`` rungs, the
    ones ``analysis.leaderboard.task_view`` reads. **Pure.**"""
    out: dict[str, list[tuple[str, str]]] = {}
    for analysis_id, record in records.items():
        rungs = {**((record.get("overall_choice") or {}).get("rungs") or {}), **(record.get("described") or {})}
        for rung, info in rungs.items():
            learner = info.get("learner") if isinstance(info, t.Mapping) else None
            if learner is not None and (str(analysis_id), str(rung)) not in out.get(str(learner), []):
                out.setdefault(str(learner), []).append((str(analysis_id), str(rung)))
    return out


def task_table(task: pd.DataFrame, *, names: t.Mapping[tuple[str, str], str] | None = None,
               tried: t.Mapping[str, t.Sequence[tuple[str, str]]] | None = None,
               experiments: t.Mapping[str, str] | None = None,
               across_detectors: t.Mapping[str, str] | None = None) -> pd.DataFrame:
    """``analysis.leaderboard.task_view``'s rows as a reader sees them: one model's best per row. **Pure.**

    A model is named as the rest of the page names it: by its name in the experiment its row comes from (the task
    view's ``rung``; a permutation control by its own, never its model's), a readout of frozen foundation models by
    its name in ``names`` (keyed by the row's ``(analysis_id, rung)``: each experiment's record says what its rungs
    read); the score it was chosen by in the page's words (:func:`metric_name`). The task view gives a model one row
    across experiments (its ``learner``), so where ``tried`` (:func:`tried_as`) holds other names it was tried under,
    :data:`ALSO_TRIED_COLUMN` says them, ``name (experiment)``. An experiment is said by its name in ``experiments``
    (by its id: :func:`recorded_options`), its id where that holds none. ``across_detectors`` gives, by experiment id,
    the label of a choice across detectors, which the caller passes for a novelty experiment (:func:`choice_words`):
    its winner's ``its winner`` cell reads ``yes (<label>)``, so the choice across detectors is never shown unlabelled.
    """
    experiments = experiments or {}
    across = across_detectors or {}
    keys = pd.Series(list(zip(task["analysis_id"].astype(str), task["rung"].astype(str))), index=task.index,
                     dtype=object)
    names = _with_bases(names)
    out = pd.DataFrame({
        "model": _model_names(task["rung"].astype(object), names, keys if names else None),
        "is": task["role"].map(ROLE_WORDS).fillna(task["role"]),
        "design": task["protocol"].map(protocol_words), "chosen by": _named(task["target"]),
        "best score": task["score"],
        "settings tried": task["n_settings"],
        "in experiment": task["analysis_id"].map(lambda a: experiments.get(str(a), a)),
        "its winner": [(f"yes ({across[str(a)]})" if str(a) in across else "yes") if bool(chosen) else ""
                       for chosen, a in zip(task["chosen_overall"], task["analysis_id"])],
    })
    if tried:
        also = [", ".join(f"{names.get(other, other[1])} ({experiments.get(other[0], other[0])})"
                          for other in tried.get(str(learner), [])
                          if other != key)
                for learner, key in zip(task["learner"], keys)]
        if any(also):
            out.insert(1, ALSO_TRIED_COLUMN, also)
    return out


#: How the table of every model tried says a column every row shares (:func:`task_shown`), in this order.
TASK_COMMON_WORDS: dict[str, str] = {
    "in experiment": "in experiment `{}`", "design": "under {}", "chosen by": "with the choice made on {}",
}


def task_shown(table: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """The table of every model tried (:func:`task_table`) without the columns every row shares (the experiment, the
    design, the score chosen by: :data:`TASK_COMMON_WORDS`), and the sentence that says them once; unchanged, with
    ``None``, where every one of them varies. **Pure.**

    A question asked by one experiment holds one of each, and those columns, the widest, are what a laptop's width
    can spare: the model's name keeps its room."""
    common = [c for c in TASK_COMMON_WORDS if c in table.columns and len(table) and table[c].nunique(dropna=False) == 1]
    if not common:
        return table, None
    said = ", ".join(TASK_COMMON_WORDS[c].format(table[c].iloc[0]) for c in common)
    return table.drop(columns=common), f"Every model here was tried {said}."


# --- (b) what the experiment found ------------------------------------------------------------------------


#: What a nested cross-validation's rounds were each chosen on (the record's ``selection_data``, by inner scheme:
#: ``experiments.pipeline.SELECTION_DATA``'s ``nested_cv`` values), in the page's words, as one round's: said again
#: because ``viz`` may not import ``experiments``, and a test holds the keys equal.
NESTED_SELECTION_WORDS: dict[str, str] = {
    "each outer round's select part": "that round's model-selection fold",
    "each outer round's inner rounds (the chosen setting's mean over them)": (
        "a cross-validation over that round's remaining folds"),
}


def _nested(choice: t.Mapping[str, t.Any]) -> bool:
    """Whether a choice was made over several rounds (nested cross-validation), not one (hold-out)."""
    return len(choice.get("per_round") or []) > 1


def choice_words(choice: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None,
                 across_detectors: str | None = None) -> str:
    """The overall choice (the record's ``overall_choice``) in words, its score named in the page's words, a readout by
    its name in ``names`` (:func:`headline_table`'s). **Pure.**

    Under hold-out (one round), the model chosen, where, and its score there. Under nested cross-validation the choice
    is the model with the best score averaged over the rounds (``analysis.leaderboard.overall_choice``), and each
    round also chose on its own (the record's ``per_round``), which may differ: both are said
    (:func:`per_round_words`), and the score said is the average, never one round's.

    ``across_detectors``, where given, is said after the model chosen: the label of a choice across detectors, which
    the caller passes for a novelty experiment (``models.novelty.experiment.ACROSS_DETECTORS``, the one wording,
    handed in since this module imports no model code), so its overall choice is never read as its finding.
    """
    names = names or {}
    chosen = choice.get("chosen")
    said = names.get(chosen, chosen) if chosen else "nothing"
    if chosen and across_detectors:
        said = f"{said} ({across_detectors})"
    among = ", ".join(names.get(r, r) for r in choice.get("among") or [])
    metric = metric_name((choice.get("target") or {}).get("name") or "", markdown=True)
    if not _nested(choice):
        score = f", where its {metric} was {choice['score']:.3f}" if choice.get("score") is not None else ""
        return (f"**The choice**: {said} was chosen, on {_selection_words(choice['selection_data'])}{score}, among "
                f"{among}.")
    rounds = choice["per_round"]
    if chosen is None:
        lead = f"**The choice**: nothing was chosen, among {among}."
    else:
        each = NESTED_SELECTION_WORDS.get(str(choice.get("selection_data")), "that round's model-selection data")
        score = f": {choice['score']:.3f}" if choice.get("score") is not None else ""
        lead = (f"**The choice**: {said}, among {among}, for the best {metric} averaged over the {len(rounds)} rounds, "
                f"each read on {each}{score}.")
    return f"{lead} {per_round_words(choice, names=names)}"


def _rounds_list(rounds: t.Sequence[int]) -> str:
    """Rounds as a sentence lists them: ``round 4``, ``rounds 0 and 1``, ``rounds 0, 1, 2 and 3``."""
    said = [str(k) for k in rounds]
    if len(said) == 1:
        return f"round {said[0]}"
    return f"rounds {', '.join(said[:-1])} and {said[-1]}"


def per_round_words(choice: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None) -> str:
    """Which model each round of a nested cross-validation chose on its own (the record's ``per_round``), in a
    sentence: the overall choice first, then the others as the rounds first chose them, each with how many rounds and
    which. **Pure.**

    ``Round by round, each round choosing on its own: logreg in 4 of the 5 (rounds 0, 1, 2 and 3), dummy_prior in 1
    (round 4).`` A round that chose nothing (no model could be scored there) is said as *nothing*.
    """
    names = names or {}
    rounds = choice.get("per_round") or []
    by: dict[t.Any, list[int]] = {}
    for entry in rounds:
        by.setdefault(entry.get("chosen"), []).append(int(entry["outer_round"]))
    chosen = choice.get("chosen")
    order = ([chosen] if chosen is not None else []) + [c for c in by if c != chosen]

    def said(c: t.Any) -> str:
        return names.get(c, c) if c is not None else "nothing"

    n = len(rounds)
    if len(by) == 1 and chosen in by:
        return f"Round by round, each round choosing on its own: {said(chosen)} in all {n}."
    parts = []
    for i, c in enumerate(order):
        ks = by.get(c, [])
        count = (f"{len(ks)} of the {n}" if i == 0 else f"{len(ks)}") if ks else f"none of the {n}"
        parts.append(f"{said(c)} in {count}" + (f" ({_rounds_list(ks)})" if ks else ""))
    return f"Round by round, each round choosing on its own: {', '.join(parts)}."


def _selection_words(selection_data: t.Any) -> str:
    """Where a choice was made (the record's ``selection_data``) as a sentence says it: a task set by the glossary's
    term (``single_split``'s ``task_select``: *the model-selection set*), every other value, already words, as the
    record has it."""
    term = split_use.SET_TERMS.get(str(selection_data))
    return f"the {term}" if term else str(selection_data)


#: The rung name of the overall choice's row under nested cross-validation (``analysis.leaderboard.OVERALL_RUNG``),
#: said again because ``viz`` may not import ``analysis``; a test holds the two equal. The page never shows it: the
#: tables and sentences call that row :data:`PROCEDURE_NAME` and say what it is (:data:`OVERALL_ROW_WORDS`).
OVERALL_ROW: str = "overall_choice@rounds"

#: The procedure's row as the page names it, in its tables and its sentences: choosing a model, then testing it on
#: people it never saw, scored as a whole.
PROCEDURE_NAME: str = "the procedure: choose, then test"

#: What that row is, in a reader's words: each outer round's evaluation part scored by the model chosen in that round
#: (``leaderboard.overall_rows``), against the chosen model's own row, chosen on parts that are also its evaluation
#: parts, so optimistic in expectation though it may read lower on a given split (``leaderboard.overall_choice``).
OVERALL_ROW_WORDS: str = (f"The row **{PROCEDURE_NAME}** is the honest score of the whole procedure: in each round, "
                          "a model is chosen on that round's model-selection data, then tested on the people that "
                          "round held out, as it would be on new people. The chosen model's own row is a little "
                          "flattering, because it was picked after seeing these same results, though on a given "
                          "split it can also read lower.")


#: Added to :data:`OVERALL_ROW_WORDS` where some tables shown hold that row and others do not; ``{tables}`` names those
#: that do, by their metrics in the page's words.
OVERALL_ROW_WHERE: str = " That row is in the tables of {tables} only."


def overall_row_words(tables: t.Mapping[str, t.Iterable[str]]) -> str | None:
    """:data:`OVERALL_ROW_WORDS` where a table shown holds that row; ``None`` where none does, as under a single split,
    where the chosen model's own row is the choice's. **Pure.**

    ``tables`` maps each metric whose table is shown to the rungs of its rows as shown (``rung``), so a procedure row
    the results hold but no table shows (one with no value, kept only to count who went unscored) is never described.
    Where only some tables hold it (a criterion the fitted model reports itself, such as the silhouette, holds none),
    they are named (:data:`OVERALL_ROW_WHERE`).
    """
    holding = [metric for metric, rungs in tables.items() if OVERALL_ROW in {str(r) for r in rungs}]
    if not holding:
        return None
    if len(holding) == len(tables):
        return OVERALL_ROW_WORDS
    return OVERALL_ROW_WORDS + OVERALL_ROW_WHERE.format(
        tables=_and_list([metric_name(m, markdown=True) for m in holding]))


#: The record's sentences on the choice (``analysis.leaderboard.overall_choice``'s ``says``, which the runner prints
#: too) that the page says elsewhere in its own words, and so does not repeat: no permutation control
#: (``_render_controls``' line under the results), and under nested cross-validation what the choice's results are
#: (:data:`OVERALL_ROW_WORDS`). Matched by their start, the library's words; a test holds them to it.
_SAID_ELSEWHERE: tuple[str, ...] = (
    "no permutation control was run for this task",
    "the overall choice's performance is estimated by the procedure's row",
    # The same sentence as the records already written word it.
    "the overall choice's expected performance is the procedure's",
)

#: What the record's sentences on the choice name its data and its rungs by (``overall_choice``'s ``says``).
_SELECTION_DATA: str = "the selection data"


def _says_patterns(metric: str) -> list[tuple[re.Pattern, str]]:
    """The record's sentences on the choice, each as the library writes it (``analysis.leaderboard.overall_choice``),
    with the page's words for it: ``{name}`` fields are model names, ``{metric}`` the target's name in the page's
    words, ``{data}`` where the choice was made. A test runs every case of ``overall_choice`` through them."""
    m = re.escape(metric)
    seed = r"(?P<chosen>.+?) drawn with the experiment's seed (?P<seed>-?\d+)"
    return [
        (re.compile(r"^rung (?P<name>.+?) has no selection score in round (?P<round>\d+) \((?P<reason>.*)\): it does "
                    r"not compete there$"),
         "{name} could not be scored {where} ({reason}), so it did not compete{there}."),  # said once per model
        (re.compile(rf"^round (?P<round>\d+): a tie at {m} (?P<score>\S+) among (?P<tied>.+); {seed}$"),
         "In round {round}, {tied} tied at {metric} {score}; {chosen} was drawn at random, with the experiment's "
         "seed ({seed})."),
        (re.compile(rf"^a tie at {m} (?P<score>\S+) among (?P<tied>.+) on {_SELECTION_DATA}; {seed}$"),
         "{tied} tied{tied_on} at {metric} {score}{averaged}; {chosen} was drawn at random, with the experiment's "
         "seed ({seed})."),
        (re.compile(rf"^nothing was chosen overall: no competing rung was scored on {_SELECTION_DATA} in every "
                    r"round, so none has a mean over the rounds; each round chose among the rungs it could score, "
                    rf"and \(b\)'s row {re.escape(OVERALL_ROW)} scores that procedure$"),
         "Nothing was chosen overall: no model was scored on the model-selection data in every round, so none has an "
         f"average over the rounds. Each round chose among the models it could score, and the row *{PROCEDURE_NAME}* scores that "
         "procedure."),
        (re.compile(rf"^nothing was chosen: no competing rung could be scored on {_SELECTION_DATA}$"),
         "Nothing was chosen: no model could be scored on {data}."),
        (re.compile(rf"^no learner beat the chance floor: the rung chosen on {_SELECTION_DATA}, (?P<chosen>.+?) "
                    r"\((?P<model>[^()]+)\), reads no input$"),
         "No model beat the trivial baseline: the one chosen, {chosen}, reads neither the wearable data nor any "
         "other table."),
        (re.compile(r"^the rung chosen, (?P<chosen>.+?) \((?P<model>[^()]+)\), reads no input: every learner in the "
                    rf"choice \((?P<learners>.+)\) failed to be scored on {_SELECTION_DATA}, so none competed$"),
         "The model chosen, {chosen}, is a trivial baseline, reading neither the wearable data nor any other table: "
         "every other model ({learners}) failed to be scored {failed_where}, so none competed."),
        (re.compile(r"^the rung chosen, (?P<chosen>.+?) \((?P<model>[^()]+)\), reads no input: no learner competed$"),
         "The model chosen, {chosen}, is a trivial baseline, reading neither the wearable data nor any other table: "
         "no model reading wearable data competed."),
        (re.compile(r"^no chance floor was run for this task: .*$"),
         "No trivial baseline was run in this experiment, so nothing here says whether a model does better than a "
         "guess."),
    ]


def choice_says(choice: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None) -> list[str]:
    """The record's sentences on the choice (its ``overall_choice``'s ``says``) in the page's words. **Pure.**

    The record keeps the library's sentences, which the runner prints as they are; the page says each in its own
    words (:func:`_says_patterns`): a model for a rung, the trivial baseline for a chance floor, the model-selection
    set (or the rounds' model-selection folds) for the selection data, the score's name in full (:func:`metric_name`),
    each model by its name in ``names``. The two the page says elsewhere are left out (:data:`_SAID_ELSEWHERE`), and a
    sentence it does not know is shown as the record has it.
    """
    names = names or {}
    name = str((choice.get("target") or {}).get("name") or "")
    nested = _nested(choice)
    data = "the rounds' model-selection data" if nested else f"the {split_use.SET_TERMS[splits.TASK_SELECT]}"
    fields = {"metric": metric_name(name, markdown=True), "data": data,
              "averaged": " averaged over the rounds" if nested else "",
              "tied_on": "" if nested else f" on {data},",
              # Under nested cross-validation a model unscored in any round has no average, so does not compete.
              "failed_where": "in at least one round" if nested else f"on {data}"}

    def named(text: str) -> str:
        return ", ".join(names.get(r, r) for r in text.split(", "))

    patterns = _says_patterns(name)
    unscored_pattern, unscored_said = patterns[0]
    # A model not scored on the selection data is said once, at its first line, with every round it was not scored in
    # and its reasons in the page's words.
    unscored: dict[str, tuple[list[int], list[str]]] = {}
    for line in (str(line) for line in choice.get("says") or []):
        match = unscored_pattern.match(line)
        if match is not None:
            rounds_, reasons_ = unscored.setdefault(match["name"], ([], []))
            rounds_.append(int(match["round"]))
            plain = reason_words(match["reason"])
            if plain not in reasons_:
                reasons_.append(plain)
    n_rounds = len(choice.get("per_round") or [])
    out = []
    for line in (str(line) for line in choice.get("says") or []):
        if line.startswith(_SAID_ELSEWHERE):
            continue
        match = unscored_pattern.match(line)
        if match is not None:
            rung = match["name"]
            if rung not in unscored:
                continue  # said already, at its first line
            rounds_, reasons_ = unscored.pop(rung)
            if not nested:
                where, there = f"on {fields['data']}", ""
            elif len(set(rounds_)) == n_rounds and n_rounds > 1:
                where, there = f"in any of the {n_rounds} rounds", ""
            else:
                where, there = f"in {_rounds_list(sorted(set(rounds_)))}", " there"
            out.append(unscored_said.format(name=named(rung), where=where, reason="; ".join(reasons_), there=there))
            continue
        for pattern, words in patterns[1:]:
            match = pattern.match(line)
            if match is None:
                continue
            found = {k: (named(v) if k in ("name", "chosen", "tied", "learners") else v)
                     for k, v in match.groupdict().items()}
            line = words.format(**fields, **found)
            break
        out.append(line)
    return out


# --- a model that could not be scored --------------------------------------------------------------------------


#: The library's reasons a model, a setting or a round could not be scored or fitted, and a kept model applied to a
#: dataset was scored on nobody there, by the constant that writes each (``riseup.models.fit``,
#: ``riseup.models.search``, ``riseup.models.apply``), said again because ``viz`` may not import ``models``; a test
#: holds each equal to its constant. :func:`reason_words` says each in the page's words.
REASON_TEMPLATES: dict[str, str] = {
    "fit.TARGET_UNDEFINED_ON_KEYS": ("the model-reported target {target!r} is undefined on these keys (one cluster "
                                     "among them, or as many clusters as keys)"),
    "search.TARGET_NOT_FINITE": "the target {target!r} is not finite ({value!r}): the setting diverged",
    "fit.TARGET_NOT_FINITE": "the target {target!r} is not finite ({value!r})",
    "fit.DIVERGED": "model {key!r} diverged: {n} of its predictions on {what} are not finite",
    "fit.TOO_FEW_KEYS": "{n} fit key(s) cannot be split into {k} clusters",
    "fit.NOT_SCORED_ON_SELECTION": "the setting could not be scored on its selection data: {reason}",
    "fit.NOT_CHOSEN": ("no setting of model {key!r} could be scored on its selection data in this round ({n} tried), "
                       "so it has no model there: {reasons}"),
    "fit.NOT_FITTED": "model {key!r} could not be fitted on this round's data, so it has no model there: {reason}",
    "fit.FINAL_NOT_CHOSEN": ("it has no model in outer round(s) {rounds}, so it keeps no model: a final round is "
                             "fitted only for a rung with a model in every outer round, the rounds that estimate the "
                             "kept model's performance"),
    "search.NO_SUCCESSFUL_TRIAL": "the search at {path} has no successful trial among {n}: {reasons}",
    "apply.NOBODY_NESTED_CV": ("the kept model is nested_cv's final round, fitted on every part of the experiment's "
                               "people: its performance is estimated by the experiment's own outer rounds, each part "
                               "scored by a model that never saw it, so nobody here is scored"),
    "apply.NOBODY_DESCRIPTIVE": ("the kept model was fitted and read on the same people (descriptive): nobody here is "
                                 "scored"),
    "apply.NOBODY_UNSAID": ("the kept model's record (protocol {protocol!r}, round {role!r}) does not say which people "
                            "its experiment held out for evaluation, so nobody is scored"),
    "apply.NOBODY_SPLIT_UNREADABLE": ("the split the model was kept under, {split!r}, cannot be read here ({error}), "
                                      "so nobody is scored"),
    "apply.NOBODY_SPLIT_DIFFERS": ("split {split!r} in this dataset folder is not the one the model was kept under "
                                   "(its membership differs), so the people its experiment held out cannot be told "
                                   "here and nobody is scored"),
    "apply.NOBODY_UNLABELLED": "this dataset folder holds no labels of the kept task's kind: predictions only",
    "apply.NOBODY_RECORD_UNREADABLE": ("the kept model's record of purpose cannot be read here, so the people its "
                                       "experiment held out cannot be told and nobody is scored"),
    "apply.NOBODY_NONE_LABELLED": ("none of the people the kept model's experiment held out for evaluation is labelled "
                                   "here, so there is no score"),
}


def _settings_words(n: str) -> str:
    return "the one setting it tried" if n == "1" else f"none of the {n} settings it tried"


#: Each reason of :data:`REASON_TEMPLATES` in the page's words, from its fields (a nested ``reason`` or ``reasons``
#: already in the page's words; ``target`` named by :func:`metric_name`; ``units`` the people or sessions scored).
_REASON_WORDS: dict[str, t.Callable[[t.Mapping[str, str]], str]] = {
    "fit.TARGET_UNDEFINED_ON_KEYS": lambda f: (f"it put these {f['units']} all in one cluster, or each in a cluster of "
                                               f"their own, where the {f['target']} is undefined"),
    "search.TARGET_NOT_FINITE": lambda f: f"its {f['target']} came out as {f['value']}, not a number: it diverged",
    "fit.TARGET_NOT_FINITE": lambda f: (f"it gives no {f['target']}" if f["value"] == "None" else
                                        f"its {f['target']} came out as {f['value']}, not a number"),
    "fit.DIVERGED": lambda f: f"it diverged: {f['n']} of its predictions are not numbers",
    "fit.TOO_FEW_KEYS": lambda f: f"{f['n']} {f['units']} cannot be split into {f['k']} clusters",
    "fit.NOT_SCORED_ON_SELECTION": lambda f: f["reason"],
    "fit.NOT_CHOSEN": lambda f: (f"{_settings_words(f['n'])} could be scored: {f['reasons']}" if f["n"] != "1" else
                                 f"the one setting it tried could not be scored: {f['reasons']}"),
    "fit.NOT_FITTED": lambda f: f"it could not be fitted: {f['reason']}",
    "fit.FINAL_NOT_CHOSEN": lambda f: (f"it has no model in {'round' if f['rounds'].isdigit() else 'rounds'} "
                                       f"{f['rounds']}, so it keeps no model: a model is kept only when it has one in "
                                       "every round, the rounds that say how well it does"),
    "search.NO_SUCCESSFUL_TRIAL": lambda f: f"{_settings_words(f['n'])} could be scored: {f['reasons']}",
    "apply.NOBODY_NESTED_CV": lambda f: ("its model is the final one of a nested cross-validation, fitted on everyone "
                                         "in the experiment it was kept from, so nobody here is new to it: how well it "
                                         "does is what that experiment found, each part scored by a model that never "
                                         "saw it"),
    "apply.NOBODY_DESCRIPTIVE": lambda f: ("its model was fitted and read on the same people "
                                           f"({split_use.DESIGN_WORDS[split_use.DESCRIBE]}), so nobody here is new to "
                                           "it"),
    "apply.NOBODY_UNSAID": lambda f: ("the record of its model does not say whom the experiment it was kept from held "
                                      "out for evaluation"),
    "apply.NOBODY_SPLIT_UNREADABLE": lambda f: (f"the split it was kept under, {f['split']}, cannot be read here: "
                                                f"{f['error']}"),
    "apply.NOBODY_SPLIT_DIFFERS": lambda f: (f"the split {f['split']} here holds other people than when its model was "
                                             "kept, so whom it held out for evaluation cannot be told"),
    "apply.NOBODY_UNLABELLED": lambda f: "this dataset holds no labels for its question: it gives predictions only",
    "apply.NOBODY_RECORD_UNREADABLE": lambda f: ("the record of its model cannot be read here, so whom its experiment "
                                                 "held out for evaluation cannot be told"),
    "apply.NOBODY_NONE_LABELLED": lambda f: ("none of the people held out for evaluation in the experiment it was kept "
                                             "from is labelled here"),
}


def _template_pattern(template: str) -> re.Pattern:
    """A reason template as a pattern matching what it writes: each ``{field}`` (``{field!r}``: its ``repr``) a named
    group, matched as little as the text around it allows, the last one to the end."""
    out, last = [], 0
    for field in re.finditer(r"\{(\w+)(!r)?\}", template):
        out.append(re.escape(template[last:field.start()]))
        out.append(rf"(?P<{field[1]}>.*?)" if field.end() < len(template) else rf"(?P<{field[1]}>.*)")
        last = field.end()
    out.append(re.escape(template[last:]))
    return re.compile("^" + "".join(out) + "$", re.DOTALL)


def _unquoted(value: str) -> str:
    return value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"" else value


def reason_words(reason: t.Any, *, level: t.Any = None) -> str:
    """Why a model, a setting or a round could not be scored or fitted (a reason the record keeps), in the page's
    words. **Pure.**

    Each of the library's reasons (:data:`REASON_TEMPLATES`) is said by its words in :data:`_REASON_WORDS`, a reason
    nested in it (``reason``; ``reasons``, distinct and joined by ``"; "``) said the same way, the target by
    :func:`metric_name`, the keys as the people or sessions (``level``); a reason none of them writes is shown as the
    record has it.
    """
    text = str(reason)
    for key, template in REASON_TEMPLATES.items():
        match = _template_pattern(template).match(text)
        if match is None:
            continue
        fields = {k: _unquoted(v) for k, v in match.groupdict().items()}
        if "target" in fields:
            fields["target"] = metric_name(fields["target"])
        if "reason" in fields:
            fields["reason"] = reason_words(fields["reason"], level=level)
        if "reasons" in fields:
            fields["reasons"] = "; ".join(dict.fromkeys(reason_words(r, level=level)
                                                        for r in fields["reasons"].split("; ")))
        fields["units"] = LEVEL_PLURALS.get(str(level), "people")
        return _REASON_WORDS[key](fields)
    return text


@dataclasses.dataclass(frozen=True)
class Unscored:
    """One model that could not be scored on the selection data in some round, or keeps no model, as the record says.

    ``unscored_rounds``: the rounds it was not scored in on the selection data (the record's ``overall_choice``'s
    ``rungs``), each with its reason in the page's words in ``reasons`` (distinct); ``no_model_rounds``: the rounds it
    has no model in (a failed round, ``failed_at`` ``"selection"``); ``final_reason``: why it keeps no model (the final
    round's reason), or ``None``. A model with no model in some round has no results over the rounds (leaderboard (b)
    leaves it out) and keeps no model.
    """

    rung: str
    unscored_rounds: tuple[int, ...]
    reasons: tuple[str, ...]
    no_model_rounds: tuple[int, ...]
    final_reason: str | None

    @property
    def has_results(self) -> bool:
        return not self.no_model_rounds

    @property
    def keeps_model(self) -> bool:
        return not self.no_model_rounds and self.final_reason is None


#: A failed round's ``failed_at`` where a model could not be scored on its selection data (``models.experiment``).
FAILED_AT_SELECTION: str = "selection"


def unscored_rungs(record: t.Mapping[str, t.Any]) -> list[Unscored]:
    """Every model the record says could not be scored on the selection data in some round, has no model in some
    round, or keeps no model, in the order the record lists its models. **Pure.**

    Read from the record alone: its ``overall_choice``'s ``rungs`` (each round's ``status`` and ``reason``), its
    ``runs`` (a round ``state`` ``"failed"``: with ``failed_at`` ``"selection"``, a round with no model; without it,
    the final round, whose ``reason`` is why it keeps no model) and ``final_round``'s ``failed``. A record written
    before failed rounds were recorded says only what it holds.
    """
    level = ((record.get("units") or {}).get("task_spec") or {}).get("level")
    choice_rungs = (record.get("overall_choice") or {}).get("rungs") or {}
    final_failed = (record.get("final_round") or {}).get("failed") or {}
    order = list(dict.fromkeys([*(_base_rung(r) for r in record.get("runs") or {}), *choice_rungs]))
    out = []
    for rung in order:
        rounds, reasons = [], []
        for entry in (choice_rungs.get(rung) or {}).get("rounds") or []:
            if entry.get("status") != "ok":
                rounds.append(int(entry["outer_round"]))
                plain = reason_words(entry.get("reason"), level=level) if entry.get("reason") else None
                if plain and plain not in reasons:
                    reasons.append(plain)
        no_model, final = [], final_failed.get(rung)
        for name, entries in (record.get("runs") or {}).items():
            if _base_rung(name) != rung:
                continue
            for entry in entries or []:
                if entry.get("state") != "failed":
                    continue
                if entry.get("failed_at") == FAILED_AT_SELECTION:
                    no_model.append(int(entry["outer"]))
                elif final is None:
                    final = entry.get("reason")
        if rounds or no_model or final:
            out.append(Unscored(rung=rung, unscored_rounds=tuple(sorted(set(rounds))), reasons=tuple(reasons),
                                no_model_rounds=tuple(sorted(set(no_model))),
                                final_reason=None if final is None else reason_words(final, level=level)))
    return out


def unscored_banner(record: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None) -> str | None:
    """The warning above what an experiment found, where a model has no results over the rounds or keeps no model:
    each such model once, the rounds it could not be scored in on the model-selection data, and what follows
    (:func:`unscored_rungs`); ``None`` where every model has its results and its model. Why each could not be scored is
    said under the choice (:func:`choice_says`). **Pure.**"""
    names = names or {}
    nested = (record.get("spec") or {}).get("protocol") == "nested_cv"
    n_rounds = len((record.get("overall_choice") or {}).get("per_round") or [])
    lines = []
    for found in unscored_rungs(record):
        name = names.get(found.rung, found.rung)
        if found.no_model_rounds:
            if not nested:
                where = f"on the {split_use.SET_TERMS[splits.TASK_SELECT]}"
            elif len(found.no_model_rounds) == n_rounds and n_rounds > 1:
                where = f"on the model-selection data in any of the {n_rounds} rounds"
            else:
                where = f"on the model-selection data in {_rounds_list(found.no_model_rounds)}"
            if where.startswith("on the model-selection data in any"):
                lines.append(f"**{name}** could not be scored {where}, so it has no results below and keeps no "
                             "model.")
            else:
                lines.append(f"**{name}** could not be scored {where}, so it has no model there: it is left out of "
                             "the results below, and it keeps no model.")
        elif found.final_reason:
            lines.append(f"**{name}** keeps no model: {found.final_reason}.")
    if not lines:
        return None
    return ("**Not every model has results.** " + " ".join(lines) + " Why each could not be scored is said under "
            "**The choice**.")


def left_out(record: t.Mapping[str, t.Any]) -> frozenset[str]:
    """The models with no results over the rounds (a round with no model, :func:`unscored_rungs`), by name. **Pure.**

    Leaderboard (b) leaves them out, so the page leaves out every reading of them pooled over the rounds (a
    clustering's sizes, criteria and agreement), and says so (:func:`absent_words`)."""
    return frozenset(u.rung for u in unscored_rungs(record) if not u.has_results)


def is_listed(rung: t.Any, gone: t.Collection[str]) -> bool:
    """Whether a model's readings are shown: its name, without a seed, is not among ``gone`` (:func:`left_out`)."""
    return _base_rung(rung) not in gone


def listed(frame: pd.DataFrame, record: t.Mapping[str, t.Any], *, column: str = "rung") -> pd.DataFrame:
    """``frame`` without the rows of a model left out (:func:`left_out`), read from its ``column``. **Pure.**"""
    gone = left_out(record)
    if not gone or not len(frame):
        return frame
    return frame.loc[[is_listed(r, gone) for r in frame[column]]]


def absent_words(record: t.Mapping[str, t.Any], listed: t.Iterable[str], *,
                 names: t.Mapping[str, str] | None = None) -> str | None:
    """The models a list leaves out because they have no results over the rounds (:func:`unscored_rungs`), in a
    sentence said beside it; ``None`` where it leaves out none. **Pure.**"""
    names = names or {}
    shown = {_base_rung(r) for r in listed}
    absent = [names.get(u.rung, u.rung) for u in unscored_rungs(record) if not u.has_results and u.rung not in shown]
    if not absent:
        return None
    verb = "has" if len(absent) == 1 else "have"
    return (f"Not listed: {_and_list(absent)}, which {verb} no results: "
            f"{'it' if len(absent) == 1 else 'each'} could not be scored on the model-selection data in some round "
            "(above).")


#: What the found results say beneath their heading: the scores shown, and where to read them. A record whose spec
#: states no threshold policy reports only the metrics that need no threshold (``experiments.results.reported``).
_FOUND_CAPTION: str = ("Each model's score{interval}, on each set of people it was scored on, for every metric "
                       "the experiment reports{which}. The model-selection set is where the choice was made; the "
                       "evaluation set (or the held-out parts) says how well it does on people it never saw.{baseline}"
                       "{pooled}")

#: Said in :data:`_FOUND_CAPTION` where a table shown holds an interval and the scores are the mean over held-out
#: parts (``nested_cv``). Each part also trained the other rounds' models, so the parts' scores move together, and
#: the interval, which re-draws people within each part as if the parts were independent, is too narrow: most of all
#: near chance, where a nominal 95 % interval was measured to cover the truth about four times in five.
_NARROW_WORDS: str = (" Over the held-out parts this interval re-draws people only, and it is narrower than it should "
                      "be, most of all near chance, because each part also trained the other rounds' models.")

#: Said after :data:`_NARROW_WORDS` where a table shown holds the interval across the parts
#: (:data:`ACROSS_PARTS_COLUMNS`): Nadeau and Bengio's corrected resampled t interval, read from how the held-out
#: parts' scores spread, which counts the variation between training runs that the people interval leaves out. It is
#: usually the wider of the two, not always: it rests on the K parts' scores alone, a t interval on K - 1 degrees of
#: freedom whose own width varies a lot from study to study, so it comes out narrower now and then (with five parts,
#: about one study in ten).
_ACROSS_PARTS_WORDS: str = (" The interval across the parts beside it applies a standard correction for the overlap "
                            "between training sets (Nadeau and Bengio's): an approximation, not an exact interval. It "
                            "also counts how the score would move with another training run, so it is usually wider; "
                            "resting on the parts' own scores alone (K − 1 degrees of freedom for K parts), it can "
                            "also come out narrower.")

#: The fewest draws a permutation control is read on as more than weak (``analysis.permutation.MIN_DRAWS``): said
#: again because ``viz`` may not import ``analysis``; a test holds the two equal.
CONTROL_MIN_DRAWS: int = 20

#: Said last: whether a model beats chance is read from the draws of a permutation control, not from either interval.
_CHANCE_WORDS: str = (" Whether a model beats chance is read from a permutation control (the model trained on shuffled "
                      f"labels) of at least {CONTROL_MIN_DRAWS} draws.")

#: What :func:`found_caption` adds under ``nested_cv`` where the found tables show both intervals.
POOLED_INTERVAL_WORDS: str = f"{_NARROW_WORDS}{_ACROSS_PARTS_WORDS}{_CHANCE_WORDS}"

#: Said in :data:`_FOUND_CAPTION` only where a table shown holds a trivial baseline's row, and where one holds an
#: interval.
_BEATS_BASELINE: str = " A model worth having beats its trivial baseline there."
_WITH_INTERVAL: str = " with its interval"

#: The same for a clustering: its trivial baseline is a check, not a level to beat (:data:`CLUSTERING_MARKS_WORDS`), and
#: under Describe nobody is held out and nothing is chosen.
_CLUSTERING_FOUND_CAPTION: dict[bool, str] = {
    False: ("Each model's score{interval}, on each set of people it was scored on, for every metric the "
            "experiment reports{which}. The model-selection set is where the choice was made; the evaluation set (or "
            "the held-out parts) says how the clusters hold on people the model never saw.{pooled}"),
    True: ("Each model's score{interval}, on everyone, for every metric the experiment reports{which}: "
           "nobody is held out, and nothing is chosen."),
}


def _threshold_policy(record: t.Mapping[str, t.Any]) -> t.Mapping[str, t.Any] | None:
    return (((record.get("spec") or {}).get("metrics")) or {}).get("threshold_policy") or None


#: The unit aggregations that decide at the cut-off: ``riseup.analysis.aggregate``'s aggregators whose
#: ``needs_threshold`` is true, said again because ``viz`` may not import ``analysis``; a test holds the two equal.
VOTE_AGGREGATIONS: tuple[str, ...] = ("majority_vote",)


def _units_aggregation(record: t.Mapping[str, t.Any]) -> str | None:
    """The record's spec's ``level_aggregation.units``; ``None`` where it holds none (a novelty experiment)."""
    return (((record.get("spec") or {}).get("level_aggregation")) or {}).get("units")


def found_caption(record: t.Mapping[str, t.Any], *, clustering: bool, intervals: bool, baseline: bool,
                  across_parts: bool = False) -> str:
    """The caption under *What this experiment found*: every metric the experiment reports, those needing a threshold
    among them only where its spec states a threshold policy. A clustering's (``clustering``, the dashboard's reading
    of the record's task kind) says no trivial baseline is to be beaten, and under Describe that nothing is held out.
    It says the scores' interval only where a table shown holds one (``intervals``: :func:`has_intervals`), and the
    trivial baseline to beat only where a table shown holds its row (``baseline``). Where the scores are the mean over
    held-out parts (the spec's ``protocol`` is ``nested_cv``) and an interval is shown, a model's caption says the
    interval is too narrow and that chance is read from a permutation control; where a table shown also holds the
    interval across the parts (``across_parts``: :func:`has_across_parts`), it says what that one counts too: all of
    :data:`POOLED_INTERVAL_WORDS`. A clustering holding a permutation control (a rung whose role is ``control``) gets
    the same words, since the same interval sits beside the same kind of chance level; one holding none says the
    interval's caution and what the interval across the parts counts only where a table shown holds that interval,
    and nothing of a permutation control. **Pure.**"""
    if clustering:
        caption = _CLUSTERING_FOUND_CAPTION[describes(record)]
    else:
        caption = _FOUND_CAPTION
    pooled = intervals and _protocol(record) == "nested_cv"
    words = ""
    if pooled and clustering and "control" not in _rung_roles(record).values():
        words = f"{_NARROW_WORDS}{_ACROSS_PARTS_WORDS}" if across_parts else ""
    elif pooled:
        words = POOLED_INTERVAL_WORDS if across_parts else f"{_NARROW_WORDS}{_CHANCE_WORDS}"
    return caption.format(which="" if _threshold_policy(record) else " that needs no cut-off",
                          interval=_WITH_INTERVAL if intervals else "",
                          baseline=_BEATS_BASELINE if baseline else "", pooled=words)


def _protocol(record: t.Mapping[str, t.Any]) -> t.Any:
    return (record.get("spec") or {}).get("protocol")


#: The scores that count the results placed in each group (``analysis.metrics.classification``: the metrics reading a
#: decision): with two groups, at a cut-off between them; with more, at each result's most likely group, where
#: ``accuracy`` and ``balanced_accuracy`` keep their names and the per-group scores are averaged over the groups. By
#: their registry names, in the page's words. Any other metric is shown by its name.
SCORE_NAMES: dict[str, str] = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "precision": "precision",
    "recall": "sensitivity (recall)",
    "specificity": "specificity",
    "f1": "F1",
    "fpr": "false-positive rate",
    "fnr": "false-negative rate",
    "f1_macro": "F1 (averaged over the groups)",
    "precision_macro": "precision (averaged over the groups)",
    "recall_macro": "sensitivity (recall, averaged over the groups)",
}

#: Youden's J, the one objective of a chosen cut-off the metric registry does not hold (``analysis.thresholds.YOUDEN``).
_OBJECTIVE_NAMES: dict[str, str] = {"youden": "Youden's J (sensitivity + specificity − 1)"}

def score_name(metric: str) -> str:
    """A score counting the results placed in each group, in :data:`SCORE_NAMES`' words, or the registry's name.
    **Pure.** The page names every metric by :func:`metric_name`, which reads this."""
    return SCORE_NAMES.get(str(metric), str(metric))


#: Every other metric the tab reports, by its registry name, in full: the scores a choice may be made on
#: (``compose.selection_metrics``, ``compose.clustering_selection_metrics``: the registry's ``selectable`` metrics that
#: read scores) in the words Study design ⑥ already says them (``split_use``'s recruitment sentences) and the
#: registry's ``description``, and the regression's scores read beside them.
#: A clustering's label-free criteria are ``model.CRITERIA_WORDS``', the scores at a cut-off
#: :data:`SCORE_NAMES`' and a per-group AUROC :data:`PER_GROUP_NAMES`': :func:`metric_name` reads all four, one name
#: per metric.
METRIC_NAMES: dict[str, str] = {
    "auprc": "area under the precision-recall curve (AUPRC)",
    "auroc": "area under the ROC curve (AUROC)",
    "auroc_ovr_macro": "area under the ROC curve (AUROC), each group against the rest, averaged over the groups",
    "brier": "Brier score",
    "log_loss": "log loss",
    "concordance": "concordance (Harrell's C)",
    "mae": "mean absolute error",
    "mse": "mean squared error",
    "rmse": "root mean squared error",
    "r2": "R²",
    "skill": "skill (against the trivial baseline)",
    "mean_error": "mean error (the model's numbers minus those observed)",
    "calibration_slope": "calibration slope",
    "ami": "adjusted mutual information (AMI)",
    "ari": "adjusted Rand index (ARI)",
    "cluster_auroc": "cluster-score AUROC",
}

#: The metrics a task with more than two groups reports once per group (the registry's one-against-the-rest families,
#: ``auroc_ovr:<group>``), by family, in words: ``{group}`` is the group's name.
PER_GROUP_NAMES: dict[str, str] = {"auroc_ovr": "area under the ROC curve (AUROC), {group} against the rest"}

#: What separates such a metric's family from its group: ``analysis.metrics.registry.ONE_VS_REST_SEPARATOR``, said
#: again because ``viz`` may not import ``analysis`` (``tests/dashboard/test_import_purity.py``); a test holds the two
#: equal.
ONE_VS_REST_SEPARATOR: str = ":"


def metric_name(metric: str, *, markdown: bool = False) -> str:
    """A metric's name in full, in the page's words, wherever the page names one. **Pure.**

    :data:`METRIC_NAMES`' words, a label-free criterion's (``model.CRITERIA_WORDS``), a score at a cut-off's
    (:data:`SCORE_NAMES`), or a per-group metric's (:data:`PER_GROUP_NAMES`, its group in italics where ``markdown``);
    the registry's name only for a metric none of them names.
    """
    criteria = {name: label for name, (label, _) in model_view.CRITERIA_WORDS.items()}
    name = str(metric)
    family, _, group = name.partition(ONE_VS_REST_SEPARATOR)
    if group and family in PER_GROUP_NAMES:
        return PER_GROUP_NAMES[family].format(group=f"*{group}*" if markdown else group)
    return METRIC_NAMES.get(name) or criteria.get(name) or score_name(name)


#: A published rule of thumb for an area under the ROC curve, with its source: the one scale of discrimination the
#: field cites (the 0.5 to 0.7 band is not named by this edition).
AUROC_SCALE: str = ("**A published rule of thumb** (Hosmer and Lemeshow, *Applied Logistic Regression*, 2nd ed., 2000): "
                    "0.5 is chance, 0.7 to 0.8 acceptable, 0.8 to 0.9 excellent, 0.9 or more outstanding: a "
                    "convention for discrimination, not a judgement of clinical usefulness.")

#: A published rule of thumb for the average silhouette of a clustering, with its source.
SILHOUETTE_SCALE: str = ("**A published rule of thumb** (Kaufman and Rousseeuw, *Finding Groups in Data*, 1990): above "
                         "0.70 a strong structure, 0.51 to 0.70 a reasonable one, 0.26 to 0.50 a weak one that may be "
                         "artificial, 0.25 or less no substantial structure.")

#: Said of a score with no published scale that only orders the models scored on the same people.
RANKS_ONLY: str = "**No published scale**: it only ranks the models scored on the same people."

#: Said of a ranking score with no published scale, fixed at 0.5 by chance and at 1 by a perfect ranking: Harrell's C,
#: and the cluster-score AUROC, whose cluster is identified on the model-selection set, so Hosmer and Lemeshow's scale,
#: published for a model's own AUROC (:data:`AUROC_SCALE`), is not held to it.
RANKS_BETWEEN_CHANCE_AND_PERFECT: str = ("**No published scale**: 0.5 is chance and 1 a perfect ranking; between them "
                                         "it ranks the models.")

#: Said of a score counting the results placed in each group (:data:`SCORE_NAMES`): how good is good enough is the
#: study's to say.
DEPENDS_ON_USE: str = ("**No published scale**: what is good enough depends on what the result is for (finding cases "
                       "asks for sensitivity, confirming them for specificity) and on the cut-off.")

#: What each metric's number can be held to, by registry name: a published rule of thumb with its source, or, for every
#: other score, that it has none, with the anchors its definition fixes (chance, perfect, the trivial baseline). A
#: metric absent here and from :data:`SCORE_NAMES` and :data:`PER_GROUP_NAMES` is said nothing of.
SCALE_WORDS: dict[str, str] = {
    "auroc": AUROC_SCALE,
    "auroc_ovr_macro": AUROC_SCALE,
    "cluster_auroc": RANKS_BETWEEN_CHANCE_AND_PERFECT,
    "silhouette": SILHOUETTE_SCALE,
    "concordance": RANKS_BETWEEN_CHANCE_AND_PERFECT,
    "auprc": ("**No published scale**: a guess scores about the share of the group a high score points to; above that "
              "it ranks the models."),
    "brier": ("**No published scale**: 0 is perfect, and how low is good depends on how common the group is; it ranks "
              "the models."),
    "log_loss": ("**No published scale**: 0 is perfect, and how low is good depends on how common the group is; it "
                 "ranks the models."),
    "mae": "**No published scale**: in the number's own units; it ranks the models.",
    "mse": "**No published scale**: in the number's own units, squared; it ranks the models.",
    "rmse": "**No published scale**: in the number's own units; it ranks the models.",
    "mean_error": ("**No published scale**: in the number's own units; 0 means the model's numbers are neither too high "
                   "nor too low on average."),
    "r2": ("**No published scale**: 0 is no better than predicting everyone's mean and 1 perfect; what is good depends "
           "on the question and on how spread out the numbers are."),
    "skill": "**No published scale**: 0 is the trivial baseline and 1 perfect; above 0 the model beats the baseline.",
    "calibration_slope": ("**No published scale**: 1 is ideal; below 1 the model's numbers are too extreme, above 1 too "
                          "cautious."),
    "ami": "**No published scale**: 0 is the agreement chance gives and 1 perfect agreement; between them it ranks.",
    "ari": "**No published scale**: 0 is the agreement chance gives and 1 perfect agreement; between them it ranks.",
    "davies_bouldin": RANKS_ONLY,
    "calinski_harabasz": RANKS_ONLY,
    "log_likelihood": RANKS_ONLY,
}


def scale_words(metric: str) -> str | None:
    """What a metric's number can be held to, in a sentence said under its table: a published rule of thumb with its
    source (a model's own AUROC, the silhouette) or that it has none (:data:`SCALE_WORDS`; a score at a cut-off,
    :data:`DEPENDS_ON_USE`; a per-group AUROC, :data:`AUROC_SCALE`); ``None`` for a metric none of them knows.
    **Pure.**"""
    name = str(metric)
    family, _, group = name.partition(ONE_VS_REST_SEPARATOR)
    if group and family in PER_GROUP_NAMES:
        return AUROC_SCALE if family == "auroc_ovr" else None
    if name in SCALE_WORDS:
        return SCALE_WORDS[name]
    return DEPENDS_ON_USE if name in SCORE_NAMES else None


def objective_name(objective: str) -> str:
    """What a cut-off chosen on the model-selection set was made to make largest, in words. **Pure.**"""
    return _OBJECTIVE_NAMES.get(str(objective)) or score_name(objective)


def cutoff_words(record: t.Mapping[str, t.Any]) -> str | None:
    """Where the cut-off of the scores that need one came from (the record's spec's ``metrics.threshold_policy``), in
    a sentence; ``None`` where the spec states none. **Pure.**

    ``fixed``: the experiment's number. ``train_prevalence``: the share of the group a high score points to among the
    people (or sessions) each model learned from, per model and round. ``tuned``: chosen per model and round on its
    model-selection set, to make the objective largest; under ``single_split`` the threshold scores on the
    model-selection set (``task_select``), where it was chosen, are in sample.
    """
    policy = _threshold_policy(record)
    if not policy:
        return None
    spec = record.get("spec") or {}
    task = spec.get("task_spec") or {}
    group = f"*{task['positive_class']}*" if task.get("positive_class") else model_view.HIGH_SCORE_GROUP
    lead = "**The cut-off**: the scores that need one (sensitivity, specificity and the rest) are computed at"
    name = policy.get("policy")
    if name == "fixed" and _units_aggregation(record) in VOTE_AGGREGATIONS:
        noun = LEVEL_WORDS.get(str(task.get("level")), "person")
        return (f"**The cut-off**: {float(policy['value']):.3g}, the number the experiment gives, is compared with "
                f"each window's probability: a window at or above it votes for {group}, and a {noun} is counted in "
                f"{group} when at least half its windows do. So every score reads it, the AUROC too, which ranks "
                f"{level_plural(task.get('level'))} by their share of windows voting for {group}.")
    if name == "fixed":
        return (f"{lead} {float(policy['value']):.3g}, the number the experiment gives: a score at or above it "
                f"counts a {LEVEL_WORDS.get(str(task.get('level')), 'person')} in {group}.")
    if name == "train_prevalence":
        return (f"{lead} the share of {group} among the {level_plural(task.get('level'))} each model learned from, set for each model in each "
                "round (listed below).")
    if name == "tuned":
        in_sample = (" On the model-selection set, where it was chosen, they are in sample."
                     if spec.get("protocol") == "single_split" else "")
        return (f"{lead} a cut-off chosen for each model in each round on its model-selection set, to make "
                f"{objective_name(policy.get('objective'))} largest (listed below).{in_sample}")
    return f"{lead} a cut-off set by the policy {name!r}."


#: Where a ``descriptive`` experiment's results were scored (``models.schema.SCORED_SETS``' ``descriptive``: everyone
#: it fitted, read on the same people), as a table says it.
_EVERYONE: str = "everyone"


def scored_on_words(task_set: t.Any, *, fold: t.Any = None) -> str:
    """Where a result was scored, as a table's *scored on* column says it, never by the set's identifier. **Pure.**

    A task set (the results tables' ``task_set``, ``models.schema.SCORED_SETS``) by the glossary's term
    (``split_use.SET_TERMS``: ``evaluation set``); a union of them (``task_fit+task_select``, a per-person detector's
    selection data) by each one's term; ``descriptive`` as :data:`_EVERYONE`; a null (``nested_cv``, scored over the
    outer folds) as the held-out parts, or the one held-out part ``fold`` where it is given.
    """
    if task_set is None or (not isinstance(task_set, str) and pd.isna(task_set)):
        return "held-out parts" if fold is None else f"held-out part {fold}"
    if task_set == split_use.DESCRIPTIVE:
        return _EVERYONE
    return " and ".join(split_use.SET_TERMS.get(name, name) for name in str(task_set).split("+"))


def _the(where: str) -> str:
    """:func:`scored_on_words`' words as a sentence says them, after *on*: ``the evaluation set``, ``everyone``."""
    return where if where == _EVERYONE else f"the {where}"


#: How an experiment applying kept models records whom each was scored on (its record's ``scored_on``, each entry's
#: ``scoring``): copies of ``models.apply.HELD_OUT`` and ``models.apply.EXTERNAL_CHECK``, since ``viz`` may not
#: import ``models``; a test holds each equal to its constant. ``None`` is nobody.
APPLY_HELD_OUT: str = "held_out"
APPLY_EXTERNAL_CHECK: str = "external_check"

#: Said above :func:`applied_scoring_words`' sentences.
APPLIED_SCORING_HEADING: str = "**Whom each model was scored on**"


def applied_scoring_words(record: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None) -> list[str]:
    """Whom each model of an experiment that applies kept models was scored on, one sentence each, by its name in
    ``names`` (by the experiment's name for it); empty for any other experiment. **Pure.**

    From the record's ``scored_on`` (``models.apply.whom_scored``'s rule, recorded per model; its ``units`` list
    every labelled unit whoever was scored): a model kept on this dataset is scored on the evaluation set of the
    experiment it was kept from only (:func:`scored_on_words`), the people that experiment never fitted or chose on,
    with the count scored here; one kept on another dataset on everyone labelled here, an external check; one scored
    on nobody here says why (:func:`reason_words`).
    """
    entries = record.get("scored_on")
    if not isinstance(entries, t.Mapping):
        return []
    names = names or {}
    lines = []
    for rung, entry in entries.items():
        entry = entry or {}
        name = names.get(str(rung), str(rung))
        n = entry.get("n_people_scored")
        counted = "" if n is None or pd.isna(n) else f" ({plural(int(n), 'person', 'people')})"
        scoring = entry.get("scoring")
        if scoring == APPLY_HELD_OUT:
            lines.append(f"**{name}** was kept on this dataset, so it is scored on the "
                         f"{scored_on_words(splits.TASK_EVALUATE)} of the experiment it was kept from only{counted}: "
                         "the people that experiment never fitted or chose on. Everyone else here gets its predictions "
                         "but no score.")
        elif scoring == APPLY_EXTERNAL_CHECK:
            lines.append(f"**{name}** was kept on another dataset, so it is scored on everyone labelled "
                         f"here{counted}: an external check.")
        elif scoring is None:
            reason = entry.get("reason")
            lines.append(f"**{name}** is scored on nobody here"
                         + (f": {reason_words(reason)}." if reason else "."))
        else:
            lines.append(f"**{name}** is scored on {scoring}{counted}.")
    return lines


def cutoff_table(record: t.Mapping[str, t.Any]) -> pd.DataFrame | None:
    """The cut-off each model was scored at, per round (the record's ``thresholds``: ``train_prevalence`` and
    ``tuned``, ``models.schema.THRESHOLD_COLUMNS``), as a reader sees it; ``None`` where the record holds none (no
    policy, or ``fixed``, whose one number :func:`cutoff_words` says). **Pure.**"""
    rows = record.get("thresholds") or []
    if not rows:
        return None
    return pd.DataFrame({
        "model": [str(r.get("rung")) for r in rows],
        "scored on": [scored_on_words(r.get("task_set"), fold=r.get("fold")) for r in rows],
        "cut-off": [float(r.get("threshold")) for r in rows],
    })


def metric_heading(metric: str, *, on_everyone: bool | None, greater_is_better: bool | None,
                   is_selection: bool) -> str:
    """One reported metric's heading, the metric named in the page's words (:func:`metric_name`): on whom its rows were
    read, which way is better, and whether it chose."""
    whom = {True: "everyone scored", False: "the representative people", None: "no model has a value"}[on_everyone]
    chose = "; the choice was made on it (on the model-selection set)" if is_selection else ""
    return f"**Results on {metric_name(metric, markdown=True)}**: {whom}; {DIRECTION_WORDS[greater_is_better]}{chose}."


def undefined_words(undefined: t.Mapping[str, int]) -> str | None:
    """The models a reported score has no value for, said under its heading: each with the folds in which the score is
    undefined (``experiments.results.Reported.undefined``, a key ``"<rung> on <set>"`` said with the set in words,
    ``split_use.sets_in_words``); ``None`` where every model has its value. **Pure.**

    A score is undefined where its formula has nothing to divide by (precision where nobody is placed in some group),
    and no number stands in for it (``analysis.experiment``), so such a model has no row in the table.
    """
    if not undefined:
        return None
    each = [f"{split_use.sets_in_words(name)} (in {n} fold{'s' if n != 1 else ''})" for name, n in undefined.items()]
    listed = ", ".join(each[:-1]) + f" and {each[-1]}" if len(each) > 1 else each[0]
    return (f"No value for {listed}: the score is undefined there, for example precision where nobody is placed in "
            "some group, and no number stands in for it.")


#: What a results row is (its ``role``, ``models.schema.RESULT_ROLES``) as the results tables say it: a rung's role
#: (:data:`ROLE_WORDS`), and under nested cross-validation the procedure's row (:data:`OVERALL_ROW`).
ROW_ROLE_WORDS: dict[str, str] = {**ROLE_WORDS, "overall_choice": "each round's choice", "unmarked": ""}

#: Where a results row stands in the experiment's choice (its ``choice``, ``models.schema.RESULT_CHOICES``), in words:
#: under nested cross-validation the model the rounds' average chose is ``chosen_on_its_evaluation_parts`` on its own
#: row, the procedure's row being the one ``chosen`` (:data:`OVERALL_ROW_WORDS` says why).
CHOICE_WORDS: dict[str, str] = {
    "chosen": "chosen",
    "chosen_on_its_evaluation_parts": "chosen on the rounds' average",
    "not_chosen": "not chosen",
    "not_competing": "not competing",
    "no_choice": "nothing chosen",
    "unmarked": "",
}


#: The mark beside the best model of a results table (:func:`best_rows`).
BEST_MARK: str = "✓"

#: What the marks in the results tables mean, said once above them (:func:`best_rows`, :func:`baseline_rows`).
BEST_MARKS_WORDS: str = f"In each table, {BEST_MARK} and bold mark the best model on each set of people."
MARKS_WORDS: str = (f"{BEST_MARKS_WORDS} The shaded row "
                    "is the trivial baseline, which reads neither the wearable data nor any other table: it is never "
                    "ticked, even when it tops a score for a trivial reason (calling everyone a patient gives a "
                    "perfect sensitivity). A model worth having beats it.")

#: The same for a clustering, whose trivial baseline draws clusters at random: a check, not the level to beat, since
#: AMI and ARI are already corrected for chance.
CLUSTERING_MARKS_WORDS: str = (f"{BEST_MARKS_WORDS} The "
                               "shaded row is the trivial baseline, which assigns clusters at random and reads no "
                               "wearable data: a check, never ticked, and not a level to beat. Where AMI and ARI are "
                               "shown, they are already corrected for chance: 0 is chance, whatever the baseline "
                               "scores.")


def marks_words(*, clustering: bool, baseline: bool) -> str:
    """What the marks in the results tables mean: :data:`CLUSTERING_MARKS_WORDS` for a clustering, otherwise
    :data:`MARKS_WORDS`; only :data:`BEST_MARKS_WORDS` where no table shown holds a trivial baseline's row
    (``baseline``), as a clustering's whose baseline gives no score. **Pure.**"""
    if not baseline:
        return BEST_MARKS_WORDS
    return CLUSTERING_MARKS_WORDS if clustering else MARKS_WORDS

#: The rows that may be marked best: the models themselves. A trivial baseline can top one score for a trivial reason
#: (calling everyone a patient gives a perfect sensitivity), the procedure's row is no model, and a permutation
#: control is a check, so none of them is ever marked.
_MARKABLE_ROLES: frozenset[str] = frozenset({"learner"})


def best_rows(rows: pd.DataFrame, *, greater_is_better: bool | None) -> pd.Series:
    """Which of leaderboard (b)'s headline rows of one metric (:func:`headline_table`'s ``rows``) hold the best model:
    among the models (:data:`_MARKABLE_ROLES`), the best value on each set of people scored on, ties all marked.
    **Pure.**

    Nothing is marked where the metric has no better direction (``greater_is_better`` ``None``), and a row with no
    value never is.
    """
    marked = pd.Series(False, index=rows.index)
    if greater_is_better is None or not len(rows):
        return marked
    values = pd.to_numeric(rows["value"], errors="coerce")
    eligible = rows["role"].astype(str).isin(_MARKABLE_ROLES) & values.notna()
    groups = rows["task_set"].astype(object).where(rows["task_set"].notna(), "")
    for _, index in groups[eligible].groupby(groups[eligible]).groups.items():
        scores = values.loc[index]
        top = scores.max() if greater_is_better else scores.min()
        marked.loc[scores.index[np.isclose(scores.to_numpy(dtype=float), top, rtol=0, atol=1e-12)]] = True
    return marked


def baseline_rows(rows: pd.DataFrame) -> pd.Series:
    """Which headline rows are a trivial baseline's (role ``reference``, :data:`ROLE_WORDS`). **Pure.**"""
    return rows["role"].astype(str).eq("reference")


#: A model fitted under several seeds has a summary row in the results (``analysis.experiment.SEED_SUMMARY_SUFFIX``):
#: ``<base>@seeds``, the mean over its seeds, with no interval. Said again because ``viz`` may not import
#: ``analysis``; a test holds it equal.
SEED_SUMMARY_SUFFIX: str = "@seeds"

#: How a summary row (:data:`SEED_SUMMARY_SUFFIX`) is named after its model: a permutation control's seeds are its
#: draws.
SEED_SUMMARY_WORDS: dict[str, str] = {"control": "the mean over its draws", "learner": "the mean over its seeds"}

#: Said once above the results tables of an experiment with a permutation control (:func:`without_draws`).
DRAWS_WORDS: str = ("A permutation control is one row in each table: the mean over its draws, with no interval, "
                    "since how far the draws spread is not a confidence interval. Their spread, and whether they did "
                    "better than chance, are under **Permutation controls** below.")


def without_draws(rows: pd.DataFrame) -> pd.DataFrame:
    """Leaderboard (b)'s rows of one metric without a permutation control's draws: a control's rows ``<base>@seed<k>``
    are left out where its summary row ``<base>@seeds`` is there (:data:`SEED_SUMMARY_SUFFIX`), which
    :func:`headline_table` names. A model's own seeds are kept. **Pure.**"""
    rung = rows["rung"].astype(str)
    summarised = {r[:-len(SEED_SUMMARY_SUFFIX)] for r in rung if r.endswith(SEED_SUMMARY_SUFFIX)}
    draw = (rows["role"].astype(str).eq("control") & rung.str.contains("@", regex=False)
            & ~rung.str.endswith(SEED_SUMMARY_SUFFIX) & rung.map(_base_rung).isin(summarised))
    return rows.loc[~draw.to_numpy(dtype=bool)]


def headline_table(rows: pd.DataFrame, metric: str, *, names: t.Mapping[str, str] | None = None,
                   greater_is_better: bool | None = None) -> pd.DataFrame:
    """Leaderboard (b)'s headline rows of one metric (``analysis.leaderboard.headline``) as a reader sees them, what
    each row is and where it stands in the choice in words (:data:`ROW_ROLE_WORDS`, :data:`CHOICE_WORDS`).

    Each model is named by its name in the experiment (the table's ``rung``), under the column *model*, a readout of
    frozen foundation models by its name in ``names`` (``riseup.viz.views.readouts.names``, by rung): a row of the
    same table, its *people* fewer where it scored fewer; the score's column by the metric's name in the page's words
    (:func:`metric_name`). The first column, *best*, holds :data:`BEST_MARK` beside the best model on each set of
    people (:func:`best_rows`, by ``greater_is_better``).
    """
    best = best_rows(rows, greater_is_better=greater_is_better)
    model = _model_names(rows["rung"], names)
    rung = rows["rung"].astype(str)
    summary = rung.str.endswith(SEED_SUMMARY_SUFFIX).to_numpy(dtype=bool)
    if summary.any():
        names = _with_bases(names)
        model.loc[summary] = [
            f"{names.get(base, base)}, {SEED_SUMMARY_WORDS['control' if role == 'control' else 'learner']}"
            for base, role in zip(rung[summary].str[:-len(SEED_SUMMARY_SUFFIX)], rows["role"].astype(str)[summary])]
    return pd.DataFrame({
        "best": best.map({True: BEST_MARK, False: ""}),
        "model": model, "is": rows["role"].map(ROW_ROLE_WORDS).fillna(rows["role"]),
        "choice": rows["choice"].map(CHOICE_WORDS).fillna(rows["choice"]),
        "scored on": rows["task_set"].map(scored_on_words), metric_name(metric): rows["value"],
        # Numbers, so a score with no interval (a criterion the fitted model reports) shows empty cells, never None.
        "interval from": pd.to_numeric(rows["ci_low"], errors="coerce"),
        "to": pd.to_numeric(rows["ci_high"], errors="coerce"), "people": rows["n_participants"],
    })


#: Said above a results table whose rows were all scored on one set of people, whose column it then leaves out
#: (:func:`one_set`); ``{where}`` as a sentence says it (the held-out parts, everyone).
ONE_SET_WORDS: str = "Every row is scored on {where}."


def one_set(table: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """A results table (:func:`headline_table`) without its *scored on* column where every row holds the same set,
    with the sentence that says it (:data:`ONE_SET_WORDS`); unchanged, with ``None``, where the rows' sets differ (a
    hold-out's model-selection and evaluation sets). **Pure.**

    Under nested cross-validation and Describe every row is scored on one set (the held-out parts, everyone), and
    that column is the one a laptop's width can spare: the model's name, what it is and where it stands in the choice,
    the longest cells there, keep their room.
    """
    sets = table["scored on"].dropna().unique() if "scored on" in table.columns else ()
    if not len(table) or len(sets) != 1:
        return table, None
    return table.drop(columns=["scored on"]), ONE_SET_WORDS.format(where=_the(str(sets[0])))


#: A results table's interval columns (:func:`headline_table`).
INTERVAL_COLUMNS: tuple[str, str] = ("interval from", "to")


def without_empty_intervals(table: pd.DataFrame) -> pd.DataFrame:
    """A results table (:func:`headline_table`) without its interval columns where no row has an interval (a criterion
    the fitted model reports, such as the silhouette); unchanged otherwise, a row without one left empty. **Pure.**"""
    present = [c for c in INTERVAL_COLUMNS if c in table.columns]
    if present and table[present].isna().all().all():
        return table.drop(columns=present)
    return table


def has_intervals(tables: t.Iterable[pd.DataFrame]) -> bool:
    """Whether any results table shown (:func:`headline_table`) holds an interval, so the page says what one is.
    **Pure.**"""
    return any(c in table.columns and table[c].notna().any() for table in tables for c in INTERVAL_COLUMNS)


# --- the interval across the held-out parts ---------------------------------------------------------

#: A results table's interval across the held-out parts (:func:`with_across_parts`), beside the people interval
#: (:data:`INTERVAL_COLUMNS`).
ACROSS_PARTS_COLUMNS: tuple[str, str] = ("across the parts from", "across the parts to")

#: The columns of a corrected interval frame (``experiments.results.CORRECTED_LOW``, ``CORRECTED_HIGH``), said again
#: because ``viz`` may not import ``experiments``; a test holds them equal.
CORRECTED_LOW: str = "t_low"
CORRECTED_HIGH: str = "t_high"

#: The results' columns that key a pooled row, the key a corrected interval frame is read by
#: (``experiments.results.corrected_intervals``' ``by``): the model, the set scored on (empty on every row scored over
#: held-out parts), the people read (the stratum), the reading and the metric.
ACROSS_PARTS_KEY: tuple[str, ...] = ("rung", "task_set", "stratum", "analysis", "metric")

#: The reading leaderboard (b)'s headline rows are read from (``analysis.leaderboard.headline``'s default
#: ``analysis``), and their stratum by whether they are on everyone (``analysis.experiment.STRATUM_ALL``) or on the
#: representative people (``analysis.experiment.STRATUM_REPRESENTATIVE``): said again because ``viz`` may not import
#: ``analysis``; a test holds each equal.
HEADLINE_READING: str = "unmatched"
HEADLINE_STRATA: dict[bool, str] = {True: "all", False: "representative"}


def shows_across_parts(record: t.Mapping[str, t.Any]) -> bool:
    """Whether the found tables show the interval across the held-out parts: where a model's scores are the mean over
    held-out parts (the spec's ``protocol`` is ``nested_cv``), so the people interval beside it is pooled over
    rounds; a clustering's too (its AMI, ARI and cluster AUROC; a criterion the fitted model reports has no people
    interval, so nothing is set beside it). A single split (one round) gets none. **Pure.**"""
    return _protocol(record) == "nested_cv"


def with_across_parts(table: pd.DataFrame, rows: pd.DataFrame, corrected: pd.DataFrame | None, *, metric: str,
                      on_everyone: bool | None) -> pd.DataFrame:
    """A results table (:func:`headline_table`, ``rows`` its headline rows, in order) with the interval across the
    held-out parts beside the people interval: :data:`ACROSS_PARTS_COLUMNS`, right after the people interval's ``to``.
    **Pure.**

    ``corrected`` is the experiment's corrected interval frame (``experiments.results.corrected_intervals`` over its
    results, by :data:`ACROSS_PARTS_KEY`: Nadeau and Bengio's corrected resampled t interval of each pooled row, from
    its parts' values); the rows of the headline's reading (:data:`HEADLINE_READING`), stratum (``on_everyone``,
    :data:`HEADLINE_STRATA`) and ``metric`` are joined to the table's rows by model and set scored on (an empty set
    matching an empty one). It is shown only beside a people interval: a row with no people interval, or with no such
    interval (a permutation control's mean over its draws, one part's value not finite, every part's value the same),
    is left empty, and the table
    is returned unchanged where it shows no people interval, where ``corrected`` is ``None`` or where no row has
    both.
    """
    if corrected is None or on_everyone is None or INTERVAL_COLUMNS[1] not in table.columns or not len(table):
        return table
    mine = corrected.loc[((corrected["metric"].astype(str) == metric)
                          & (corrected["analysis"].astype(str) == HEADLINE_READING)
                          & (corrected["stratum"].astype(str) == HEADLINE_STRATA[bool(on_everyone)])).to_numpy(
                             dtype=bool)]
    # One row per (model, set scored on): the frame holds one row per key of ACROSS_PARTS_KEY.
    found = mine.set_index(pd.MultiIndex.from_arrays([mine["rung"].astype(str), _set_key(mine["task_set"])]))
    wanted = pd.MultiIndex.from_arrays([rows["rung"].astype(str), _set_key(rows["task_set"])])
    low = pd.to_numeric(found[CORRECTED_LOW].reindex(wanted), errors="coerce").to_numpy(dtype="float64")
    high = pd.to_numeric(found[CORRECTED_HIGH].reindex(wanted), errors="coerce").to_numpy(dtype="float64")
    people = (np.isfinite(pd.to_numeric(table[INTERVAL_COLUMNS[0]], errors="coerce").to_numpy(dtype="float64"))
              & np.isfinite(pd.to_numeric(table[INTERVAL_COLUMNS[1]], errors="coerce").to_numpy(dtype="float64")))
    beside = people & np.isfinite(low) & np.isfinite(high)
    if not beside.any():
        return table
    low, high = np.where(beside, low, np.nan), np.where(beside, high, np.nan)
    out = table.copy()
    at = list(out.columns).index(INTERVAL_COLUMNS[1]) + 1
    out.insert(at, ACROSS_PARTS_COLUMNS[0], low)
    out.insert(at + 1, ACROSS_PARTS_COLUMNS[1], high)
    return out


def _set_key(task_set: pd.Series) -> pd.Series:
    """The set scored on as a join key: an empty set (scored over held-out parts) as ``""``, so it matches itself."""
    return task_set.astype(object).where(task_set.notna(), "").astype(str).reset_index(drop=True)


def has_across_parts(tables: t.Iterable[pd.DataFrame]) -> bool:
    """Whether any results table shown holds the interval across the parts (:func:`with_across_parts`), so the page
    says what it is. **Pure.**"""
    return any(c in table.columns and table[c].notna().any() for table in tables for c in ACROSS_PARTS_COLUMNS)


def several_labels_words(record: t.Mapping[str, t.Any]) -> str | None:
    """The people holding more than one label, counted beside the result: the record's own count. **Pure.**

    Read from the record's ``several_states`` (``models.experiment.several_states_record``,
    which counts on the task's units), so the number is the one the run recorded. A record
    without it holds nobody in more than one state; a task with no labelling (a clustering read
    on its own) has nothing to count, and ``None`` is returned.
    """
    several = record.get("several_states")
    units = record.get("units") or {}
    value = (several or units).get("target_kind") == "value"
    what = "more than one value" if value else "more than one label"
    if several:
        return (f"**People holding {what}**: {int(several['n_in_several_states']):,} of the "
                f"{int(several['n_people']):,} people in this analysis. They are kept, and each person's recordings "
                "stay in one part of the split; they are listed below.")
    if not (units.get("task_spec") or {}).get("labelling"):
        return None
    return f"**People holding {what}**: none; everyone in this analysis holds one throughout."


def controls_table(readings: t.Sequence[t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """The permutation controls' readings (the record's ``control_readings``) as a reader sees them."""
    return pd.DataFrame([{
        "control": r["control"],
        "scored on": scored_on_words(r.get("task_set")),
        "mean over draws": r["mean"], "spread (sd)": r["sd"], "draws": r["n_draws"],
        "reads": ("above or below chance: something besides the signal may be learned" if r.get("flagged") else
                  "no different from chance"), "note": r.get("mark") or ""} for r in readings])


def p_value_words(p_values: t.Sequence[t.Mapping[str, t.Any]]) -> str:
    """How often the controls' draws reached each model's own score, in one sentence."""
    return ("How often the controls' draws reached each model's own score (a p-value): "
            + "; ".join(f"{p['rung']} on {_the(scored_on_words(p.get('task_set')))}: {p['n_reaching']} of "
                        f"{p['n_draws']}, "
                        f"p = {p['p_value']:.3f}" for p in p_values) + ".")


def selection_metric(record: t.Mapping[str, t.Any]) -> str | None:
    """The metric the experiment's choice was made on (its spec's ``selection.metric``); ``None`` if it chose none."""
    return ((record.get("spec") or {}).get("selection") or {}).get("metric")


#: The trials table's column saying why a trial could not be scored or fitted (:func:`trials_rows`).
WHY_COLUMN: str = "why it was not scored"


#: The trials table's column giving each trial's values of the settings searched (:func:`trials_rows`), and what it
#: says for a model that searched nothing.
SETTING_COLUMN: str = "setting"
ONE_SETTING: str = "its one setting"

#: A trial's round as the trials table says it: the outer round's number, and the final round, which chooses the
#: kept model's setting on all the rounds' data (``models.experiment``'s ``final``).
FINAL_ROUND_WORDS: str = "for the kept model"

#: A trial's ``status`` (``models.search``'s visits) in the page's words.
TRIAL_STATUS_WORDS: dict[str, str] = {"ok": "scored", "failed": "not scored"}


def _trial_params(record: t.Mapping[str, t.Any]) -> dict[tuple[str, str, int], dict[str, t.Any]]:
    """Each trial's searched settings by ``(rung, outer round, trial)``: the record's ``runs`` entries, whose
    ``trials`` hold each trial's ``params`` (the searched settings alone, as JSON text)."""
    import json

    out: dict[tuple[str, str, int], dict[str, t.Any]] = {}
    for rung, entries in (record.get("runs") or {}).items():
        for entry in entries or []:
            for trial in entry.get("trials") or []:
                params = trial.get("params")
                if isinstance(params, str):
                    params = json.loads(params or "{}")
                out[(str(rung), str(entry.get("outer")), int(trial["trial"]))] = dict(params or {})
    return out


def _params_text(params: t.Mapping[str, t.Any] | None) -> str:
    """A trial's searched settings as the trials table says them (``learning_rate 0.13, max_depth 3``, ``3
    clusters``); :data:`ONE_SETTING` where it searched none, and nothing where the record holds no trial."""
    if params is None:
        return ""
    if not params:
        return ONE_SETTING
    return ", ".join(_setting_text(key, [params[key]]) for key in sorted(params))


def trials_rows(trials: pd.DataFrame, record: t.Mapping[str, t.Any], *,
                names: t.Mapping[str, str] | None = None, reasons: pd.DataFrame | None = None) -> pd.DataFrame:
    """The trials on the model-selection set as a reader sees them, read on the metric the choice was made on (all
    of them if none was). **Pure.**

    One row per trial (and inner fold): the model, named by its name in the experiment (the stored table's ``rung``;
    a readout by its name in ``names``, :func:`headline_table`'s); its round where there are several (the final
    round :data:`FINAL_ROUND_WORDS`) and its inner fold where it has one; the values it tried of the settings searched
    (:data:`SETTING_COLUMN`, from the record's ``runs``, :func:`_params_text`); its score, under the metric's name in
    the page's words (:func:`metric_name`); whether it was chosen (:data:`BEST_MARK`) and whether it tied at the best
    score; the iterations early stopping chose, where any did; whether it was scored, where one was not
    (:data:`TRIAL_STATUS_WORDS`); and its seconds. The stored table's identifiers (the experiment's id, the setting's
    hash, ``is_target``) are not shown. Where ``reasons`` holds failed trials (``experiments.readers.failed_trials``:
    ``rung``, ``outer_round``, ``trial``, ``reason``), the column :data:`WHY_COLUMN` says why each could not be
    scored, in the page's words (:func:`reason_words`), and is empty for every other trial.
    """
    metric = selection_metric(record)
    shown = trials if metric is None else trials.loc[(trials["metric"] == metric).to_numpy(dtype=bool)]
    shown = shown.reset_index(drop=True)
    where = list(zip(shown["rung"].astype(str), shown["outer_round"].astype(str),
                     shown["trial"].astype(int)))
    params = _trial_params(record)
    out = pd.DataFrame({"model": _model_names(shown["rung"].astype(object), names)})
    rounds = shown["outer_round"].astype(str)
    if rounds.nunique() > 1:
        out["round"] = rounds.where(rounds != "final", FINAL_ROUND_WORDS).to_numpy()
    if shown["inner_round"].notna().any() and shown["inner_round"].nunique() > 1:
        out["inner fold"] = shown["inner_round"].to_numpy()
    out["trial"] = shown["trial"].to_numpy()
    out[SETTING_COLUMN] = [_params_text(params.get(key)) for key in where]
    if metric is None:
        out["metric"] = _named(shown["metric"]).to_numpy()
        out["score"] = shown["value"].to_numpy()
    else:
        out[metric_name(metric)] = shown["value"].to_numpy()
    out["chosen"] = shown["chosen"].map({True: BEST_MARK}).fillna("").to_numpy()
    out["tied at the best"] = shown["tied"].map({True: "yes"}).fillna("").to_numpy()
    if shown["chosen_iteration"].notna().any():
        out["iterations (early stopping)"] = shown["chosen_iteration"].to_numpy()
    status = shown["status"].astype(str)
    if (status != "ok").any():
        out["status"] = status.map(TRIAL_STATUS_WORDS).fillna(status).to_numpy()
    out["seconds"] = shown["seconds"].to_numpy()
    if reasons is not None and len(reasons):
        level = ((record.get("units") or {}).get("task_spec") or {}).get("level")
        why = {(str(r), str(k), int(n)): reason_words(text, level=level)
               for r, k, n, text in reasons[["rung", "outer_round", "trial", "reason"]].itertuples(index=False)}
        out[WHY_COLUMN] = [why.get(key, "") for key in where]
    return out


# --- (c) each model in detail -------------------------------------------------------------------------------


def positive_class(record: t.Mapping[str, t.Any]) -> str | None:
    """The task's positive class (its spec's ``positive_class``), or ``None``."""
    return record["spec"]["task_spec"].get("positive_class")


def roc_classes(record: t.Mapping[str, t.Any]) -> list[str]:
    """Which classes a rung's ROC curve is drawn for: the positive class alone, or every class of the task.

    With a positive class, one curve, for it; without one (a multiclass task), one curve per
    class, each against the rest, in the task's order (the record's ``units.classes``).
    """
    positive = positive_class(record)
    return [positive] if positive else list(record["units"].get("classes") or [])


def held_out_words(rows: pd.DataFrame) -> str:
    """Where a rung's curves are read, as a sentence says it: the evaluation set (``task_evaluate``), or each
    held-out part in turn (``nested_cv``)."""
    return _the(scored_on_words(splits.TASK_EVALUATE if rows[splits.TASK_SET_COLUMN].notna().any() else None))


def roc_words(level: t.Any, rows: pd.DataFrame) -> str:
    """The ROC curve's caption: how well the scores rank the scored units (:func:`level_plural`), where it is read
    (:func:`held_out_words`), and how its area relates to the table's AUROC.

    On the evaluation set the curve and the table read the same scores, so the area is the table's AUROC. Under
    ``nested_cv`` (rows with no task set) the curve pools every held-out part's scores, while the table's AUROC is the
    mean of each part's own, so the two may differ.
    """
    area = ("the area under it is the AUROC above" if rows[splits.TASK_SET_COLUMN].notna().any() else
            "the area under it is that of the held-out parts' scores pooled together, which may differ from the "
            "AUROC above, the mean of each part's own")
    return (f"How well the scores rank {level_plural(level)}, on {held_out_words(rows)}: the higher the curve above "
            f"the diagonal (a guess), the better; {area}.")


def task_representative(record: t.Mapping[str, t.Any]) -> t.Any:
    """The task's ``representative``, Study design ⑥'s answer, as the record's spec holds it: ``None``, ``"all"`` or a
    marked part (``split_use.recruitment_of`` says it as the answer). **Pure.**"""
    return ((record.get("spec") or {}).get("task_spec") or {}).get("representative")


def calibration_words(level: t.Any, representative: t.Any = None) -> str:
    """The calibration curve's caption: what it shows, that the scored units (:func:`level_plural`) are put in bins of
    equal size (:data:`CALIBRATION_STRATEGY`), and, where a marked part was drawn from the population, that it is
    drawn on that part alone (``analysis.experiment.prevalence_rows``, the people the Brier score is read on)."""
    words = ("Whether the predicted probabilities come true as often as they say: on the diagonal, a predicted 30 % "
             f"happens 30 % of the time. {level_plural(level).capitalize()} are put in bins of equal size.")
    choice, column, values = split_use.recruitment_of(representative)
    if choice == "column":
        words += (f" Drawn on those marked {_and_list([str(v) for v in values])} in `{column}`, the people drawn from "
                  "the population, since how often a probability comes true depends on how common the group is.")
    return words


#: Said in place of the calibration curve where it is not drawn (``analysis.experiment.prevalence_rows`` gives no
#: rows), by Study design ⑥'s answer (``split_use.recruitment_of``): under the first, as the scores that depend on how
#: common each group is are not reported (``models_view.chosen_numbers_words``); under a marked part, where no one
#: scored is in it. ``{group}`` is the group a high probability points to; ``{marked}`` the marked part.
CALIBRATION_NOT_DRAWN: dict[str, str] = {
    "none": ("**No calibration curve**: this study chose how many people to recruit in each group, so the share of "
             "{group} among the people evaluated is not their share in a clinic or the population, and how often a "
             "predicted probability comes true changes with that share even when the model does not. So it is not "
             "drawn, as the Brier score is not reported."),
    "column": ("**No calibration curve**: it is drawn only on the people drawn from the population, those marked "
               "{marked}, and none of the people scored here is."),
}


#: Said in place of the calibration curve under a vote (:data:`VOTE_AGGREGATIONS`): a scored unit's value is its share
#: of windows voting for the group, not a probability, as the Brier score and the log loss are refused for it.
#: ``{group}`` is the group the windows vote for; ``{unit}`` the scored unit.
VOTE_CALIBRATION_NOT_DRAWN: str = (
    "**No calibration curve**: these models decide by a vote of the windows, so a {unit}'s score is its share of "
    "windows voting for {group}, not a probability, and there is no forecast whose coming true to check. So it is not "
    "drawn, as the Brier score is not reported under a vote.")


def vote_calibration_words(record: t.Mapping[str, t.Any], positive: str | None) -> str | None:
    """Why no calibration curve is drawn under a vote (:data:`VOTE_CALIBRATION_NOT_DRAWN`); ``None`` under every other
    aggregation, where the curve's other conditions decide (:func:`calibration_not_drawn_words`). **Pure.**"""
    if _units_aggregation(record) not in VOTE_AGGREGATIONS:
        return None
    level = ((record.get("spec") or {}).get("task_spec") or {}).get("level")
    return VOTE_CALIBRATION_NOT_DRAWN.format(group=f"*{positive}*" if positive else "the group",
                                             unit=level_noun(level))


def calibration_not_drawn_words(representative: t.Any, positive: str | None) -> str:
    """Why no calibration curve is drawn (:data:`CALIBRATION_NOT_DRAWN`), by the task's ``representative``. **Pure.**"""
    choice, column, values = split_use.recruitment_of(representative)
    if choice == "column":
        return CALIBRATION_NOT_DRAWN["column"].format(
            marked=f"{_and_list([str(v) for v in values])} in `{column}`")
    return CALIBRATION_NOT_DRAWN["none"].format(group=f"*{positive}*" if positive else "the group")


def point_words(level: t.Any) -> str:
    """The predicted-against-observed figure's caption: what one point is."""
    return f"Each point is one scored {level_noun(level)}: on the diagonal, the prediction is the value observed."


def detail_first(rungs: t.Sequence[str], record: t.Mapping[str, t.Any]) -> int:
    """Which of ``rungs`` a Model picker opens on (*Each model in detail*, and a clustering's tables of who is in which
    cluster, the instant one and a kept comparison's): the experiment's choice (its record's ``overall_choice``), or,
    for a model fitted under several seeds, its first seed's fit. Where nothing was chosen (a clustering's Describe) or
    the choice is not listed, the first listed that is not a trivial baseline (role ``reference`` in the record,
    :data:`ROLE_WORDS`), so a reader does not first see clusters drawn at random; the first listed where every one is.
    **Pure.**"""
    chosen = (record.get("overall_choice") or {}).get("chosen")
    if chosen is not None:
        for i, rung in enumerate(rungs):
            if rung == chosen or _base_rung(rung) == chosen:
                return i
    roles = _rung_roles(record)
    return next((i for i, rung in enumerate(rungs) if roles.get(_base_rung(rung)) != "reference"), 0)


#: A searched setting's name as a sentence says it, before (``prefix``) or after (``suffix``) its values: the number
#: of clusters reads *2, 3 and 4 clusters*; any other by its own name, *C 0.1, 1 and 10*.
_SETTING_WORDS: dict[str, tuple[str, str]] = {"n_clusters": ("", " clusters")}

#: How many tried values a sentence lists before it gives their range instead.
_LISTED_VALUES: int = 6


def _value_text(value: t.Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _and_list(items: t.Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _setting_text(key: str, values: t.Sequence[t.Any]) -> str:
    """Values of one setting as a sentence says them: ``2, 3, 4 and 5 clusters``, ``C 0.1 and 1``, or their range
    past :data:`_LISTED_VALUES`."""
    prefix, suffix = _SETTING_WORDS.get(key, (f"{key} ", ""))
    shown = [_value_text(v) for v in values]
    if len(shown) > _LISTED_VALUES and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return f"{len(shown)} values of {key}{suffix} from {shown[0]} to {shown[-1]}"
    return f"{prefix}{_and_list(shown)}{suffix}"


def _sort_key(value: t.Any) -> tuple[int, t.Any]:
    return (0, value) if isinstance(value, (int, float)) and not isinstance(value, bool) else (1, str(value))


def search_words(record: t.Mapping[str, t.Any], *, names: t.Mapping[str, str] | None = None,
                 rule: str | None = None) -> list[str]:
    """For each model that tried several settings, what it tried and which won, in a sentence. **Pure.**

    Read from the record's ``runs`` (each round's ``trials``, their ``params`` the searched settings alone, and its
    ``chosen``): ``kmeans tried 2, 3, 4 and 5 clusters; 2 clusters scored best in every round (silhouette 0.41 on
    average, the next best 0.26), so the results below use 2 clusters.`` A round's score of a setting is its mean over
    that round's inner folds, as the choice read it, and the next best is the best other setting's; which way is
    better is the choice's own (the chosen setting's score is the best of its round). Where the rounds chose
    differently, each choice is said with its rounds; the kept model's, trained on everyone, is said where the record
    holds it. A model with one setting tried is not said. ``rule`` is a sentence saying how the settings
    were chosen where the best value of the measure alone did not decide (a novelty experiment's): the winner is then
    said to have won, not to have scored best, without the scores, and the rule follows.
    """
    import json

    names = names or {}
    metric = metric_name(selection_metric(record), markdown=True) if rule is None and selection_metric(record) else None
    won = "scored best" if rule is None else "won"
    out: list[str] = []
    for rung, entries in (record.get("runs") or {}).items():
        rounds, final = [], None
        for entry in entries or []:
            trials: dict[int, dict[str, t.Any]] = {}
            for trial in entry.get("trials") or []:
                one = trials.setdefault(int(trial["trial"]), {"params": json.loads(trial.get("params") or "{}"),
                                                             "scores": []})
                if trial.get("score") is not None:
                    one["scores"].append(float(trial["score"]))
            chosen = (entry.get("chosen") or {}).get("trial")
            failed = entry.get("state") == "failed" and entry.get("failed_at") == FAILED_AT_SELECTION
            tied = [int(k) for k in (entry.get("chosen") or {}).get("tied_trials") or []]
            item = {"outer": entry.get("outer"), "trials": trials, "chosen": chosen, "failed": failed, "tied": tied}
            if str(entry.get("outer")) == "final":
                final = item
            else:
                rounds.append(item)
        settings = {json.dumps(tr["params"], sort_keys=True) for r in rounds for tr in r["trials"].values()}
        if len(settings) < 2:
            continue
        parsed = [json.loads(x) for x in settings]
        keys = sorted({k for p in parsed for k in p if len({json.dumps(q.get(k)) for q in parsed}) > 1})
        model = names.get(rung, rung)

        def said(params: t.Mapping[str, t.Any]) -> str:
            if len(keys) == 1:
                return _setting_text(keys[0], [params.get(keys[0])])
            return "the setting " + ", ".join(f"{k} {_value_text(params.get(k))}" for k in keys)

        if len(keys) == 1:
            values = sorted({p.get(keys[0]) for p in parsed if keys[0] in p}, key=_sort_key)
            tried = _setting_text(keys[0], values)
        else:
            tried = f"{len(settings)} settings of {_and_list(keys)}"
        failed = [r["outer"] for r in rounds if r["failed"]]
        scored = [r for r in rounds if not r["failed"]]
        if not scored:  # no setting could be scored in any round: no results, and nothing chosen to say
            where = ("on the model-selection data in any round" if len(rounds) > 1 else
                     f"on the {split_use.SET_TERMS[splits.TASK_SELECT]}")
            out.append(f"{model} tried {tried}; none could be scored {where}, so it has no results.")
            continue
        unscored = (f", and none could be scored in {_rounds_list(failed)}, so it has no results below" if failed
                    else "")
        by: dict[str, list[t.Any]] = {}
        gaps: list[tuple[float, float]] = []
        for r in scored:
            if r["chosen"] is None or r["chosen"] not in r["trials"]:
                by.setdefault("nothing", []).append(r["outer"])
                continue
            mine = r["trials"][r["chosen"]]
            by.setdefault(said(mine["params"]), []).append(r["outer"])
            means = {k: sum(v["scores"]) / len(v["scores"]) for k, v in r["trials"].items() if v["scores"]}
            others = [m for k, m in means.items()
                      if k != r["chosen"] and r["trials"][k]["params"] != mine["params"]]
            if r["chosen"] in means and others:
                top = means[r["chosen"]]
                if all(top >= o for o in others):
                    gaps.append((top, max(others)))
                elif all(top <= o for o in others):
                    gaps.append((top, min(others)))
        n = len(scored)
        if len(by) == 1 and failed:
            (winner, outers), = by.items()
            numbers = ""
            if metric and len(gaps) == n:
                average = " on average" if n > 1 else ""
                numbers = (f" ({metric} {sum(g[0] for g in gaps) / n:.2f}{average}, the next best "
                           f"{sum(g[1] for g in gaps) / n:.2f})")
            text = (f"{model} tried {tried}; {winner} {won} in {_rounds_list(outers)}{numbers}{unscored}.")
        elif len(by) == 1:
            (winner, _), = by.items()
            where = "in every round" if n > 1 else ""
            numbers = ""
            if metric and len(gaps) == n and n:
                mean_top = sum(g[0] for g in gaps) / n
                mean_next = sum(g[1] for g in gaps) / n
                average = " on average" if n > 1 else ""
                numbers = f" ({metric} {mean_top:.2f}{average}, the next best {mean_next:.2f})"
            text = (f"{model} tried {tried}; {winner} {won}{(' ' + where) if where else ''}{numbers}, so the "
                    f"results below use {winner}.")
        else:
            parts = []
            for choice, outers in by.items():
                ks = [str(o) for o in outers]
                parts.append(f"{choice} in {len(ks)} ({'round' if len(ks) == 1 else 'rounds'} {_and_list(ks)})")
            if failed:
                text = (f"{model} tried {tried}; the rounds it could be scored in chose differently: "
                        f"{_and_list(parts)}{unscored}.")
            else:
                text = (f"{model} tried {tried}; the rounds chose differently: {_and_list(parts)}. Each round's "
                        "results below use its own choice.")
        tied_rounds = [r for r in scored if _tied_settings(r) > 1]
        if len(tied_rounds) == 1 and n == 1:
            text += TIE_WORDS.format(k=_tied_settings(tied_rounds[0]))
        elif tied_rounds:
            text += TIE_ROUNDS_WORDS.format(rounds=_rounds_list([r["outer"] for r in tied_rounds]))
        if final is not None and final["chosen"] in final["trials"] and n > 1:
            text += (f" The kept model, trained on everyone, uses {said(final['trials'][final['chosen']]['params'])}, "
                     "chosen again on all the rounds' data.")
        out.append(text if rule is None else f"{text} {rule}")
    return out


#: Said after a search's sentence where its best score was a tie (the record's ``chosen.tied_trials``): the search
#: draws one of the tied settings with the model's seed (``models.search.choose``), so a rerun draws the same.
TIE_WORDS: str = (" The best score was a tie between {k} settings, equal up to rounding; the one used was drawn at random "
                  "with the model's seed, so a rerun draws the same.")
TIE_ROUNDS_WORDS: str = (" In {rounds}, the best score was a tie between settings, settled by a draw with the model's "
                         "seed, so a rerun draws the same.")


def _tied_settings(round_: t.Mapping[str, t.Any]) -> int:
    """How many distinct settings a round's search tied at its best score (its ``chosen.tied_trials``, told apart by
    their values: two trials of one setting are one)."""
    import json

    trials = round_["trials"]
    return len({json.dumps(trials[k]["params"], sort_keys=True) for k in round_["tied"] if k in trials})


def _base_rung(rung: t.Any) -> str:
    """A rung's name without its seed: ``logreg@seed3`` is ``logreg`` (``models.schema.SEED_SEPARATOR``), a name
    with no seed itself."""
    return str(rung).split("@", 1)[0]


def setting_chosen(record: t.Mapping[str, t.Any], rung: str, kept: t.Mapping[str, t.Any]) -> bool:
    """Whether the experiment chose a setting for a kept model on the model-selection data. **Pure.**

    It did where the record's spec gives the model a search of settings to try (its rung's ``search``), or where
    early stopping chose how long it trained (``kept.json``'s ``chosen_iteration``). A model with no settings (a
    chance floor such as ``dummy_prior``) or with one fixed setting had none chosen, and the page does not say it
    had (:func:`kept_evaluation_words`).
    """
    rungs = (record.get("spec") or {}).get("rungs") or {}
    searched = (rungs.get(_base_rung(rung)) or {}).get("search") is not None
    return searched or kept.get("chosen_iteration") is not None


#: Where a hold-out's kept model's expected performance comes from, by the kept round's role (``kept.json``'s
#: ``provenance.role``): the chosen setting trained again on both sets (``refit``), or the model chosen as it was
#: (``select``, the refit switched off). The library's own statement of it is ``models.experiment``'s
#: (``provenance.evaluation``); these are the page's words for the same facts. A model that had no setting chosen
#: (:func:`setting_chosen`) is said without one (:data:`_HOLD_OUT_KEPT_FIXED`).
_HOLD_OUT_KEPT: dict[str, str] = {
    "refit": "This kept model is the chosen setting trained again on the training set and the model-selection set "
             "together.",
    "select": "This kept model is the one trained on the training set and chosen on the model-selection set, not "
              "trained again.",
}
_HOLD_OUT_KEPT_FIXED: dict[str, str] = {
    "refit": "This kept model was trained again on the training set and the model-selection set together.",
    "select": "This kept model is the one trained on the training set, not trained again.",
}
_HOLD_OUT_EVALUATION: str = ("The evaluation set took no part in training or choosing it, so its results there say "
                             "how well it does on people it never saw.")

#: Where a nested cross-validation's kept model's expected performance comes from (``models.experiment``'s statement
#: of it, ``_final_statement``, in the page's words): it was fitted on everyone, so no result of its own says it; the
#: held-out results of the rounds do, for a model made the same way: this model's own row (each round its own choice
#: of setting, where it had one chosen) and :data:`OVERALL_ROW`'s (each round its own choice of model). Under the
#: next-fold choice (``inner: "holdout"``) the setting it keeps was chosen on every model-selection fold at once
#: (:data:`_NESTED_KEPT_HOLDOUT`), which is said only of a model that had a setting chosen.
def _nested_kept(chosen: bool) -> str:
    again = ", once its setting was chosen again on all of them" if chosen else ""
    own = "its own row, each round with its own choice of setting" if chosen else "its own row"
    return (f"This kept model was trained on everyone in the split{again}: no one is left that it never saw, so no "
            "result of its own says how well it does on new people. The held-out results above say it for a model "
            "made the same way, each round's models trained and chosen without the part that round held out: for "
            f"this model, {own}; for the experiment's choice of model, the row **{PROCEDURE_NAME}**, each round with its "
            "own choice of model.")


_NESTED_KEPT_HOLDOUT: str = (
    " Its setting was chosen on every model-selection fold at once, while each round chose on its one fold, so those "
    "results measure a choice made on fewer people than this model's.")


def kept_evaluation_words(kept: t.Mapping[str, t.Any], *, setting_chosen: bool) -> str | None:
    """Where a kept model's expected performance comes from, in the page's words. **Pure.**

    Said from the kept record's facts (``kept.json``'s ``provenance``: its protocol, the kept round's role, the
    inner scheme): under hold-out, what the kept model was trained on and that the evaluation set says how well it
    does; under nested cross-validation, that it was fitted on everyone, so the rounds' held-out results say it for a
    model made the same way. ``setting_chosen`` (:func:`setting_chosen`) says whether a setting was chosen for it:
    only then is the choice of its setting said. The library's own statement of the same (``provenance.evaluation``,
    written by ``models.experiment``) names its parts in the code's words; it is shown, each set in the glossary's
    words (``split_use.sets_in_words``), only for a record these facts do not cover. ``None`` where the record holds
    neither.
    """
    provenance = kept.get("provenance") or {}
    protocol = provenance.get("protocol")
    if protocol == "single_split" and provenance.get("role") in _HOLD_OUT_KEPT:
        said = (_HOLD_OUT_KEPT if setting_chosen else _HOLD_OUT_KEPT_FIXED)[provenance["role"]]
        return f"{said} {_HOLD_OUT_EVALUATION}"
    if protocol == "nested_cv":
        holdout = setting_chosen and provenance.get("inner") == "holdout"
        return _nested_kept(setting_chosen) + (_NESTED_KEPT_HOLDOUT if holdout else "")
    statement = provenance.get("evaluation")
    return split_use.sets_in_words(statement) if statement else None


#: How a kept model makes one result from its windows (its decision rule's ``aggregation``, the experiment's
#: ``level_aggregation.units``: ``analysis.aggregate``'s aggregators), as :func:`kept_words` says it after *by*; the
#: same aggregators as Study design's *How results are made* (``study_design.UNITS_WORDS``). ``{group}`` is the group
#: a high score points to, as :func:`kept_words` names it; the vote's cut-off is said after, *deciding at* its value.
AGGREGATION_WORDS: dict[str, str] = {
    "mean_probability": "the mean of its windows' probabilities",
    "majority_vote": ("a vote of its windows, each window at or above the cut-off voting for {group} and the result "
                      "being that group when at least half do"),
    "mean_value": "the mean of its windows' numbers",
}


def kept_words(kept: t.Mapping[str, t.Any], *, positive: str | None = None) -> str:
    """A kept model's record of purpose (``kept.json``) in one sentence: what it is, where kept, how it decides; the
    unit it scores (:data:`LEVEL_WORDS`) and how its windows make a result (:data:`AGGREGATION_WORDS`) in words, its
    cut-off naming the group a high score points to (``positive``, the task's :func:`positive_class`) as
    :func:`cutoff_words` does. **Pure.**"""
    provenance = kept.get("provenance") or {}
    rule = kept.get("decision_rule") or {}
    threshold = ("" if rule.get("threshold") is None
                 else f", deciding at "
                 f"{model_view.threshold_words(rule['threshold'], positive=positive, units=level_plural(rule.get('level')))}")
    aggregation = str(rule.get("aggregation") or "")
    group = f"*{positive}*" if positive else model_view.HIGH_SCORE_GROUP
    how = (AGGREGATION_WORDS[aggregation].format(group=group) if aggregation in AGGREGATION_WORDS
           else f"the {aggregation} of its windows")
    return (f"Fitted as **{kept['learner']['model']}**, on the split `{provenance.get('split', {}).get('name')}`; "
            f"it scores one {level_noun(rule.get('level'))} by {how}{threshold}.")


# --- a clustering's clusters -------------------------------------------------------------------------------

#: Where a clustering's clusters are read (``riseup.experiments.readers.Clusters.scored_on``), in words.
SCORED_ON_WORDS: dict[str | None, str] = {
    splits.TASK_EVALUATE: (f"on **the {split_use.SET_TERMS[splits.TASK_EVALUATE]}**: the people the models never saw "
                           "while being fitted or chosen"),
    "descriptive": "on **everyone**: each model was fitted on these people and is read on them",
    None: "on **each part in turn**, by the model that never saw that part",
}

def _part_column(frame: pd.DataFrame, per_part: bool) -> pd.DataFrame:
    """The fold shown as the held-out part it is (``nested_cv``), or dropped where there is one fit per model."""
    return frame.rename(columns={"fold": "part"}) if per_part else frame.drop(columns=["fold"])


def sizes_table(sizes: pd.DataFrame, *, per_part: bool) -> pd.DataFrame:
    """``analysis.clustering.cluster_sizes``' rows as one row per model (and part), a column per cluster."""
    shown = sizes.assign(cluster=sizes["cluster"].map(lambda c: "not assigned" if pd.isna(c) else f"cluster {int(c)}"))
    table = shown.pivot_table(index=["rung", "fold"], columns="cluster", values="n_keys", aggfunc="sum",
                              fill_value=0, sort=False).reset_index()
    table.columns.name = None
    return _part_column(table.rename(columns={"rung": "model"}), per_part)


def sizes_caption(level: t.Any) -> str:
    """What the cluster sizes count, exactly."""
    return (f"Each count is a number of {level_noun(level)}s, exactly. A cluster's number is only a name: cluster 0 "
            "of one model is not cluster 0 of another.")


def criteria_table(criteria: pd.DataFrame) -> pd.DataFrame:
    """The models' label-free criteria (``readers.clustering_criteria``) as one row per model (and part)."""
    words = {name: label for name, (label, _) in model_view.CRITERIA_WORDS.items()}
    shown = criteria.assign(criterion=criteria["criterion"].map(lambda c: words.get(c, c)))
    index = ["rung", "fold"] if shown["task_set"].isna().all() else ["rung"]
    table = shown.pivot_table(index=index, columns="criterion", values="value", aggfunc="first",
                              sort=False).reset_index()
    table.columns.name = None
    return table.rename(columns={"rung": "model", "fold": "part"})


def criteria_caption(present: t.Iterable[str]) -> str:
    """How each criterion present is read: its name and which way is better, the silhouette's followed by its published
    rule of thumb (:data:`SILHOUETTE_SCALE`), then which of the others only rank the models (:data:`RANKS_ONLY`)."""
    present = set(present)
    words: list[str] = []
    ranking: list[str] = []
    for name, (label, how) in model_view.CRITERIA_WORDS.items():
        if name not in present:
            continue
        words.append(f"{label}: {how}.")
        if name == "silhouette":
            words.append(SILHOUETTE_SCALE)
        elif SCALE_WORDS.get(name) == RANKS_ONLY:
            ranking.append(label)
    if ranking:
        words.append(f"{_and_list(ranking)} {'has' if len(ranking) == 1 else 'have'} **no published scale**: "
                     f"{'it only ranks' if len(ranking) == 1 else 'they only rank'} the models fitted on the same "
                     "people.")
    return " ".join(words)


#: The criteria table's column holding each model's number of clusters, under Describe.
CLUSTERS_COLUMN: str = "number of clusters"

#: Under Describe, said before the criteria's own words: each model's number of clusters was typed, nothing chose
#: it, and the rows compare several numbers by scores that read no label.
DESCRIBE_CRITERIA_WORDS: str = (
    "Each model's number of clusters is the one typed for it on **Models**: nothing chose it on these people. To "
    "compare several numbers, read the rows side by side. These scores read the recordings alone, never a label, so "
    "the comparison never uses a label.")


def describes(record: t.Mapping[str, t.Any]) -> bool:
    """Whether a record is a Describe experiment's (its spec's protocol ``descriptive``): everyone clustered at once,
    nobody held out, nothing chosen. **Pure.**"""
    return (record.get("spec") or {}).get("protocol") == split_use.protocol_of(split_use.DESCRIBE)


def typed_clusters(record: t.Mapping[str, t.Any]) -> dict[str, int | None]:
    """Each model's number of clusters as its spec fixes it (its ``params``' ``n_clusters``), by name. **Pure.**

    Under Describe every model's is fixed, since nothing may search it; elsewhere a model searching it has ``None``.
    """
    rungs = (record.get("spec") or {}).get("rungs") or {}
    out: dict[str, int | None] = {}
    for name, body in rungs.items():
        k = ((body or {}).get("params") or {}).get("n_clusters")
        out[str(name)] = int(k) if isinstance(k, int) and not isinstance(k, bool) else None
    return out


def criteria_reading(criteria: pd.DataFrame, record: t.Mapping[str, t.Any]) -> tuple[pd.DataFrame, str]:
    """The models' label-free criteria (``readers.clustering_criteria``) as the page shows them, and how to read them.
    **Pure.**

    Under Describe (:func:`describes`), one row per model with the number of clusters typed for it
    (:data:`CLUSTERS_COLUMN`, from :func:`typed_clusters`; a model's seeded fits, ``name@seed``, read their model's)
    beside its criteria (the models in the order the run records them, the criteria in the order
    ``model.CRITERIA_WORDS`` says them, the silhouette first), and :data:`DESCRIBE_CRITERIA_WORDS` before each
    criterion's direction (:func:`criteria_caption`), so several typed numbers are compared side by side without a
    label. Otherwise :func:`criteria_table` and :func:`criteria_caption` as they are.
    """
    table = criteria_table(criteria)
    caption = criteria_caption(criteria["criterion"])
    if not describes(record):
        return table, caption
    typed = typed_clusters(record)
    numbers = [typed.get(_base_rung(model)) for model in table["model"]]
    table.insert(1, CLUSTERS_COLUMN, pd.array(numbers, dtype="Int64"))
    # The criteria in the order their words are said (the silhouette first), so the columns read as the caption.
    said = [label for label, _ in model_view.CRITERIA_WORDS.values() if label in table.columns]
    rest = [c for c in table.columns if c not in said]
    return table[[*rest, *said]], f"{DESCRIBE_CRITERIA_WORDS} {caption}"


# --- a clustering compared with a label file, after the fact (a cluster comparison) ---------------------------

#: The notes ``analysis.clustering.overlap`` and ``experiments.readers.overlap_with`` set on a reading whose AMI and
#: ARI are not computed, said again because ``viz`` may not import ``analysis``; a test holds each equal to its
#: constant. :func:`agreement_withheld_words` says each in the page's words.
NO_REPRESENTATIVE_GROUPING: str = ("AMI and ARI depend on the class mix, and the task names no representative "
                                   "sample: the grouping's contingency table and class mix are recorded, its AMI and "
                                   "ARI are not")
UNNAMED_GROUPING: str = ("AMI and ARI against a label file this experiment did not name come from a cluster "
                         "comparison, which asks how that file's people were chosen.")

#: What the form below the instant table is called, on its heading and on its button.
COMPARE_HEADING: str = "Compare these clusters with this label file, and keep the result"
COMPARE_BUTTON: str = "Compare and keep the result"

#: Why the instant table shows no AMI and ARI, by the reading's note (:func:`agreement_withheld_words`): a label file
#: the experiment did not name (they come from a comparison), one whose people the experiment does not say were
#: drawn from the population (a clustering of everyone; a grouping read under a case-control answer), the study's own
#: label file under its case-control answer (a comparison is not made with it), or fewer than two categories read.
AGREEMENT_WITHHELD_WORDS: dict[str, str] = {
    "unnamed": ("AMI and ARI are not computed here: this experiment did not name this label file, so they come from a "
                f"comparison, which first asks how the people in it were chosen (**{COMPARE_HEADING}**, below). The "
                "tables below are exact all the same."),
    "not_drawn": ("AMI and ARI are not computed here: they depend on how common each category is, and this experiment "
                  "does not say how the people in this label file were chosen. A comparison asks it "
                  f"(**{COMPARE_HEADING}**, below). The tables below are exact all the same."),
    "own_case_control": ("AMI and ARI are not computed: this study says its people were recruited in chosen numbers "
                         "for each category (⑥ on Study design), and both change with how common each category is, "
                         "so they would describe that mix, not a population. The tables below are exact all the "
                         "same."),
    "few_categories": "AMI and ARI are not computed here: the people read hold fewer than two of its categories.",
}


def own_labelling(record: t.Mapping[str, t.Any]) -> str | None:
    """The label file an experiment was designed with (its spec's task's ``labelling``), or ``None`` for a clustering
    of everyone. **Pure.**"""
    return ((record.get("spec") or {}).get("task_spec") or {}).get("labelling") or None


def agreement_withheld_words(notes: t.Iterable[t.Any], *, own: bool) -> str:
    """Why the instant table of a clustering against a label file shows no AMI and ARI, from its readings' notes, in
    the page's words (:data:`AGREEMENT_WITHHELD_WORDS`); ``own`` is whether the file is the experiment's own
    (:func:`own_labelling`). **Pure.** Which file gets no AMI and ARI is the reader's rule
    (``experiments.readers.overlap_with``), never decided here."""
    said = {str(n) for n in notes if n}
    if UNNAMED_GROUPING in said:
        return AGREEMENT_WITHHELD_WORDS["unnamed"]
    if NO_REPRESENTATIVE_GROUPING in said:
        return AGREEMENT_WITHHELD_WORDS["own_case_control" if own else "not_drawn"]
    return AGREEMENT_WITHHELD_WORDS["few_categories"]


#: Said above the form: what a comparison does, ``{file}`` the label file.
COMPARE_WORDS: str = ("A comparison reads AMI and ARI against `{file}` on the people this experiment's clusters were "
                      "read on, with their interval, refitting nothing, and keeps the result on the dataset, dated, "
                      "listed below with every other.")

#: Said where the label file picked is the one the experiment was designed with: its readings are the ones above,
#: under the study's own answer to ⑥, and a comparison is made with any other file (the runner refuses this one).
OWN_LABELLING_WORDS: str = ("`{file}` is the label file this experiment was designed with: its clusters are read "
                            "against it above, under the answer given on Study design (⑥). A comparison is made with "
                            "any other label file.")

#: Said once above the comparisons kept: a comparison chooses nothing, and every one tried stays listed.
CHOOSES_NOTHING_WORDS: str = (
    "A comparison chooses nothing and changes nothing: the experiment's own choice, made without any label, is marked "
    "and stays as it was. Choosing a model, a number of clusters or a label file by these numbers would choose on the "
    "people they were read on, who are kept for reporting, so every comparison made stays listed, dated.")

#: The heading of the comparisons kept, its picker's label, and what it says with none.
KEPT_HEADING: str = "Comparisons kept for this experiment"
KEPT_LABEL: str = "Comparison"
NO_COMPARISONS_WORDS: str = "None yet."

#: The headings of a reading's tables: who is in which cluster (the instant table's too), and what is shown beside it:
#: under case-control the spread over the clusters and the odds ratios, otherwise each cluster against the rest.
WHO_IS_WHERE_HEADING: str = "Who is in which cluster, by category"
SHARES_HEADING: str = "How each category's people spread over the clusters"
ODDS_RATIO_HEADING: str = "Odds ratios between categories"
ENRICHMENT_HEADING: str = "Each cluster against the rest"

#: The form's widgets, and what it says before, while and after ``riseup.run.compare_clusters`` runs: checked first by
#: its dry run, as Explain is.
REFERENCE_LABEL: str = "The category the others are set against"
REFERENCE_HELP: str = ("With three or more categories, recruited in chosen numbers, each category's odds ratio is set "
                       "against this one. They are listed in the label file's own order, the order its rows first hold "
                       "them, and the first is offered first: it is the one a comparison is set against when none is "
                       "chosen, if anyone compared holds it.")
ANSWER_FIRST_WORDS: str = "Say how the people in this file were chosen, and the comparison can be checked."
CHECK_LABEL: str = "Check"
CHECK_HELP: str = "Finds the clusters and the label file, and counts who can be read. Compares nothing, writes nothing."
CHECK_FIRST_WORDS: str = "Check first: who can be read, and how much is read, are shown before it starts."
ALREADY_KEPT_WORDS: str = "This exact comparison is already kept: pick it below."
BUSY_WORDS: str = "Another run is writing this dataset; compare once it has finished."
RUNNING_HEADING: str = "A comparison is running"
RUNNING_WORDS: str = "You can close this page; it carries on. Stop ends it cleanly; nothing of it is kept."
STOP_WORDS: str = "Stopping… nothing of this comparison is kept."

#: How the last comparison this app started for an experiment ended, by its exit (``{when}`` UTC, ``{file}``).
LAST_RUN_WORDS: dict[str, str] = {
    "finished": "The last comparison ({when} UTC, `{file}`) finished: it is listed below.",
    "already": "The last comparison ({when} UTC, `{file}`) was already kept: it is listed below.",
    "stopped": "The last comparison ({when} UTC, `{file}`) was stopped; nothing of it is kept.",
    "failed": "The last comparison ({when} UTC, `{file}`) stopped without finishing, and said why:",
    "no_outcome": "The last comparison ({when} UTC, `{file}`) ended without reporting how.",
}


def plan_words(outcome: t.Mapping[str, t.Any], labelling: str) -> str:
    """What a comparison's check (its dry run's outcome: ``funnel``, ``bytes_to_read``) says it would read, exactly.
    **Pure.**"""
    from riseup.preprocessing.io import budget

    said = funnel_words({"funnel": outcome.get("funnel") or {}, "labelling": labelling})
    read = outcome.get("bytes_to_read")
    return said + (f" It reads {budget.human(int(read))} from the dataset." if read is not None else "")

#: How a comparison's answer to how the people were chosen is said in its label (:func:`comparison_label`), by
#: ⑥'s answer (``split_use.recruitment_of`` of the record's ``representative``).
SAMPLING_WORDS: dict[str, str] = {
    "none": "a number chosen for each category",
    "all": "drawn from the population",
    "column": "a marked part drawn from the population",
}

#: What the label file is now, beside a comparison (``experiments.readers.cluster_comparisons``' ``label_file``): the
#: label it carries in the list, and the sentence said under it. ``current`` says nothing.
LABEL_FILE_MARKS: dict[str, str] = {"changed": "the label file has changed since", "missing": "the label file is gone"}
LABEL_FILE_WORDS: dict[str, str] = {
    "changed": ("**The label file has changed since**: `{file}` was rewritten after this comparison was made, so its "
                "numbers describe the file as it was then. Compare again to read it as it is now; this one stays "
                "listed."),
    "missing": ("**The label file is gone**: `{file}` is no longer among the dataset's label files, so this "
                "comparison describes a file that cannot be read again. It stays listed as it was."),
}


def sampling_words(comparison: t.Mapping[str, t.Any]) -> str:
    """How a comparison says its people were chosen, in a few words (:data:`SAMPLING_WORDS`), a marked part with its
    column and values. **Pure.**"""
    choice, column, values = split_use.recruitment_of(comparison.get("representative"))
    if choice == "column":
        return f"those marked {_and_list([str(v) for v in values])} in `{column}` drawn from the population"
    return SAMPLING_WORDS[choice]


def comparison_label(comparison: t.Mapping[str, t.Any]) -> str:
    """One kept comparison as its list names it: the label file, how its people were chosen, when it was made (UTC),
    and what the label file is now where it is no longer as compared (:data:`LABEL_FILE_MARKS`). **Pure.**"""
    when = str(comparison.get("created") or "")[:16].replace("T", " ")
    mark = LABEL_FILE_MARKS.get(str(comparison.get("label_file")))
    parts = [f"{comparison.get('labelling')}", sampling_words(comparison), f"{when} UTC" if when else ""]
    return " · ".join(p for p in [*parts, mark or ""] if p)


def label_file_words(comparison: t.Mapping[str, t.Any]) -> str | None:
    """What the label file is now, said under a comparison whose file has changed or is gone
    (:data:`LABEL_FILE_WORDS`); ``None`` where it is as compared. **Pure.**"""
    words = LABEL_FILE_WORDS.get(str(comparison.get("label_file")))
    return words.format(file=comparison.get("labelling")) if words else None


#: A comparison's side (its record's ``side``) as :data:`SCORED_ON_WORDS` keys it: where the experiment's clusters
#: were read.
_SIDE_SCORED_ON: dict[str, str | None] = {"evaluate": splits.TASK_EVALUATE, "outer_rounds": None,
                                          "in_sample": "descriptive"}


def side_words(comparison: t.Mapping[str, t.Any]) -> str:
    """Where a comparison read the clusters, as the clusters pane says it (:data:`SCORED_ON_WORDS`). **Pure.**"""
    return "Read " + SCORED_ON_WORDS[_SIDE_SCORED_ON.get(str(comparison.get("side")))] + "."


def funnel_words(comparison: t.Mapping[str, t.Any]) -> str:
    """Who a comparison could read, from its record's ``funnel``, exactly: the people holding a category in the file,
    those the experiment put in clusters where it read them, and the file's people among them. **Pure.**"""
    funnel = comparison.get("funnel") or {}
    return (f"**Who could be read**: {int(funnel.get('in_file', 0)):,} people hold a category in "
            f"`{comparison.get('labelling')}`; this experiment put {int(funnel.get('clustered', 0)):,} people in "
            f"clusters where it read them, and {int(funnel.get('on_side', 0)):,} of them are among the file's.")


def reading_words(overlap: t.Mapping[str, t.Any], *, representative: t.Any = None) -> str:
    """Who one model's reading counts, from its counts (``Overlap.record()``), exactly: those read (in one category and
    one cluster, and marked as drawn from the population where a marked part was), and those not read, each said.
    **Pure.**"""
    marked = ""
    if isinstance(representative, t.Mapping) and overlap.get("n_representative") is not None:
        marked = (f", and marked in `{representative.get('column')}` as drawn from the population "
                  f"({int(overlap['n_representative']):,} marked)")
    return (f"Of the {int(overlap.get('n_people', 0)):,} people of this file this model put in clusters, "
            f"{int(overlap.get('n_read', 0)):,} are read: wholly in one category and in one cluster{marked}. Not read: "
            f"{int(overlap.get('n_mixed', 0)):,} whose windows carry two categories (*mixed*), "
            f"{int(overlap.get('n_unlabelled', 0)):,} with a window carrying none (*unlabelled*) and "
            f"{int(overlap.get('n_split', 0)):,} whose recordings fall as often in one cluster as in another (*split "
            "across clusters*).")


#: Said where a comparison reads a label file of stretches of time (``labelling_mode`` ``span``): a person counts in a
#: category only where every window clustered lies in it.
SPAN_WORDS: str = ("This label file gives categories to stretches of time, so a person counts in a category only where "
                   "every window clustered lies in it: a stretch covering only part of their recordings leaves them "
                   "*unlabelled*.")

#: Said where some people are mixed or unlabelled: the answer to ⑥ is read as holding for those wholly in one
#: category, the only people read.
WHOLLY_IN_ONE_WORDS: str = ("The answer on how the people in `{file}` were chosen is taken to hold for the people "
                            "wholly in one category, the only ones read; those *mixed* or *unlabelled* are counted "
                            "apart.")

#: Said of a comparison read on everyone, each model fitted on the same people (``side`` ``in_sample``).
IN_SAMPLE_WORDS: str = ("**In sample**: each model was fitted on these same people, so the comparison describes them "
                        "and says nothing yet about new people.")

#: Said of a comparison under case-control (``representative`` ``None``): no AMI or ARI, as for a designed clustering,
#: and what is shown instead, which sampling by category leaves unchanged. ``{reference}`` is the category
#: the odds ratios are set against.
CASE_CONTROL_WORDS: str = (
    "**AMI and ARI are not computed**: you said the people in `{file}` were recruited in chosen numbers for each "
    "category, and both change with how common each category is, so they would describe that mix, not a population. "
    "**What is shown instead** does not change with those numbers: how each category's people spread over the "
    "clusters, and each category's odds ratio against *{reference}*.")

#: Under the odds ratios of a comparison under case-control.
ODDS_RATIO_WORDS: str = (
    "Each odds ratio sets a category against *{reference}*: the odds that a person of the category is in this "
    "cluster rather than another, over the same odds for a person of *{reference}*. Above 1, the category leans to "
    "this cluster more than *{reference}* does. Its interval is the 95% interval of Woolf's method. It is empty "
    "where a count of zero leaves it undefined, the counts beside it saying which: the people of the category, then "
    "of *{reference}*, each as *in this cluster / in the other clusters*. These odds ratios hold if the people were "
    "chosen by these categories alone.")

#: Under the spread of each category over the clusters (the column shares).
SHARES_WORDS: str = ("How each category's people spread over the clusters: of a category's people read, how many are "
                     "in each cluster. Recruiting chosen numbers for each category leaves this unchanged.")

#: Under the enrichment of a comparison whose people were drawn from the population (``analysis.clustering.enrichment``).
ENRICHMENT_WORDS: str = ("For each cluster and category: how many of the cluster's people read hold the category, "
                         "and the odds ratio of the category in this cluster against the other clusters. Above 1, the "
                         "category is more common in this cluster than in the rest. Empty where a count of zero leaves "
                         "it undefined.")

#: Said where a model's table is one to one: never on a number's equality with 1, which floating point may miss or
#: reach by rounding. Only where AMI was read on that reading and the people were drawn from the population (``all``),
#: where the whole table is the people read: under case-control no AMI is read, and under a marked part AMI reads the
#: marked people while the table holds everyone (:func:`comparison_notes`).
ONE_TO_ONE_WORDS: str = (
    "**{model}: each cluster holds one category, and each category one cluster**, among the people read, so AMI and "
    "ARI read 1. A label made from these clusters agrees with them by construction: RISE UP writes the clusters "
    "nowhere and cannot tell, so check that `{file}` was made without them.")

#: Said where a comparison reads a trivial baseline: a check, never the reference, since AMI and ARI give chance 0;
#: under case-control, where neither is computed, its odds ratios are the check.
BASELINE_CHECK_WORDS: str = ("The trivial baseline puts people in clusters at random. It is a check that the comparison "
                             "reads close to 0 where nothing is known, not a reference to beat: AMI and ARI already "
                             "give 0 to the agreement chance gives.")
BASELINE_CHECK_CASE_CONTROL_WORDS: str = ("The trivial baseline puts people in clusters at random. It is a check that "
                                          "its odds ratios read close to 1 where nothing is known, not a reference to "
                                          "beat.")

#: Said of each permutation control of the experiment (its role ``control``) that the comparison did not read: a
#: control shuffles the labels alone, and a clustering is fitted without them, so its clusters are its model's again.
CONTROL_NOT_COMPARED_WORDS: str = ("**{model}** is a permutation control, and is not compared: it shuffles only the "
                                   "labels, and the clusters are fitted without them, so its clusters would be its "
                                   "model's own over again.")

#: Said of a category with fewer than ``split_use.FEW_PEOPLE`` people read: the Study design page's number, RISE UP's
#: own rule of thumb for drawing attention to a small group, not a published threshold. The words state the count and
#: that a number read on so few is uncertain, never that 10 is a published limit. A warning only, hiding and refusing
#: nothing.
FEW_PEOPLE_WORDS: str = ("Category *{category}* has fewer than {few} people read ({where}), so any number read on it "
                         "is uncertain.")

#: Said where a reading has a value but no interval (``Overlap.record()`` drops an interval that is not finite).
NO_INTERVAL_WORDS: dict[str, str] = {
    "no_draws": "No interval is given: the experiment re-draws nobody (its bootstrap draws are 0).",
    "cannot_vary": ("Where no interval is given, re-drawing these people cannot change the number: every re-draw "
                    "holds the same people in each category."),
}


def _readings(comparison: t.Mapping[str, t.Any], gone: t.Collection[str] = ()) -> list[t.Mapping[str, t.Any]]:
    return [r for r in comparison.get("readings") or [] if is_listed(r.get("rung"), gone)]


def readings_of(comparison: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> list[t.Mapping[str, t.Any]]:
    """A comparison's readings, one per model and part, without a model left out of the experiment's readings
    (:func:`left_out`), the experiment's choice first. **Pure.**"""
    gone = left_out(experiment)
    chosen = (experiment.get("overall_choice") or {}).get("chosen")
    readings = _readings(comparison, gone)
    return sorted(readings, key=lambda r: chosen is None or _base_rung(r.get("rung")) != chosen)


def read_per_part(comparison: t.Mapping[str, t.Any]) -> bool:
    """Whether a comparison was read part by part (``side`` ``outer_rounds``: nested cross-validation's held-out
    parts), so its readings and scores are shown per part. **Pure.**"""
    return str(comparison.get("side")) == "outer_rounds"


def case_control_words(comparison: t.Mapping[str, t.Any]) -> str | None:
    """Why a comparison under case-control (``representative`` ``None``) shows no AMI or ARI, and what it shows instead
    (:data:`CASE_CONTROL_WORDS`); ``None`` under any other answer. **Pure.**"""
    if comparison.get("representative") is not None:
        return None
    return CASE_CONTROL_WORDS.format(file=comparison.get("labelling"), reference=reference_of(comparison))


def comparison_notes(comparison: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> list[str]:
    """What is said under a kept comparison, in order, from its record's facts and the experiment's: in sample, a file
    of stretches of time, those mixed or unlabelled, few people of a category, a table one to one, the trivial baseline
    as a check, then each permutation control not compared. **Pure.**

    Each is worded here from a fact, never from the engine's sentences:
    ``side`` ``in_sample``; ``labelling_mode`` ``span``; a reading's ``n_mixed`` or ``n_unlabelled``; a category of a
    reading's ``class_mix`` under ``split_use.FEW_PEOPLE``; a reading's table one to one (:func:`one_to_one`), where
    AMI was read on it and its people were drawn from the population; a
    reading of a trivial baseline (the experiment's own record says which); a model of the experiment in the role
    ``control`` that the comparison holds no reading of (:data:`CONTROL_NOT_COMPARED_WORDS`). The record's own
    ``notes``, the engine's sentences, are not shown: what they say is the last of these. Where the comparison was
    read, who could be read and case-control are said above its numbers (:func:`side_words`, :func:`funnel_words`,
    :func:`case_control_words`).
    """
    file = comparison.get("labelling")
    readings = readings_of(comparison, experiment)
    out = []
    if str(comparison.get("side")) == "in_sample":
        out.append(IN_SAMPLE_WORDS)
    if str(comparison.get("labelling_mode")) == "span":
        out.append(SPAN_WORDS)
    if any(int(r["overlap"].get("n_mixed") or 0) + int(r["overlap"].get("n_unlabelled") or 0) > 0 for r in readings):
        out.append(WHOLLY_IN_ONE_WORDS.format(file=file))
    out.extend(few_people_words(readings, per_part=read_per_part(comparison)))
    # A table one to one is said only where AMI was read on it and the whole table is the people read (drawn from the
    # population): never under case-control (no AMI) or a marked part (AMI reads the marked people only).
    if split_use.recruitment_of(comparison.get("representative"))[0] == split_use.POPULATION_ANSWER:
        said = [r for r in readings if r["overlap"].get("ami") is not None and one_to_one(r["overlap"])]
        for model in dict.fromkeys(str(r.get("rung")) for r in said):
            out.append(ONE_TO_ONE_WORDS.format(model=model, file=file))
    roles = _rung_roles(experiment)
    if any(roles.get(_base_rung(r.get("rung"))) == "reference" for r in readings):
        out.append(BASELINE_CHECK_CASE_CONTROL_WORDS if comparison.get("representative") is None else
                   BASELINE_CHECK_WORDS)
    read = {_base_rung(r.get("rung")) for r in comparison.get("readings") or []}
    out.extend(CONTROL_NOT_COMPARED_WORDS.format(model=rung) for rung, role in sorted(roles.items())
               if role == "control" and rung not in read)
    return out


def reference_of(comparison: t.Mapping[str, t.Any]) -> str | None:
    """The category a case-control comparison's odds ratios are set against: the record's ``reference_category``, or
    the one its rows name. **Pure.**"""
    if comparison.get("reference_category"):
        return str(comparison["reference_category"])
    for reading in comparison.get("readings") or []:
        found = overlap_reference(reading["overlap"])
        if found is not None:
            return found
    return None


def overlap_reference(overlap: t.Mapping[str, t.Any]) -> str | None:
    """The category one reading's odds ratios are set against (its ``odds_ratios``' ``reference``), or ``None`` where
    it holds none. **Pure.**"""
    for row in overlap.get("odds_ratios") or []:
        return str(row["reference"])
    return None


#: Said under a reading's table of who is where: its people by category (its ``class_mix``), read by AMI and ARI
#: where they were read, otherwise the people in one category and one cluster, whom the spread over the clusters and
#: the odds ratios read under case-control.
CLASS_MIX_WORDS: dict[bool, str] = {
    True: "People read by AMI and ARI, by category: {mix}.",
    False: "People in one category and one cluster, by category: {mix}.",
}


def class_mix_words(overlap: t.Mapping[str, t.Any]) -> str | None:
    """A reading's people by category (``Overlap.record()``'s ``class_mix``), worded by whether AMI and ARI read them
    (:data:`CLASS_MIX_WORDS`); ``None`` where it holds none. **Pure.**"""
    mix = overlap.get("class_mix") or {}
    if not mix:
        return None
    said = ", ".join(f"{category} {int(n):,}" for category, n in mix.items())
    return CLASS_MIX_WORDS[overlap.get("ami") is not None].format(mix=said)


def beside_tables(overlap: t.Mapping[str, t.Any], *, enrichment: bool = True) -> list[tuple[str, pd.DataFrame, str]]:
    """What is shown beside a reading's table of who is where, as ``(heading, table, words)``, in order: under
    case-control (and wherever AMI and ARI are not read, which the reader reads as case-control), how each category
    spreads over the clusters and the odds ratios against the reference category; otherwise, where ``enrichment``,
    each cluster against the rest. Only the tables the reading holds. **Pure.**"""
    out = []
    shares = shares_table(overlap)
    if shares is not None:
        out.append((SHARES_HEADING, shares, SHARES_WORDS))
    odds = odds_ratio_table(overlap)
    if odds is not None:
        out.append((ODDS_RATIO_HEADING, odds, ODDS_RATIO_WORDS.format(reference=overlap_reference(overlap))))
    rest = enrichment_table(overlap) if enrichment else None
    if rest is not None:
        out.append((ENRICHMENT_HEADING, rest, ENRICHMENT_WORDS))
    return out


def few_people_words(readings: t.Sequence[t.Mapping[str, t.Any]], *, per_part: bool) -> list[str]:
    """For each category with fewer than ``split_use.FEW_PEOPLE`` people read in some reading (its ``class_mix``), one
    warning: the fewest, and under nested cross-validation the parts where. **Pure.** ``split_use.FEW_PEOPLE`` is
    RISE UP's rule of thumb, not a published threshold (:data:`FEW_PEOPLE_WORDS`). A warning only: nothing is hidden
    or refused."""
    few: dict[str, dict[t.Any, int]] = {}
    for reading in readings:
        for category, n in (reading["overlap"].get("class_mix") or {}).items():
            if int(n) < split_use.FEW_PEOPLE:
                where = few.setdefault(str(category), {})
                fold = reading.get("fold")
                where[fold] = min(int(n), where.get(fold, int(n)))
    out = []
    for category, where in few.items():
        if per_part:
            parts = [f"part {fold}: {n}" for fold, n in sorted(where.items(), key=lambda kv: _sort_key(kv[0]))]
            said = _and_list(parts)
        else:
            said = f"{min(where.values())}"
        out.append(FEW_PEOPLE_WORDS.format(category=category, few=split_use.FEW_PEOPLE, where=said))
    return out


def _read_cells(overlap: t.Mapping[str, t.Any]) -> list[tuple[int, str, int]]:
    """A reading's contingency among the people in one category and one cluster: ``(cluster, category, n)``."""
    from_contingency = []
    for cell in overlap.get("contingency") or []:
        cluster, category, n = cell.get("cluster"), str(cell.get("state")), int(cell.get("n") or 0)
        if isinstance(cluster, str) or category in _NOT_READ_ROWS or n <= 0:
            continue
        from_contingency.append((int(cluster), category, n))
    return from_contingency


#: The contingency's columns of people not read by AMI and ARI (``analysis.clustering.MIXED``, ``UNLABELLED``), said
#: again because ``viz`` may not import ``analysis``; a test holds them equal.
_NOT_READ_ROWS: frozenset[str] = frozenset({"mixed", "unlabelled"})


def one_to_one(overlap: t.Mapping[str, t.Any]) -> bool:
    """Whether a reading's table is one to one among the people wholly in one category and one cluster: at least two
    clusters and two categories, each cluster holding people of one category only, and each category in one cluster
    only (the fact behind an AMI of 1, never the number's equality). **Pure.**"""
    cells = _read_cells(overlap)
    clusters = {c for c, _, _ in cells}
    categories = {s for _, s, _ in cells}
    return (len(clusters) >= 2 and len(categories) >= 2 and len(cells) == len(clusters) == len(categories))


def _rung_roles(record: t.Mapping[str, t.Any]) -> dict[str, str]:
    """Each model of an experiment by its role (``reference``, ``learner``, ``control``), from its record's
    ``overall_choice`` rungs, or ``described`` under Describe."""
    rungs = {**((record.get("overall_choice") or {}).get("rungs") or {}), **(record.get("described") or {})}
    return {str(r): str(info.get("role")) for r, info in rungs.items() if isinstance(info, t.Mapping)}


#: The comparison table's column marking the experiment's own choice, and what it says there.
CHOICE_COLUMN: str = "the experiment's choice"
CHOICE_MARK: str = "chosen without any label"


def comparison_table(table: pd.DataFrame, experiment: t.Mapping[str, t.Any]) -> pd.DataFrame:
    """A kept comparison's AMI and ARI (``agreement_table`` of its ``scores``, through
    ``experiments.results.agreement_rows``) as the page shows them: each model with what it is (:data:`ROLE_WORDS`),
    the experiment's own choice first and marked (:data:`CHOICE_COLUMN`; the experiment's record says which, made
    without any label), no best model marked. **Pure.**"""
    if not len(table):
        return table
    chosen = (experiment.get("overall_choice") or {}).get("chosen")
    roles = _rung_roles(experiment)
    base = table["model"].map(_base_rung)
    mine = base.eq(chosen) if chosen is not None else pd.Series(False, index=table.index)
    out = table.copy()
    out.insert(1, "is", base.map(lambda r: ROLE_WORDS.get(roles.get(r, ""), "")).to_numpy())
    out.insert(2, CHOICE_COLUMN, mine.map({True: CHOICE_MARK, False: ""}).to_numpy())
    order = sorted(range(len(out)), key=lambda i: not bool(mine.iloc[i]))
    return out.iloc[order].reset_index(drop=True)


def no_interval_words(comparison: t.Mapping[str, t.Any], table: pd.DataFrame) -> str | None:
    """Why a value of :func:`comparison_table` has no interval (:data:`NO_INTERVAL_WORDS`); ``None`` where every value
    has one. **Pure.**"""
    if not len(table):
        return None
    missing = False
    for value, interval in (("AMI", "AMI interval"), ("ARI", "ARI interval")):
        if value in table.columns and interval in table.columns:
            has_value = pd.to_numeric(table[value], errors="coerce").notna()
            empty = table[interval].fillna("").astype(str).eq("")
            missing = missing or bool((has_value & empty).any())
    if not missing:
        return None
    draws = (comparison.get("bootstrap") or {}).get("n")
    return NO_INTERVAL_WORDS["no_draws" if draws is not None and int(draws) == 0 else "cannot_vary"]


def shares_table(overlap: t.Mapping[str, t.Any]) -> pd.DataFrame | None:
    """How each category's people read spread over the clusters (a reading's ``column_shares``), a row per
    cluster and a column per category, each cell its people over the category's with the share: ``12 of 30 (40%)``.
    ``None`` where the reading holds none (it was not read under case-control). **Pure.**"""
    rows = overlap.get("column_shares") or []
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["cell"] = [f"{int(n):,} of {int(of):,} ({share:.0%})"
                     for n, of, share in zip(frame["n"], frame["n_category"], frame["share"])]
    table = frame.pivot_table(index="cluster", columns="category", values="cell", aggfunc="first", sort=True)
    table.index = [f"cluster {int(c)}" for c in table.index]
    table.columns.name = None
    return table.fillna("")


def odds_ratio_table(overlap: t.Mapping[str, t.Any]) -> pd.DataFrame | None:
    """A case-control reading's odds ratios (its ``odds_ratios``) as a reader sees them: per cluster and category,
    the category it is set against, the odds ratio and its 95% interval (Woolf's), and the four counts it is made of,
    two to a cell (:data:`ODDS_RATIO_COUNT_COLUMNS`); the odds ratio as :func:`ratio_words` says it, empty where
    undefined. ``None`` where the reading holds none. **Pure.**"""
    rows = overlap.get("odds_ratios") or []
    if not rows:
        return None
    category, against = ODDS_RATIO_COUNT_COLUMNS
    return pd.DataFrame({
        "cluster": [f"cluster {int(r['cluster'])}" for r in rows],
        "category": [str(r["category"]) for r in rows],
        "against": [str(r["reference"]) for r in rows],
        "odds ratio": [ratio_words(r.get("odds_ratio")) for r in rows],
        "95% interval": [interval_words(r.get("ci_low") if r.get("ci_low") is not None else np.nan,
                                        r.get("ci_high") if r.get("ci_high") is not None else np.nan) for r in rows],
        category: [_pair_words(r["a"], r["b"]) for r in rows],
        against: [_pair_words(r["c"], r["d"]) for r in rows],
    })


def _pair_words(here: t.Any, others: t.Any) -> str:
    """Two counts in one cell, *in this cluster / in the others*: ``12 / 1,030``."""
    return f"{int(here):,} / {int(others):,}"


def enrichment_table(overlap: t.Mapping[str, t.Any]) -> pd.DataFrame | None:
    """A reading's enrichment (``analysis.clustering.enrichment``: each cluster against the rest, filled where the
    people were drawn from the population) as a reader sees it, the odds ratio as :func:`ratio_words` says it, empty
    where undefined; ``None`` where it holds none (case-control). **Pure.**"""
    rows = overlap.get("enrichment") or []
    if not rows:
        return None
    return pd.DataFrame({
        "cluster": [f"cluster {int(r['cluster'])}" for r in rows],
        "category": [str(r["class"]) for r in rows],
        "people": [int(r["n"]) for r in rows],
        "of the cluster's": [int(r["n_cluster"]) for r in rows],
        "share": [r.get("share") for r in rows],
        "odds ratio against the other clusters": [ratio_words(r.get("odds_ratio")) for r in rows],
    })


#: The odds-ratio table's two columns of counts (:func:`odds_ratio_table`): the people of the category, then of the
#: category it is set against, each cell *in this cluster / in the other clusters*, so the four counts an odds ratio is
#: made of fit the page's width beside it; :data:`ODDS_RATIO_WORDS` says which is which.
ODDS_RATIO_COUNT_COLUMNS: tuple[str, str] = ("category: this cluster / others", "against: this cluster / others")

#: The columns of a reading's tables that hold numbers written as text (an odds ratio as :func:`ratio_words` says it,
#: empty where undefined; two counts in one cell), which a table aligns right, as it does its numbers.
NUMBERS_AS_TEXT: frozenset[str] = frozenset({"odds ratio", "odds ratio against the other clusters",
                                             *ODDS_RATIO_COUNT_COLUMNS})


def ratio_words(value: float | None) -> str:
    """An odds ratio as a cell shows it: three decimals, as :func:`interval_words` gives its interval, or **empty**
    where it is undefined (a reading records ``None`` where a count of zero leaves it so). Never a number column with
    gaps: a table draws a gap in one as the word "None", where its caption says the cell is empty. **Pure.**"""
    return "" if value is None or not np.isfinite(float(value)) else f"{float(value):.3f}"


def interval_words(low: float, high: float) -> str:
    """An interval as ``low to high`` (three decimals), or empty when either end is missing."""
    return "" if pd.isna(low) or pd.isna(high) else f"{low:.3f} to {high:.3f}"


#: :func:`agreement_table`'s held-out part column under nested cross-validation, and its row of the reading over every
#: part.
PART_COLUMN: str = "part"
POOLED_PART: str = "mean over the parts"


def agreement_table(rows: pd.DataFrame, *, per_part: bool, corrected: pd.DataFrame | None = None) -> pd.DataFrame:
    """AMI and ARI with their intervals, one row per model (and part), from ``experiments.results.agreement_rows``.

    Under ``nested_cv`` (``per_part``) every part has a row and the reading over every part is
    named "mean over the parts"; read on one side, the part column is dropped. ``corrected``, where the tab
    passes it (``experiments.results.corrected_intervals`` of the reading's scores by model and metric: Nadeau and
    Bengio's corrected interval of each reading over every part, from the parts' own values), adds the interval
    across the parts after each metric's interval, :data:`AGREEMENT_ACROSS_PARTS`, on the reading over every part
    alone and only beside a people interval; a column with no such value is left out.
    """
    table = rows.pivot_table(index=["rung", "fold"], columns="metric", values="value", aggfunc="first", sort=False)
    spans = rows.assign(interval=[interval_words(lo, hi) for lo, hi in zip(rows["ci_low"], rows["ci_high"])])
    spans = spans.pivot_table(index=["rung", "fold"], columns="metric", values="interval", aggfunc="first",
                              sort=False)
    people = rows.groupby(["rung", "fold"], sort=False)["n_participants"].first()
    out = pd.DataFrame({"AMI": table.get("ami"), "AMI interval": spans.get("ami"), "ARI": table.get("ari"),
                        "ARI interval": spans.get("ari"), "people read": people}).reset_index()
    if corrected is not None and per_part:
        out = _agreement_across_parts(out, rows, corrected)
    out = out.rename(columns={"rung": "model", "fold": PART_COLUMN})
    if not per_part:
        return out.drop(columns=[PART_COLUMN])
    pooled = set(rows.loc[rows["pooled"].to_numpy(dtype=bool), "fold"].astype(str))
    out[PART_COLUMN] = [(POOLED_PART if str(p) in pooled else p) for p in out[PART_COLUMN]]
    return out


#: :func:`agreement_table`'s interval across the parts of each metric, after its interval.
AGREEMENT_ACROSS_PARTS: dict[str, str] = {"ami": "AMI across the parts", "ari": "ARI across the parts"}

#: Said under an agreement table holding :data:`AGREEMENT_ACROSS_PARTS` (:func:`agreement_across_parts_words`): what
#: each of the two intervals of the reading over every part counts, in the words the found tables' caption uses
#: (:data:`_NARROW_WORDS`, :data:`_ACROSS_PARTS_WORDS`).
AGREEMENT_ACROSS_PARTS_WORDS: str = (f"On the *{POOLED_PART}* row, AMI and ARI each have two intervals, the first over "
                                     f"re-drawn people.{_NARROW_WORDS}{_ACROSS_PARTS_WORDS}")


def agreement_across_parts_words(table: pd.DataFrame) -> str | None:
    """:data:`AGREEMENT_ACROSS_PARTS_WORDS` where an agreement table (:func:`agreement_table`, or
    :func:`comparison_table` of one) holds an interval across the parts; ``None`` otherwise. **Pure.**"""
    return AGREEMENT_ACROSS_PARTS_WORDS if any(c in table.columns for c in AGREEMENT_ACROSS_PARTS.values()) else None


def _agreement_across_parts(out: pd.DataFrame, rows: pd.DataFrame, corrected: pd.DataFrame) -> pd.DataFrame:
    """``out`` (one row per model and part, before renaming) with :data:`AGREEMENT_ACROSS_PARTS` after each metric's
    interval: ``corrected``'s interval of the model's metric on the pooled row, where that row has a people interval
    and both ends are finite; empty elsewhere, and the column left out where it holds nothing."""
    pooled = set(rows.loc[rows["pooled"].to_numpy(dtype=bool), "fold"].astype(str))
    found = corrected.set_index([corrected["rung"].astype(str), corrected["metric"].astype(str)])
    for metric, column in AGREEMENT_ACROSS_PARTS.items():
        heading = f"{metric.upper()} interval"
        if heading not in out.columns:
            continue
        words = []
        for rung, fold, people in zip(out["rung"].astype(str), out["fold"].astype(str), out[heading]):
            low = high = float("nan")
            if fold in pooled and isinstance(people, str) and people and (rung, metric) in found.index:
                low, high = (float(found.loc[(rung, metric), CORRECTED_LOW]),
                             float(found.loc[(rung, metric), CORRECTED_HIGH]))
            words.append(interval_words(low, high) if np.isfinite(low) and np.isfinite(high) else "")
        if any(words):
            out.insert(list(out.columns).index(heading) + 1, column, words)
    return out
