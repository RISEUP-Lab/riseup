"""What the Models tab says about the models of an experiment, its plan and its runs, and the words it says them in.

**It decides about an experiment's layout; it never fits.** Models writes the
rungs (the spec's word for one model with its inputs; the page says *model*), the protocol, the selection and the
controls. What the registries offer is ``riseup.experiments.compose``'s, and what a rung *is* (a trivial baseline, a
model, a permutation control) is ``riseup.experiments.pipeline.rung_role``'s, the one rule; the dashboard calls them
and hands this module their answers as plain data (``viz`` imports neither ``models``, ``analysis`` nor ``experiments``):

- :data:`INTRO` -- the tab's introduction: one path, every model of the study read as one list,
  trained in one experiment and evaluated on the same held-out people; testing a kept model on another dataset is
  ``riseup.run.apply``'s, on the command line, not the dashboard's;
- :func:`selection_words`, :data:`INNER_QUESTION`, :data:`INNER_WORDS` and :func:`inner_captions` -- Models ①,
  *Model selection*: the design is Study design ⑤'s
  (:mod:`riseup.viz.views.split_use` maps each design to its protocol), so ① states no fact of it; under Hold-out and
  Describe it says what is chosen and that nothing is asked, and under nested cross-validation it asks how each round
  chooses its best model, each answer with what it costs and what the experiment loader refuses under it;
  :data:`INNER_ADVICE`, :func:`fold_sizes`, :func:`fold_sizes_words`, :func:`inner_advice_words` and
  :func:`candidates_words` -- above that question, one fixed line of advice with the study's own sizes (how many
  people of each group one fold holds, counted from the study's units) and how many candidate settings each round
  compares, with no answer marked as recommended;
- :data:`EXPERIMENT_SEED`, :data:`SEARCH_SEED` and :func:`read_only_settings` -- the seeds the page picks for the
  reader and never asks, shown read only with the other settings it does not ask, in
  three columns: the setting, its value and what it does, in Study design's words where it says them
  (``study_design.fixed_field_words``) and :data:`FIXED_WORDS`', :data:`SEED_WORDS` and :data:`SEARCH_SEED_WORDS`
  otherwise;
- :func:`metric_option` -- a score the best model may be chosen by, by its name in full;
- :data:`CUTOFF_QUESTION`, :func:`cutoff_answer_keys`, :func:`cutoff_answers`, :func:`cutoff_captions`,
  :func:`cutoff_choice`, :func:`cutoff_of` and their kin -- where the cut-off between the two groups comes from,
  asked beside the selection score for a binary classification: no cut-off, a number stated, the
  share of the group a high score points to among the people each model learned from, or one chosen on the
  model-selection set to make a chosen score largest. Which answers the design allows is the experiment's gate's
  answer (``compose.threshold_refusals``, whose keys are the policies themselves, ``models.schema.THRESHOLD_POLICIES``,
  the one definition: the answers are read from it, never listed here), and what a chosen cut-off may make largest
  for this study the threshold parser's and the gate's (``compose.threshold_objectives``: :func:`objectives_offered`,
  :func:`objectives_same_cutoff_words`, and :func:`objectives_missing_words` with ``compose.extreme_objectives``, those
  never offered); this module words them, and turns the answers into the experiment's
  ``threshold_policy`` and back; :func:`cutoff_intro` says what a score and a cut-off are, of the study's unit (a
  person, a recording session, a visit: ``results.LEVEL_WORDS``, never *result*) and its two groups, the other one
  named by :func:`other_group`; :func:`reported_words` what the selection score does and what Results reports
  instead; with more than two groups, :func:`cutoff_not_asked_words` says why nothing is
  asked and what is reported at each result's most likely group;
- :data:`DRAWS_WORDS` -- Models ④: what a permutation control's draws are and what they give (the control itself is
  ``model.permutation_control_words``'); :func:`controls_offered` and :data:`NO_CONTROL_UNDER_DESCRIBE` -- no
  control under Describe, which holds nobody out and whose experiment refuses one;
- :data:`ROLE_WORDS`, :func:`rung_line` and :func:`source_words` -- a model in the experiment's list, in a line: its
  plain name and key, a trivial baseline or a permutation control said so, and what it reads in words (its sources'
  parts from ``experiments.design.source_parts``, the source grammar's own parser);
- :data:`KIND_QUESTION`, :data:`KIND_WORDS`, :func:`model_kind`, :func:`kinds_offered`, :func:`kind_captions`,
  :data:`PLANNED_KINDS_WORDS`, :data:`MODEL_WORDS`, :func:`model_option` and :func:`model_line` -- adding a model in
  two steps: which kind of model (a trivial baseline, classical
  machine learning on a table of features, deep learning on the recording itself, or a foundation model for time
  series read by a small trained model, worded by :mod:`riseup.viz.views.foundation`; that no other kind is built
  said under them, never offered), then the model by its plain name; :func:`baseline_words` -- which trivial baseline
  the study holds and where the others are;
  :func:`families_offered`, :data:`FAMILIES_MISSING`, :data:`QUALITY_LABEL`, :data:`QUALITY_WORDS` and
  :func:`quality_words` -- a feature set's families a model may read (only those the set can compute) and its windows'
  quality measures; :data:`DEMOGRAPHIC_BASELINE_WORDS` -- age and sex alone, a demographic baseline;
  :data:`INPUTS_HEADING` and :data:`NOTHING_READ_HEADING` -- the heading over a model's inputs, and over none;
  :data:`INPUTS_MISSING` and :func:`inputs_missing` -- a model with nothing to read yet is still to choose, its
  settings unchecked until it has; :data:`DEMOGRAPHIC_ROLE_WORDS`, :data:`DEMOGRAPHIC_HINTS`,
  :func:`demographic_columns`, :func:`demographic_help`, :func:`demographic_none_words` and
  :func:`demographic_words` -- the participants columns each demographics role may read
  (``compose.demographics_roles``), likely ones first, never one the study's label file was made from;
  :data:`DEMOGRAPHIC_PROXY_WORDS` -- always under the pickers: a column recorded because of the illness can give the
  label away;
  :data:`NIGHT_STATISTIC_WORDS` and :func:`night_option` -- a night set's measures and summaries by plain name;
  :func:`night_columns_offered` and :func:`night_columns_empty_words` -- the measures offered, but those the dataset
  declares unusable or holds no value of, said under the list; :func:`night_set_missing` and :func:`night_set_begun`
  -- a night set half chosen is still to choose, never dropped;
- :func:`clusters_number_words`, :func:`search_offered` and :func:`free_name` -- under
  Describe (``descriptive``, a clustering of everyone with nobody held out), how each model's number of clusters is
  set (the number typed: the protocol chooses nothing) and how several numbers are
  compared, one model per number; and a new model's suggested name, one
  no other model of the experiment has;
- :data:`UNAVAILABLE_WORDS` -- why a model the analysis admits cannot run here (``registry.check_fit``);
- :func:`plan_sentence`, :func:`plan_units`, :func:`plan_people` and :func:`plan_rungs` -- a planned experiment
  (``compose.plan_summary``, the dry run's outcome) in words and small tables;
- :func:`checklist_line`, :func:`plan_counts_line`, :func:`launch_waits_words` and their kin -- ⑤ *Check and launch*:
  the checklist, the two buttons and why one waits (indexed over their own section, at the end of the module);
- :data:`ENDED_WORDS` and :data:`STEP_WORDS` -- the runs this app started, in words; :func:`recorded_row` (with
  :data:`RECORDED_COLUMNS`, :func:`chosen_words` and :data:`NO_LABELS_WORDS`) -- an experiment
  recorded on the dataset, in a row: the name it was saved under first, the model it chose by its
  plain name, its record's id last;
- :func:`settings_heading`, :func:`settings_explanation` (with :data:`HYPERPARAMETER_WORDS` and
  :data:`SEARCH_METHODS_WORDS`), :data:`SEARCH_QUESTION`, :data:`SEARCH_CHOICES`, :data:`METHOD_WORDS`,
  :func:`no_search_words`, the YAML's words (:data:`YAML_TOGGLE` and its kin), :data:`COMPUTE_ONLY_SETTINGS`,
  :func:`asked_settings`, :func:`settings_shown`, :func:`settings_hows` and :func:`settings_body` -- a model's
  hyperparameters form (never asking a setting of the computer, such as ``n_jobs``):
  what a hyperparameter is and how a search chooses them;
  whether each is given one value (preselected), searched or written in YAML, which it shows (one read under one choice only, while that choice is set to a value
  reading it: ``models.domains.reads``, which the gate holds), how each may be given under the search method, and the
  form as a search file's two keys (``params``, ``search``), which the experiment's own gate then reads
  (``compose.read_search``).
"""

from __future__ import annotations

import json
import re
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.viz.views import cohort_summary as cohort_summary_view
from riseup.viz.views import features as features_view
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import results as results_view
from riseup.viz.views import sleep as sleep_view
from riseup.viz.views import split_use
from riseup.viz.views import steps as steps_view
from riseup.viz.views import study_design as study_design_view
from riseup.viz.words import plural

__all__ = [
    "KEEPS_SCORING_WORDS",
    "LAUNCH_WEIGHTS_BUDGET_GIB",
    "keeps_scoring_models",
    "launch_flags",
    "ADD_CARD_READY",
    "ADD_CARD_TITLE",
    "ADD_WAIT_KIND",
    "ADD_WAIT_MODEL",
    "ADD_WAIT_REFUSED",
    "ADD_WAIT_SETTINGS",
    "BASELINE_NAME",
    "CANDIDATES_LATER",
    "CARD_READY",
    "CARD_TO_FIX",
    "CHECK_WAITS_INNER",
    "CHECK_WAITS_PROTOCOL",
    "CIRCADIAN_TAIL",
    "CLUSTERING_METRIC_HELP",
    "COMPUTE_ONLY_SETTINGS",
    "CONTROLS_NEED_HELD_OUT",
    "CONTROLS_NEED_LABELS",
    "CUTOFF_NONE",
    "CUTOFF_OBJECTIVE_QUESTION",
    "CUTOFF_QUESTION",
    "CUTOFF_VALUE_LABEL",
    "DEMOGRAPHIC_BASELINE_WORDS",
    "DEMOGRAPHIC_HINTS",
    "DEMOGRAPHIC_PROXY_WORDS",
    "DEMOGRAPHIC_ROLE_WORDS",
    "DESCRIBE_CLUSTERS_WORDS",
    "DESCRIBE_SCORE_WORDS",
    "DESCRIBE_SELECTION_WORDS",
    "DRAWS_WORDS",
    "EARLY_STOPPING_HELP",
    "EARLY_STOPPING_WORDS",
    "ENDED_WORDS",
    "EXPERIMENT_SEED",
    "FAMILIES_MISSING",
    "REFUSED_SET_MISSING",
    "store_option",
    "FIXED_WORDS",
    "FOLD_PEOPLE",
    "FOCAL_WORDS",
    "HOLD_OUT_SELECTION_WORDS",
    "HOW_WORDS",
    "HYPERPARAMETER_WORDS",
    "INNER_ADVICE",
    "INNER_QUESTION",
    "INNER_WORDS",
    "INPUTS_HEADING",
    "INPUTS_MISSING",
    "INTRO",
    "KIND_BASELINE",
    "KIND_QUESTION",
    "KIND_WORDS",
    "LAUNCH_NOT_YET",
    "LAUNCH_READY",
    "LAUNCH_TO_CHECK",
    "METHOD_WORDS",
    "METRIC_HELP",
    "MODEL_WORDS",
    "NIGHTS_UNREADABLE_WORDS",
    "NIGHTS_CONFLICT_MISSING",
    "NIGHT_MIN_MISSING",
    "NIGHT_STATISTICS_MISSING",
    "NIGHT_STATISTIC_WORDS",
    "NOTHING_READ_HEADING",
    "NOTHING_READ_WORDS",
    "NO_CONTROL_ADDED",
    "NO_CONTROL_UNDER_DESCRIBE",
    "NO_HYPERPARAMETERS",
    "NO_SEARCH",
    "OWN_SCORE_HELP",
    "OWN_SCORE_LABEL",
    "PLANNED_KINDS_WORDS",
    "QUALITY_LABEL",
    "QUALITY_WORDS",
    "READ_ONLY_COLUMNS",
    "REFUSED_LEAD",
    "ROLE_WORDS",
    "SAME_CUTOFF_WORDS",
    "SAVE_NAME_CAPTION",
    "SAVE_NAME_HELP",
    "SAVE_NAME_LABEL",
    "SEARCH_CHOICES",
    "SEARCH_METHODS_WORDS",
    "SEARCH_QUESTION",
    "SEARCH_SEED",
    "SEARCH_SEED_ROW",
    "SEARCH_SEED_WORDS",
    "SEED_ROW",
    "SEED_WORDS",
    "SCORE_HEADING_NO_CUTOFF",
    "STEP_HEADINGS",
    "STEP_TITLES",
    "STEP_WORDS",
    "TABLE_LOSS_WORDS",
    "TRIALS_HELP",
    "UNAVAILABLE_WORDS",
    "WAIT_BASELINE_CLUSTERS",
    "WAIT_INNER",
    "WAIT_MODEL",
    "WAIT_PROTOCOL",
    "WAIT_SCORE",
    "WRITE_YAML",
    "YAML_CAPTION",
    "YAML_HELP",
    "YAML_LABEL",
    "YAML_TOGGLE",
    "add_card_state_words",
    "asked_settings",
    "baseline_words",
    "candidates_words",
    "card_nights_words",
    "card_state_words",
    "card_wont_compete_words",
    "cards_problem_words",
    "check_waits",
    "chosen_numbers_words",
    "clusters_number_words",
    "controls_answer",
    "controls_offered",
    "cutoff_answer_keys",
    "cutoff_answers",
    "cutoff_asked",
    "cutoff_captions",
    "cutoff_choice",
    "cutoff_intro",
    "cutoff_not_asked_words",
    "cutoff_of",
    "cutoff_scores_words",
    "cutoff_value_help",
    "demographic_columns",
    "demographic_help",
    "demographic_none_words",
    "demographic_words",
    "families_offered",
    "fold_sizes",
    "fold_sizes_words",
    "gathered_sources",
    "free_name",
    "hyperparameter_words",
    "inner_advice_words",
    "inner_captions",
    "inputs_missing",
    "kind_captions",
    "kinds_offered",
    "metric_option",
    "model_kind",
    "model_line",
    "model_option",
    "metric_short",
    "models_count_words",
    "models_steps",
    "night_clock_words",
    "night_columns_empty_words",
    "night_columns_left_out_words",
    "night_conflict_words",
    "night_columns_offered",
    "night_set_begun",
    "night_set_missing",
    "night_min_help",
    "night_option",
    "night_set_problems",
    "night_statistics_left_out_words",
    "no_search_words",
    "objective_words",
    "objectives_missing_words",
    "objectives_offered",
    "objectives_same_cutoff_words",
    "other_group",
    "clustering_metric_help",
    "plan_compared",
    "plan_people",
    "plan_rungs",
    "plan_sentence",
    "plan_units",
    "step_heading",
    "quality_words",
    "read_only_settings",
    "reported_words",
    "rung_line",
    "search_offered",
    "selection_words",
    "settings_body",
    "settings_explanation",
    "settings_heading",
    "settings_hows",
    "settings_shown",
    "source_words",
    "still_words",
    "waiting_words",
    "wont_compete_words",
]

#: The tab's introduction: one path, every model of the study read as one list, trained in one
#: experiment and evaluated on the people the study held out, so they share one results table. It is drawn before the
#: design is known, so one clause says what holds under Describe, which holds nobody out (``split_use.DESIGN_CAPTIONS``:
#: the clusters describe these people only).
INTRO: str = ("Train models for the study designed on **Study design**: choose the models to compare and how the best "
              "is chosen, then check and launch. Every model reads the study's same windows and is evaluated on "
              "the people this study held out, so they appear together in one results table on **Results** (under "
              f"**{split_use.DESIGN_WORDS[split_use.DESCRIBE]}**, which holds nobody out, the models describe "
              "everyone).")

# --- ① Model selection ---------------------------------------------------------------------------------------------

#: The protocols of Hold-out and Nested cross-validation (``split_use.protocol_of``).
_SINGLE_SPLIT: str = split_use.protocol_of(split_use.HOLD_OUT)
_NESTED_CV: str = split_use.protocol_of(split_use.NESTED)

#: Models ① under Hold-out: nothing is asked, since ``single_split`` scores every setting and every model on
#: ``task_select``, the model-selection set (``models.experiment``, *Protocols*).
HOLD_OUT_SELECTION_WORDS: str = ("Each model's hyperparameters and the best model are chosen on the model-selection "
                                 "set, as set out in step ⑤ of the Study design tab. Nothing to choose here.")

#: Models ① under Describe: ``descriptive`` chooses nothing and holds nobody out.
DESCRIBE_SELECTION_WORDS: str = "Nothing is chosen: every model is read on everyone."

#: Models ③ under Describe, in place of the score: nothing is chosen, so several combinations of hyperparameters are
#: several models.
DESCRIBE_SCORE_WORDS: str = ("Nothing is chosen: each combination of hyperparameters is a model of its own, and every "
                             "model is read.")

#: The help of ③'s **Choose the best model by**, for a study of labels and for a clustering: the score every choice is
#: made on (a search's target is the experiment's ``selection.metric``, ``models.search``).
METRIC_HELP: str = ("The score every choice is made on: each model's hyperparameters, and the overall winner. It has "
                    "no default, because it decides what 'best' means.")
CLUSTERING_METRIC_HELP: str = "The score every choice is made on, on the model-selection set."

#: What a clustering's score asks, in a few words, by metric (``compose.clustering_selection_metrics``): said in the
#: help for the scores offered only, so a study with no label file reads nothing of AMI.
_CLUSTERING_METRIC_ASKS: dict[str, str] = {
    "ami": "AMI asks how well the clusters match the categories compared",
    "silhouette": "the silhouette asks how well the clusters are separated, with no label",
}


def clustering_metric_help(offered: t.Sequence[str]) -> str:
    """The help of ③'s **Choose the best model by** for a clustering: :data:`CLUSTERING_METRIC_HELP`, then what each
    score among ``offered`` asks, for those the page has words for. **Pure.**"""
    asks = [_CLUSTERING_METRIC_ASKS[m] for m in _CLUSTERING_METRIC_ASKS if m in offered]
    if not asks:
        return CLUSTERING_METRIC_HELP
    said = "; ".join(asks)
    return f"{CLUSTERING_METRIC_HELP} {said[:1].upper() + said[1:]}."


def selection_words(protocol: str | None) -> str | None:
    """What Models ① says under ``protocol`` where it asks nothing: Hold-out's and Describe's sentence; ``None``
    under nested cross-validation, where :data:`INNER_QUESTION` is asked instead, and while no design is chosen.
    **Pure.**"""
    return {_SINGLE_SPLIT: HOLD_OUT_SELECTION_WORDS, _DESCRIPTIVE: DESCRIBE_SELECTION_WORDS}.get(str(protocol))


#: Under nested cross-validation (``nested_cv``), how each round chooses its best model: the question, asked with
#: nothing chosen, and its answers by ``inner`` (``models.experiment.rounds_for``: the next fold, ``(k + 1) mod K``,
#: or inner rounds over the folds but the one evaluated).
INNER_QUESTION: str = "How should each round choose its best model?"
INNER_WORDS: dict[str, str] = {
    "holdout": "On the next fold, as its model-selection set",
    "cv": "By cross-validation over the remaining folds",
}

#: What each answer costs and what it refuses, by ``inner``, as ``models.experiment`` runs and loads it: under
#: ``"holdout"`` each setting is trained once per round, under ``"cv"`` once per remaining fold (``rounds_for``: the
#: *K* − 1 inner rounds, each choosing on one of the remaining folds; a trial's score is its mean over them), which the
#: runner's plan counts (``compose.plan_summary``'s ``n_fits``, said as the models trained: :func:`plan_sentence`).
_INNER_COST: dict[str, str] = {
    "holdout": "Quicker: fewer models to train.",
    "cv": ("Every combination of hyperparameters is tried on each remaining fold in turn, so the choice rests on more "
           "people and is steadier. Slower: each combination is trained once per remaining fold (the plan in ⑤ counts "
           "every model trained)."),
}
#: What each answer takes, for a study of labels: an array rung (a network) is refused under ``inner: "cv"``, whose
#: inner rounds are not built for it (``models.experiment.load_experiment``).
_INNER_NETWORKS: dict[str, str] = {
    "holdout": "Takes every model, deep-learning ones included.",
    "cv": "Deep-learning models are not available with it: they need the first answer, on the next fold.",
}
#: What each answer takes, for a clustering (no clustering model is a network): a model choosing its own setting by
#: a label-free score (the rung's own ``selection``) is refused under ``inner: "cv"``
#: (``models.experiment._check_clustering``).
_INNER_OWN_SCORE: dict[str, str] = {
    "holdout": "Takes every model, one choosing its own hyperparameters by a score that reads no label included.",
    "cv": ("A model choosing its own hyperparameters by a score that reads no label is not available with it: it "
           "needs the first answer, on the next fold."),
}
#: Said under the next fold where the loader refuses a cut-off chosen on the model-selection set there and accepts
#: another (``compose.threshold_refusals``): a classification of two groups. The page's first use of
#: *cut-off*, so it says what one is.
_INNER_NO_TUNED_CUTOFF: str = ("With this answer, ③ cannot choose the cut-off (the score that separates the two "
                               "groups) on the model-selection set.")


def inner_captions(*, clustering: bool, tuned_cutoff_refused: bool) -> list[str]:
    """What each answer to :data:`INNER_QUESTION` means, in :data:`INNER_WORDS`' order. **Pure.**

    ``clustering`` words what a clustering's models refuse instead of a network's; ``tuned_cutoff_refused`` adds,
    under the next fold, that the cut-off cannot be chosen on the model-selection set: the dashboard passes the
    loader's answer (``compose.threshold_refusals`` under ``inner: "holdout"`` refusing ``tuned`` while
    :func:`cutoff_asked`), so the sentence appears only where ③ asks where the cut-off comes from.
    """
    takes = _INNER_OWN_SCORE if clustering else _INNER_NETWORKS
    out = []
    for inner in INNER_WORDS:
        words = [_INNER_COST[inner], takes[inner]]
        if inner == "holdout" and tuned_cutoff_refused:
            words.append(_INNER_NO_TUNED_CUTOFF)
        out.append(" ".join(words))
    return out


#: Said above :data:`INNER_QUESTION` for a study of labels or values: one fixed line of advice, the same for every
#: study, then the study's own sizes (:func:`fold_sizes_words`). It states only what the methods literature agrees
#: on: choosing on one small part is unbiased but noisy, and averaging over several parts is steadier (Cawley and
#: Talbot 2010, JMLR 11:2079; Arlot and Celisse 2010, Statistics Surveys 4:40). No published threshold says when a
#: fold is too small, so the page marks neither answer as recommended. Its last clause is the experiment loader's
#: refusal of a network (an array rung) under ``inner: "cv"`` (``models.experiment.load_experiment``), which
#: :func:`inner_captions` also says. Never said for a clustering (:func:`inner_advice_words`).
INNER_ADVICE: str = ("Each round chooses its model on people it was not trained on. Choosing on a single fold is "
                     "quicker, but with few people in it the choice depends heavily on who happens to be there. "
                     "Averaging over the remaining folds is steadier and is the usual choice when groups are small; "
                     "it takes longer and is not yet available for deep-learning models.")

#: The one column of :func:`fold_sizes` for a study with no groups (a value, a clustering): its people.
FOLD_PEOPLE: str = "people"


def fold_sizes(units: pd.DataFrame, *, groups: t.Sequence[str] | None) -> pd.DataFrame | None:
    """How many people each fold holds, of each group: one row per fold, every count exact. **Pure.**

    ``units`` is the study's units as an experiment's plan builds them (``tasks.support.build_task``'s ``units``: one
    row per window, with ``participant_id``, ``outer_fold``, the fold of its person in the split, and ``target``), so
    the folds are those the rounds of nested cross-validation choose on, one at a time: the next fold, or each
    remaining fold in turn (``models.experiment.rounds_for``). ``groups`` are the study's groups in ②'s order (the
    task spec's ``classes``), a column each, every one even where a fold holds nobody of it; a person with windows in
    two groups is counted in both, as the plan counts the people per part (``compose.plan_summary``'s ``people``).
    ``groups`` ``None`` (a value, or a clustering) gives one column, :data:`FOLD_PEOPLE`. The rows are indexed by the
    fold's number, in order; ``None`` where no unit has a fold.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    if "outer_fold" not in units.columns or not units["outer_fold"].notna().any():
        return None
    held = units.loc[units["outer_fold"].notna().to_numpy(dtype=bool)]
    folds = held["outer_fold"].astype(int).to_numpy()
    people = pd.DataFrame({pid: held[pid].astype(str).to_numpy(), "fold": folds})
    if groups is None:
        table = people.groupby("fold")[pid].nunique().to_frame(FOLD_PEOPLE)
    else:
        people["group"] = held["target"].astype("string").to_numpy()
        pairs = people.dropna(subset=["group"]).drop_duplicates()
        table = (pairs.groupby(["fold", "group"])[pid].nunique().unstack(fill_value=0)
                 .reindex(index=sorted(set(folds)), columns=[str(g) for g in groups], fill_value=0))
    table = table.sort_index().fillna(0).astype(int)
    table.index.name = "fold"
    table.columns.name = None
    return table


def _counts_words(values: t.Iterable[t.Any]) -> tuple[str, bool]:
    """``"8"``, or ``"7 to 8"`` where the folds differ, and whether it reads as one (a single 1)."""
    counts = [int(v) for v in values]
    low, high = min(counts), max(counts)
    return (f"{low:,}" if low == high else f"{low:,} to {high:,}"), low == high == 1


def fold_sizes_words(table: pd.DataFrame | None) -> str | None:
    """The study's own sizes, in a sentence (:func:`fold_sizes`): how many people one fold holds of each group, a
    group by its name as the page writes one (``Here, one fold holds 8 *patients* and 7 *controls*.``), or how many
    people where the study has no groups (``Here, one fold holds 15 people.``); a range where the folds differ
    (``7 to 8``). Every count exact. ``None`` without a table. **Pure.**"""
    if table is None or not len(table):
        return None
    if list(table.columns) == [FOLD_PEOPLE]:
        said, one = _counts_words(table[FOLD_PEOPLE])
        return f"Here, one fold holds {said} {'person' if one else 'people'}."
    return "Here, one fold holds " + _and([f"{_counts_words(table[g])[0]} *{g}*" for g in table.columns]) + "."


def inner_advice_words(sizes: pd.DataFrame | None, *, clustering: bool) -> str | None:
    """What Models ① says above :data:`INNER_QUESTION`: :data:`INNER_ADVICE`, then the study's own sizes
    (:func:`fold_sizes_words`) where they are known. **Pure.**

    For a clustering, the sizes alone, ``None`` without them: the advice speaks of groups and of deep-learning models,
    and no clustering model is a network; nor does the literature hold a usual way for a clustering to choose.
    """
    said = fold_sizes_words(sizes)
    if clustering:
        return said
    return INNER_ADVICE if said is None else f"{INNER_ADVICE} {said}"


#: Said under the advice while the models are still to choose (``experiments.design.candidate_settings`` gives
#: ``None``): the number of candidate settings is known only once ② holds a model that learns.
CANDIDATES_LATER: str = "How many candidate settings each round compares is known once the models are chosen in ②."


def candidates_words(n: int | None) -> str:
    """How many candidate settings each round compares, ``n`` (``experiments.design.candidate_settings``: each
    model that competes, once for each combination of hyperparameters it tries); :data:`CANDIDATES_LATER` where it
    is ``None``. **Pure.**"""
    if n is None:
        return CANDIDATES_LATER
    return (f"Each round compares {plural(int(n), 'candidate setting')}: each model chosen in ②, once for each "
            "combination of hyperparameters it tries.")


# --- ③ where the cut-off between the two groups comes from -------------------------------------------------------

#: The answer setting no cut-off. The other answers are the threshold policies, ``models.schema.THRESHOLD_POLICIES``,
#: the one definition: ``viz`` imports no ``models``, so they come in as the keys of the tab's ``refusals``
#: (``compose.threshold_refusals``) and :func:`cutoff_answer_keys` puts them in the page's order.
CUTOFF_NONE: str = "none"

#: The question, asked beside the selection score for a classification of two groups, with nothing chosen.
CUTOFF_QUESTION: str = "Where does the cut-off between groups come from?"

#: The number a stated cut-off asks for, and what a chosen one is asked to make largest.
CUTOFF_VALUE_LABEL: str = "The cut-off"
CUTOFF_OBJECTIVE_QUESTION: str = "What should the cut-off make largest?"

_GROUP: str = "the group a high score points to"

#: What still has to be chosen, said in the page's "Still to choose" line.
_CUTOFF_MISSING: dict[str, str] = {
    "answer": "where the cut-off between groups comes from",
    "refused": "an answer to where the cut-off comes from that this design allows",
    "fixed": "the cut-off's number",
    "tuned": "what the cut-off makes largest",
}

#: A cut-off chosen on the model-selection set, by the protocol and its inner (``models.experiment``'s
#: *Thresholds*): under ``single_split`` it is chosen with the select model, which is then not refitted (``refit``
#: false); under ``nested_cv`` with ``inner: "cv"`` it is chosen on the inner rounds' pooled out-of-fold
#: scores and used for the round's refit model.
_TUNED_WORDS: dict[tuple[str, str | None], str] = {
    ("single_split", None): (
        "Each score on the model-selection set is tried as the cut-off, and the one that makes the score you choose "
        "below largest is kept. The chosen model then does not learn again from the model-selection set before it is "
        "evaluated, since the cut-off was chosen for the model as it was."),
    ("nested_cv", "cv"): (
        "In each round, each score the cross-validation over the remaining folds gives on its model-selection folds is "
        "tried as the cut-off, and the one that makes the score you choose below largest is kept, for the model that "
        "then learns from all of those folds."),
}
_TUNED_ANY: str = ("Each score on the model-selection set is tried as the cut-off, and the one that makes the score "
                   "you choose below largest is kept.")

#: Why a cut-off chosen on the model-selection set is not offered under nested cross-validation choosing on the next
#: fold (the loader's refusal): each round would keep its select model unrefitted while the kept
#: model of the final round is a refit, so the rounds would validate another procedure than the one kept.
_TUNED_ON_THE_NEXT_FOLD: str = (
    "Not available while each round chooses on the next fold: each round's model would not learn again from that fold "
    "once its cut-off is chosen, but the kept model does, so the rounds would not test the way the kept model is made. "
    "Choose cross-validation in ① to use it.")

_UNAVAILABLE_SUFFIX: str = " (not available with this design)"

def _group(positive: str | None) -> str:
    """The group a high score points to, by its name (as ②'s warnings write a group) where the study names it."""
    return f"*{positive}*" if positive else _GROUP


def _other(negative: str | None) -> str:
    """The other group, by its name where the study names it (:func:`other_group`)."""
    return f"*{negative}*" if negative else "the other group"


def _unit(level: t.Any) -> str:
    """Whom one score describes, by the task's level (``results.LEVEL_WORDS``): the page names the scored unit by it,
    never *result*; a person where the level is not known."""
    return results_view.LEVEL_WORDS.get(str(level), "person")


def _plural(level: t.Any) -> str:
    """:func:`_unit` in the plural (``results.LEVEL_PLURALS``)."""
    return results_view.LEVEL_PLURALS.get(str(level), "people")


def other_group(groups: t.Iterable[str], positive: str | None) -> str | None:
    """The group a low score points to: of a two-group study's ``groups`` (the task spec's ``classes``, by name), the
    one that is not ``positive``; ``None`` where there are not two groups or ``positive`` is not one of them.
    **Pure.**"""
    names = [str(name) for name in groups]
    if positive is None or len(names) != 2 or str(positive) not in names:
        return None
    return next(name for name in names if name != str(positive))


def cutoff_intro(positive: str | None, *, negative: str | None = None, level: t.Any = None) -> str:
    """What a score and a cut-off are, said under :data:`CUTOFF_QUESTION`, of the study's
    unit at ``level`` (:func:`_unit`) and its two groups: ``positive``, the one a high score points to, and
    ``negative`` (:func:`other_group`). **Pure.**

    At a cut-off a unit is counted in the group a high score points to when its score is at or above it (``score >=
    threshold``, ``analysis.metrics.classification``); AUROC reads the scores' ranking, so it needs none.
    """
    group, unit = _group(positive), _unit(level)
    return (f"For each {unit}, a model gives a score, usually its probability, from 0 to 1, that the {unit} is in "
            f"{group}. A **cut-off** (or decision threshold) turns that score into a group: at or above it, the {unit} "
            f"is counted in {group}; below it, in {_other(negative)}. Sensitivity, specificity and the other scores "
            f"that count {_plural(level)} in each group need a cut-off. The area under the ROC curve looks at every "
            "cut-off at once, so it needs none.")


def cutoff_asked(refusals: t.Mapping[str, str | None]) -> bool:
    """Whether the question is asked: the loader accepts at least one policy for the study
    (``compose.threshold_refusals``; none for a task that is not binary). **Pure.**"""
    return any(refusal is None for refusal in refusals.values())


def cutoff_answer_keys(refusals: t.Mapping[str, str | None]) -> tuple[str, ...]:
    """The question's answers in the page's order: :data:`CUTOFF_NONE`, then each threshold policy. **Pure.**

    The policies are ``refusals``' keys (``compose.threshold_refusals``: every one of
    ``models.schema.THRESHOLD_POLICIES``, the one definition, with the gate's refusal of it or ``None``), in its
    order, so the page lists what the library holds and restates no list of its own.
    """
    return (CUTOFF_NONE, *refusals)


def cutoff_answers(positive: str | None, *, level: t.Any, refusals: t.Mapping[str, str | None]) -> dict[str, str]:
    """Each answer of :func:`cutoff_answer_keys` in words, an answer the design does not allow marked so. **Pure.**"""
    group = _group(positive)
    words = {
        CUTOFF_NONE: "None: report only the scores that need no cut-off",
        "fixed": "A number you give",
        "train_prevalence": f"The share of {group} among the {_plural(level)} each model learned from",
        "tuned": "Chosen on the model-selection set",
    }
    refused = {name for name, refusal in refusals.items() if refusal}
    return {key: words[key] + (_UNAVAILABLE_SUFFIX if key in refused else "") for key in cutoff_answer_keys(refusals)}


def cutoff_captions(positive: str | None, *, level: t.Any, protocol: str | None, inner: str | None,
                    refusals: t.Mapping[str, str | None]) -> list[str]:
    """What each answer means, in :func:`cutoff_answer_keys`' order, under the design (``protocol``, ``inner``).
    **Pure.**

    An answer the loader refuses (``refusals``, ``compose.threshold_refusals``) says why instead: in the page's words
    for a chosen cut-off under nested cross-validation choosing on the next fold, in the loader's own otherwise.
    """
    group, unit, noun = _group(positive), _unit(level), _plural(level)
    words = {
        CUTOFF_NONE: "Only the scores that need no cut-off are reported, such as the area under the ROC curve.",
        "fixed": (f"Each {unit}'s score is compared with your number: at or above it, the {unit} is counted in "
                  f"{group}."),
        "train_prevalence": (f"For example, with 30% of the {noun} a model learned from in {group}, a score of 0.3 or "
                             f"more counts a {unit} in it. It reads no label of the {noun} evaluated."),
        "tuned": _TUNED_WORDS.get((str(protocol), inner), _TUNED_ANY),
    }
    for name, refusal in refusals.items():
        if refusal and name in words:
            words[name] = (_TUNED_ON_THE_NEXT_FOLD if (name, protocol, inner) == ("tuned", "nested_cv", "holdout")
                           else f"Not available with this design: {refusal}")
    return [words[key] for key in cutoff_answer_keys(refusals)]


def cutoff_value_help(positive: str | None, *, level: t.Any = None) -> str:
    """The stated cut-off's help: what it is compared with, of the study's unit at ``level``. **Pure.**"""
    unit = _unit(level)
    return (f"A {unit} whose score is at or above this number is counted in {_group(positive)}. Most models give a "
            "probability, from 0 to 1.")


def metric_option(name: str) -> str:
    """A score the best model may be chosen by (``compose.selection_metrics``), as ③'s list offers it: its name in
    full, first letter upper case (``results.metric_name``: ``Area under the ROC curve (AUROC)``). **Pure.**"""
    text = results_view.metric_name(name)
    return text[:1].upper() + text[1:]


def objective_words(name: str, *, prevalence_dependent: bool) -> str:
    """One objective a chosen cut-off may make largest (``compose.threshold_objectives``), in words. **Pure.**"""
    text = results_view.objective_name(name)
    text = text[:1].upper() + text[1:]
    return text + (", which depends on how common each group is" if prevalence_dependent else "")


def objectives_offered(objectives: t.Mapping[str, t.Mapping[str, t.Any]]) -> list[str]:
    """The objectives a chosen cut-off is offered to make largest: those the experiment's gate accepts for this study
    (``compose.threshold_objectives``, ``refusal`` ``None``), in its order. **Pure.**"""
    return [name for name, about in objectives.items() if not about.get("refusal")]


#: Why Youden's J and balanced accuracy, both offered, choose the same cut-off: both are kept.
SAME_CUTOFF_WORDS: str = (
    "Youden's J and balanced accuracy choose the same cut-off: balanced accuracy is (J + 1) / 2, so the cut-off that "
    "makes one largest makes the other largest too, and where several cut-offs tie, both take the highest.")

#: Where each objective never offered (``compose.extreme_objectives``) is largest on its own, ``{group}`` the group a
#: high score points to (``analysis.thresholds.EXTREME_OBJECTIVES`` gives the library's reasons).
_EXTREME_WORDS: dict[str, str] = {
    "recall": "sensitivity at one low enough that every score in {group} reaches it",
    "specificity": "specificity at one high enough that no score outside {group} reaches it",
    "precision": "precision usually at a very high one, which only the few highest scores reach",
}


def objectives_same_cutoff_words(offered: t.Sequence[str]) -> str | None:
    """:data:`SAME_CUTOFF_WORDS` where both Youden's J and balanced accuracy are offered (:func:`objectives_offered`);
    ``None`` otherwise. ``analysis.thresholds.tune_threshold`` takes the highest cut-off on a tie for both, two values
    tying by ``models.schema.scores_tie``. **Pure.**"""
    return SAME_CUTOFF_WORDS if {"youden", "balanced_accuracy"} <= set(offered) else None


def objectives_missing_words(objectives: t.Mapping[str, t.Mapping[str, t.Any]], *, extreme: t.Sequence[str],
                             positive: str | None = None) -> str | None:
    """Why an objective is not offered, said under the list: those the gate refuses for this study
    (``compose.threshold_objectives``), then those never offered on any design (``extreme``,
    ``compose.extreme_objectives``); ``None`` where there are none. **Pure.**

    The gate refuses one depending on how common each group is where the study chose how many people to recruit in
    each group (``experiments.check_scoring``): unlike the score that chooses the best model,
    which judges every model on the same mix, the cut-off is kept with the model. Any other refusal is said in the
    gate's words.
    Sensitivity, specificity and precision are never offered: on its own, each is largest at an extreme cut-off,
    where :data:`_EXTREME_WORDS` says.

    Raises
    ------
    KeyError
        An objective in ``extreme`` with no words in :data:`_EXTREME_WORDS`.
    """
    on_the_mix = [n for n, about in objectives.items() if about.get("refusal") and about.get("prevalence_dependent")]
    words = []
    if on_the_mix:
        listed = _and([results_view.objective_name(n) for n in on_the_mix])
        one = len(on_the_mix) == 1
        words.append(
            f"{listed[:1].upper()}{listed[1:]} {'is' if one else 'are'} not offered: {'it depends' if one else 'they depend'}"
            f" on how common each group is, so a cut-off chosen on {'it' if one else 'them'} would suit the mix of "
            "groups this study chose to recruit, not the people the model is later used on.")
    for name, about in objectives.items():
        if about.get("refusal") and name not in on_the_mix:
            text = results_view.objective_name(name)
            words.append(f"{text[:1].upper()}{text[1:]} is not offered: {about['refusal']}")
    if extreme:
        listed = _and([results_view.objective_name(n) for n in extreme])
        where = "; ".join(_EXTREME_WORDS[n].format(group=_group(positive)) for n in extreme)
        one = len(extreme) == 1
        words.append(f"{listed[:1].upper()}{listed[1:]} {'is' if one else 'are'} never offered: on its own, "
                     f"{'it' if one else 'each'} is largest at an extreme cut-off ({where}).")
    return " ".join(words) or None


def cutoff_choice(answer: str | None, *, refusals: t.Mapping[str, str | None], value: float | None = None,
                  objective: str | None = None) -> tuple[dict[str, t.Any] | None, str | None]:
    """The experiment's ``metrics.threshold_policy`` from the answers, and what is still to choose. **Pure.**

    Returns ``(policy, missing)``: ``(None, None)`` for *None* (no cut-off, chosen on purpose); the policy as
    ``analysis.thresholds.parse_policy`` reads it once complete; ``(None, words)`` while anything is still to choose,
    or the answer is not one of ``refusals``' policies (``compose.threshold_refusals``) or is one the design does not
    allow.
    """
    if answer == CUTOFF_NONE:
        return None, None
    if answer not in refusals:
        return None, _CUTOFF_MISSING["answer"]
    if refusals[answer]:
        return None, _CUTOFF_MISSING["refused"]
    if answer == "fixed":
        if value is None:
            return None, _CUTOFF_MISSING["fixed"]
        return {"policy": "fixed", "value": float(value)}, None
    if answer == "tuned":
        if not objective:
            return None, _CUTOFF_MISSING["tuned"]
        return {"policy": "tuned", "objective": str(objective)}, None
    return {"policy": answer}, None


def cutoff_of(policy: t.Mapping[str, t.Any] | None) -> tuple[str, float | None, str | None]:
    """A saved experiment's ``metrics.threshold_policy`` as the answers, ``(answer, value, objective)``: what
    :func:`cutoff_choice` reads back into the same policy. ``None`` is the answer *None*. **Pure.**"""
    if not policy:
        return CUTOFF_NONE, None, None
    value = policy.get("value")
    return str(policy.get("policy")), None if value is None else float(value), policy.get("objective")


#: What the selection score does and what is reported instead (one paragraph in place of the
#: glossary's *model selection* and a sentence of its own). The score picked chooses on the model-selection set only
#: (``models.search``, ``models.experiment``'s overall choice); Results reports the study's scores
#: (``compose.reported_metrics``, never the reader's pick, which is not itself reported where it depends on how common
#: each group is in a study with a number chosen for each group) on the evaluation set (``task_evaluate``). Its people
#: are *kept aside*, never *throughout*: under ``nested_cv`` a round's evaluation fold is learned from and chosen on by
#: the other rounds, and the kept model learns from everyone, so what holds is that round's.
#: Why the evaluation set: the model-selection set was used to choose, so it cannot also say how good the choice is.
_REPORTED: str = ("The score you pick only chooses the model, on the model-selection set (under nested "
                  "cross-validation, each round's model-selection fold or folds). Because this set was used to "
                  "choose, it cannot also say fairly how good the choice is: picking the highest score also picks up "
                  "chance differences between models, so the winner's score there tends to be too high. Results "
                  "therefore reports this study's scores on the evaluation set: people kept aside, whom no model "
                  "learned from and on whom nothing was chosen (under nested cross-validation, each round's "
                  "evaluation fold, kept aside from that round's models and choices).")

#: Added where :data:`CUTOFF_QUESTION` follows: its answer adds the scores computed at a cut-off.
_REPORTED_CUTOFF: str = "Scores that need a cut-off (explained below) are reported once you say where it comes from."


def reported_words(*, asked: bool) -> str:
    """What the selection score does and what is reported instead, said under it; ``asked``: whether
    :data:`CUTOFF_QUESTION` follows, whose answer adds the scores computed at a cut-off. **Pure.**"""
    return f"{_REPORTED} {_REPORTED_CUTOFF}" if asked else _REPORTED


def chosen_numbers_words(prevalence: t.Mapping[str, bool], *, representative: bool,
                         positive: str | None) -> str | None:
    """Said under ③'s scores for a study that chose how many people to recruit in each group (no ``representative``
    sample): the share of each group in it is not its share in a clinic or the population, and the scores that depend
    on it change with it even when the model does not, so they are not reported; they may still choose the best
    model, every model being judged on the same mix. **Pure.**

    ``prevalence``: each score offered, with whether it depends on how common each group is
    (``experiments.design.selection_prevalence``), named in running text (``results.metric_name``), the sentence's
    first letter alone in upper case. ``positive``:
    the group a high score points to, named with two groups (the task's ``positive_class``) and ``None`` with more;
    with two groups and AUPRC listed, its value for a model guessing at random is said: the share of that group. The
    numbers of people in each group are not said: the Models tab holds none. ``None`` where the study names people
    drawn from the population, or no such score is offered.
    """
    names = [results_view.metric_name(m) for m, depends in prevalence.items() if depends]
    if representative or not names:
        return None
    listed = _and(names)
    listed = listed[:1].upper() + listed[1:]
    one = len(names) == 1
    change = "changes" if one else "change"
    if positive:
        group = _group(positive)
        share = f"the share of {group} in it is not their share in a clinic or the population"
        moves = f"{listed} {change} with that share even when the model does not"
        if prevalence.get("auprc"):
            moves += (": a model guessing at random has an AUPRC close to the share of "
                      f"{group} among the people evaluated")
    else:
        share = "the share of each group in it is not its share in a clinic or the population"
        moves = f"{listed} {change} with those shares even when the model does not"
    which, they = ("this score is", "It") if one else ("these scores are", "They")
    return (f"This study chose how many people to recruit in each group, so {share}. {moves}. So {which} not "
            f"reported. {they} can still choose the best model, since every model is judged on the same mix.")


def cutoff_not_asked_words(n_groups: int, *, scores: t.Mapping[str, bool], representative: bool,
                           level: t.Any = None) -> str | None:
    """Said where the question is not asked of a classification: with more than two groups, that there is no one
    cut-off, that each unit at ``level`` (:func:`_unit`) is counted in its most likely group, and which scores are reported there under this
    study's answer to Study design ⑥. **Pure.**

    ``scores``: the scores at the most likely group, each with whether it depends on how common each group is
    (``compose.most_likely_group_metrics``); such a score is reported only where ``representative``, the study naming
    people drawn from the population (``compose.reported_metrics``). ``None`` for two groups or
    none.
    """
    if n_groups <= 2:
        return None
    reported = [results_view.score_name(m) for m, depends in scores.items() if representative or not depends]
    left_out = [results_view.score_name(m) for m, depends in scores.items() if depends and not representative]
    words = [f"With more than two groups there is no one cut-off between them, so none is asked: each {_unit(level)} is "
             "counted in its most likely group."]
    if reported:
        words.append(f"There, this study reports {_and(reported)}.")
    if left_out:
        listed = _and(left_out)
        one = len(left_out) == 1
        words.append(f"{listed[:1].upper()}{listed[1:]} {'is' if one else 'are'} not reported: "
                     f"{'it depends' if one else 'they depend'} on how common each group is, and this study chose "
                     "how many people to recruit in each group. "
                     f"{'Its value' if one else 'Their values'} would change with that choice even when the model "
                     "does not, and say nothing of a clinic or the population.")
    return " ".join(words)


def cutoff_scores_words(with_cutoff: t.Sequence[str], without: t.Sequence[str]) -> str | None:
    """The scores a cut-off adds to the report, in words: ``compose.reported_metrics`` with the chosen policy and
    without one; ``None`` where it adds none. **Pure.**"""
    added = [m for m in with_cutoff if m not in set(without)]
    if not added:
        return None
    return (f"With this cut-off, also reported: {', '.join(results_view.score_name(m) for m in added)}. Scores that "
            "depend on how common each group is are computed only where step ⑥ of the Study design tab names people "
            "drawn from the population.")


# --- ④ controls -----------------------------------------------------------------------------------------------------

#: Said in ④ under Describe, in place of the control's form: ``descriptive`` holds nobody out, and the experiment
#: refuses a permutation control under it, since a control is read on held-out people's labels
#: (``models.experiment._check_descriptive``; a test holds :func:`controls_offered` to the loader's refusal).
NO_CONTROL_UNDER_DESCRIBE: str = ("Describe holds nobody out, so a permutation control would have no one to be scored "
                                  "on: none is offered.")


def controls_offered(protocol: str | None) -> bool:
    """Whether ④ offers a permutation control under ``protocol``: never under Describe (``descriptive``), whose
    experiment refuses one (:data:`NO_CONTROL_UNDER_DESCRIBE`); the page never offers what the loader refuses.
    **Pure.**"""
    return protocol != _DESCRIPTIVE


#: Said under ④'s **Draws**: a control's draws are its seeds (``compose.control_body``), each a shuffle with the model
#: trained again (``models.experiment``, *The permutation control*); fewer than ``analysis.permutation.MIN_DRAWS`` (20)
#: are read and marked weak, one is not read (``permutation.NOT_READ``); and the draws give the model the control copies
#: its p-value, (k + 1) / (B + 1), at least 1 / (B + 1) (``permutation.permutation_p_value``), which Results shows
#: (``results.p_value_words``). A test holds the 20 to ``MIN_DRAWS``.
DRAWS_WORDS: str = ("Draws: how many times the labels are shuffled, each with the model trained again. 20 or more give "
                    "a full reading; fewer are marked weak, and one alone is not read. The draws also give the real "
                    "model a p-value on Results, which can be no smaller than 1 / (draws + 1).")


#: Why a model the analysis admits cannot run on this dataset (``models.registry.UNAVAILABLE_REASONS``, the three
#: reasons ``registry.check_fit`` gives), in words a reader can act on.
UNAVAILABLE_WORDS: dict[str, str] = {
    "input_contract": "it reads a signal or a resolution this dataset's recordings do not have",
    "licence": "its licence does not permit this use",
    "weights": "what it needs to run (a library, or its trained weights) is not installed on this machine",
}

#: What a rung is (``experiments.pipeline.rung_role``: ``models.schema.RESULT_ROLES``), in the page's words: Results'
#: own map, so a model is called the same on both tabs.
ROLE_WORDS: dict[str, str] = results_view.ROLE_WORDS


#: The role a model's line leaves unsaid: a model's own (``experiments.pipeline.rung_role``'s ``"learner"``); a trivial
#: baseline and a permutation control are named so.
_LEARNER: str = "learner"

#: A demographics source's roles (``compose.demographics_roles``: ``tabular.DEMOGRAPHICS_KINDS``), as the page says
#: them: the add form's choices and a model's line.
DEMOGRAPHIC_ROLE_WORDS: dict[str, str] = {"age": "age", "birth_year": "year of birth", "sex": "sex"}


def _and(items: t.Sequence[str], last: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c`` (``last``: the word before the last item); ``""`` for none."""
    items = list(items)
    return ", ".join(items[:-1]) + f" {last} " + items[-1] if len(items) > 1 else "".join(items)


def source_words(part: t.Mapping[str, t.Any]) -> str:
    """One source of a table model in words, from its parts (``experiments.design.source_parts``, the source
    grammar's own parser): ``the feature set `S` (descriptive)``, ``the quality measures of the windows of `S```,
    ``age (`alter`) and sex (`geschlecht`)``, ``a summary of their nights (`logreg_nights`)``; any other source as
    written. **Pure.**"""
    kind, name = part.get("kind"), part.get("name")
    if kind == "features":
        picked = [*part.get("families", ()), *(f"`{c}`" for c in part.get("named", ()))]
        return f"the feature set `{name}`" + (f" ({_and(picked)})" if picked else "")
    if kind == "window_qc":
        return f"the quality measures of the windows of `{name}`"
    if kind == "demographics" and part.get("roles"):
        return _and([f"{DEMOGRAPHIC_ROLE_WORDS.get(role, role)} (`{column}`)"
                     for role, column in part["roles"].items()])
    if kind == "nights":
        names = part.get("names") or [name]
        return f"a summary of their nights ({', '.join(f'`{n}`' for n in names)})"
    return f"`{part.get('text')}`"


def gathered_sources(parts: t.Sequence[t.Mapping[str, t.Any]]) -> list[dict[str, t.Any]]:
    """A model's sources as its card says them: a feature set's families gathered from all its sources, and its
    night sets named together. **Pure.**

    Where two models read overlapping families, the experiment writes one source per family
    (``experiments.compose.disjoint_inputs``), and a night set per measure and summary; the reader chose one feature
    set with its families and one summary of nights, so the card says that, whichever way the experiment is
    written. Each gathered source stands where its first part stood, its ``families`` and ``named`` columns in
    their parts' order; a gathered nights part holds its sets' names in ``names`` (``name``: the first).
    """
    out: list[dict[str, t.Any]] = []
    stores: dict[t.Any, dict[str, t.Any]] = {}
    nights: dict[str, t.Any] | None = None
    for part in parts:
        kind = part.get("kind")
        if kind == "features":
            held = stores.get(part.get("name"))
            if held is None:
                held = stores[part.get("name")] = {**part, "families": tuple(part.get("families", ())),
                                                   "named": tuple(part.get("named", ()))}
                out.append(held)
            else:
                held["families"] = tuple(dict.fromkeys([*held["families"], *part.get("families", ())]))
                held["named"] = tuple(dict.fromkeys([*held["named"], *part.get("named", ())]))
        elif kind == "nights":
            if nights is None:
                nights = {**part, "names": [part.get("name")]}
                out.append(nights)
            else:
                nights["names"].append(part.get("name"))
        else:
            out.append(dict(part))
    return out


def _channel_words(channel: str) -> str:
    """A channel a network reads: its name in words with its key (``movement (`enmo`)``), as a summary cell names it
    (``cohort_summary.signal_words``)."""
    words = cohort_summary_view.signal_words(channel)
    return f"`{channel}`" if words == channel else f"{words} (`{channel}`)"


def rung_line(name: str, body: t.Mapping[str, t.Any], role: str,
              sources: t.Sequence[t.Mapping[str, t.Any]] | None = None) -> str:
    """A model of the experiment as the list shows it: its plain name (:data:`MODEL_WORDS`) and its key, its role
    where it is not a model's, its name in the experiment where that is not its key, what it reads in words, and its
    settings. **Pure.**

    ``role`` is ``experiments.pipeline.rung_role``'s answer for the rung; ``sources`` are its sources' parts
    (``experiments.design.source_parts``, in ``body["sources"]``' order), each said by :func:`source_words`; without
    them a source is shown as written. ``**Frequency of each group** (`dummy_prior`), a trivial baseline: reads no
    wearable data``;
    ``**Random forest** (`random_forest`): reads the feature set `S` (descriptive)``.
    """
    key = str(body.get("model"))
    plain = MODEL_WORDS.get(key, (None, None))[0]
    who = f"**{plain}** (`{key}`)" if plain else f"`{key}`"
    if role != _LEARNER:
        who += f", a {ROLE_WORDS.get(role, role)}"
    if name != key:
        who += (" named" if role != _LEARNER else ", named") + f" `{name}`"
    texts = list(body.get("sources") or [])
    parts = list(sources) if sources is not None and len(sources) == len(texts) else [{"text": s} for s in texts]
    if texts:
        reads = "; ".join(source_words(part) for part in gathered_sources(parts))
    elif body.get("channels"):
        reads = "the recording's " + _and([_channel_words(str(c)) for c in body["channels"]])
    else:
        # a trivial baseline, the one model reading neither sources nor channels
        reads = "neither the wearable data nor any other table"
    settings = []
    if body.get("params"):
        settings.append("fixed " + ", ".join(f"{k}={json.dumps(v)}" for k, v in body["params"].items()))
    search = body.get("search")
    if search:
        method = search.get("method", "grid")
        tries = f", {search['n_trials']} combinations" if search.get("n_trials") else ""
        if search.get("parameters"):
            # A search file's own form (a choice, a fixed value or a range, ``models.search``).
            tried = ", ".join(f"{k} in {json.dumps(v.get('values', v))}" for k, v in search["parameters"].items())
        else:
            tried = ", ".join(sorted({k for alternative in search.get("space") or [] for k in alternative}))
        settings.append(f"a {method} search{tries} over {tried}" if tried else f"a {method} search{tries}")
    if body.get("seeds"):
        settings.append(f"{len(body['seeds'])} draws")
    if (body.get("selection") or {}).get("metric"):
        settings.append(f"its hyperparameters chosen by the {results_view.metric_name(body['selection']['metric'])}")
    line = f"{who}: reads {reads}"
    return line + (f" ({'; '.join(settings)})" if settings else "")


# --- ② the models in plain words: by kind, then by name -----------------------------------------------------------

#: The add form's first question, and its answers by the kind of model (:func:`model_kind`), in the page's order: a
#: trivial baseline (``compose.models_for``' ``floor``, ``registry.NO_INPUT_MODELS``: it reads no input);
#: classical machine learning, trained on a table of features, one row per window (``registry.describe_models``'
#: ``input_kind`` ``"table"``: a feature set's features, demographics, a night set); and deep learning, networks
#: trained on the recording's own measures at the study's resolution (``"array"``: the canonical ``epochs`` channels a
#: network reads, ``models.data.reader``); and foundation models for time series, networks others trained, used
#: unchanged and read by a small trained model (``viz.views.foundation``; offered where a readout reads the study's
#: label, never under Describe).
KIND_QUESTION: str = "Which kind of model?"
KIND_BASELINE: str = "none"
KIND_WORDS: dict[str, str] = {
    KIND_BASELINE: "Trivial baseline",
    "table": "Classical machine learning",
    "array": "Deep learning",
    foundation_view.KIND: foundation_view.KIND_WORDS,
}

#: Said under the kinds, always, and never offered as one: the kinds offered are every kind built for the
#: analysis. Nothing on a dataset can unlock another, so no reason is given beyond that.
PLANNED_KINDS_WORDS: str = "No other kind of model is built for this analysis."

#: The add form's heading over a model's inputs, for a model that has some to choose (a table of features, the
#: recording itself, a clustering's table).
INPUTS_HEADING: str = "Select the inputs to the model (at least one)"

#: The heading in its place over a model reading nothing, where there is nothing to select, and the words under it.
NOTHING_READ_HEADING: str = "What it reads"
NOTHING_READ_WORDS: str = ("Nothing: a trivial baseline reads neither the wearable data nor any other table. It "
                           "predicts from the labels of the training set alone, or at random.")

#: Each model a composed experiment may name (``compose.models_for``, ``compose.clustering_models``), by its registry
#: key: its name on the page and what it does, in one line made plain from its ``registry.Entry.summary``. The option a
#: page offers is still the key (:func:`model_option` shows both), so the experiment's file and the list of models name
#: it as the registry does. A line may name the study's unit, ``{unit}`` and ``{units}``, which :func:`model_line`
#: fills at the study's level (never *result*). A trivial baseline scores windows, as every model
#: of a table does, and a unit's score is the mean of its windows' (``analysis.aggregate``'s ``mean_probability`` and
#: ``mean_value``): ``dummy_random`` draws each window's score (``tabular.models.unit_uniforms``), so a unit's is a mean
#: of draws; the others give every window one score, so every unit has it too.
MODEL_WORDS: dict[str, tuple[str, str]] = {
    # trivial baselines: they read no input (dummy_prior, dummy_mean and dummy_median read the labels of
    # the people they learn from; dummy_random and dummy_cluster draw from the seed and each unit's key alone)
    "dummy_prior": ("Frequency of each group",
                    "Gives every window, and so every {unit}, the same score, drawing nothing at random: the frequency "
                    "of each group among the people it learned from, each person counted once. As everyone gets the "
                    "same score, it tells no one apart."),
    "dummy_random": ("Random scores", "Gives every window a random score between 0 and 1, whatever its group; {units} "
                                      "are scored by the mean of their windows' scores."),
    "dummy_mean": ("Mean", "Gives every window, and so every {unit}, the same number: the mean of the numbers it "
                           "learned from."),
    "dummy_median": ("Median", "Gives every window, and so every {unit}, the same number: the median of the numbers "
                               "it learned from."),
    "dummy_cluster": ("Random clusters", "Puts everyone in a cluster at random."),
    # models reading a table of features, one row per window
    "logreg": ("Logistic regression", "A weighted sum of the measures, the simplest model to read. Missing values "
                                      "are filled with each measure's median."),
    "random_forest": ("Random forest", "Many decision trees, each grown on a random part of the data, averaged. "
                                       "Missing values are filled with each measure's median."),
    "hgb": ("Gradient boosting", "Decision trees added one after another, each correcting the ones before "
                                 "(scikit-learn's histogram gradient boosting); it handles missing values itself. The "
                                 "default model for a table of features."),
    "xgboost": ("XGBoost", "Gradient boosting from the XGBoost library, installed separately (riseup[xgboost])."),
    "sklearn": ("Any scikit-learn model", "A model of the scikit-learn library, named by its import path in its "
                                          "settings. Missing values are filled with each measure's median."),
    "ridge": ("Ridge regression", "A weighted sum of the measures, its weights kept small. Missing values are filled "
                                  "with each measure's median."),
    # models reading the recording itself: deep-learning networks
    "mlp": ("Multilayer perceptron", "A small network reading the whole window at once."),
    "cnn": ("Convolutional network", "Looks for short patterns along the window's timeline, then averages what it "
                                     "finds."),
    "lstm": ("LSTM", "A recurrent network reading the window a piece at a time, an hour per piece by default."),
    "transformer": ("Transformer", "An attention network reading the window in pieces, an hour per piece by default, "
                                   "each weighed against the others."),
    "seq_lstm": ("LSTM over consecutive windows", "Reads a person's consecutive windows within one stretch of "
                                                  "recording: a convolutional network on each window, then an LSTM "
                                                  "across them in time order."),
    "seq_transformer": ("Transformer over consecutive windows", "Reads a person's consecutive windows within one "
                                                                "stretch of recording: a convolutional network on each "
                                                                "window, then a Transformer across them, each placed "
                                                                "by its day."),
    # clustering
    "kmeans": ("k-means", "Puts each in the cluster whose centre is nearest. Missing values are filled with each "
                          "measure's median."),
    "gaussian_mixture": ("Gaussian mixture", "Describes the clusters as overlapping bell curves and puts each in its "
                                             "most likely one. Missing values are filled with each measure's median."),
    "ward": ("Ward's hierarchical clustering", "Joins the most alike step by step. It describes only the people it was "
                                               "fitted on, so it is offered under Describe only."),
}
# A model of a number is its twin's network or library with one number out: the same name and words.
for _twin in ("hgb", "random_forest", "xgboost", "mlp", "cnn", "lstm", "transformer"):
    MODEL_WORDS[f"{_twin}_regressor"] = MODEL_WORDS[_twin]
MODEL_WORDS["sklearn_regressor"] = MODEL_WORDS["sklearn"]
del _twin


def model_kind(described: t.Mapping[str, t.Any]) -> str:
    """A model's kind, as :data:`KIND_QUESTION` sorts it: :data:`KIND_BASELINE` for a trivial baseline
    (``compose.models_for``' ``floor``), else what it reads, its ``input_kind`` (``"table"`` or ``"array"``).
    **Pure.**"""
    return KIND_BASELINE if described.get("floor") else str(described.get("input_kind"))


def kinds_offered(models: t.Mapping[str, t.Mapping[str, t.Any]], *, foundation: bool = False) -> tuple[str, ...]:
    """The answers to :data:`KIND_QUESTION` that some model of ``models`` gives, in :data:`KIND_WORDS`' order, and
    the foundation models' where ``foundation`` (a readout reads the study's label: ``compose.READOUT_FIXED`` holds
    its target kind). **Pure.**"""
    present = {model_kind(described) for described in models.values()} | ({foundation_view.KIND} if foundation
                                                                            else set())
    return tuple(k for k in KIND_WORDS if k in present) + tuple(sorted(present - set(KIND_WORDS)))


def kind_captions(kinds: t.Sequence[str], *, epoch_length_s: int) -> list[str]:
    """What each answer of ``kinds`` means, deep learning at the study's resolution (``epoch_length_s``, its windows'
    epochs, from the design: the resolution a network reads, ``models.data.reader``). **Pure.**

    The trivial baseline's answer has none: the glossary's line on a trivial baseline, drawn above the form under ②
    (``GLOSSARY["trivial baseline"]``), already says what it is.
    """
    resolution = preprocess_view.duration_adjective(int(epoch_length_s))
    words = {
        "table": ("Trained on a table for each window: the features a feature set computed, the person's age and sex, "
                  "a summary of their nights of sleep, or several of these."),
        "array": (f"Networks trained on the recording itself, on the measures you choose, at the study's {resolution} "
                  "resolution."),
        foundation_view.KIND: foundation_view.KIND_CAPTION,
        KIND_BASELINE: "",
    }
    return [words.get(kind, "") for kind in kinds]


def model_option(key: str) -> str:
    """A model as a list offers it: its name on the page and its registry key, ``Gradient boosting (hgb)``; the key
    alone for a model :data:`MODEL_WORDS` does not name. **Pure.**"""
    named = MODEL_WORDS.get(key)
    return f"{named[0]} ({key})" if named else key


def model_line(key: str, *, level: t.Any = None) -> str | None:
    """What a model does, in one line (:data:`MODEL_WORDS`), the study's unit named at ``level`` (:func:`_unit`);
    ``None`` for a model it does not name. **Pure.**"""
    named = MODEL_WORDS.get(key)
    return named[1].replace("{units}", _plural(level)).replace("{unit}", _unit(level)) if named else None


def _which(key: str, level: t.Any) -> str:
    """``**Random scores** (`dummy_random`), which gives every window a random score ...``."""
    name = MODEL_WORDS.get(key, (key, ""))[0]
    line = model_line(key, level=level) or ""
    said = f"**{name}** (`{key}`)"
    return f"{said}, which {line[:1].lower()}{line[1:].rstrip('.')}" if line else said


def baseline_words(baselines: t.Sequence[str], listed: t.Collection[str], *, level: t.Any = None) -> str | None:
    """Which trivial baseline this study holds, and where the others are, the study's unit
    named at ``level``. **Pure.**

    ``baselines`` are the trivial baselines the study's task may hold, the one added by default first
    (``compose.floors_for``: ``compose.DEFAULT_FLOORS``' first); ``listed`` the models of the experiment's list, by
    their registry keys. ``None`` where the task admits none.
    """
    if not baselines:
        return None
    held = [key for key in baselines if key in set(listed)]
    others = [key for key in baselines if key not in set(listed)]
    said = []
    if held:
        noun = "trivial baseline" if len(held) == 1 else "trivial baselines"
        said.append(f"This study's {noun}: " + "; ".join(_which(key, level) for key in held) + ".")
    if others:
        where = f"**Add a model** ▸ *{KIND_WORDS[KIND_BASELINE]}*"
        said.append(f"{'Also under' if held else 'Under'} {where}: "
                    + "; ".join(_which(key, level) for key in others) + ".")
    return " ".join(said)


#: What Models adds after the sentence a set with no circadian features shares with Explore
#: (:func:`riseup.viz.views.features.not_calculated_words`): where longer windows are chosen, and where their set is
#: computed.
CIRCADIAN_TAIL: str = ("To use them, choose longer windows in step ③ of the Study design tab and compute their "
                       "feature set on **Preprocess ▸ Features**.")

#: What is still to choose while a feature set is chosen and none of its families is: the page adds no family of its
#: own (a source naming none reads all three, ``models.data.tabular.parse_source``, which a set too short for the daily
#: rhythm then refuses at planning).
FAMILIES_MISSING: str = "which families of the feature set it reads"

#: What is still to choose while a feature set models can't read is chosen (``compose.refused_feature_sets``; the
#: reason is said under the picker, ``study_design.refused_set_words``): the page adds no source from it.
REFUSED_SET_MISSING: str = "a feature set models can read"


def store_option(slug: str, refused: str | None = None) -> str:
    """A feature set as a model's inputs list it: its name, and, where models can't read it (``refused``, the
    library's reason: ``compose.refused_feature_sets``), why (``study_design.refused_mark``). **Pure.**"""
    return slug if refused is None else f"{slug} {study_design_view.refused_mark(refused)}"


def families_offered(families: t.Sequence[str], circadian: t.Collection[str],
                     config: t.Mapping[str, t.Any] | None) -> tuple[list[str], str | None]:
    """The families of a feature set a model may read, and why any other is not offered. **Pure.**

    ``families`` are the families a ``features`` source may name (``compose.feature_families``), ``circadian`` those
    the daily-rhythm checks gate (``models.data.tabular.CIRCADIAN_FAMILIES``), ``config`` the set's ``config.json``.
    A set whose windows are shorter than the days the daily rhythm needs computes none of it
    (:func:`riseup.viz.views.features.circadian_asked`, ``classical.circadian_applies``), so those families are left
    out and said so in the sentence Explore says too (:func:`riseup.viz.views.features.not_calculated_words`), then
    where longer windows are chosen (:data:`CIRCADIAN_TAIL`); with no config nothing says otherwise, and every family
    is offered.
    """
    if config is None or features_view.circadian_asked(config):
        return list(families), None
    gone = [f for f in families if f in set(circadian)]
    offered = [f for f in families if f not in set(circadian)]
    if not gone:
        return offered, None
    need = features_view.rhythm_days_needed(config)
    return offered, (f"{features_view.not_calculated_words(int(config['length']), need)} {CIRCADIAN_TAIL}")


#: The quality checkbox's label: each window's quality measures beside its features (a ``window_qc:<set>`` source).
QUALITY_LABEL: str = "Also each window's quality measures"

#: Small counts in words, as a sentence says them (:func:`quality_words`).
_NUMBER_WORDS: dict[int, str] = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
                                 9: "nine", 10: "ten"}

#: What each quality measure a ``window_qc`` source adds says, by its column (``models.data.tabular.WINDOW_QC_FEATURES``,
#: in its order; each column as ``windowing.classical.sweep_windows`` writes it): the hours worn for at least the set's
#: share of the hour (``min_wear_fraction_per_hour``), their share of the window's hours, the days whose wear time
#: reaches the set's hours (``min_valid_hours_per_day``, ``tables.daily.daily_validity``), the hours of the day holding
#: a value on at least one such day, and whether the window passed the daily-rhythm checks (``qc_pass``).
QUALITY_WORDS: dict[str, str] = {
    "n_valid_hours": "the hours worn for at least {share} of the hour",
    "valid_hours_fraction": "those hours as a share of the window's hours",
    "n_valid_days": "the days with at least {hours} of wear",
    "n_populated_profile_bins": "how many of the day's 24 hours hold a value on at least one of those days",
    "qc_pass": "whether the window passed the checks its daily-rhythm features need",
}


def quality_words(config: t.Mapping[str, t.Any] | None) -> str:
    """What the quality checkbox adds, said under it as a short list, one measure per line, with the set's own
    thresholds (its ``config.json``). **Pure.**

    On a set whose windows are too short for the daily rhythm (:func:`riseup.viz.views.features.circadian_asked`),
    every window fails those checks, so the last measure is the same for every window, and that is said.
    """
    config = config or {}
    share = config.get("min_wear_fraction_per_hour")
    hours = config.get("min_valid_hours_per_day")
    filled = {
        "share": f"{float(share):.0%}" if share is not None else "the set's share",
        "hours": f"{int(hours)} hours" if hours is not None else "the set's hours",
    }
    said = [QUALITY_WORDS[column].format(**filled) for column in QUALITY_WORDS]
    if not features_view.circadian_asked(config):
        said[-1] += " (never on this set, whose windows are too short for them, so the same for every window)"
    count = _NUMBER_WORDS.get(len(said), str(len(said)))
    return (f"Adds these {count} measures to the features the model reads, each saying how much of the window was "
            "recorded and worn:\n" + "\n".join(f"- {line}" for line in said))


#: Said under a table model's demographics: age and sex alone make a demographic baseline.
DEMOGRAPHIC_BASELINE_WORDS: str = (
    "A model reading age and sex alone, with no feature set, is a **demographic baseline**: it shows how far the "
    "labels follow age and sex before any wearable data are read. A model reading the wearable data then shows what "
    "they add beyond it.")

#: What the hyperparameters' check still needs from the Models tab's own panes, in the page's words: under nested
#: cross-validation, ①'s answer (the experiment loader refuses ``nested_cv`` without an ``inner``,
#: ``models.experiment.load_experiment``); and the protocol, which Study design's step ⑤ names. ③'s score is not
#: among them: the check reads the task kind's first score while none is chosen (``compose.read_search``), and no
#: refusal of a model's hyperparameters depends on which.
CHECK_WAITS_INNER: str = "how each round chooses its best model (①)"
CHECK_WAITS_PROTOCOL: str = "how the people are used (step ⑤ of the Study design tab)"


def check_waits(protocol: str | None, inner: str | None) -> list[str]:
    """What the hyperparameters' check waits for, said in the add form's "Still to choose" line; the check runs only
    once this is empty, so the loader's refusal of an experiment with an answer still to give is never shown as a
    refusal of the model's hyperparameters. **Pure.**"""
    if protocol is None:
        return [CHECK_WAITS_PROTOCOL]
    if protocol == _NESTED_CV and inner is None:
        return [CHECK_WAITS_INNER]
    return []


#: What is still to choose while a model that reads something has no input yet (a table model's sources, a network's
#: channels). Its settings are checked only once it has one: the experiment loader refuses a model reading nothing
#: (``models.experiment.load_experiment``), which is no refusal of the settings.
INPUTS_MISSING: str = "what it reads"


def inputs_missing(kind: str, chosen: t.Sequence[str]) -> str | None:
    """:data:`INPUTS_MISSING` while a model that reads a table or the recording (``kind``, :func:`model_kind`) has
    nothing in ``chosen``, the inputs chosen so far; ``None`` for a trivial baseline, which reads nothing, and once one
    is chosen. **Pure.**"""
    return None if kind == KIND_BASELINE or list(chosen) else INPUTS_MISSING


#: The words in a participants column's name that make it a likely one for a demographics role, offered first. A
#: convenience only: every column of a kind the role reads is offered, the others after these in the file's order.
#: Matched on the name's words (``age_at_onset`` is likely for age, ``stage`` is not).
DEMOGRAPHIC_HINTS: dict[str, tuple[str, ...]] = {
    "age": ("age",),
    "birth_year": ("birth", "dob"),
    "sex": ("sex", "gender"),
}


def _name_words(column: str) -> set[str]:
    """A column name's words: ``year_of_birth``, ``YearOfBirth`` -> ``{"year", "of", "birth"}``."""
    return set(re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", column).lower()))


def _likeliness(column: str, role: str) -> int:
    """0 a column named as the role, 1 as one of its hints, 2 one with a hint among its name's words, 3 any other."""
    hints = DEMOGRAPHIC_HINTS.get(role, ())
    lowered = column.lower()
    if lowered == role:
        return 0
    if lowered in hints:
        return 1
    return 2 if _name_words(column) & set(hints) else 3


def demographic_columns(kinds: t.Mapping[str, str], roles: t.Mapping[str, t.Sequence[str]], *,
                        made_from: t.Collection[str]) -> dict[str, list[str]]:
    """Each demographics role's columns, as the add form offers them: those of a kind it reads, likely ones first,
    and none the study's label file was made from. **Pure.**

    ``kinds`` are the participants columns a model may read, each with its kind
    (:func:`riseup.viz.views.model.participant_column_kinds`, which never holds ``participant_id``); ``roles`` each
    role with the kinds it reads (``compose.demographics_roles``: ``tabular.DEMOGRAPHICS_KINDS``, the one definition,
    which the experiment's check holds: age numbers; year of birth numbers or dates; sex categories, true/false or
    text). Within a role, a column named as the role comes first (``sex``), then one named as one of its
    :data:`DEMOGRAPHIC_HINTS` (``gender``), then one with such a word in its name (``year_of_birth``), then the rest,
    each in the file's order. ``made_from``: the columns the experiment's check refuses a model of this study
    (``riseup.experiments.design.label_source_columns``, on the check's own definition).
    """
    out = {}
    for role, fits in roles.items():
        offered = [column for column, kind in kinds.items() if kind in set(fits) and column not in made_from]
        out[role] = sorted(offered, key=lambda column: _likeliness(column, role))
    return out


def _kinds_words(kinds: t.Sequence[str]) -> str:
    """``numbers or dates``: participants-column kinds in words (``model.COLUMN_KIND_WORDS``)."""
    return _and([model_view.COLUMN_KIND_WORDS.get(k, k) for k in kinds], "or")


def demographic_help(roles: t.Mapping[str, t.Sequence[str]]) -> str:
    """Which columns the demographics pickers offer, said in their help (``roles`` as for
    :func:`demographic_columns`). **Pure.**"""
    each = "; ".join(f"{DEMOGRAPHIC_ROLE_WORDS.get(role, role)} from {_kinds_words(fits)}"
                     for role, fits in roles.items())
    return (f"Only columns of a kind each can be read from are offered, as the participants file describes them: "
            f"{each}. The likeliest come first.")


def demographic_none_words(role: str, roles: t.Mapping[str, t.Sequence[str]], *, kinds: t.Mapping[str, str],
                           made_from: t.Collection[str]) -> str:
    """A demographics picker's placeholder where :func:`demographic_columns` offers ``role`` nothing: ``No column of
    numbers``, or ``No other column of numbers`` where the only ones are those the label file was made from. **Pure.**
    """
    fits = set(roles.get(role, ()))
    withheld = any(column in made_from and kind in fits for column, kind in kinds.items())
    return f"No {'other ' if withheld else ''}column of {_kinds_words(roles.get(role, ()))}"


_DEMOGRAPHICS: str = "Age, sex or both."
_DEMOGRAPHICS_NOT_THE_LABEL: str = ("A model never reads the column its label file was made from, so that column is "
                                    "not listed: if the label was made from sex, the sex column is left out.")


#: Said under the demographics pickers, always: which column to choose, and why a column
#: recorded because of the illness is not one. The page cannot tell such a column by its name on every dataset, so it
#: says so to the reader and refuses nothing.
DEMOGRAPHIC_PROXY_WORDS: str = (
    "Choose the column that records the person's sex (or age). A column recorded because of the illness, such as a "
    "diagnosis, a rating-scale score or the care setting, can give the label away, and the model would then look "
    "better than it is.")


def demographic_words(made_from: t.Collection[str]) -> str:
    """Said under the demographics pickers. **Pure.**

    The second sentence only where there is a column to withhold (``made_from``, as in :func:`demographic_columns`):
    a clustering's fit reads no label and a supplied label file records no column, so there the experiment's check
    refuses nothing and every column is offered.
    """
    return f"{_DEMOGRAPHICS} {_DEMOGRAPHICS_NOT_THE_LABEL}" if made_from else _DEMOGRAPHICS


#: The statistics a night set may take (``windowing.nights.NIGHT_STATISTICS``: the mean, the sample SD and the count
#: of usable nights), in words.
NIGHT_STATISTIC_WORDS: dict[str, str] = {"mean": "mean", "sd": "standard deviation", "n": "number of nights"}


def night_clock_words(columns: t.Iterable[str]) -> str | None:
    """Said under a night set's measures where some are times of day (``windowing.nights.CLOCK``): they are averaged
    as hours after noon of the night's date, so a night is never split at midnight (``windowing.nights.clock_hours``).
    ``None`` where none is a time of day. **Pure.**"""
    from riseup.preprocessing.windowing import nights

    clock = [night_option(c).split(" (")[0] for c in columns if nights.NIGHT_COLUMNS.get(c) == nights.CLOCK]
    if not clock:
        return None
    listed = clock[0] if len(clock) == 1 else f"{', '.join(clock[:-1])} and {clock[-1]}"
    return (f"Times of day ({listed.lower()}) are averaged as hours after noon of the night's date, so a night is never "
            "split at midnight: 23:30 counts as 11.5 and 07:00 the next morning as 19.")


def night_option(column: str) -> str:
    """A measure a night set may summarise (``windowing.nights.NIGHT_COLUMNS``), as the add form offers it: its name
    in Explore's table of nights (``sleep.TABLE_COLUMNS``) without its unit, then its key: ``Total sleep (TST)``.
    **Pure.** The value chosen stays the key."""
    label = sleep_view.TABLE_COLUMNS.get(column)
    return f"{label.split(' (')[0]} ({column})" if label else column


#: The settings that set how the computer runs a model, not the model: hidden from the settings form, so each stays
#: at its default (nothing is written for it in the saved file). A saved experiment opened again keeps its own value,
#: since a saved model never passes the form. ``n_jobs``: how many processor cores a random forest or XGBoost uses
#: (``models.domains``: workers, threads).
COMPUTE_ONLY_SETTINGS: tuple[str, ...] = ("n_jobs",)


def asked_settings(settings: t.Sequence[t.Mapping[str, t.Any]]) -> list[t.Mapping[str, t.Any]]:
    """The settings the form asks: each of ``settings`` (``experiments.design.settings``) but
    :data:`COMPUTE_ONLY_SETTINGS`, in order. **Pure.**"""
    return [s for s in settings if s.get("name") not in COMPUTE_ONLY_SETTINGS]


# --- Describe: the number of clusters ------------------------------------------------------------------------------

#: The protocol of Describe (``split_use.protocol_of``): a clustering of everyone at once, nobody held out, nothing
#: chosen (the experiment refuses a search and a model's own criterion under it).
_DESCRIPTIVE: str = split_use.protocol_of(split_use.DESCRIBE)

#: Under Describe, how each model's number of clusters is set and how several numbers are compared: one model per
#: number, each read on Results by the scores that read no label (the silhouette, the Davies–Bouldin and
#: Calinski–Harabasz indices, which every clustering round records: ``readers.clustering_criteria``).
DESCRIBE_CLUSTERS_WORDS: str = (
    f"Under **{split_use.DESIGN_WORDS[split_use.DESCRIBE]}**, each model puts everyone in the number of clusters "
    "typed for it: nothing chooses that number on these people. To compare several numbers, add one model per number "
    "(k-means with 2, with 3 and with 4 clusters, say), each under its own name. **Results** then shows, for each "
    "model, the scores that read no label (the silhouette, the Davies–Bouldin index and the Calinski–Harabasz "
    "index), so the comparison never uses a label.")


def clusters_number_words(protocol: str | None) -> str | None:
    """How a clustering's number of clusters is set under ``protocol``, said where the models are added; ``None``
    under any protocol but Describe's, where a search may choose it. **Pure.**"""
    return DESCRIBE_CLUSTERS_WORDS if protocol == _DESCRIPTIVE else None


def search_offered(protocol: str | None) -> bool:
    """Whether a model's settings form offers a search under ``protocol``. **Pure.**

    Never under Describe (``descriptive``): it chooses nothing, so the experiment refuses a search
    and each setting is typed; several settings are several models.
    """
    return protocol != _DESCRIPTIVE


def settings_heading(protocol: str | None, *, searchable: bool = True) -> str:
    """The heading over a model's hyperparameters: set or searched where a search is offered
    (under ``protocol``, :func:`search_offered`, and for a model with a hyperparameter a search may try:
    ``searchable``), the hyperparameters alone otherwise. **Pure.**"""
    if search_offered(protocol) and searchable:
        return "**Its hyperparameters: set them, or search for the best**"
    return "**Its hyperparameters**"


#: What a hyperparameter is, said under :func:`settings_heading` wherever it is drawn, with two examples; the people a model learns from are said by :func:`hyperparameter_words`.
HYPERPARAMETER_WORDS: str = (
    "A model learns its **parameters** from the training set (e.g. a linear regression's weights). Its "
    "**hyperparameters** are fixed before it learns (e.g. the degree of a polynomial in polynomial regression).")


def hyperparameter_words(protocol: str | None) -> str:
    """:data:`HYPERPARAMETER_WORDS`, a model learning from everyone under Describe (``descriptive`` holds nobody out,
    so there is no training set). **Pure.**"""
    if protocol == _DESCRIPTIVE:
        return HYPERPARAMETER_WORDS.replace(
            "its **parameters** from the training set (e.g. a linear regression's weights)",
            "its **parameters** (e.g. a linear regression's weights) from everyone")
    return HYPERPARAMETER_WORDS

#: How a search tries combinations, by method (``models.search.METHODS``: ``grid`` every combination of the values
#: listed; ``random`` ``n_trials`` drawn at random; ``bayes`` Optuna's TPE sampler, each draw from the scores before).
SEARCH_METHODS_WORDS: str = (
    "A search needs the values to try and a way to try them. **Grid** tries every combination of the values listed. "
    "**Random** draws as many combinations as you say. **Bayesian** chooses each next combination from how the "
    "earlier ones scored.")


def settings_explanation(protocol: str | None, inner: str | None, *, asked: bool, clustering: bool = False) -> str:
    """What hyperparameters are and how a search chooses them, said under :func:`settings_heading`. **Pure.**

    ``asked``: whether :data:`SEARCH_QUESTION` follows (a search offered under ``protocol`` for a model with a
    hyperparameter to try). Without it only :data:`HYPERPARAMETER_WORDS` is said. With it, how a search goes under the
    design: a search's target is the experiment's ``selection.metric`` (``models.search``: never the search file's),
    chosen in Models ③; each combination is fitted on the training set and scored on the model-selection set
    (``single_split``), in each round on that round's (``nested_cv``), or under ``inner: "cv"`` by cross-validation
    over the remaining folds, once per fold (``models.experiment.rounds_for``: a trial's score is its mean over the
    inner rounds). A clustering model may be given a label-free score of its own (the rung's ``selection``), asked
    below the form, except under ``inner: "cv"``, which refuses it (``models.experiment``).
    """
    if not asked:
        return hyperparameter_words(protocol)
    if protocol == _NESTED_CV and inner == "cv":
        how = ("in each round the model learns once per remaining fold for each combination tried, each is scored by "
               "cross-validation over the remaining folds, as ① chose, with the score chosen in ③")
    elif protocol == _NESTED_CV:
        how = ("in each round the model learns once for each combination tried, each is scored on the round's "
               "model-selection set with the score chosen in ③")
    else:
        how = ("the model learns once for each combination tried, each is scored on the model-selection set with the "
               "score chosen in ③")
    if clustering and inner != "cv":
        how += " (or one of its own, chosen below)"
    return (f"{HYPERPARAMETER_WORDS} Give each hyperparameter one value, or search for the best combination: {how}, "
            f"and the best is kept. {SEARCH_METHODS_WORDS}")


def free_name(model: str, taken: t.Collection[str], params: t.Mapping[str, t.Any] | None = None) -> str:
    """A name for a new model of ``model`` that no model in ``taken`` has, as the add form suggests it. **Pure.**

    The learner's own name while it is free (``kmeans``); then, where its number of clusters is fixed in ``params``,
    the learner's with that number (``kmeans_k3``), so one learner added once per number reads by its number; then
    the first of these numbered from 2 that is free (``kmeans_k3_2``, or ``kmeans_2`` where no number is fixed).
    """
    taken = set(taken)
    if model not in taken:
        return model
    k = (params or {}).get("n_clusters")
    stem = f"{model}_k{k}" if isinstance(k, int) and not isinstance(k, bool) else model
    if stem not in taken:
        return stem
    i = 2
    while f"{stem}_{i}" in taken:
        i += 1
    return f"{stem}_{i}"


# --- ⑤ saving the experiment ------------------------------------------------------------------------------------

#: The name ⑤ saves the experiment under: it names its two specs (``specs/tasks/<name>.json`` and
#: ``specs/experiments/<name>.json``, written by ``experiments.specs.write_specs``), never a folder of the trained
#: models, which are kept under ids of their own (``runs/``, ``analysis/``). Its label, its help and the caption under
#: the name and the description.
SAVE_NAME_LABEL: str = "Name of this experiment"
SAVE_NAME_HELP: str = "Saved as specs/tasks/<name>.json and specs/experiments/<name>.json."
SAVE_NAME_CAPTION: str = ("Its recipe (the study and the models) is saved under this name in the dataset folder, so "
                          "it can be run again or from a terminal. The trained models and their results are stored "
                          "separately.")


# --- the plan ------------------------------------------------------------------------------------


def plan_compared(plan: t.Mapping[str, t.Any]) -> tuple[int, str | None]:
    """The models a plan compares and its permutation controls, counted apart: ``(models, the controls in words)``,
    the words ``None`` without a control. **Pure.**

    Both are read from the plan's ``rungs`` (``compose.plan_summary``), each with the role
    ``experiments.pipeline.rung_role`` gave it: a control's draws are entries of their own there (one a draw, under
    the control's ``base``), and none of them competes, so they are not counted among the models compared, as Results
    names only the others in its choice. An entry with no role (a plan read from an older record) counts as a model.
    """
    rungs = plan.get("rungs") or []
    draws: dict[t.Any, int] = {}
    for rung in rungs:
        if rung.get("role") == "control":
            draws[rung.get("base")] = draws.get(rung.get("base"), 0) + 1
    n_models = len(rungs) - sum(draws.values())
    if not draws:
        return n_models, None
    name = ROLE_WORDS["control"]
    counts = set(draws.values())
    if len(draws) == 1:
        return n_models, f"a {name} of {plural(next(iter(counts)), 'draw')}"
    each = (f"of {plural(next(iter(counts)), 'draw')} each" if len(counts) == 1
            else f"of {plural(sum(draws.values()), 'draw')} in all")
    return n_models, f"{len(draws)} {name}s {each}"


def plan_sentence(plan: t.Mapping[str, t.Any]) -> str:
    """The plan's rounds, its model rounds and the models it trains, each count said with what it counts. **Pure.**

    A **model round** is one model in one round, the final round included: every model takes part in every round, and
    the model rounds are what the count in a running experiment's output counts (``machine.PROGRESS_LABEL``,
    ``machine.progress_words``). Each draw of a permutation control takes part in every round as a model does, so it
    counts as one there, and is named apart from the models compared (:func:`plan_compared`). The models trained
    (``n_fits``: one model learning from one set of people) are counted as ① counts them (:func:`inner_captions`): a
    model round may train its model several times, once for each setting it tries (on each remaining fold, under
    cross-validation) and again with the one chosen.
    """
    protocol = plan.get("protocol")
    rounds = int(plan.get("rounds", 0) or 0)
    final = bool(plan.get("final_round"))
    if protocol == "single_split":
        what = "one round on the training, model-selection and evaluation sets"
    elif protocol == "descriptive":
        what = "one round fitted and read on everyone at once, nobody held out"
    else:
        what = f"{rounds} rounds, each holding one part out" + (
            ", then a final round fitted on everyone to keep" if final else "")
    trained = f"{int(plan.get('n_fits', 0) or 0):,} models trained in all"
    n_rungs = len(plan.get("rungs") or [])
    if not n_rungs:
        return f"**The plan**: {what}; {trained}."
    n_models, controls = plan_compared(plan)
    model_rounds = n_rungs * (rounds + (1 if final else 0))
    who = plural(n_models, "model") + (f" and {controls}" if controls else "")
    one = "one model, or one draw of a control, in one round each" if controls else "one model in one round each"
    return (f"**The plan**: {what}. With {who}, that is "
            f"{plural(model_rounds, 'model round')} ({one}), counted as "
            f"*{machine_view.PROGRESS_LABEL}* while it runs, and {trained}: a model round may train its model several "
            "times, once for each setting it tries and again with the one chosen.")


def plan_units(plan: t.Mapping[str, t.Any]) -> str:
    """The units the plan builds, per group, in a sentence. **Pure.**"""
    units = plan.get("units") or []
    return "Units: " + "; ".join(
        (f"{u['class']}: " if u.get("class") else "") + f"{u['n_units']:,} windows of {u['n_participants']:,} people"
        for u in units) + "."


def plan_people(plan: t.Mapping[str, t.Any]) -> tuple[str, pd.DataFrame] | None:
    """People per part or task set (and group), as a heading and a table; ``None`` without any. **Pure.**

    A task set is named by the page's words (``split_use.PLACE_WORDS``: *Training set*), never by its identifier. With
    groups, a column per group; with none (a clustering reading no label file), one column headed *people*, as the
    table of splits heads it (``split_use.splits_table``), never by the plan's key.
    """
    people = pd.DataFrame(plan.get("people") or [])
    if not len(people):
        return None
    holdout = plan.get("protocol") == "single_split"
    where = "set" if holdout else "part"
    if holdout:
        people = people.assign(where=people["where"].map(split_use.set_words))
    if people["class"].notna().any():
        table = people.pivot_table(index="where", columns="class", values="n_participants", aggfunc="sum", sort=False)
        table.columns.name = None  # the plan's key; the page names no "class": each column is a group
    else:
        table = people.set_index("where")[["n_participants"]].rename(columns={"n_participants": "people"})
    return f"People per {where}:", table


def plan_rungs(plan: t.Mapping[str, t.Any],
               foundation: t.Mapping[str, foundation_view.Model] | None = None) -> list[dict[str, t.Any]]:
    """Each planned model, what it is and the models it trains, as table rows. **Pure.**

    What it is reads as the list of models says it (:func:`rung_line`): its plain name and key, a trivial baseline or a
    permutation control said so (``Frequency of each group (dummy_prior), a trivial baseline``). A rung reading an
    embedding set (an ``embeddings:<set>`` input the plan's ``embeddings`` resolves) is named by its foundation model,
    from ``foundation`` (the models by catalogue key), by its one name with its rung beside it
    (``viz.views.foundation.readout_what``): ``Chronos-2 with a logistic regression readout (chronos2)``.
    """
    sets = plan.get("embeddings") or {}

    def what(r: t.Mapping[str, t.Any]) -> str:
        key, role = str(r["model"]), str(r["role"])
        read = [str(i).split(":", 1)[1] for i in r.get("inputs") or [] if str(i).startswith("embeddings:")]
        embedder = (sets.get(read[0]) or {}).get("embedder") if read else None
        said = (foundation_view.readout_what(foundation[embedder], readout=key, key=str(r["rung"]))
                if foundation and embedder in foundation else model_option(key))
        return said if role == _LEARNER else f"{said}, a {ROLE_WORDS.get(role, role)}"

    return [{"model": r["rung"], "what it is": what(r), "models trained": r["n_fits"],
             "tries": "" if r["search"] is None else f"{r['n_trials']} combinations per round ({r['search']})"}
            for r in plan.get("rungs") or []]


# --- the runs this app started ----------------------------------------------------------------------

#: Each runner the Study design and Models tabs (and Results' explanations) start, as its step is named.
STEP_WORDS: dict[str, str] = {"labels": "label file", "split": "split", "experiment": "experiment",
                              "explain": "explanation", "embed": "foundation models reading the windows"}

#: How a finished run ended, by exit code, in words (``riseup.run._entry``'s named codes; ``riseup.run.experiment``'s
#: pause). The dashboard fills the codes in from the runners' own constants.
ENDED_WORDS: dict[str, str] = {
    "done": "done", "refused": "refused", "bad_arguments": "refused (the command or the spec)",
    "already_complete": "nothing to do", "in_progress": "did not start: another run was writing",
    "paused": "paused", "stopped": "stopped",
}

#: The table of experiments recorded on a dataset (:func:`recorded_row`), its columns in order: the name it was saved
#: under first, then the short facts, so they stay in view, the question it asks after them, and its record's id last,
#: the Results tab's key.
RECORDED_COLUMNS: tuple[str, ...] = ("experiment", "labels", "design", "split", "models", "model chosen",
                                     "what it asks", "id")

#: The *labels* cell of an experiment that reads none (a clustering finds its groups itself).
NO_LABELS_WORDS: str = "none"


def chosen_words(record: t.Mapping[str, t.Any]) -> str:
    """The model an experiment chose overall, by its plain name (:data:`MODEL_WORDS`), with the reader's own name for
    it where that differs; where nothing was chosen, why (``results.NOTHING_CHOSEN_WORDS``). **Pure.**"""
    spec = record.get("spec") or {}
    rung = (record.get("overall_choice") or {}).get("chosen")
    if not isinstance(rung, str) or not rung:
        return results_view.NOTHING_CHOSEN_WORDS[split_use.design_of(spec.get("protocol")) == split_use.DESCRIBE]
    model = ((spec.get("rungs") or {}).get(rung) or {}).get("model")
    if model not in MODEL_WORDS:
        return rung
    name = MODEL_WORDS[model][0]
    return name if rung == model else f"{name} ({rung})"


def recorded_row(record: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """One recorded experiment as the table of experiments on a dataset says it, under :data:`RECORDED_COLUMNS`:
    its name (``results.recorded_name``), its label file (:data:`NO_LABELS_WORDS` where it reads none), its
    design in Study design's words (``results.protocol_words``), its split, how many models it compared, the one it
    chose (:func:`chosen_words`), its question and its record's id. **Pure.**"""
    spec = record.get("spec") or {}
    task = spec.get("task_spec") or {}
    values = (results_view.recorded_name(record),
              task.get("labelling") or NO_LABELS_WORDS, results_view.protocol_words(spec.get("protocol")),
              task.get("split"), len(spec.get("rungs") or {}), chosen_words(record),
              (record.get("spec_source") or {}).get("description") or "", record.get("analysis_id"))
    return dict(zip(RECORDED_COLUMNS, values))


__all__ += ["NO_LABELS_WORDS", "RECORDED_COLUMNS", "chosen_words", "recorded_row"]


# --- the seeds the page picks --------------------------------------------------------------------------------------

#: The experiment's ``seed``, picked for the reader and never asked: every rung without seeds of its own takes it
#: (``models.experiment``, *Rungs with seeds*), as its model's ``random_state`` (a trivial baseline's guesses,
#: ``tabular.models.dummy_random``; a clustering floor's random clusters) and to draw among search trials tied at the
#: best score (``search.choose``, ``fit.choose_final``). A permutation control added on the page carries seeds of its
#: own, one per draw (``compose.control_body``), so its shuffles do not read this one.
EXPERIMENT_SEED: int = 0

#: The ``seed`` of every search a model added on the page runs (``models.search``: which candidates a random or
#: Bayesian search tries; a grid tries every combination, whatever the seed). A model opened from a saved experiment
#: keeps its own, in its ``search``.
SEARCH_SEED: int = 0

#: The two seeds' rows in the table of settings the page does not ask, by their names there.
SEED_ROW: str = "seed"
SEARCH_SEED_ROW: str = "search seed"

#: What each seed draws, said in its row, so neither reads as the bootstrap's own seed (``bootstrap.seed``, which draws
#: the people resampled for an interval: :data:`FIXED_WORDS`). How a row is changed is the table's caption, said once
#: above it.
SEED_WORDS: str = ("What each model draws at random (a trivial baseline's guesses and random clusters included), and "
                   "which of equally good settings a search keeps. A permutation control added here shuffles with "
                   "seeds of its own, one per draw: 0, 1, 2 and so on.")
SEARCH_SEED_WORDS: str = ("Which combinations a random or Bayesian search tries (a grid tries every combination). 0 "
                          "for every model added here; a model opened from a saved experiment keeps the seed in its "
                          "file.")

#: The table's columns: each setting by its name in the experiment's file, its value as the file holds it (JSON), and
#: what it does.
READ_ONLY_COLUMNS: tuple[str, str, str] = ("setting", "value", "what it does")

#: What each setting the page does not ask does, where Study design says nothing of it: Study design's own lines say
#: how a result is made from its windows and how each person counts in fitting
#: (``study_design.fixed_field_words``, one definition), and these the rest of ``compose.FIXED_FIELDS`` and
#: ``compose.CLUSTERING_FIXED``: the intervals (Study design ⑤'s sentence, ``split_use.INTERVAL_WORDS``, with what the
#: bootstrap's seed draws: ``analysis.bootstrap``); the selection level (``person``: each choice scored over the task's
#: scoring key, its results, ``analysis.evaluate.score``); and a clustering's no weighting (each result read once, one
#: row per scoring key), no threshold and pooling (``models.experiment``'s rung ``pool``: each feature's mean over a
#: key's units). ``{unit}`` is the study's unit, filled by :func:`read_only_settings` at its level
#: (never *result*).
FIXED_WORDS: dict[str, str] = {
    "bootstrap": f"{split_use.INTERVAL_WORDS} Its seed fixes which people each resample draws.",
    "selection_level": "Each choice is made on scores computed over one score per {unit}, not over single windows.",
    "weighting": "Each {unit} counts once: a clustering reads one row per {unit}.",
    "threshold_policy": "No cut-off: a clustering puts each {unit} in a cluster without one.",
    "pool": "Each feature is averaged over a {unit}'s windows before a model reads it.",
}


def read_only_settings(fixed: t.Mapping[str, t.Any], *, protocol: str | None, level: str,
                       seed: int) -> list[dict[str, str]]:
    """The settings the page does not ask, as Models ⑤ lists them read only: one row per field of ``fixed``
    (``compose.FIXED_FIELDS`` or ``compose.CLUSTERING_FIXED``, never changed), then the experiment's ``seed`` and the
    search seed (:data:`SEED_ROW`, :data:`SEARCH_SEED_ROW`), each row in :data:`READ_ONLY_COLUMNS`. **Pure.**

    A field says what it does in Study design's words where Study design says it
    (``study_design.fixed_field_words``, at the study's results ``level``), in :data:`FIXED_WORDS`' otherwise; the
    seeds in :data:`SEED_WORDS` and :data:`SEARCH_SEED_WORDS`. ``seed`` is the one the experiment is composed with
    (:data:`EXPERIMENT_SEED`, or an opened experiment's own). Under Describe (``descriptive``), which chooses nothing,
    neither the selection level (``compose.clustering_experiment_dict`` writes no ``selection``) nor the search seed
    (:func:`search_offered`) is listed.
    """
    chooses = search_offered(protocol)
    ours = {name: words.replace("{unit}", _unit(level)) for name, words in FIXED_WORDS.items()}
    said = {**ours, **study_design_view.fixed_field_words(fixed, levels=[level])}
    setting, value, does = READ_ONLY_COLUMNS
    rows = [{setting: name, value: json.dumps(v), does: said.get(name, "")} for name, v in fixed.items()
            if chooses or name != "selection_level"]
    rows.append({setting: SEED_ROW, value: json.dumps(int(seed)), does: SEED_WORDS})
    if chooses:
        rows.append({setting: SEARCH_SEED_ROW, value: json.dumps(SEARCH_SEED), does: SEARCH_SEED_WORDS})
    return rows


# --- a model's settings ------------------------------------------------------------------------------

#: The method of a model's settings used as they are (``settings_hows``, ``settings_body``): no search.
NO_SEARCH: str = "none"

#: How a model's hyperparameters are set, asked wherever a search is offered:
#: one value each, the answer preselected (a search is never forced), searched, or written as a search file in YAML,
#: opened on what the form holds (:data:`WRITE_YAML`).
SEARCH_QUESTION: str = "How are its hyperparameters set?"
WRITE_YAML: str = "yaml"
SEARCH_CHOICES: dict[str, str] = {
    "as_given": "Give each one value",
    "search": "Search for the best combination",
    WRITE_YAML: "Write them in YAML",
}

#: Where :data:`SEARCH_QUESTION` is not asked (under Describe, a model with nothing a search may try, or none at all),
#: the YAML is a toggle beside the form instead.
YAML_TOGGLE: str = "Write them in YAML instead"
YAML_HELP: str = ("The same hyperparameters as a search file, for a reader who prefers to write them. Edits made here "
                  "are read by the same checks, and are not copied back into the form.")
YAML_CAPTION: str = ("A search file: `params` holds each fixed value; a `search` block tries several. A hyperparameter "
                     "commented out is read only under another choice.")
YAML_LABEL: str = "The hyperparameters, as YAML"

#: Said for a model with no hyperparameter the form asks, and the lead of the checks' refusal of the form's values.
NO_HYPERPARAMETERS: str = "It has no hyperparameter to choose."
REFUSED_LEAD: str = "The checks refuse these hyperparameters, and say why:"

#: How a search tries combinations, by search method (``models.search.METHODS``), in words, and the number a random or
#: Bayesian search asks for (``n_trials``: the trials of each round's search, ``models.search``).
METHOD_WORDS: dict[str, str] = {
    "grid": "Grid: every combination of the values listed",
    "random": "Random: combinations drawn at random, as many as you say",
    "bayes": "Bayesian: each combination chosen from how the earlier ones scored, as many as you say",
}
TRIALS_HELP: str = "How many combinations are tried in each round."

#: Below a clustering model's search (never under Describe): which score chooses its hyperparameters, the experiment's
#: (③) by default, or a label-free criterion of its own (the rung's ``selection``, ``compose.clustering_rung_body``).
OWN_SCORE_LABEL: str = "Choose its hyperparameters by"
OWN_SCORE_HELP: str = ("The experiment's score by default; a label-free criterion (the silhouette) chooses this "
                       "model's hyperparameters without reading any label.")


def no_search_words(protocol: str | None) -> str:
    """Said in place of :data:`SEARCH_QUESTION` where no search is offered: under Describe (:func:`search_offered`),
    or for a model with no setting a search may try (``dummy_random``, which the experiment refuses a search on).
    **Pure.**"""
    if not search_offered(protocol):
        return (f"Under **{split_use.DESIGN_WORDS[split_use.DESCRIBE]}** nothing is chosen, so there is no search: "
                "each hyperparameter is fixed, at the value given here.")
    return "None of its hyperparameters can be searched: each is fixed, at the value given here."

#: How one setting is given in the form.
HOW_WORDS: dict[str, str] = {"default": "its default", "fixed": "one value", "values": "try these values",
                             "range": "a range"}

#: What a network's early stopping watches (``models.experiment.EARLY_STOPPING_ON``), in words. Either way it reads
#: the round's model-selection set only.
EARLY_STOPPING_WORDS: dict[str, str] = {
    "selection": "the selection metric, on the model-selection set (the default)",
    "loss": "the training loss, on the model-selection set",
}

#: The early-stopping question's help (``riseup.dashboard.tabs.models_settings``).
EARLY_STOPPING_HELP: str = ("A network stops fitting after some epochs without improvement on the model-selection set: "
                            "in the selection metric, or in its training loss.")

#: Under the focal loss each window's weight is scaled by its difficulty, said where it is chosen.
FOCAL_WORDS: str = ("Under the focal loss a window the model already fits well counts for less, so a person whose "
                    "windows are easy counts for less than counting each person the same would say.")

#: How a table model is trained: as its library trains it (scikit-learn's or XGBoost's own loss), which
#: the page does not offer to change; "loss" is never introduced on the page, so it is not said.
TABLE_LOSS_WORDS: str = ("This model is trained the way its library trains it; a network's training options do not "
                         "apply.")

_SEARCHED = ("values", "range")


def _effective(setting: t.Mapping[str, t.Any], entry: t.Mapping[str, t.Any] | None) -> tuple[bool, t.Any]:
    """``(searched, value)``: whether a setting is searched, and the one value it takes when it is not."""
    how = (entry or {}).get("how", "default")
    if how in _SEARCHED:
        return True, None
    if how == "fixed" and (entry or {}).get("value") is not None:
        return False, entry["value"]
    return False, setting.get("default")


def settings_shown(settings: t.Sequence[t.Mapping[str, t.Any]],
                   entries: t.Mapping[str, t.Mapping[str, t.Any]]) -> list[str]:
    """The settings the form shows, in order. **Pure.**

    A setting read under one choice only (``read_when``: ``(choice, values)``) is shown while that choice is
    fixed, or left at its default, to a value reading it; never while the choice is searched (each choice's own
    settings then belong in an alternative of their own, written in the YAML view) or set to a value not reading it.
    So the form never sends a setting its choice does not read.
    """
    by_name = {s["name"]: s for s in settings}
    out = []
    for s in settings:
        rule = s.get("read_when")
        if rule is not None:
            choice, readers = rule
            searched, value = _effective(by_name.get(choice, {}), entries.get(choice))
            if searched or value not in tuple(readers):
                continue
        out.append(s["name"])
    return out


def settings_hows(setting: t.Mapping[str, t.Any], method: str) -> list[str]:
    """How one setting may be given under ``method`` (:data:`NO_SEARCH` or a ``models.search.METHODS`` word). **Pure.**

    A required setting has no default to keep; one that may not be searched (``searchable`` false) is fixed; a range
    is drawn from by a random or Bayesian search only, and only for a number.
    """
    out = ([] if setting.get("required") else ["default"]) + ["fixed"]
    if method != NO_SEARCH and setting.get("searchable"):
        out.append("values")
        if method in ("random", "bayes") and setting.get("kind") in ("int", "float"):
            out.append("range")
    return out


def _distribution(kind: str, log: bool) -> dict[str, t.Any]:
    if kind == "int":
        return {"distribution": "q_log_uniform_values", "q": 1} if log else {"distribution": "int_uniform"}
    return {"distribution": "log_uniform_values" if log else "uniform"}


def settings_body(settings: t.Sequence[t.Mapping[str, t.Any]], entries: t.Mapping[str, t.Mapping[str, t.Any]], *,
                  method: str, seed: int, n_trials: int | None) -> tuple[dict[str, t.Any], list[str]]:
    """The form's settings as a search file's two keys, ``{"params": ..., "search": ...}``, and what is still missing.

    **Pure.** Each shown setting (:func:`settings_shown`) is left at its default (not written), fixed
    (``params``), given values to try (``{"values": [...]}``) or a range (``{"distribution", "min", "max"}``, on a
    log scale if asked); ``search`` is written only under a search method with a setting to try, with ``seed`` as its
    seed (:data:`SEARCH_SEED` on the page). Whether each value fits is the gate's to say (``compose.read_search``),
    never this function's.
    """
    shown = set(settings_shown(settings, entries))
    params: dict[str, t.Any] = {}
    space: dict[str, t.Any] = {}
    missing: list[str] = []
    for s in settings:
        name = s["name"]
        if name not in shown:
            continue
        entry = entries.get(name) or {}
        how = entry.get("how", "default")
        if how == "fixed" and entry.get("value") is not None:
            params[name] = entry["value"]
        elif how == "values" and entry.get("values"):
            space[name] = {"values": list(entry["values"])}
        elif how == "range" and entry.get("low") is not None and entry.get("high") is not None:
            space[name] = {**_distribution(s.get("kind"), bool(entry.get("log"))), "min": entry["low"],
                           "max": entry["high"]}
        elif how != "default" or s.get("required"):
            missing.append(name)
    body: dict[str, t.Any] = {"params": params}
    if method != NO_SEARCH:
        if not space:
            missing.append("a hyperparameter to try several values of")
        if method in ("random", "bayes") and n_trials is None:
            missing.append("the number of combinations to try")
        search: dict[str, t.Any] = {"method": method, "seed": int(seed)}
        if method in ("random", "bayes") and n_trials is not None:
            search["n_trials"] = int(n_trials)
        if space:
            body["search"] = {**search, "parameters": space}
    return body, missing


# --- the steps of the tab ------------------------------------------------------------------------------------------

#: The tab's five steps as its step bar names them, one short word each (``viz.views.steps``: a button has a fifth
#: of the page's width, and *Back* and *Next* name a step by the same word), in order; and each step's heading on its
#: panel, which is the pane's own.
STEP_TITLES: tuple[str, ...] = ("Selection", "Models", "Score", "Controls", "Launch")
STEP_HEADINGS: tuple[str, ...] = ("① Model selection", "② The models",
                                  "③ Criterion for model selection, and the cut-off", "④ Controls",
                                  "⑤ Check and launch")

#: ③'s heading for a clustering, which has no cut-off between groups (:data:`FIXED_WORDS`' ``threshold_policy``).
SCORE_HEADING_NO_CUTOFF: str = "③ Criterion for model selection"


def step_heading(number: int, *, clustering: bool = False) -> str:
    """Step ``number``'s heading on its panel: :data:`STEP_HEADINGS`, ③'s without the cut-off for a clustering.
    **Pure.**"""
    return SCORE_HEADING_NO_CUTOFF if clustering and number == 3 else STEP_HEADINGS[number - 1]

#: What a step still needs, in the page's words: said under the step while it is on screen (:func:`still_words`), in
#: the bar's tooltip, and first on ⑤ with the step it belongs to (:func:`waiting_words`).
WAIT_PROTOCOL: str = "how the people are used, in step ⑤ of the Study design tab"
WAIT_INNER: str = "how each round chooses its best model"
WAIT_MODEL: str = "a model"
WAIT_BASELINE_CLUSTERS: str = "how many clusters the trivial baseline draws among"
WAIT_SCORE: str = "the score to choose by"


def still_words(missing: t.Sequence[str]) -> str:
    """What a step still needs, on one line: ``"Still to choose: the score to choose by."`` **Pure.**"""
    return "Still to choose: " + ", ".join(missing) + "."


def waiting_words(missing: t.Sequence[str], number: int) -> list[str]:
    """What step ``number`` still needs, each item with its step, as ⑤ is told it: ``"a model (②)"``. An item
    naming another tab (:data:`WAIT_PROTOCOL`) is left as it is. **Pure.**"""
    return [item if item == WAIT_PROTOCOL else f"{item} ({steps_view.NUMBERS[number - 1]})" for item in missing]


#: A step's answer on the bar is the second line under its button (``viz.views.steps.status_lines``): two to four
#: words that make sense beside the step's short title alone, with no full stop.
#: ①'s answer, by protocol and by the round's choice under nested cross-validation.
_SELECTION_ANSWER: dict[str, str] = {_SINGLE_SPLIT: "on the model-selection set"}
_INNER_ANSWER: dict[str, str] = {"holdout": "on one fold", "cv": "by cross-validation"}
#: ① and ③ under Describe, which chooses nothing; the step's tooltip says why in full.
_NOTHING_CHOSEN: str = "nothing is chosen"
_DESCRIBE_CHOOSES_NOTHING: str = "Describe chooses nothing"
#: Why ④ offers no control, in the step's tooltip: a clustering reading no label has none to shuffle; Describe holds
#: nobody out. And each one's answer on the bar.
CONTROLS_NEED_LABELS: str = "this clustering reads no label"
CONTROLS_NEED_HELD_OUT: str = "Describe holds nobody out"
_NO_CONTROL_ANSWER: dict[str, str] = {CONTROLS_NEED_LABELS: "no labels read", CONTROLS_NEED_HELD_OUT: "nobody held out"}
#: ④'s answer while no control is added: the step is optional.
NO_CONTROL_ADDED: str = "none added"
#: ⑤ on the bar, in place of a state's word (nothing is chosen there, so it is never "to choose"): what it says
#: while ①–④ still need something, once they do not, and once the checks have passed; and its tooltip in each case.
LAUNCH_NOT_YET: str = "Not yet"
LAUNCH_TO_CHECK: str = "To check"
LAUNCH_READY: str = "Ready"
_LAUNCH_WAITS: str = "Steps ① to ④ come first."
_LAUNCH_CHECKS: str = "Open this step: RISE UP checks the experiment against the dataset's files here."
_LAUNCH_HERE: str = "The checks passed: save the experiment or launch it here."

#: An abbreviation in brackets in a score's name in full (``(AUROC)``): the score's short name where it has one.
_ABBREVIATION = re.compile(r"\(([A-Z][A-Z0-9]+)\)")


def metric_short(name: str) -> str:
    """③'s answer on the bar: a score's short name, read from its name in full (``results.metric_name``) so the two
    never disagree. The abbreviation the full name gives in brackets where it gives one (``AUROC``, ``AMI``);
    otherwise the name up to its first bracket or comma (``Brier score``, ``skill``, ``sensitivity``). **Pure.**"""
    full = results_view.metric_name(name)
    found = _ABBREVIATION.search(full)
    return found.group(1) if found else re.split(r" \(|,", full, maxsplit=1)[0].strip()


def models_count_words(n: int) -> str:
    """②'s answer on the bar: how many models are compared (controls apart). **Pure.**"""
    return "1 model" if n == 1 else f"{n} models"


def controls_answer(controls: t.Sequence[str]) -> str:
    """④'s answer on the bar: how many controls are added. **Pure.**"""
    return "1 control" if len(controls) == 1 else f"{len(controls)} controls"


def _todo(number: int, missing: t.Sequence[str], problem: str | None) -> steps_view.Step:
    reason = problem or still_words(missing)
    return steps_view.Step(number, STEP_TITLES[number - 1], steps_view.TODO, reason=reason)


def models_steps(*, protocol: str | None, inner: str | None, n_models: int, score_asked: bool, metric: str | None,
                 cutoff: str | None = None, selection_missing: t.Sequence[str] = (),
                 models_missing: t.Sequence[str] = (), score_missing: t.Sequence[str] = (),
                 controls: t.Sequence[str] = (), controls_not_offered: str | None = None,
                 problems: t.Mapping[int, str] | None = None, ready: bool = False) -> list[steps_view.Step]:
    """The tab's five steps with their states, for its step bar (``viz.views.steps``). **Pure.**

    Parameters
    ----------
    protocol : str or None
        The experiment's protocol, named by the design chosen in Study design ⑤.
    inner : str or None
        Under nested cross-validation, how each round chooses its best model; ``None`` while it is not chosen.
    n_models : int
        How many models the experiment compares, its trivial baseline among them, its controls apart.
    score_asked : bool
        Whether ③ asks a score: not for a clustering under Describe, which chooses nothing.
    metric : str or None
        The score chosen in ③.
    cutoff : str or None
        ③'s answer to where the cut-off comes from (:func:`cutoff_answer_keys`), where it is asked and answered. Not
        said on the bar, whose line holds the score's short name only; the step's panel says it.
    selection_missing, models_missing, score_missing : sequence of str
        What ①, ② and ③ still need, in the page's words (the tab's "still to choose" items, by step).
    controls : sequence of str
        The permutation controls added, by name (the bar says how many).
    controls_not_offered : str or None
        Why ④ offers no control (:data:`CONTROLS_NEED_LABELS`, :data:`CONTROLS_NEED_HELD_OUT`); ``None`` where it
        offers one.
    problems : mapping of int to str, optional
        A refusal shown on step ①, ② or ③ (the checks', a model's): that step is to choose again, the refusal its
        reason.
    ready : bool
        Whether the experiment composes, the loaders' check passes **and the plan was read and did not refuse**
        (the tab's to say: the plan is ⑤'s own). ⑤ is then done and says :data:`LAUNCH_READY`, provided ①–④ are all
        settled here too. Never pass ``True`` for a plan that refused or was not read.

    Returns
    -------
    list of viz.views.steps.Step
        ① to do under nested cross-validation until ``inner`` is chosen, done under Hold-out, not needed under
        Describe; ② to do with nothing to compare; ③ to do until the score (and the cut-off) is chosen, not needed
        where no score is asked; ④ optional, done with a control, not needed where none is offered; ⑤ to do,
        saying :data:`LAUNCH_NOT_YET` while a step before it is to do and :data:`LAUNCH_TO_CHECK` once none is, and
        done, saying :data:`LAUNCH_READY`, once ``ready``.
    """
    problems = dict(problems or {})
    step, titles = steps_view.Step, STEP_TITLES
    out: list[steps_view.Step] = []
    if selection_missing or problems.get(1):
        out.append(_todo(1, selection_missing, problems.get(1)))
    elif protocol == _DESCRIPTIVE:
        out.append(step(1, titles[0], steps_view.NOT_NEEDED, answer=_NOTHING_CHOSEN,
                        reason=DESCRIBE_SELECTION_WORDS.rstrip(".")))
    else:
        answer = _INNER_ANSWER.get(str(inner)) if protocol == _NESTED_CV else _SELECTION_ANSWER.get(str(protocol))
        out.append(step(1, titles[0], steps_view.DONE, answer=answer))
    if models_missing or problems.get(2):
        out.append(_todo(2, models_missing, problems.get(2)))
    else:
        out.append(step(2, titles[1], steps_view.DONE, answer=models_count_words(n_models)))
    if not score_asked:
        out.append(step(3, titles[2], steps_view.NOT_NEEDED, answer=_NOTHING_CHOSEN, reason=_DESCRIBE_CHOOSES_NOTHING))
    elif score_missing or problems.get(3):
        out.append(_todo(3, score_missing, problems.get(3)))
    else:
        out.append(step(3, titles[2], steps_view.DONE, answer=metric_short(metric) if metric else None))
    if controls_not_offered:
        out.append(step(4, titles[3], steps_view.NOT_NEEDED, answer=_NO_CONTROL_ANSWER.get(controls_not_offered),
                        reason=controls_not_offered))
    elif controls:
        out.append(step(4, titles[3], steps_view.DONE, answer=controls_answer(controls)))
    else:
        out.append(step(4, titles[3], steps_view.OPTIONAL, answer=NO_CONTROL_ADDED))
    if not all(before.settled for before in out):
        out.append(step(5, titles[4], steps_view.TODO, words=LAUNCH_NOT_YET, reason=_LAUNCH_WAITS))
    elif not ready:
        out.append(step(5, titles[4], steps_view.TODO, words=LAUNCH_TO_CHECK, reason=_LAUNCH_CHECKS))
    else:
        out.append(step(5, titles[4], steps_view.DONE, words=LAUNCH_READY, reason=_LAUNCH_HERE))
    return out


# --- a clustering model the chosen score cannot score: it does not compete -----------------------------------------

#: The name the page gives a clustering's trivial baseline in these sentences (its name in the experiment is
#: ``dummy``, which the reader never typed).
BASELINE_NAME: str = "the trivial baseline"


def _named(models: t.Sequence[str], baseline: str | None) -> str:
    """``models`` as the page names them: the trivial baseline in words, the others by their name in the
    experiment."""
    return _and([BASELINE_NAME if name == baseline else f"`{name}`" for name in models])


def _still_shown_words(*, one: bool, baseline_only: bool) -> str:
    """What Results shows of models the chosen score cannot score: the size of their clusters (``Results``' cluster
    sizes list every model), and the scores they do have, which the trivial baseline has none of (it reports no
    criterion, so the page promises none for it)."""
    its = "its" if one else "their"
    shown = f"{'It is' if one else 'They are'} still trained, and Results shows the size of {its} clusters"
    if baseline_only:
        return shown + "."
    return shown + f", with any other score {'it gives' if one else 'they give'}."


def wont_compete_words(metric: str, models: t.Sequence[str], *, baseline: str | None = None) -> str:
    """Said under ③'s score where it gives ``models`` no value (``compose.clustering_scored_by`` false) and the
    experiment still runs: they are trained and shown on Results (:func:`_still_shown_words`), and are never the
    model chosen. **Pure.** ``baseline`` is the trivial baseline's name in the experiment, said in words."""
    one = len(models) == 1
    named = _named(models, baseline)
    return (f"{named[:1].upper() + named[1:]} won't compete: {'it gives' if one else 'they give'} no "
            f"{results_view.metric_name(metric)}, so {'it is' if one else 'they are'} never the model chosen. "
            + _still_shown_words(one=one, baseline_only=all(name == baseline for name in models)))


def card_wont_compete_words(metric: str, *, baseline: bool = False) -> str:
    """The note on a model in ② that the chosen score cannot score (:func:`wont_compete_words`, for one model, where
    the reader sees the model). **Pure.**"""
    it = "The trivial baseline" if baseline else "This model"
    return (f"**Won't compete.** {it} gives no {results_view.metric_name(metric)}, the score chosen in ③, so it is "
            "never the model chosen. " + _still_shown_words(one=True, baseline_only=baseline))


# --- what the study's windows and the dataset let a night set ask --------------------------------------------------

#: Why the windows cannot give a night statistic, in the page's words, by statistic; one the page has no words for is
#: said in the library's (``models.experiment.night_set_limits``' reason).
_NIGHT_STATISTIC_WHY: dict[str, str] = {
    "sd": "a window of one day holds one night, so there is no spread across nights to measure",
}


def _statistic_why(statistic: str, reason: str) -> str:
    return _NIGHT_STATISTIC_WHY.get(statistic, reason)


def night_statistics_left_out_words(refused: t.Mapping[str, str]) -> str | None:
    """Said under a night set's summaries where the study's windows cannot give some
    (``compose.night_set_limits``' ``refused_statistics``), which the list leaves out. ``None`` where it leaves none
    out. **Pure.**"""
    if not refused:
        return None
    return "Not offered with this study's windows: " + "; ".join(
        f"{NIGHT_STATISTIC_WORDS.get(statistic, statistic)} ({_statistic_why(statistic, reason)})"
        for statistic, reason in refused.items()) + "."


def night_min_help(max_min_nights: int) -> str:
    """The help of *from at least (nights)*: the most the study's windows can hold. **Pure.**"""
    days = "1 day" if max_min_nights == 1 else f"{max_min_nights} days"
    nights = "1 night" if max_min_nights == 1 else f"{max_min_nights} nights"
    return (f"A window is summarised only where it holds at least this many usable nights. At most "
            f"{max_min_nights}: this study's windows are {days} long, so each holds at most {nights}.")


def night_columns_left_out_words(unusable: t.Mapping[str, str]) -> str | None:
    """Said under a night set's measures where the dataset declares some unusable
    (``canonical.dataset_unusable_columns``), which the list leaves out, each with the dataset's reason. ``None``
    where it leaves none out. **Pure.**"""
    if not unusable:
        return None
    return "Not offered on this dataset, which declares them unusable: " + "; ".join(
        f"{night_option(column)} ({reason.rstrip('.')})" for column, reason in unusable.items()) + "."


def night_columns_offered(columns: t.Sequence[str], *, unusable: t.Collection[str],
                          empty: t.Collection[str]) -> list[str]:
    """The measures a night set is offered, of the library's ``columns``: all but those the dataset declares
    ``unusable`` and those ``empty`` on it (holding no value in any night). The one rule the add form's list and
    what it keeps of an earlier choice both read. **Pure.**"""
    return [c for c in columns if c not in unusable and c not in empty]


def night_columns_empty_words(empty: t.Sequence[str]) -> str | None:
    """Said under a night set's measures where the dataset's table of nights holds no value of some
    (``viz.views.model.night_columns_without_values``), which the list leaves out. ``None`` where it leaves none
    out. **Pure.**"""
    if not empty:
        return None
    return ("Not offered on this dataset, whose nights hold no value of them: "
            + "; ".join(night_option(column) for column in empty) + ".")


#: What is still to choose of nights of sleep once a measure is picked: a night set is added whole or not at all, so
#: one half chosen is never dropped without a word (how the nights are summarised; *from at least*, which has no
#: default by design).
NIGHT_STATISTICS_MISSING: str = "how its nights are summarised"
NIGHT_MIN_MISSING: str = "from at least how many nights"


def night_set_missing(columns: t.Sequence[str], statistics: t.Sequence[str], min_nights: t.Any) -> list[str]:
    """What a night set half chosen still needs, in the add form's words; none where no measure is picked (no night
    set is asked for) or all three are given. **Pure.**"""
    if not columns:
        return []
    return [*([] if statistics else [NIGHT_STATISTICS_MISSING]), *([] if min_nights else [NIGHT_MIN_MISSING])]


def night_set_begun(missing: t.Iterable[str]) -> bool:
    """Whether ``missing`` (what a form still needs) holds a night set half chosen (:func:`night_set_missing`): the
    model then has something to read once it is finished, so the form does not also ask what it reads. **Pure.**"""
    return bool({NIGHT_STATISTICS_MISSING, NIGHT_MIN_MISSING} & set(missing))


#: Said on the night pickers where the dataset's table of nights cannot be read as it stands (``compose.night_root``'s
#: ``problem``: the table absent or not complete, or the dataset's description file malformed).
NIGHTS_UNREADABLE_WORDS: str = (
    "Nights of sleep cannot be read on this dataset as it stands, so a model reading them would be refused at "
    "**Check and launch**. The dataset's table of nights is built on the **Preprocess** tab; what the dataset says:")


def night_set_problems(night_set: t.Mapping[str, t.Any], *, refused: t.Mapping[str, str], max_min_nights: int,
                       unusable: t.Mapping[str, str], empty: t.Collection[str] = ()) -> list[str]:
    """What a night set already in the experiment asks that the study's windows or the dataset cannot give, each in
    a clause (``"summarises nights by their standard deviation, and ..."``); none where it asks nothing they
    refuse. **Pure.**

    ``refused`` and ``max_min_nights`` are ``compose.night_set_limits``' for the study's windows; ``unusable`` the
    measures the dataset declares unusable (``compose.night_root``). The same three rules planning refuses by
    (``models.experiment._check_named_columns``). ``empty``: the measures the dataset's nights hold no value of
    (``viz.views.model.night_columns_without_values``), which reading the nights refuses
    (``models.data.tabular``: *not available on this root*).
    """
    out = []
    for statistic in night_set.get("statistics") or []:
        if statistic in refused:
            out.append(f"it summarises nights by their {NIGHT_STATISTIC_WORDS.get(statistic, statistic)}, and "
                       f"{_statistic_why(statistic, refused[statistic])}")
    asked = night_set.get("min_nights")
    if isinstance(asked, int) and asked > max_min_nights:
        days = "1 day" if max_min_nights == 1 else f"{max_min_nights} days"
        out.append(f"it asks for at least {asked} nights in a window, and this study's windows are {days} long")
    for column in night_set.get("columns") or []:
        if column in unusable:
            out.append(f"it reads {night_option(column)}, which the dataset declares unusable "
                       f"({unusable[column].rstrip('.')})")
        elif column in empty:
            out.append(f"it reads {night_option(column)}, and this dataset's nights hold no value of it")
    return out


# --- the cards of ② ------------------------------------------------------------------------------------------------

#: A model's state on its card, in words and an icon; colour only decorates (as the step bar's states).
CARD_READY: str = ":green[:material/check_circle: **Ready**]"
CARD_TO_FIX: str = ":orange[:material/error: **Cannot run as it stands**]"
#: The card holding the form that adds a model, and what it still needs before *Add this model*.
ADD_CARD_TITLE: str = "Add a model"
ADD_WAIT_KIND: str = "which kind of model"
ADD_WAIT_MODEL: str = "which model"
ADD_WAIT_SETTINGS: str = "its hyperparameters"
ADD_WAIT_REFUSED: str = "hyperparameters the checks accept"
ADD_CARD_READY: str = ":green[:material/check_circle: **Ready to add**]"


def card_state_words(kind: str | None, *, ready: bool) -> str:
    """The line under a model on its card: its state, then its kind (:data:`KIND_WORDS`), in lower case. **Pure.**"""
    state = CARD_READY if ready else CARD_TO_FIX
    words = KIND_WORDS.get(str(kind))
    return f"{state} · {words[:1].lower() + words[1:]}" if words else state


def add_card_state_words(missing: t.Sequence[str]) -> str:
    """The line at the top of the card adding a model: what is still to choose before it can be added, or that it
    can. **Pure.**"""
    if not missing:
        return ADD_CARD_READY
    return ":orange[:material/radio_button_unchecked: **Still to choose:** " + ", ".join(missing) + "]"


def card_nights_words(problems: t.Sequence[str]) -> str:
    """What a card says where its model's nights of sleep ask what the study's windows or the dataset cannot give
    (:func:`night_set_problems`), and what to do: a model is not edited in place. **Pure.**"""
    return ("The nights of sleep this model reads cannot be given: " + "; ".join(problems)
            + ". Remove it, and add it again with what the study allows.")


def night_conflict_words(conflicts: t.Sequence[t.Any], *, model: str, adding: bool) -> str | None:
    """What a model's card says (``adding``: the card adding it) where it asks a summary of a night measure from
    another number of nights than another model does (``experiments.compose.night_conflicts``: each conflict's
    ``column``, ``statistic`` and ``asks``, ``(model, nights)`` per model), and the two ways to make it work.
    ``None`` where no conflict names ``model``. **Pure.**

    One experiment gives each summary of a measure once (every model's inputs are one table, so two models asking
    the same summary read the same numbers); asked from the same number of nights it is shared, which the
    experiment composes itself.
    """
    said = []
    for conflict in conflicts:
        asks = dict(conflict.asks)
        if model not in asks:
            continue
        what = f"the {NIGHT_STATISTIC_WORDS.get(conflict.statistic, conflict.statistic)} of {night_option(conflict.column)}"
        others = _and([f"`{other}` from at least {nights}" for other, nights in asks.items() if other != model])
        said.append(f"{what} from at least {asks[model]} {'night' if asks[model] == 1 else 'nights'}, and {others}")
    if not said:
        return None
    this = "This model would read" if adding else "This model reads"
    fix = ("Give “from at least (nights)” the same number as the other model, or choose another measure or summary "
           "here." if adding else
           "Remove one of them and add it again with the same “from at least (nights)”, or with another measure "
           "or summary.")
    return (f"{this} {'; '.join(said)}. One experiment holds each summary of a measure once, from one number of "
            f"nights, so that every model reading it reads the same numbers. {fix}")


#: What the add form still needs where the nights asked clash with another model's (:func:`night_conflict_words`).
NIGHTS_CONFLICT_MISSING: str = "the same number of nights as the other model reading that summary"


def cards_problem_words(names: t.Sequence[str]) -> str:
    """②'s reason on the bar, and its line on the step, where models cannot run as they stand. **Pure.**"""
    one = len(names) == 1
    return (f"{_and([f'`{name}`' for name in names])} cannot run as {'it stands' if one else 'they stand'}: "
            f"{'its card says' if one else 'their cards say'} why.")


# --- ⑤ Check and launch: the checklist, the two buttons ------------------------------------------------------------
#
# The step has no Check button and no Plan button: the loaders' check of the two specs runs on every redraw
# (``dashboard.cache.check_experiment``), and the runner's dry run by itself once they pass
# (``dashboard.tabs.models_launch.render_step``). What each found is a line of one checklist, said here:
#
# - :data:`CHECK_INTRO` -- what the step does, under its heading;
# - :data:`CHECKLIST_STATES`, :data:`CHECKLIST_ICONS`, :data:`CHECKLIST_LEADS` and :func:`checklist_line` -- a line of
#   the checklist: its state as an icon and, where the state is not *passed*, as a word too;
# - :func:`waiting_line` -- one thing steps ① to ④ still need;
# - :data:`SETTINGS_PASSED`, :data:`SETTINGS_REFUSED`, :data:`SETTINGS_WAITING` -- the loaders' check;
# - :data:`PLAN_WAITING`, :data:`PLAN_REFUSED`, :func:`plan_timed_out_words`,
#   :data:`PLAN_NOT_WRITTEN`, :data:`PLAN_AGAIN_LABEL`, :func:`plan_counts_line`, :func:`plan_trained_line`,
#   :data:`PLAN_PASSED_PLAINLY`, :data:`PLAN_DETAILS_LABEL`, :func:`plan_notices` -- the dry run: while it runs, refused,
#   and passed with its counts in words and whatever it warned of (the session labels with no recordings);
# - :data:`NO_TRIAL_WORDS` -- what these checks cannot know: they train nothing;
# - :data:`REFUSAL_TARGETS`, :data:`GO_MODELS_LABEL` -- where a refusal's part is changed;
# - :data:`SAVE_LABEL`, :data:`SAVE_HELP`, :data:`LAUNCH_LABEL`, :data:`LAUNCH_HELP`, :data:`REPLACE_LABEL`,
#   :func:`name_invalid_words`, :func:`replace_words`, :func:`saved_words`, :func:`not_saved_words`, :func:`launch_waits_words` and the
#   ``WAITS_*`` reasons -- the two buttons, and why one waits;
# - :data:`GOVERNED_SAVE_WORDS` -- a dataset in a bucket: the specs and the command, nothing launched.

#: Under ⑤'s heading: what the step does before anything is pressed.
CHECK_INTRO: str = ("RISE UP checks what it can before anything starts: your choices as you make them, then the "
                    "dataset's files. Nothing is saved or started until you press a button below.")

#: The states a line of the checklist can be in.
CHECK_PASSED, CHECK_WAITING, CHECK_NOTICE, CHECK_REFUSED, CHECK_NOTE = "passed", "waiting", "notice", "refused", "note"
CHECKLIST_STATES: tuple[str, ...] = (CHECK_PASSED, CHECK_WAITING, CHECK_NOTICE, CHECK_REFUSED, CHECK_NOTE)

#: Each state's icon (a Material Symbol), shapes that differ without colour.
CHECKLIST_ICONS: dict[str, str] = {
    CHECK_PASSED: ":material/check_circle:", CHECK_WAITING: ":material/radio_button_unchecked:",
    CHECK_NOTICE: ":material/warning:", CHECK_REFUSED: ":material/error:", CHECK_NOTE: ":material/info:",
}

#: Each state's word before the line, so the state is read without the icon; a line that passed needs none.
CHECKLIST_LEADS: dict[str, str] = {
    CHECK_PASSED: "", CHECK_WAITING: "**Waiting.** ", CHECK_NOTICE: "**Note.** ", CHECK_REFUSED: "**Refused.** ",
    CHECK_NOTE: "",
}


def checklist_line(state: str, text: str) -> str:
    """A line of ⑤'s checklist, in Markdown: the state's icon, its word where it is not *passed*, then ``text``.
    **Pure.**"""
    if state not in CHECKLIST_STATES:
        raise ValueError(f"{state!r} is not a checklist state; known: {list(CHECKLIST_STATES)}")
    return f"{CHECKLIST_ICONS[state]} {CHECKLIST_LEADS[state]}{text}"


def waiting_line(item: str) -> str:
    """One thing steps ① to ④ still need (``render_step``'s ``waiting``, each naming its step), as a line. **Pure.**"""
    return f"Still to choose: {item.strip().rstrip('.')}."


#: The loaders' check of the two specs (``experiments.specs.check_specs``): passed, refused, and not run yet.
SETTINGS_PASSED: str = "Your choices fit together: the study and every model's settings are complete and accepted."
SETTINGS_REFUSED: str = "One of your choices is not accepted:"
SETTINGS_WAITING: str = "Your choices are checked together once the steps before this one are complete."

#: The dry run not run yet: it waits for the loaders' check.
PLAN_WAITING: str = "The dataset's files are read once your choices are accepted."
#: The dry run refused: the runner's words follow, in plain words where they are known.
PLAN_REFUSED: str = "This experiment cannot start on this dataset as it is:"
#: The temporary copy of the specs the dry run reads could not be written (the computer's temporary folder).
PLAN_NOT_WRITTEN: str = ("RISE UP could not write to this computer's temporary folder, which it needs to read the "
                         "dataset's files for this experiment. The reason is below.")
#: The button reading the dataset's files again after a refusal, for a problem fixed outside this page.
PLAN_AGAIN_LABEL: str = "Read the dataset's files again"
#: A dry run that passed without a plan to say in words (an experiment this page does not compose).
PLAN_PASSED_PLAINLY: str = "The dataset holds what this experiment reads."
#: The folded section holding the plan's tables.
PLAN_DETAILS_LABEL: str = "The plan in detail"


def plan_timed_out_words(seconds: float) -> str:
    """The dry run did not end within the time the page gives it (``dashboard.pane.CHECK_TIMEOUT``). **Pure.**"""
    return (f"Reading the dataset's files did not finish within {plural(round(seconds / 60), 'minute')}, so RISE UP "
            "could not count what this experiment would train. Launch waits for it: read them again, or save the "
            "experiment and run it from a terminal.")


def plan_counts_line(plan: t.Mapping[str, t.Any]) -> str:
    """The windows the plan found and the people they belong to, per group, as a line of the checklist. **Pure.**

    ``plan`` is the runner's plan (``experiments.compose.plan_summary``); a plan without ``units`` (one this page does
    not compose) says :data:`PLAN_PASSED_PLAINLY`.
    """
    units = plan.get("units") or []
    if not units:
        return PLAN_PASSED_PLAINLY
    said = "; ".join((f"{u['class']}: " if u.get("class") else "")
                     + f"{plural(int(u['n_units']), 'window')} of {plural(int(u['n_participants']), 'person', 'people')}"
                     for u in units)
    return f"The dataset holds what this experiment reads: {said}."


def plan_trained_line(plan: t.Mapping[str, t.Any]) -> str:
    """How many models launching compares, over how many rounds, and how many trainings that takes, as a line of the
    checklist. **Pure.**

    The models are the plan's ``rungs`` but a permutation control's draws, which are counted apart
    (:func:`plan_compared`: 3 models and a control of 20 draws are never "23 models"); the trainings are its
    ``n_fits`` (one model learning from one set of people), the draws' included, as :func:`plan_sentence` counts them
    and ``experiment_files.launch_lines`` names them: a model is trained once for each setting it tries and again
    with the one chosen, so the trainings outnumber the models. The rounds are said as the sentence says them, in
    fewer words (the sentence in full is under :data:`PLAN_DETAILS_LABEL`).
    """
    n_models, controls = plan_compared(plan)
    models = plural(n_models, "model") + (f", with {controls}," if controls else "")
    trainings = plural(int(plan.get("n_fits", 0) or 0), "training")
    protocol = plan.get("protocol")
    rounds = int(plan.get("rounds", 0) or 0)
    if protocol == "single_split":
        over = "in one round on the training, model-selection and evaluation sets"
    elif protocol == "descriptive":
        over = "in one round on everyone at once, nobody held out"
    else:
        over = f"over {plural(rounds, 'round')}, each holding one part out" + (
            ", then a final round on everyone" if plan.get("final_round") else "")
    drawn = "; each draw of a control is trained as a model is" if controls else ""
    return (f"Launching compares {models} {over}: {trainings} in all (a model is trained once for each setting it "
            f"tries, and again with the one chosen{drawn}).")


def plan_notices(errors: str | None, *, lead: str) -> list[str]:
    """What a dry run that passed warned of, one entry per warning, in the runner's own words. **Pure.**

    A runner prints each warning as one line starting ``lead`` (``riseup.run._entry.WARNING_LEAD``,
    ``_entry.plain_warning``), written for a reader who does not code: the sessions in the label file that have no
    recordings and are left out, above all. Every other line of ``errors`` is left out, and a warning printed twice
    is said once.
    """
    found: list[str] = []
    for line in (errors or "").splitlines():
        if line.startswith(lead):
            text = line[len(lead):].strip()
            if text and text not in found:
                found.append(text)
    return found


#: What the checks above cannot know (why a study they passed can still fail): they read the settings and the
#: dataset's files and train nothing.
NO_TRIAL_WORDS: str = ("These checks read your choices and the dataset's files. They train nothing, so they cannot "
                       "tell how a model behaves on the data: a model can still fail once the experiment runs (a "
                       "clustering that puts everyone in one group cannot be scored, for example). If one does, it "
                       "is left out of the choice in that round and of the results, and the experiment goes on: "
                       "Results says which rounds and why. "
                       "The experiment stops only if no model can be scored in some round, and this tab then says "
                       "why.")

#: Where a refusal's part (``viz.views.refusals.PARTS``) is changed: a step of this tab (its number), or another tab
#: (its title); a part named here by neither has no one place (a choice on ①, ③ or ④; the computer; unknown).
REFUSAL_TARGETS: dict[str, int | str] = {"model": 2, "study": "Study design", "dataset": "Dataset"}
#: The button opening ②, under a refusal about a model.
GO_MODELS_LABEL: str = "Go to ② The models"

#: The two buttons.
SAVE_LABEL: str = "Save without launching"
SAVE_HELP: str = ("Saves the experiment's two files in the dataset folder and starts nothing: open it again later "
                  "from this tab, or run it from a terminal.")
LAUNCH_LABEL: str = "Launch"
LAUNCH_HELP: str = "Saves the experiment under its name, then starts it. You can close the page while it runs."

#: The weights, in GiB, an experiment launched from this tab may keep (the runner's ``--weights-budget-gib``): its
#: plan refuses above it and says how to keep less, so a large model's weights never fill a disk unannounced.
LAUNCH_WEIGHTS_BUDGET_GIB: int = 5

#: Said with the plan of an experiment launched keeping each round's trained model (:func:`keeps_scoring_models`).
KEEPS_SCORING_WORDS: str = ("Each round's trained model is kept, so the model can be explained on the people each "
                            "round held out.")

#: The designs that hold nobody out: an experiment under one keeps no round's model to explain on held-out people,
#: and the runner refuses to be asked to.
_NOTHING_HELD_OUT: frozenset[str] = frozenset({"descriptive", "apply"})

#: The questions whose models are not explained (a clustering, a novelty detector).
_NOT_EXPLAINED: frozenset[str] = frozenset({"clustering", "novelty"})


def keeps_scoring_models(task: t.Mapping[str, t.Any] | None, experiment: t.Mapping[str, t.Any] | None) -> bool:
    """Whether this tab launches an experiment keeping each round's trained model (the runner's
    ``--keep-scoring-models``), so the Explain tab can read it on the people each round held out: a question with a
    label to predict, under a design that holds people out, and only where the app shows that tab
    (``views.model.explain_shown``). Pure but for that switch, read from the environment."""
    question = (task or {}).get("question") or "prediction"
    return (model_view.explain_shown() and question not in _NOT_EXPLAINED
            and (experiment or {}).get("protocol") not in _NOTHING_HELD_OUT)


def launch_flags(task: t.Mapping[str, t.Any] | None, experiment: t.Mapping[str, t.Any] | None) -> list[str]:
    """The options this tab plans and launches an experiment with, after its spec: each round's trained model kept
    where it applies (:func:`keeps_scoring_models`), and the weights kept within :data:`LAUNCH_WEIGHTS_BUDGET_GIB`."""
    keep = ["--keep-scoring-models"] if keeps_scoring_models(task, experiment) else []
    return [*keep, "--weights-budget-gib", f"{LAUNCH_WEIGHTS_BUDGET_GIB:g}"]
#: The tick replacing a saved experiment of the same name whose content differs.
REPLACE_LABEL: str = "Replace the saved experiment of this name"

#: Why a button waits, each said once in :func:`launch_waits_words`.
WAITS_NAME: str = "a name for the experiment"
WAITS_STEPS: str = "the steps before this one"
WAITS_SETTINGS: str = "a choice that is not accepted, above"
WAITS_PLAN: str = "the dataset's files, read without a refusal"
WAITS_READING: str = "every foundation model to have read the windows"
WAITS_REPLACE: str = "the tick to replace the saved experiment of this name"


def name_invalid_words(name: str) -> str:
    """A name that cannot be a file name (``experiments.specs`` refuses it), under the name's box. **Pure.**"""
    return (f"`{name}` cannot be used as a name: it becomes a file name, so use letters, digits, `.`, `_` or `-` "
            "only, with no spaces.")


def replace_words(name: str) -> str:
    """An experiment of this name is saved and differs from the choices on the page. **Pure.**"""
    return (f"An experiment named `{name}` is already saved in this dataset, with other choices. Tick the box to "
            "replace it, or give this one another name.")


def saved_words(name: str, *, launched: bool = False) -> str:
    """The saved experiment of this name is the one on the page: nothing more to save. **Pure.**

    ``launched``: this app has launched the file as it is saved now (the tab's record of the runs it started), so the
    line says so and never asks for **Launch**; how the launch ended is said at the top of the tab.
    """
    saved = f"Saved as `specs/experiments/{name}.json` (and its task, `specs/tasks/{name}.json`)"
    if launched:
        return (f"{saved}, and launched from this tab. Open it again later from this tab, or run it from a terminal "
                "with the command below.")
    return (f"{saved}. Saving starts nothing: press **Launch** to run it, open it again later from this tab, or run "
            "it from a terminal with the command below.")


def not_saved_words(reason: str) -> str:
    """A save the library refused, with its reason. **Pure.**"""
    return f"Not saved: {reason}"


def launch_waits_words(reasons: t.Sequence[str], *, button: str = LAUNCH_LABEL) -> str | None:
    """Why ``button`` cannot be pressed yet, in one line; ``None`` where nothing holds it. **Pure.**"""
    if not reasons:
        return None
    return f"**{button}** waits for: " + "; ".join(reasons) + "."


#: On a dataset in a bucket: nothing is saved, planned or launched from here.
GOVERNED_SAVE_WORDS: str = ("This dataset is in cloud storage. RISE UP saves an experiment's files beside a local "
                            "dataset only, reads nothing to plan the experiment from here, and an experiment on a "
                            "dataset in cloud storage is started from a terminal: save the two files below where you "
                            "start the run, and run the command below.")

#: The folded sections under the name.
FIXED_SETTINGS_LABEL: str = "Settings this page does not ask (read only)"
FIXED_SETTINGS_WORDS: str = ("They take RISE UP's default values, as Study design says in words. To change one, "
                             "save the experiment, edit its file, and run it from a terminal.")
SPECS_LABEL: str = "The experiment's two files, as they will be saved"
DESCRIPTION_LABEL: str = "What it asks, in a sentence (optional)"

__all__ += [
    "CHECKLIST_ICONS", "CHECKLIST_LEADS", "CHECKLIST_STATES", "CHECK_INTRO", "CHECK_NOTE", "CHECK_NOTICE",
    "CHECK_PASSED", "CHECK_REFUSED", "CHECK_WAITING", "DESCRIPTION_LABEL", "FIXED_SETTINGS_LABEL",
    "FIXED_SETTINGS_WORDS", "GOVERNED_SAVE_WORDS", "GO_MODELS_LABEL", "LAUNCH_HELP", "LAUNCH_LABEL", "NO_TRIAL_WORDS",
    "PLAN_AGAIN_LABEL", "PLAN_DETAILS_LABEL", "PLAN_NOT_WRITTEN", "PLAN_PASSED_PLAINLY", "PLAN_REFUSED",
    "PLAN_WAITING", "REFUSAL_TARGETS", "REPLACE_LABEL", "SAVE_HELP", "SAVE_LABEL", "SETTINGS_PASSED",
    "SETTINGS_REFUSED", "SETTINGS_WAITING", "SPECS_LABEL", "WAITS_NAME", "WAITS_PLAN", "WAITS_READING",
    "WAITS_REPLACE", "WAITS_SETTINGS", "WAITS_STEPS", "checklist_line", "launch_waits_words", "name_invalid_words",
    "not_saved_words",
    "plan_counts_line", "plan_notices", "plan_timed_out_words", "plan_trained_line", "replace_words", "saved_words",
    "waiting_line",
]
