"""What the Study design, Models and Results tabs show about a dataset's label files and splits, and their words.

**It decides about the dataset; it never fits.** Study design lists the label
files and frozen splits on the root and composes the commands that write new ones. What it lists is read here, from
the outcome contract (``preprocessing.outcomes``: the label catalogue and files, the splits and their freeze records,
the participants file); what a model or an experiment offers is ``riseup.experiments.compose``'s, since ``viz``
imports neither ``models`` nor ``analysis``. Every count is exact: the app shows what its user sees exactly.

The commands are composed as the runners take them (``riseup.run.labels``,
``riseup.run.split``, ``riseup.run.explain``); the page checks each against the runner's own parser before it
runs, and the runner checks everything again. A band, a qualifier or a stratum is
never chosen here: they are the user's.

:data:`GLOSSARY` is the one place the terms a reader of these tabs needs are explained: each page explains a term
once, where it first appears, from here; :func:`permutation_control_words` says what a permutation control is for one
task, its glossary entry the words true of every task. The words of Study design's own panes are
:mod:`riseup.viz.views.study_design`'s, and those of the Models tab :mod:`riseup.viz.views.models_view`'s.
"""

from __future__ import annotations

import dataclasses
import os
import re
import typing as t

import pandas as pd

from riseup.preprocessing import labeling, schema
from riseup.preprocessing.io import canonical, paths, processes
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.preprocessing.outcomes import split_files, splits
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.tables import sessions as sessions_table
from riseup.viz.views import split_use

__all__ = [
    "CONTROL_CHANCE_WORDS",
    "CRITERIA_WORDS",
    "DESCRIBES_ONE_WORDS",
    "DESCRIBES_WORDS",
    "EXPLAIN_METHOD_WORDS",
    "COMPARE_RUNNER",
    "EXPLAIN_RUNNER",
    "EXPLAIN_SUBSET_WORDS",
    "EXPLAIN_TAB_VARIABLE",
    "GLOSSARY",
    "HONEST_READING",
    "NESTED_EXPLAIN_SUBSETS",
    "COLUMN_KIND_WORDS",
    "LABEL_FILES_PAGE",
    "LABEL_KIND_WORDS",
    "LABELS_RUNNER",
    "LabelColumns",
    "LabelFile",
    "LabelState",
    "LEFT_OUT_WORDS",
    "MODE_WORDS",
    "OWN_LABEL_FILE_WORDS",
    "OWN_SPLIT_FILE_WORDS",
    "OWN_SPLIT_PAGE",
    "SPLIT_RUNNER",
    "SplitSummary",
    "THRESHOLD_POLICY_WORDS",
    "HIGH_SCORE_GROUP",
    "command_text",
    "compare_argv",
    "explain_argv",
    "explain_shown",
    "explain_subset_captions",
    "explain_subset_words",
    "explained_whom_words",
    "in_sample_term",
    "in_sample_words",
    "kept_protocol",
    "label_column_option",
    "label_column_order",
    "label_columns",
    "label_files",
    "label_kinds",
    "label_modes",
    "several_states_table",
    "UNCATALOGUED_WORDS",
    "labels_argv",
    "labels_file_argv",
    "left_out_words",
    "made_words",
    "name_from",
    "new_label_file_needs",
    "night_columns_without_values",
    "participant_column_kinds",
    "permutation_control_words",
    "prefilled",
    "question_labels",
    "question_words",
    "split_argv",
    "split_file_argv",
    "split_summaries",
    "stratify_columns",
    "supplied_words",
    "threshold_words",
    "trivial_baseline_term",
    "CLUSTERING_BASELINE_TERM",
    "no_baseline_words",
]

LABELS_RUNNER: str = "labels"
SPLIT_RUNNER: str = "split"
EXPLAIN_RUNNER: str = "explain"
#: The environment variable that shows the Explain tab, where it holds ``1`` (:func:`explain_shown`).
EXPLAIN_TAB_VARIABLE: str = "RISEUP_EXPLAIN_TAB"
COMPARE_RUNNER: str = "compare_clusters"

#: What a permutation control should score at, by the task's kind (``models.schema.TASK_KINDS``' word, or
#: ``"clustering"``): the metric its draws are read on (``experiments.pipeline.CONTROL_METRICS``) at that metric's
#: chance (``analysis.metrics.registry.Metric.chance``: 0.5 for AUROC, the multiclass one averaged over the groups, and
#: for concordance; 0 for AMI). ``viz`` imports neither, so a test holds these words to both.
CONTROL_CHANCE_WORDS: dict[str, str] = {
    "binary": "an AUROC of 0.5",
    "multiclass": "an AUROC of 0.5",
    "regression": "a concordance of 0.5",
    "clustering": "an AMI of 0",
}

#: How a permutation control shuffles the labels, by the task's kind, where each person holds one label (results per
#: person): ``models.experiment.permute_targets`` gives each person the labels of a donor drawn among the people of
#: their part, so each person still holds one label and each part its number of people per group. With results
#: per recording session or visit a person may hold several labels, and takes all of their donor's
#: (:data:`_SHUFFLE_SEVERAL`).
_SHUFFLE_ONE: dict[str, str] = {
    "binary": "each person still has one label, and each group keeps its number of people",
    "multiclass": "each person still has one label, and each group keeps its number of people",
    "regression": "each person takes another person's number",
    "clustering": "each person still has one label, and each category keeps its number of people",
}
_SHUFFLE_SEVERAL: str = "each person takes all the labels of another person"


def permutation_control_words(kind: str | None = None, *, level: str | None = None) -> str:
    """What a permutation control is, for a task of ``kind`` (``models.schema.TASK_KINDS``'
    word, or ``"clustering"``) whose results are at ``level``: how the labels are shuffled and the chance it should
    score at (:data:`CONTROL_CHANCE_WORDS`). With no ``kind``, the words true of every task, as :data:`GLOSSARY` holds
    them. **Pure.**

    The control is the same model trained and scored again on labels shuffled among the people
    (``models.experiment``, *The permutation control*): the draws carry nothing of the wearable data, so they centre
    on chance, and a reading clearly above it points at a leak.
    """
    how = None
    if kind is not None:
        how = _SHUFFLE_ONE.get(kind) if level in (None, "participant") else _SHUFFLE_SEVERAL
    chance = CONTROL_CHANCE_WORDS.get(str(kind))
    return ("A **permutation control** checks the experiment itself. It shuffles the labels among the people"
            + (f" ({how})" if how else "")
            + ", so the wearable data says nothing about the label any more, then trains and scores the model exactly "
            "as the real one. It should score at chance" + (f" ({chance})" if chance else "")
            + ". If it clearly does better, the model is learning something other than the wearable data, such as a "
            "leak between the training and evaluation sets.")


#: The terms the Study design, Models and Results tabs use, in a reader's words, each explained once where it first
#: appears. Internal vocabulary (shard, store, round id, hash) never appears on the page. The vocabulary of labels:
#: a **label** is a **category** or a **number**, kept in a **label file**; a **group** is
#: what a classification tells apart (the task spec's ``classes``; a category is a value of ``label_state``); a
#: clustering's results are **clusters**, never groups, so that "group" keeps one meaning. The page never says
#: outcome, state (for a label's value), target or class. Every part and set of a split has an entry, under its term in
#: ``split_use.SET_TERMS`` (which a picker among them shows): the three task sets an analysis uses, and pre-training's
#: parts, which a page names only where it cannot avoid them (a picker among a split's parts).
GLOSSARY: dict[str, str] = {
    "label": ("A **label** is what is known about a person apart from the wearable data, such as their diagnosis, "
              "their symptom state when they wore the device, or their score on a rating scale. A label is either a "
              "category or a number."),
    "category": ("A **category** is one of the values a label can take when it is not a number: e.g. label "
                 "*diagnosis*, categories *bipolar disorder*, *schizophrenia*, *healthy control*."),
    "number": ("A **number** is a label measured on a scale, e.g. 17 on a depression rating scale. Cut into ranges, "
               "it gives categories."),
    "group": ("A **group** is what the model learns to tell apart: one category, or several put together (e.g. "
              "*patients* = bipolar disorder and depression)."),
    "label file": ("Labels are kept in a **label file**, one per label (e.g. one for diagnosis, another for "
                   "depression rating-scale totals)."),
    "split": split_use.SPLIT_TERM,
    "fold": ("People are dealt into **folds** of about equal size. A person is always in one fold only: all their "
             "recordings stay together, so a model is never evaluated on someone it has already seen."),
    "training set": "Models learn from the people of the **training set**.",
    "model-selection set": ("Each model's hyperparameters and the best model are chosen on the people of the "
                            "**model-selection set**, whom the models compared did not learn from. It is often "
                            "called the validation set."),
    "evaluation set": ("The **evaluation set** is used once, at the end, to say how well the chosen model does on "
                       "people it has never seen. It is often called the test set."),
    "pre-training set": ("Some splits set people aside for **pre-training**: a model learning from wearable data "
                         "alone, with no label, before any study (run from a terminal). It learns from the people of "
                         "the **pre-training set**, whom no study designed here reads."),
    "pre-training selection set": ("Pre-training's own choices (when to stop, which checkpoint to keep) are made on "
                                   "the people of the **pre-training selection set**, whom no study designed here "
                                   "reads either."),
    "held out from pre-training": ("The people **held out from pre-training** are those pre-training never sees, "
                                   "and the only people a study designed here reads. In a split with no "
                                   "pre-training, nobody is reserved for pre-training: everyone is held out from "
                                   "it."),
    "hold-out": ("**Hold-out**: people are split once into a training set, a model-selection set and an evaluation "
                 "set, and the chosen model is evaluated once, on the evaluation set."),
    "nested cross-validation": ("**Nested cross-validation**: people are dealt into folds, and in each round one "
                                "fold in turn is the evaluation set for models developed on the others. Then a final "
                                "model learns from everyone, with the hyperparameters that scored best on the rounds' "
                                "model-selection folds (or, with cross-validation over the rest, chosen by one more "
                                "cross-validation over every fold), and that model is kept."),
    "rung": ("A **model** of an experiment is one learner with the inputs it reads and its settings (a *rung*, in "
             "the experiment's file). An experiment fits several side by side, on the same people, so they can be "
             "compared."),
    "trivial baseline": ("A **trivial baseline** is a model that reads neither the wearable data nor any other table. "
                         "It guesses from the labels alone: the frequency of each group (classification), or the mean "
                         "or median of the label (regression), among the people it learned from; or at random (a "
                         "clustering's trivial baseline puts people in clusters at random). Including one is standard "
                         "practice in machine learning: it is the reference a model is judged against. A model that "
                         "does not clearly beat it has not shown that it, or the wearable data it reads, carry "
                         "information about the label."),
    "permutation control": permutation_control_words(),
    "model selection": ("Every choice is made on the **model-selection set** (under nested cross-validation, each "
                        "round's model-selection fold or folds). Because that set was used to choose, the winner's "
                        "score there tends to be too high: picking the highest score also picks up chance differences "
                        "between models. The evaluation set, people kept aside on whom nothing was chosen (under "
                        "nested cross-validation, each round's evaluation fold, kept aside from that round's models "
                        "and choices), says how well it really does."),
    "interval": ("Each result has an **interval**: the range the score would plausibly take with other people "
                 "like these, found by re-drawing the people many times."),
    "cluster": ("A **cluster** is a set of people, or recording sessions, a model put together because their "
                "wearable data look alike; the model is never told anyone's label. A cluster's number is only a "
                "name: cluster 0 of one model is not cluster 0 of another."),
    "comparing labels": ("Comparing the clusters with a label (sex, an age band, a symptom state) asks how far its "
                         "categories and the clusters divide the same people alike; it chooses nothing."),
    "agreement": ("**AMI** and **ARI** say how far the clusters agree with a label's categories: 0 is no more than "
                  "chance, 1 the same division. They depend on how common each category is, so they are read only "
                  "on the people said to be drawn from the population, which is asked of each label file: on Study "
                  "design for the study's own, on Results for any other the clusters are compared with. They are "
                  "read once per person: a person with several recordings counts once, in the cluster most of their "
                  "recordings fall in, so their recordings agreeing with each other is not mistaken for agreement "
                  "with the label."),
    "label-free criteria": ("The **label-free criteria** say how well the clusters are separated, from the "
                            "recordings alone and with no label: each fitted model's own reading of the people it "
                            "assigned."),
    "explanation": ("An **explanation** says what a kept model relies on: how much its score drops when an input is "
                    "shuffled (over everyone), and how much each input pushes one window's prediction up or down."),
    "in sample": ("**In sample**: the people explained were used to fit or choose the model, so it may lean on what "
                  "it learned about them."),
}

#: A clustering's trivial baseline, said on a clustering's pages in place of the glossary's entry, whose words are a
#: classification's and a regression's (a guess from the labels, the reference a model is judged against). Random
#: clusters are a check, never the chance reference: the agreement of clusters with a label (AMI, ARI) is already
#: adjusted for chance, so random clusters should read close to 0 on it (Results says the same of a comparison,
#: ``viz.views.results.BASELINE_CHECK_WORDS``).
CLUSTERING_BASELINE_TERM: str = (
    "A **trivial baseline** is a model that reads neither the wearable data nor any other table: a clustering's "
    "trivial baseline puts people in clusters at random, among a number of clusters you give. It is a check, not a "
    "reference a model must beat: the scores of how far clusters agree with a label (AMI and ARI, on the Results tab) "
    "already give 0 to the agreement chance alone gives, so the trivial baseline's clusters should score close to 0 "
    "there.")

#: What leaving the trivial baseline out of a study loses, by whether the study is a clustering: a classification's or
#: a regression's models have no guess to be judged against; a clustering's comparisons have no random clusters to
#: check them with (:data:`CLUSTERING_BASELINE_TERM`).
_NO_BASELINE_WORDS: dict[bool, str] = {
    False: "No trivial baseline: nothing will say whether a model does better than a guess.",
    True: ("No trivial baseline: Results will have no clusters drawn at random to check that comparing clusters with "
           "a label reads close to 0 where nothing is known."),
}


def trivial_baseline_term(*, clustering: bool) -> str:
    """What a trivial baseline is, said once where it first appears: the glossary's entry (``GLOSSARY["trivial
    baseline"]``), or, for a clustering, :data:`CLUSTERING_BASELINE_TERM`. **Pure.**"""
    return CLUSTERING_BASELINE_TERM if clustering else GLOSSARY["trivial baseline"]


def no_baseline_words(*, clustering: bool) -> str:
    """The warning where a study is left without its trivial baseline, for a clustering or not. **Pure.**"""
    return _NO_BASELINE_WORDS[bool(clustering)]

#: What each count of rows a label file leaves out means, in words (``riseup.run.labels``'s outcome record,
#: ``left_out``); ``qualifier_missing:<column>`` is worded by :func:`left_out_words`.
LEFT_OUT_WORDS: dict[str, str] = {
    "no_value": "have no value in the column, so they give no row",
    "no_band": "have a value in no range, so they give no row",
    "not_placed": "belong to no recording session of the dataset, so they are not written",
    "not_in_store": "name a session the dataset does not hold: written, but no model will read them",
}


def left_out_words(name: str) -> str:
    """One ``left_out`` count's meaning in words. **Pure.**"""
    if name.startswith("qualifier_missing:"):
        return f"have no value in {name.split(':', 1)[1]!r}, so their category is written without it"
    return LEFT_OUT_WORDS.get(name, name)


#: Each label file mode in words: what each of its labels describes, as a file is listed.
MODE_WORDS: dict[str, str] = {
    "session": "a label per recording session",
    "span": "a label per period of dates",
}

#: What each label describes, by mode, as the maker offers it where the dataset allows both (``label_modes``).
DESCRIBES_WORDS: dict[str, str] = {
    "session": "a recording session",
    "span": "a period of dates (from a start date to an end date)",
}

#: What each label describes, by mode, said in a sentence where the dataset allows one mode only.
DESCRIBES_ONE_WORDS: dict[str, str] = {
    "session": "Each label describes one recording session.",
    "span": "Each label describes a period of dates (from a start date to an end date).",
}

#: The kinds of label a numeric column can give, in the maker's words: its numbers kept, a value per recording
#: session that a regression's models learn to give (``riseup.run.labels --kind value``), or cut into ranges, each a
#: category (``--bands``). A column of codes or words gives categories, with nothing to choose (:func:`label_kinds`).
LABEL_KIND_WORDS: dict[str, str] = {
    "values": "Keep the numbers (for regression)",
    "ranges": "Cut into ranges, each range a category",
}

#: The docs section on label files: what one holds, in either mode and kind, and how one is made or supplied.
LABEL_FILES_PAGE: str = "user-guide/tables/outcome-tables.md#label-files"

_ID, _SESSION = f"`{schema.PARTICIPANT_ID_COLUMN}`", f"`{schema.SESSION_COLUMN}`"
_START, _END = (f"`{c}`" for c in schema.LABEL_SPAN_COLUMNS)

_FORMATS = (", ".join(list(labels_io.SUPPLIED_FORMATS.values())[:-1]) + " or "
            + list(labels_io.SUPPLIED_FORMATS.values())[-1])

#: What a label file brought by the user holds, and how it reaches the dataset, in a reader's words. The columns are
#: the contract's (``labeling.LABEL_FILE_SESSION_COLUMNS``, ``LABEL_FILE_OCCASION_COLUMNS``, ``LABEL_FILE_COLUMNS``,
#: ``LABEL_FILE_VALUE_SESSION_COLUMNS``), named from its constants, and its formats ``labels.SUPPLIED_FORMATS``;
#: ``riseup.run.labels --from-file`` reads the file (``labels.read_label_table``: in a csv or tsv only ``n/a`` and an
#: empty cell are missing), tells its mode and kind from its columns, checks it as a made one is checked and adds it
#: to the dataset (*Use your own file*). A category is a value of ``label_state``.
OWN_LABEL_FILE_WORDS: str = (
    "A **label file** holds one label for every person or recording session: a category (a code or a word) or a "
    f"number. You can write one yourself, as a {_FORMATS} file kept anywhere on this computer, and add it with "
    "**Use your own file**: RISE UP checks it as it checks one made here, and adds it to the dataset under the name "
    "you give. It holds exactly one of three sets of columns:\n\n"
    f"- **a category per recording session**: {_ID}, {_SESSION} and `{schema.LABEL_STATE_COLUMN}` (a code or a "
    f"word), one row per session. {_SESSION} names the session as this dataset's tables do, not a study visit code;\n"
    f"- **a category per period of dates**: {_ID}, {_START}, {_END} and `{schema.LABEL_STATE_COLUMN}`, each period "
    "whole days with both ends included; one person's periods never overlap;\n"
    f"- **a number per recording session**: {_ID}, {_SESSION} and `{schema.LABEL_VALUE_COLUMN}` (a number), one row "
    "per session.\n\n"
    f"A file per recording session may also hold an `{schema.OCCASION_COLUMN}` column, gathering the sessions of one "
    "visit, which must then carry one label. RISE UP tells which set it is from the columns. A session "
    "or a day with no row has no label: it is never read as a control. In a csv or tsv only `n/a` and an empty cell "
    "mean missing. A file you put in the dataset's labels folder yourself is added the same way: give its path."
)

#: What the page says of a file in ``labels/`` that the catalogue does not list: ``labels.read_labelling`` refuses it
#: once a catalogue exists, and ``riseup.run.labels --from-file`` (*Use your own file*) adds it.
UNCATALOGUED_WORDS: str = (
    "Not used yet: RISE UP keeps a list of the label files it has checked in this dataset, and this one is not on "
    "it. Add it with **Use your own file** below, giving this file's path: RISE UP checks it and adds it to the list."
)

#: The docs section on a split a study supplies.
OWN_SPLIT_PAGE: str = "user-guide/tables/outcome-tables.md#a-split-the-study-supplies"


def _renamed(of_columns: bool) -> str:
    """The columns (or the values) a split file may use that RISE UP does not read, each with the name it reads in its
    place, as the page lists them: ``splits.OLD_SPLIT_NAMES``, the gate's map (a file holding one is refused, never
    renamed: ``split_files.refuse_old_names``)."""
    columns = (splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN, splits.TASK_FOLD_COLUMN)
    pairs = [f"`{name}` to `{new}`" for name, new in splits.OLD_SPLIT_NAMES.items() if (new in columns) == of_columns]
    return ", ".join(pairs[:-1]) + " and " + pairs[-1]


#: What a split file brought by the user holds, in a reader's words: ``riseup.run.split --from-file``'s file, checked
#: by ``split_files.check_split_frame`` (``participant_id``; ``pretrain_set`` among ``splits.PRETRAIN_SETS`` or empty;
#: the folds and task sets on the ``pretrain_held_out`` people only, the folds numbered from 0 with none empty, each
#: task set holding someone; no name the gate does not read, ``split_files.refuse_old_names``), and usable by a
#: question with frozen folds or task sets (``tasks.support.check_root``). A study designed here reads the
#: ``pretrain_held_out`` people alone (``tasks.support``, ``tasks.units``); ``pretrain_fit`` and ``pretrain_select``
#: are self-supervised pre-training's (``models.pretrain.TRAINED_SPLITS``), so the file's ``pretrain_fit`` is not the
#: training set, ``task_fit``. Each task set's identifier is said with its words here, the one place a reader writes
#: them. The popover keeps to the file's columns and values and says no "pre-training": Study design never introduces
#: that step (it lists no pre-training analysis), so its reader has not met the word. It says what the column is for
#: (who a study may use) before its values, and of the two other values only what they do to a study designed here: a
#: person given either is set aside for a step this page does not run, and left out.
OWN_SPLIT_FILE_WORDS: str = (
    "A csv, tsv or parquet file with one row per person, and these columns:\n\n"
    f"- {_ID};\n"
    f"- `{splits.PRETRAIN_SET_COLUMN}` (optional): who a study may use. Write `{splits.PRETRAIN_HELD_OUT}` for every "
    "person a study designed here may use; for most studies, that is everyone, and a file without this column says "
    "just that. The other two values, "
    f"`{splits.PRETRAIN_FIT}` and `{splits.PRETRAIN_SELECT}`, set a person aside for a separate step, run before any "
    "study and not from this page: a person given either is left out of every study designed here, and is **not** "
    "in the training set below. Leave the cell empty (`n/a`) for a person in none of the three, who is left out "
    "too;\n"
    f"- `{splits.TASK_FOLD_COLUMN}` (optional): each `{splits.PRETRAIN_HELD_OUT}` person's fold, numbered 0, 1, 2 and "
    "so on, for nested cross-validation;\n"
    f"- `{splits.TASK_SET_COLUMN}` (optional): each `{splits.PRETRAIN_HELD_OUT}` person's set, `{splits.TASK_FIT}` "
    f"(the training set), `{splits.TASK_SELECT}` (the model-selection set) or `{splits.TASK_EVALUATE}` (the "
    "evaluation set), with someone in each, for hold-out.\n\n"
    f"A question needs `{splits.TASK_FOLD_COLUMN}`, `{splits.TASK_SET_COLUMN}` or both. Any other column is kept. Once "
    "saved, it is checked as a drawn split is, every time it is read.\n\n"
    "A file that uses other common names for these columns or values is refused, and nothing is renamed for you: "
    f"rename the columns {_renamed(True)}, and the values {_renamed(False)}."
)

#: How a kept model's decision threshold was set (its ``kept.json`` decision rule's ``policy``), in words; ``{group}``
#: is the group a high score points to (:data:`HIGH_SCORE_GROUP` where the task names none), ``{units}`` what the
#: share counts at the task's level (people, recording sessions or visits: ``analysis.thresholds``).
THRESHOLD_POLICY_WORDS: dict[str, str] = {
    "fixed": "fixed in the experiment",
    "train_prevalence": "the share of {group} among the {units} it was fitted on",
    "tuned": "chosen on the model-selection set",
}

#: The group a high score points to, said where the task names no positive group.
HIGH_SCORE_GROUP: str = "the group a high score points to"


def threshold_words(threshold: t.Any, *, positive: str | None = None, units: str) -> str:
    """A kept model's decision threshold in words: the value, and how it was set where the rule says, naming the
    group a high score points to as the task does (``positive``, its positive group, in italics; otherwise
    :data:`HIGH_SCORE_GROUP`) and what a training share counts (``units``, the task's level in the plural:
    ``results.level_plural``). **Pure.**"""
    if isinstance(threshold, t.Mapping):
        value, policy = threshold.get("value"), threshold.get("policy")
        number = "" if value is None else f"{float(value):.3g}"
        group = f"*{positive}*" if positive else HIGH_SCORE_GROUP
        how = THRESHOLD_POLICY_WORDS.get(policy, policy).format(group=group, units=units) if policy else ""
        return f"{number} ({how})" if number and how else (number or how)
    return f"{float(threshold):.3g}" if isinstance(threshold, (int, float)) else str(threshold)


def question_words(labelling: t.Any, n_experiments: int, *, split: t.Any = None,
                   protocols: t.Sequence[str] = ()) -> str:
    """A task node as the Results tab lists it: its label file (or that it has none), its split (or that it has
    none), and its experiments with their designs (``split_use.design_of``: *Nested cross-validation*, *Describe*).
    **Pure.**

    The label file and the split are what make one question another (two experiments on the same label file and
    split ask the same question), so both are always said; the designs tell a reader which experiments are inside.
    """
    name = labelling if isinstance(labelling, str) and labelling else "no label file (clusters read on their own)"
    people = f"split {split}" if isinstance(split, str) and split else "no split"
    count = f"{n_experiments} experiment" + ("" if n_experiments == 1 else "s")
    designs = [split_use.DESIGN_WORDS[d] if (d := split_use.design_of(p)) else str(p) for p in protocols]
    return f"{name} · {people} · {count}" + (f" ({', '.join(designs)})" if designs else "")


def question_labels(nodes: pd.DataFrame) -> dict[str, str]:
    """Every task node (``analysis.leaderboard.recorded_task_nodes``' rows) by its name in the Results tab's
    picker, :func:`question_words`, each name told apart from every other: two nodes that would read the same (the
    same label file and split, asked with other settings) are numbered, *question 1*, *question 2*, in the nodes'
    order. The picker keys on the node, never on its name. **Pure.**"""
    def column(row, name, default=None):
        return getattr(row, name, default)

    labels = {row.task_node: question_words(row.labelling, row.n_experiments, split=column(row, "split"),
                                            protocols=column(row, "protocols", ()) or ())
              for row in nodes.itertuples()}
    seen: dict[str, list[str]] = {}
    for node, label in labels.items():
        seen.setdefault(label, []).append(node)
    for label, same in seen.items():
        if len(same) > 1:
            for i, node in enumerate(same, start=1):
                labels[node] = f"{label} · question {i}"
    return labels


def command_text(runner: str, argv: t.Sequence[str]) -> str:
    """The command as a user types it on this machine (``processes.runner_command``)."""
    return processes.runner_command(runner, argv)


# --- label files -------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LabelState:
    """One state of a label file: rows and people holding it, exact, and its description."""

    state: str
    n_rows: int
    n_participants: int
    description: str | None


@dataclasses.dataclass(frozen=True)
class LabelFile:
    """One label file on the root, as a task would read it.

    Attributes
    ----------
    name : str
    mode : str or None
        ``"session"`` or ``"span"``; ``None`` when the file cannot be read.
    kind : str or None
        ``"state"`` or ``"value"``.
    states : tuple of LabelState
        Every state, sorted; empty for a value file.
    n_rows, n_participants : int
    values : str or None
        A value file's range (``labeling.value_range``).
    made : str
        How it was made, in words (:func:`made_words`).
    description : str or None
        The catalogue entry's own description.
    problem : str or None
        Why it cannot be read as a task reads it: the reader's message, or :data:`UNCATALOGUED_WORDS` for a file the
        catalogue does not list.
    uncatalogued : bool
        Whether it is a file in ``labels/`` that an existing catalogue does not list, which the reader refuses until
        it is added (``riseup.run.labels --from-file``).
    category_order : tuple of str
        A state file's categories in the file's own order, the order its rows first hold them
        (``outcomes.labels.Labelling.category_order``): what a reference category is offered in, the first being
        the one a case-control comparison takes when none is named. Empty for a value file or one not read.

    How many people hold more than one label in a study is counted on its
    task's units, by the library's one definition
    (``tasks.units.people_in_several_states``), once the study is composed:
    never here. Study design ④
    says what the file's own rows hold per person, as a fact about the file
    (``study_design.label_facts``), beside that count, never in its place.
    """

    name: str
    mode: str | None
    kind: str | None
    states: tuple[LabelState, ...]
    n_rows: int
    n_participants: int
    values: str | None
    made: str
    description: str | None
    problem: str | None
    uncatalogued: bool = False
    category_order: tuple[str, ...] = ()


def supplied_words(file_name: str) -> str:
    """How a label file the user supplied was made, by the file's name: ``from the supplied file 'mine.csv'``. **Pure.**"""
    return f"from the supplied file {file_name!r}"


def made_words(entry: t.Mapping[str, t.Any] | None) -> str:
    """How a label file was made, from its catalogue entry's ``built_from``, in words. **Pure.**

    A file the user supplied (``riseup.run.labels --from-file``) has no ``built_from``, and its ``built_by`` names
    the file it was supplied as (``labels.SUPPLIED_FROM``).
    """
    built = (entry or {}).get("built_from")
    by = (entry or {}).get("built_by")
    if isinstance(by, t.Mapping) and by.get(labels_io.SUPPLIED_FROM):
        return supplied_words(str(by[labels_io.SUPPLIED_FROM]))
    if not isinstance(built, t.Mapping) or "column" not in built:
        return "supplied with the dataset" if entry else "supplied with the dataset (not in the catalogue)"
    if built.get("bands"):
        bands = [labels_io.Band(b["state"], b["low"], b["high"]) for b in built["bands"]]
        text = f"from the column {built['column']!r}, cut into ranges: " + "; ".join(
            f"{b.name} = {b.describe(built['column'])}" for b in bands)
    elif built.get("kind") == "value":
        text = f"from the numbers in the column {built['column']!r}"
    else:
        text = f"from the values of the column {built['column']!r}"
    qualifiers = built.get("qualifiers") or []
    if qualifiers:
        text += ", qualified by " + ", ".join(repr(q) for q in qualifiers)
    return text


def label_files(root: paths.StorePath, *, filesystem=None) -> tuple[LabelFile, ...]:
    """Every label file under ``labels/``, read as a task reads it (priced), with exact counts per state.

    A file that cannot be read is listed with the reader's message as its
    ``problem``; one unreadable file does not hide the others. A file an existing
    catalogue does not list is not read (the reader would refuse it): it is listed
    ``uncatalogued``, with :data:`UNCATALOGUED_WORDS`, which say how to add it.
    """
    try:
        listing = labels_io.list_labellings(root, filesystem=filesystem)
        read_catalogue = labels_io.read_catalogue(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as error:
        return (LabelFile(name=f"{labels_io.LABELS_DIRNAME}/{labels_io.CATALOGUE_FILENAME}", mode=None, kind=None,
                          states=(), n_rows=0, n_participants=0, values=None, made="", description=None,
                          problem=str(error)),)
    out = []
    for name in listing["name"]:
        entry, bad_entry = None, None
        try:
            entry = labels_io.catalogue_entry(read_catalogue, name)
        except ValueError as error:  # this file's entry only: the others are read
            bad_entry = str(error)
        if bad_entry is None and entry is None and read_catalogue is not None:
            out.append(LabelFile(name=name, mode=None, kind=None, states=(), n_rows=0, n_participants=0, values=None,
                                 made=made_words(None), description=None, problem=UNCATALOGUED_WORDS,
                                 uncatalogued=True))
            continue
        try:
            if bad_entry is not None:
                raise ValueError(bad_entry)
            read = labels_io.read_labelling(root, name, filesystem=filesystem)
        except (FileNotFoundError, ValueError, schema.SchemaError) as error:
            out.append(LabelFile(name=name, mode=None, kind=None, states=(), n_rows=0, n_participants=0,
                                 values=None, made=made_words(entry), description=(entry or {}).get("description"),
                                 problem=str(error)))
            continue
        rows = read.rows
        pid = schema.PARTICIPANT_ID_COLUMN
        described = (read.entry or {}).get("state_descriptions")
        described = described if isinstance(described, t.Mapping) else {}
        states: tuple[LabelState, ...] = ()
        values = None
        if read.kind == "value":
            values = labeling.value_range(rows[schema.LABEL_VALUE_COLUMN])
        else:
            grouped = rows.groupby(schema.LABEL_STATE_COLUMN, observed=True).agg(
                n_rows=(pid, "size"), n_participants=(pid, "nunique"))
            states = tuple(LabelState(state=str(s), n_rows=int(r["n_rows"]), n_participants=int(r["n_participants"]),
                                      description=described.get(str(s)))
                           for s, r in grouped.sort_index().iterrows())
        out.append(LabelFile(name=name, mode=read.mode, kind=read.kind, states=states, n_rows=int(len(rows)),
                             n_participants=int(rows[pid].nunique()), values=values,
                             made=made_words(read.entry), description=(read.entry or {}).get("description"),
                             problem=None, category_order=read.category_order))
    return tuple(out)


def several_states_table(several: t.Mapping[str, t.Any]) -> pd.DataFrame:
    """The people kept in more than one state, as a reader sees them: one row each. **Pure.**

    ``several`` is an experiment record's (or a dry run's) ``several_states``
    (``models.experiment.several_states_record``): each person, how many of
    their recordings are scored, and their classes or values.
    """
    value = several.get("target_kind") == "value"
    held = "their numbers" if value else "their groups"
    return pd.DataFrame([{"person": p["participant_id"], "recordings scored": int(p["n_keys"]),
                          held: ", ".join(f"{float(v):g}" if value else str(v) for v in p["held"])}
                         for p in several.get("people") or []],
                        columns=["person", "recordings scored", held])


@dataclasses.dataclass(frozen=True)
class LabelColumns:
    """The participants columns a label file can be made from, and the modes the dataset allows.

    Attributes
    ----------
    states : tuple of str
        Columns whose values can be states: codes or words (categorical, text).
    numbers : tuple of str
        Numeric columns: cut into bands, or written as values.
    modes : dict
        ``{mode: None}`` when the mode can be used, ``{mode: reason}`` when not.
    levels : dict
        Each column's ``Levels``, where ``participants.json`` gives them.
    problem : str or None
        Why the participants file cannot be read (then nothing else is filled in).
    kinds : dict
        Every column a label file can be made from, in the participants file's order: ``"categories"`` for a
        column of codes or words (one of :attr:`states`), ``"numbers"`` for a numeric one (one of :attr:`numbers`).
    descriptions : dict
        Each column's ``Description``, where ``participants.json`` gives one: the maker pre-fills a label file's
        description with it.
    read_as : dict
        Each column of :attr:`kinds` and the kind the participants file declares it
        (``tables/participants.column_kind``: categorical, text or numeric), which the column picker names
        (:func:`label_column_option`).
    """

    states: tuple[str, ...]
    numbers: tuple[str, ...]
    modes: dict[str, str | None]
    levels: dict[str, dict[str, str]]
    problem: str | None
    kinds: dict[str, str] = dataclasses.field(default_factory=dict)
    descriptions: dict[str, str] = dataclasses.field(default_factory=dict)
    read_as: dict[str, str] = dataclasses.field(default_factory=dict)


#: Participants columns that say who and when, never a category, a number or a qualifier.
_NOT_A_LABEL_COLUMN: frozenset[str] = frozenset({
    schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "timestamp", *schema.LABEL_SPAN_COLUMNS})


def participant_column_kinds(root: paths.StorePath, *, filesystem=None) -> dict[str, str]:
    """Each participants column a model may read beside its windows, with its kind, in the file's order.

    The kind is the participants file's own (``tables/participants.column_kind``, on ``participants.json`` and the
    file's type), as a demographics source's check reads it (``models.data.tabular``). The columns saying who and when
    (``participant_id``, ``session_id``, ``timestamp``, ``label_start``, ``label_end``) are never one. Empty where the
    file or its dictionary cannot be read.
    """
    try:
        people = participants_table.read_participants(root, filesystem=filesystem)
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem) or {}
    except (FileNotFoundError, ValueError):
        return {}
    out = {}
    for column in people.columns:
        if column in _NOT_A_LABEL_COLUMN:
            continue
        entry = dictionary.get(column) if isinstance(dictionary.get(column), dict) else None
        out[str(column)] = participants_table.column_kind(people, column, entry)
    return out


def night_columns_without_values(root: paths.StorePath, *, filesystem=None) -> tuple[str, ...]:
    """The measures of a night of sleep a model may summarise that hold no value on this root, in the library's order.

    Every table of nights carries every column its schema declares, so a measure the recordings cannot give (pulse
    rate variability where no pulse was recorded) is a column empty in every row. Measured on the root's own table
    (``canonical.columns_without_values`` on ``intervals``, over ``windowing.nights.NIGHT_COLUMNS``), never read off
    the device's or the dataset's name: parquet footers only, so a large or remote table costs a footer per file; on a
    local root a text table, or a file whose footer does not say, has those columns read. Where nothing can be told
    (a remote table without statistics, a table absent or unreadable) no measure is returned, so none is withheld on
    a guess.
    """
    from riseup.preprocessing.windowing import nights

    try:
        return tuple(canonical.columns_without_values(root, "intervals", list(nights.NIGHT_COLUMNS),
                                                      read_unrecorded=True, filesystem=filesystem))
    except (OSError, ValueError):  # a table that cannot be read says nothing (pyarrow's errors are these two)
        return ()


def label_columns(root: paths.StorePath, *, filesystem=None) -> LabelColumns:
    """Which participants columns a label file can be made from, and in which modes.

    Columns are read by their kind (``tables/participants.column_kind``):
    categorical and text columns give categories; numeric ones are kept as
    numbers or cut into ranges (:func:`label_kinds`). A
    mode is offered only where the dataset supports it: ``session`` needs a
    ``session_id`` column or the store's sessions table, ``span`` the
    ``label_start``/``label_end`` columns. The runner checks the rest.
    """
    try:
        people = participants_table.read_participants(root, filesystem=filesystem)
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem) or {}
    except (FileNotFoundError, ValueError) as error:
        return LabelColumns(states=(), numbers=(), modes={}, levels={}, problem=str(error))
    state_columns, number_columns, levels, kinds, descriptions, read_as = [], [], {}, {}, {}, {}
    for column in people.columns:
        if column in _NOT_A_LABEL_COLUMN:
            continue
        entry = dictionary.get(column) if isinstance(dictionary.get(column), dict) else None
        kind = participants_table.column_kind(people, column, entry)
        if kind in (participants_table.CATEGORICAL, participants_table.TEXT):
            state_columns.append(column)
            kinds[column] = "categories"
        elif kind == participants_table.NUMERIC:
            number_columns.append(column)
            kinds[column] = "numbers"
        if column in kinds:
            read_as[column] = kind
        if entry and isinstance(entry.get("Levels"), dict):
            levels[column] = {str(k): str(v) for k, v in entry["Levels"].items()}
        if entry and isinstance(entry.get("Description"), str) and entry["Description"].strip():
            descriptions[column] = entry["Description"].strip()
    has_sessions_table = sessions_table.sessions_state(root, filesystem=filesystem) == canonical.STATE_COMPLETE
    modes: dict[str, str | None] = {
        "session": None if (schema.SESSION_COLUMN in people.columns or has_sessions_table) else
        "the participants file has no session_id column, and the dataset has no table saying which visit each "
        "recording session belongs to",
        "span": None if all(c in people.columns for c in schema.LABEL_SPAN_COLUMNS) else
        "the participants file has no label_start and label_end columns giving each period's dates",
    }
    return LabelColumns(states=tuple(state_columns), numbers=tuple(number_columns), modes=modes, levels=levels,
                        problem=None, kinds=kinds, descriptions=descriptions, read_as=read_as)


#: Each kind of participants column (``tables/participants.column_kind``) in words: as the label maker's column picker
#: names it beside the column (:func:`label_column_option`), and as Models says which kinds a demographics role reads
#: (``models_view.demographic_help``). A truth value or a date gives no label (``outcomes.labels`` reads a category
#: from a code or a word only, a number from a number only), so the label maker never offers one, and never says
#: their words; a demographics role may read one (sex a truth value, a year of birth a date).
COLUMN_KIND_WORDS: dict[str, str] = {
    participants_table.NUMERIC: "numbers",
    participants_table.CATEGORICAL: "categories",
    participants_table.TEXT: "text",
    participants_table.BOOLEAN: "true/false",
    participants_table.DATETIME: "dates",
}


def label_column_option(columns: LabelColumns, column: str) -> str:
    """A participants column as the label maker's picker lists it: its name, then its kind in the participants file
    (:data:`COLUMN_KIND_WORDS`): ``age (numbers)``, ``sex (categories)``, ``timezone (text)``. **Pure.** The value
    chosen stays the bare column name."""
    kind = COLUMN_KIND_WORDS.get(columns.read_as.get(column, ""))
    return f"{column} ({kind})" if kind else column


#: The kind of column whose label each analysis reads, listed first by the label maker (:func:`label_column_order`):
#: a regression's label is a number; a classification's and a clustering's a category (as :func:`label_kinds`
#: preselects the numbers for a regression and ranges for the others).
_COLUMNS_FIRST: dict[str, str] = {"regression": "numbers", "classification": "categories",
                                  "clustering": "categories"}


def label_column_order(columns: LabelColumns, *, analysis: str | None) -> list[str]:
    """The columns the label maker offers (:attr:`LabelColumns.kinds`), in the participants file's order, those of
    the kind the analysis reads first: for a regression, whose label is a number, the numeric columns; for a
    classification or a clustering, whose label is a category, the columns of codes or words. With no analysis
    chosen, the file's order alone. **Pure.**"""
    offered = list(columns.kinds)
    first = _COLUMNS_FIRST.get(str(analysis))
    if first is None:
        return offered
    return [c for c in offered if columns.kinds[c] == first] + [c for c in offered if columns.kinds[c] != first]


#: Any run of characters a name may not hold (``schema.ID_PATTERN``'s alphabet: letters, digits, '.', '_', '-').
_NOT_IN_A_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def name_from(text: str) -> str:
    """A name in the identifier alphabet made from any text: each run of other characters one ``_``. **Pure.**

    ``"HDRS 17 total"`` gives ``"HDRS_17_total"``. It names a label file pre-filled from its column (``labels/<name>``)
    and a group named by its category's code (a task spec's class names keep to ``schema.ID_PATTERN``); an empty
    result means the text holds no character a name may take.
    """
    return _NOT_IN_A_NAME.sub("_", str(text)).strip("_")


def prefilled(current: str | None, last: str | None, new: str) -> str:
    """The value a pre-filled field takes when its source changes. **Pure.**

    ``new`` while the reader has not typed their own (the field is empty, or still holds ``last``, what was pre-filled
    before); otherwise what they typed, which a new source never overwrites.
    """
    return new if not current or current == last else current


def new_label_file_needs(missing: t.Sequence[str]) -> str:
    """What a new label file's form still needs, as it says it: ``The new label file still needs: a column.``
    **Pure.** "Still to choose" is the study's own line, at the end of Study design, alone."""
    return "The new label file still needs: " + ", ".join(missing) + "."


def label_kinds(columns: LabelColumns, column: str, *, analysis: str | None) -> tuple[tuple[str, ...], str | None]:
    """The kinds of label ``column`` allows (keys of :data:`LABEL_KIND_WORDS`), and the one preselected. **Pure.**

    A column of codes or words gives categories, with nothing to choose: ``((), None)``. A numeric column is cut into
    ranges, each a category, or its numbers are kept, which is offered only where a label can describe a recording
    session (a value is placed on one: ``riseup.run.labels --kind value``). The kind matching the analysis chosen in
    ① is preselected: the numbers for a regression, ranges for a classification or a clustering.
    """
    if columns.kinds.get(column, "numbers" if column in columns.numbers else "categories") != "numbers":
        return (), None
    offered = (("values",) if columns.modes.get("session", "") is None else ()) + ("ranges",)
    preselected = "values" if analysis == "regression" and "values" in offered else "ranges"
    return offered, preselected


#: Why a number kept as it is describes a recording session only.
_VALUES_ON_SESSIONS: str = ("A number kept as it is describes one recording session: a regression's models learn to "
                            "give a number per recording session from the wearable data, never one per period of "
                            "dates.")


def label_modes(columns: LabelColumns, kind: str) -> tuple[tuple[str, ...], str | None]:
    """What each label may describe (label file modes, in order), and why any mode is not offered. **Pure.**

    ``kind`` is ``"categories"`` (a column of codes or words) or a key of :data:`LABEL_KIND_WORDS`. A mode is offered
    where the dataset allows it (``columns.modes``); a number kept as it is describes a recording session only. The
    reason is ``None`` when every mode is offered, and goes into the page's tooltip.
    """
    usable = tuple(m for m in ("session", "span") if columns.modes.get(m, "") is None)
    if kind == "values":
        return tuple(m for m in usable if m == "session"), _VALUES_ON_SESSIONS
    missing = [m for m in ("session", "span") if m not in usable]
    if not missing:
        return usable, None
    why = " ".join(f"{DESCRIBES_WORDS[m].capitalize()} is not offered: {columns.modes.get(m) or 'not known here'}."
                   for m in missing)
    return usable, why


def labels_file_argv(
    root: paths.StorePath,
    *,
    labelling: str,
    path: str,
    description: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.labels``'s arguments for a label file the user wrote (``--from-file``). **Pure.**

    Its mode and kind are read from the file's columns by the runner, so neither is passed; ``path`` may be the
    dataset's own ``labels/<labelling>.parquet``, which the runner then seals in place.
    """
    argv = ["--data-root", str(root), "--labelling", labelling, "--from-file", str(path)]
    if description:
        argv += ["--description", description]
    if overwrite:
        argv.append("--overwrite")
    if dry_run:
        argv.append("--dry-run")
    return argv


def labels_argv(
    root: paths.StorePath,
    *,
    labelling: str,
    column: str,
    mode: str,
    qualifiers: t.Sequence[str] = (),
    bands: str | None = None,
    kind: str | None = None,
    description: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.labels``'s arguments for the choices made. **Pure.**

    ``bands`` is ``--bands`` text, already checked by ``labels.parse_bands``
    (the page shows the bands it read); ``kind`` is passed only when given.
    """
    argv = ["--data-root", str(root), "--labelling", labelling, "--column", column]
    for qualifier in qualifiers:
        argv += ["--qualifier", qualifier]
    if bands:
        argv += ["--bands", bands]
    argv += ["--mode", mode]
    if kind:
        argv += ["--kind", kind]
    if description:
        argv += ["--description", description]
    if overwrite:
        argv.append("--overwrite")
    if dry_run:
        argv.append("--dry-run")
    return argv


# --- splits -----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SplitSummary:
    """One frozen split on the root.

    Attributes
    ----------
    name : str
    n_participants : int
        Everyone the split names, in a set or none.
    sets : dict
        People per part of pre-training (``splits.PRETRAIN_SETS``; ``(none)`` for those in none).
    parts : dict
        People held out from pre-training per fold (``task_fold``), by fold number; empty without folds.
    subsets : dict
        People held out from pre-training per task set (``task_set``); empty without task sets.
    how : str
        How it was made, in words, from its freeze record's provenance.
    frozen : bool
        Whether its freeze record holds its task sets, where it has them.
    problem : str or None
        Why it cannot be read as a run reads it.
    columns : dict
        The split's own further columns with at most :data:`SPLIT_COLUMN_VALUES`
        values among its people held out from pre-training (a ``site`` column, say), each with those
        values: what a task's ``representative`` may name.
    recorded : bool
        Whether a freeze record is in force for it
        (``split_files.record_file_in_force``), even where it cannot be read:
        a root holding one refuses a task with no split.
    assignment_hash : str
        The content hash of who is in which set (``FrozenSplit.assignment_hash``,
        ``splits.assignment_hash``): two splits with the same one hold the same
        people in the same sets. Empty where it cannot be read.
    """

    name: str
    n_participants: int
    sets: dict[str, int]
    parts: dict[int, int]
    subsets: dict[str, int]
    how: str
    frozen: bool
    problem: str | None
    columns: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    recorded: bool = False
    assignment_hash: str = ""


#: The most values a split's own column may hold to be offered as a representative sample's column.
SPLIT_COLUMN_VALUES: int = 12

#: A split file's contract columns (``preprocessing.outcomes.split_files``), never a representative column.
_SPLIT_CONTRACT: frozenset[str] = frozenset({"participant_id", splits.PRETRAIN_SET_COLUMN, splits.TASK_FOLD_COLUMN,
                                                 splits.TASK_SET_COLUMN})


def _how(record: t.Mapping[str, t.Any] | None) -> str:
    """How a split was made, in words, from its freeze record's ``provenance``. **Pure.**

    ``strategy`` says who drew it: ``splits.DEFAULT_STRATEGY`` is what every
    draw of ``riseup.run.split`` records, so only that one is RISE UP's;
    ``supplied`` is a file the study gave; anything else was written by a
    study's own code (``freeze_split`` keeps the provenance it is given), and
    is said to be the study's.
    """
    provenance = (record or {}).get("provenance") or {}
    strategy = provenance.get("strategy")
    if strategy == "supplied":
        return f"supplied by the study ({provenance.get('source', 'a file')})"
    if not provenance:
        return "saved before RISE UP recorded how"
    parts = []
    if provenance.get("n_folds"):
        parts.append(f"{provenance['n_folds']} folds")
    if provenance.get("fractions"):
        parts.append("the three sets drawn by shares")
    elif provenance.get("subsets"):
        parts.append("the three sets made from whole folds")
    on = [b.get("labelling") or b.get("column") for b in provenance.get("balanced_on") or []]
    if on:
        parts.append("balanced on " + ", ".join(str(o) for o in on))
    if strategy == splits.DEFAULT_STRATEGY:
        parts.append(f"seed {provenance.get('seed', '?')}")
        return "drawn by RISE UP: " + ", ".join(parts)
    if provenance.get("seed") is not None:
        parts.append(f"seed {provenance['seed']}")
    return ": ".join(["drawn by the study" + ("" if strategy is None else f" (\"{strategy}\")"),
                      *([", ".join(parts)] if parts else [])])


def split_summaries(root: paths.StorePath, *, filesystem=None) -> tuple[SplitSummary, ...]:
    """Every split under ``splits/``, read as a run reads it, with exact counts per part of pre-training, fold and
    task set."""
    out = []
    for name in split_files.list_splits(root, filesystem=filesystem):
        try:
            frozen = split_files.read_frozen_split(root, name, filesystem=filesystem)
        except (FileNotFoundError, KeyError, ValueError) as error:
            try:
                recorded = split_files.record_file_in_force(root, name, filesystem=filesystem) is not None
            except (OSError, ValueError):
                recorded = False
            out.append(SplitSummary(name=name, n_participants=0, sets={}, parts={}, subsets={}, how="",
                                    frozen=False, problem=str(error), recorded=recorded))
            continue
        frame = frozen.frame
        held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
        own = {}
        for column in frame.columns:
            if column in _SPLIT_CONTRACT or not (pd.api.types.is_string_dtype(frame[column])
                                                 or pd.api.types.is_object_dtype(frame[column])):
                continue
            values = held_out[column].dropna().astype(str).unique()
            if 0 < len(values) <= SPLIT_COLUMN_VALUES:
                own[column] = tuple(sorted(values))
        per_part = frame[splits.PRETRAIN_SET_COLUMN].astype("string").fillna("(none)").value_counts()
        sets = {str(k): int(v) for k, v in per_part.items()}
        folds = held_out[splits.TASK_FOLD_COLUMN] if splits.TASK_FOLD_COLUMN in held_out.columns else None
        parts = ({int(k): int(v) for k, v in folds.dropna().value_counts().sort_index().items()}
                 if folds is not None else {})
        subsets = ({str(k): int((held_out[splits.TASK_SET_COLUMN] == k).sum()) for k in splits.TASK_SETS}
                   if splits.TASK_SET_COLUMN in held_out.columns else {})
        frozen_ok = not subsets or frozen.subsets_frozen
        out.append(SplitSummary(name=name, n_participants=int(len(frame)), sets=sets, parts=parts, subsets=subsets,
                                how=_how(frozen.record), frozen=frozen_ok, problem=None, columns=own, recorded=True,
                                assignment_hash=frozen.assignment_hash))
    return tuple(out)


def stratify_columns(root: paths.StorePath, *, filesystem=None) -> dict[str, str]:
    """Participants columns a split may be balanced on: ``{column: "categorical" | "numeric"}``.

    A categorical column is used as it is; a numeric one needs bins
    (``C:q3``, or cut points). A text column without ``Levels`` is left out:
    the split refuses it (its categories must be listed). Whether a column is
    per person (the same value on every row of a person) is the runner's check.
    """
    try:
        people = participants_table.read_participants(root, filesystem=filesystem)
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem) or {}
    except (FileNotFoundError, ValueError):
        return {}
    out = {}
    for column in people.columns:
        if column in _NOT_A_LABEL_COLUMN:
            continue
        entry = dictionary.get(column) if isinstance(dictionary.get(column), dict) else None
        kind = participants_table.column_kind(people, column, entry)
        if kind in (participants_table.CATEGORICAL, participants_table.NUMERIC, participants_table.BOOLEAN):
            out[column] = "numeric" if kind == participants_table.NUMERIC else "categorical"
    return out


def split_argv(
    root: paths.StorePath,
    *,
    name: str,
    n_folds: int | None,
    fractions: t.Mapping[str, float] | None = None,
    stratify_labelling: str | None = None,
    stratify_columns: t.Sequence[str] = (),
    missing: t.Mapping[str, str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.split``'s arguments for a draw. **Pure.**

    ``stratify_columns`` are written as the runner takes them (``C``, ``C:q3``,
    ``C:1960,1975``); every other setting keeps the runner's recorded default,
    which it prints and records.
    """
    argv = ["--data-root", str(root), "--name", name]
    if n_folds is not None:
        argv += ["--n-folds", str(int(n_folds))]
    if fractions:
        argv += ["--fractions", ",".join(f"{k}={v:g}" for k, v in fractions.items())]
    if stratify_labelling:
        argv += ["--stratify-labelling", stratify_labelling]
    for column in stratify_columns:
        argv += ["--stratify-column", column]
    for column, policy in (missing or {}).items():
        argv += ["--missing", f"{column}={policy}"]
    if overwrite:
        argv.append("--overwrite")
    if dry_run:
        argv.append("--dry-run")
    return argv


def split_file_argv(
    root: paths.StorePath,
    *,
    name: str,
    path: str,
    outside_split: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.split``'s arguments for freezing a split a study supplies (``--from-file``). **Pure.**

    ``outside_split`` puts the people of the dataset the file does not list in no set (``--outside-split``);
    without it the runner refuses a file that leaves anyone out.
    """
    argv = ["--data-root", str(root), "--name", name, "--from-file", str(path)]
    if outside_split:
        argv.append("--outside-split")
    if overwrite:
        argv.append("--overwrite")
    if dry_run:
        argv.append("--dry-run")
    return argv


# --- the Results tab: a clustering's readings, a kept model's explanations ------------------------------

#: How a reader is told what each label-free criterion of a clustering says: its name
#: on the page and which way is better. The numbers are the fitted models' own, read from the record.
CRITERIA_WORDS: dict[str, tuple[str, str]] = {
    "silhouette": ("silhouette", "from −1 to 1; higher means tighter, better separated clusters"),
    "davies_bouldin": ("Davies–Bouldin", "0 or more; lower means better separated clusters"),
    "calinski_harabasz": ("Calinski–Harabasz", "0 or more; higher means better separated clusters"),
    "log_likelihood": ("mean log-likelihood", "a mixture model's fit to the people it assigned; higher fits better"),
}

#: Whom an explanation of a hold-out's kept model reads (``riseup.run.explain --subset``), in words: a task set by its
#: short name (``splits.TASK_SET_SHORT_NAMES``) under the glossary's term for it (``split_use.SET_TERMS``), then whom
#: it holds. Anything but ``evaluate`` reads people the model was fitted or chosen on, and is marked in sample. A
#: nested cross-validation's kept model reads them otherwise: :data:`NESTED_EXPLAIN_SUBSETS`.
EXPLAIN_SUBSET_WORDS: dict[str, str] = {
    **{short: f"the {split_use.SET_TERMS[splits.TASK_SET_SHORT_NAMES[short]]}: {whom}" for short, whom in (
        ("evaluate", "the people it was judged on, never fitted (recommended)"),
        ("select", "the people the choice was made on (in sample)"),
        ("fit", "the people it was fitted on (in sample)"))},
    "all": "everyone in the split (in sample)",
}

#: The protocol whose kept model was fitted on everyone in the split (``models.explain.explanations``: ``nested_cv``'s final
#: round), so every way of explaining it reads, or may read, people it was fitted on.
_NESTED: str = "nested_cv"

#: Whom an explanation of a nested cross-validation's kept model reads, by subset: the option as the page lists it,
#: and what it means (``models.explain.explanations``, *On whom*). The kept model was fitted on everyone, so no option claims
#: people it never saw. ``evaluate`` explains each held-out part by its own round's model where every round kept
#: its trained model (``keep_weights``), and otherwise everyone by the kept model, in sample: the page cannot tell
#: which before the check, which says. ``select`` and ``fit`` name people such a model does not have, and the check
#: refuses them.
NESTED_EXPLAIN_SUBSETS: dict[str, tuple[str, str]] = {
    "evaluate": ("the held-out parts",
                 "The kept model was fitted on these people too, as on everyone. Where the experiment kept each "
                 "round's own trained model, each part is explained by the model its round trained without it; where "
                 "it did not, by the kept model, in sample. The check says which."),
    "select": (f"the {split_use.SET_TERMS[splits.TASK_SELECT]}",
               "None for this model: it was fitted on every part, so it has no model-selection set of its own, and "
               "the check refuses this."),
    "fit": (f"the {split_use.SET_TERMS[splits.TASK_FIT]}",
            "None for this model: it was fitted on every part, so it has no training set of its own, and the check "
            "refuses this."),
    "all": ("everyone in the split (in sample)", "The kept model was fitted on all of them."),
}


def kept_protocol(kept: t.Mapping[str, t.Any]) -> str | None:
    """The protocol a kept model was kept under (its ``kept.json``'s ``provenance.protocol``). **Pure.**"""
    return (kept.get("provenance") or {}).get("protocol")


def explain_subset_words(subset: str, *, protocol: str | None = None) -> str:
    """Whom an explanation reads, as the page offers and lists it, for a kept model of ``protocol``: a nested
    cross-validation's in :data:`NESTED_EXPLAIN_SUBSETS`' words, any other in :data:`EXPLAIN_SUBSET_WORDS`'.
    **Pure.**"""
    if protocol == _NESTED and subset in NESTED_EXPLAIN_SUBSETS:
        return NESTED_EXPLAIN_SUBSETS[subset][0]
    return EXPLAIN_SUBSET_WORDS.get(subset, subset)


def explained_whom_words(subset: str | None, *, protocol: str | None, in_sample: bool) -> str:
    """Whom a finished explanation read, as the list of explanations says it: the option asked
    (:func:`explain_subset_words`), and, for a nested cross-validation's held-out parts explained in sample (its
    rounds kept no model of their own), that the kept model explained them. **Pure.**"""
    if not subset:
        return ""
    words = explain_subset_words(subset, protocol=protocol)
    if protocol == _NESTED and subset == "evaluate" and in_sample:
        return f"{words}, by the kept model (in sample)"
    return words


def explain_subset_captions(subsets: t.Sequence[str], *, protocol: str | None = None) -> list[str] | None:
    """What each option of whom to explain means, under it, for a nested cross-validation's kept model; ``None`` for
    any other, whose options say it in full (:func:`explain_subset_words`). **Pure.**"""
    if protocol != _NESTED:
        return None
    return [NESTED_EXPLAIN_SUBSETS.get(s, ("", ""))[1] for s in subsets]


#: What an explanation in sample may show, said after why it is in sample (:func:`in_sample_words`).
_LEANS: str = "The model may lean on what it learned about these very people."

#: Where a hold-out's kept model has an honest reading: the people it never saw. A nested cross-validation's kept
#: model has none (it was fitted on everyone), so it is never said of one.
HONEST_READING: str = "The people it never saw, the evaluation set, give the honest reading."

#: Why an explanation is in sample, by the kept model's protocol and whom it explains (``models.explain.explanations``'s
#: reasons, in the page's words; under hold-out by the kept round's role too, ``refit`` or ``select``).
_IN_SAMPLE_WHY: dict[tuple[str, str, str | None], str] = {
    ("single_split", "select", "select"): "The kept model was chosen on these people, the model-selection set.",
    ("single_split", "select", "refit"): ("The kept model was chosen on these people, the model-selection set, then "
                                          "trained on them too, with the training set."),
    ("single_split", "fit", None): "The kept model was fitted on these people, the training set.",
    ("single_split", "all", "select"): ("The kept model was fitted on the training set and chosen on the "
                                        "model-selection set, both among these people."),
    ("single_split", "all", "refit"): ("The kept model was fitted on the training set and the model-selection set, "
                                       "both among these people."),
    (_NESTED, "all", None): "The kept model was fitted on everyone in the split, these people included.",
    (_NESTED, "evaluate", "cv"): ("The kept model was fitted on everyone in the split. Each round chose its setting "
                                  "by cross-validation, through several models, none of them the round's own, so the "
                                  "kept model explains every part itself."),
    (_NESTED, "evaluate", "holdout"): ("The kept model was fitted on everyone in the split, and not every round kept "
                                       "its own trained model, so the kept model explains every part itself: an "
                                       "experiment keeps only each model's last trained copy."),
}


def in_sample_words(subset: str | None, *, kept: t.Mapping[str, t.Any]) -> str:
    """Why an explanation of ``kept`` on ``subset`` is in sample, what that means, and, for a hold-out's kept model
    alone, where the honest reading is (:data:`HONEST_READING`): said once, after the mark the run carries
    (``models.explain.explanations.IN_SAMPLE``), never repeating it. **Pure.**

    ``kept`` is the kept model's ``kept.json``: its protocol, the kept round's role and the inner scheme decide the
    reason, as ``models.explain.explanations`` decides it. A case it does not name is said in general terms.
    """
    provenance = kept.get("provenance") or {}
    protocol, role, inner = provenance.get("protocol"), provenance.get("role"), provenance.get("inner")
    if protocol == _NESTED:
        why = _IN_SAMPLE_WHY.get((_NESTED, str(subset), None if subset == "all" else inner))
    else:
        why = _IN_SAMPLE_WHY.get((str(protocol), str(subset), None if subset == "fit" else role))
    why = why or "These people were used to fit or choose the kept model."
    honest = f" {HONEST_READING}" if protocol == "single_split" else ""
    return f"{why} {_LEANS}{honest}"


def in_sample_term(subset: str | None, *, protocol: str | None) -> str | None:
    """What *in sample* means, said under whom to explain wherever the choice may be in sample: every option but
    ``evaluate`` of a hold-out's kept model, and every option of a nested cross-validation's (fitted on everyone); the
    honest reading named only where there is one (:data:`HONEST_READING`). ``None`` where nothing chosen is in sample.
    **Pure.**"""
    if subset == "evaluate" and protocol != _NESTED:
        return None
    return GLOSSARY["in sample"] + (f" {HONEST_READING}" if protocol == "single_split" else "")

#: The explanation methods in words (``models.explain.tables.METHODS``).
EXPLAIN_METHOD_WORDS: dict[str, str] = {
    "permutation": "permutation importance: how much the score drops when an input is shuffled",
    "shap": "SHAP: how much each input pushes each window's prediction (tree models)",
    "linear": "linear terms: each input's coefficient, and its push on each window (linear models)",
    "integrated_gradients": "integrated gradients: which hours, days and channels push a network's prediction",
    "ale": "accumulated local effects: how the prediction moves with an input's value (table models)",
    "occlusion": "occlusion: how a network's prediction moves when a channel, an hour or a day is marked missing",
}


def explain_shown() -> bool:
    """Whether the dashboard shows the Explain tab, and with it everything that leads there: only where the
    environment variable :data:`EXPLAIN_TAB_VARIABLE` holds ``1``.

    The one answer, asked wherever the app would name the tab: the strip (``dashboard.navigation.shown_titles``),
    Home's list, the line and the button under a kept model on Results, and the Models tab, which keeps each round's
    trained model for the tab to read (``models_view.keeps_scoring_models``). The tab is still being reviewed, so it is
    off unless asked for; the command ``riseup.run.explain`` does not depend on it. Read from the environment at every
    call, never kept."""
    return os.environ.get(EXPLAIN_TAB_VARIABLE, "").strip() == "1"


def explain_argv(
    root: paths.StorePath,
    *,
    kept: str,
    subset: str | None = None,
    methods: t.Sequence[str] = (),
    control: bool = False,
    max_people: int | None = None,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.explain``'s arguments for the choices made. **Pure.**

    ``kept`` is ``<analysis_id>/<rung>``; ``subset``, ``methods`` and
    ``max_people`` are passed only when given (the runner's defaults are the
    kept round's evaluation people, every method that applies to the model and
    its own sample size); ``control`` explains the rung's permutation control.
    """
    argv = ["--data-root", str(root), "--kept", kept]
    if subset:
        argv += ["--subset", subset]
    if methods:
        argv += ["--methods", ",".join(methods)]
    if control:
        argv.append("--control")
    if max_people is not None:
        argv += ["--max-people", str(int(max_people))]
    if dry_run:
        argv.append("--dry-run")
    return argv


def compare_argv(
    root: paths.StorePath,
    *,
    analysis_id: str,
    labelling: str,
    sampling: t.Sequence[str],
    reference: str | None = None,
    dry_run: bool = False,
) -> list[str]:
    """``riseup.run.compare_clusters``' arguments for the choices made.
    **Pure.**

    ``sampling`` is the answer to how the file's people were chosen as the runner's own arguments, made by its one
    definition (``experiments.cluster_comparisons.sampling_arguments``, which the dashboard calls): passed through
    unread, since ``viz`` neither parses nor composes them. ``reference`` (``--reference-category``) is passed only
    where the page asked for it: a case-control answer with three or more categories.
    """
    argv = ["--data-root", str(root), "--experiment-id", analysis_id, "--labelling", labelling, *sampling]
    if reference:
        argv += ["--reference-category", reference]
    if dry_run:
        argv.append("--dry-run")
    return argv
