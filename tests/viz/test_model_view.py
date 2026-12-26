"""``riseup.viz.views.model``: what Study design lists about label files and splits, and the commands."""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import pytest

from riseup.preprocessing.io import processes
from riseup.run import labels as labels_runner
from riseup.run import split as split_runner
from riseup.viz.views import model as mv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402


def _root(tmp_path, **kw):
    root = fx.write_root(tmp_path / "nk", n_participants=12, **kw)
    people = pd.read_parquet(root / "participants.parquet")[["participant_id"]]
    people["session_id"] = pd.array(["ses-01"] * len(people), dtype="string")
    people["punkte"] = [float(i * 3) for i in range(len(people))]
    people["zustand"] = pd.array(["a", "b"] * (len(people) // 2), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"zustand": {"Levels": {"a": "Erste", "b": "Zweite"}}}), encoding="utf-8", newline="\n")
    return root


def test_a_decision_threshold_reads_as_its_value_and_how_it_was_set():
    assert mv.threshold_words({"policy": "train_prevalence", "value": 0.0625}, units="people") == (
        "0.0625 (the share of the group a high score points to among the people it was fitted on)")
    # The group by the task's own name, as the cut-off's sentence above the tables says it (results_view.cutoff_words).
    assert mv.threshold_words({"policy": "train_prevalence", "value": 0.0625}, positive="case", units="people") == (
        "0.0625 (the share of *case* among the people it was fitted on)")
    # The share counts what the task scores (analysis.thresholds.train_prevalence_threshold): sessions, at that level.
    assert mv.threshold_words({"policy": "train_prevalence", "value": 0.217}, positive="episode",
                              units="recording sessions") == (
        "0.217 (the share of *episode* among the recording sessions it was fitted on)")
    assert mv.threshold_words({"policy": "fixed", "value": 0.5}, units="people") == "0.5 (fixed in the experiment)"
    assert mv.threshold_words(0.5, units="people") == "0.5"


def test_a_question_without_a_labelling_is_named_so():
    assert mv.question_words("sex", 2) == "sex · no split · 2 experiments"
    for missing in (None, pd.NA, float("nan"), ""):
        assert mv.question_words(missing, 1).startswith("no label file")


def test_a_question_is_named_by_its_label_file_its_split_and_its_designs():
    assert mv.question_words("sex", 1, split="demov1", protocols=["nested_cv"]) == (
        "sex · split demov1 · 1 experiment (Nested cross-validation)")
    assert mv.question_words(None, 2, split=None, protocols=["descriptive", "made_up"]).endswith(
        "no split · 2 experiments (Describe, made_up)")


def test_two_questions_never_share_a_name_in_the_picker():
    # The same clustering without a label file, once described on no split, once nested on a split.
    split_names = [None, "demov1", "s1", "s1"]  # each node's split, by name
    nodes = pd.DataFrame({"task_node": ["task-a", "task-b", "task-c", "task-d"],
                          "labelling": [None, None, "sex", "sex"], "split": split_names,
                          "n_experiments": [1, 1, 1, 1],
                          "protocols": [["descriptive"], ["nested_cv"], ["single_split"], ["single_split"]]})
    labels = mv.question_labels(nodes)
    assert list(labels) == ["task-a", "task-b", "task-c", "task-d"]  # keyed on the node, never on the name
    assert len(set(labels.values())) == 4
    assert "no split" in labels["task-a"] and "split demov1" in labels["task-b"]
    assert labels["task-c"].endswith("· question 1") and labels["task-d"].endswith("· question 2")
    # The columns an older reader gave (no split, no protocols) still name every node.
    assert mv.question_labels(nodes[["task_node", "labelling", "n_experiments"]])["task-a"].startswith("no label")


def test_a_root_without_labels_or_splits_lists_none(tmp_path):
    root = _root(tmp_path)
    assert mv.label_files(root) == () and mv.split_summaries(root) == ()


def test_label_columns_are_read_by_their_kind_and_the_modes_by_what_the_dataset_holds(tmp_path):
    root = _root(tmp_path)
    columns = mv.label_columns(root)
    assert "zustand" in columns.states and "punkte" in columns.numbers
    assert "participant_id" not in columns.states + columns.numbers and "session_id" not in columns.states
    assert columns.modes["session"] is None
    assert "label_start" in columns.modes["span"]
    assert columns.levels["zustand"] == {"a": "Erste", "b": "Zweite"}


def test_a_root_without_a_participants_file_says_why(tmp_path):
    columns = mv.label_columns(fx.write_root(tmp_path / "bare", with_participants=False))
    assert columns.problem and not columns.states


def test_label_files_carry_exact_counts_per_state_and_how_each_was_made(tmp_path):
    root = _root(tmp_path)
    assert labels_runner.main(mv.labels_argv(root, labelling="z", column="zustand", mode="session")) == 0
    assert labels_runner.main(mv.labels_argv(root, labelling="b", column="punkte", mode="session",
                                             bands="lo=:10,hi=20:")) == 0
    files = {f.name: f for f in mv.label_files(root)}
    z = files["z"]
    assert (z.mode, z.kind, z.problem) == ("session", "state", None)
    assert [(s.state, s.n_rows, s.n_participants, s.description) for s in z.states] == [
        ("a", 6, 6, "Erste"), ("b", 6, 6, "Zweite")]
    assert z.made == "from the values of the column 'zustand'"
    b = files["b"]
    assert b.made == "from the column 'punkte', cut into ranges: lo = punkte < 10; hi = punkte ≥ 20"
    assert {s.state: s.n_participants for s in b.states} == {"hi": 5, "lo": 4}


def test_an_unreadable_label_file_is_listed_with_the_readers_message(tmp_path):
    root = _root(tmp_path)
    assert labels_runner.main(mv.labels_argv(root, labelling="z", column="zustand", mode="session")) == 0
    path = root / "labels" / "z.parquet"
    frame = pd.read_parquet(path)
    frame.iloc[:3].to_parquet(path, index=False)  # changed after it was catalogued
    (z,) = mv.label_files(root)
    assert z.problem and "label_source_version" in z.problem


def test_a_supplied_label_file_says_it_was_supplied_and_as_which_file(tmp_path):
    root = _root(tmp_path)
    path = tmp_path / "mine.csv"
    people = pd.read_parquet(root / "participants.parquet")
    people[["participant_id", "session_id"]].assign(label_state="a").to_csv(path, index=False, lineterminator="\n")
    assert labels_runner.main(mv.labels_file_argv(root, labelling="mine", path=str(path))) == 0
    (mine,) = mv.label_files(root)
    assert mine.problem is None and mine.made == "from the supplied file 'mine.csv'"
    assert mv.made_words({"built_by": {"script": "scripts/my_cohort/build_labels.py"}}) == "supplied with the dataset"


def test_a_label_file_the_catalogue_does_not_list_says_to_add_it_with_use_your_own_file(tmp_path):
    """Once a catalogue exists a file it does not list is refused; the page's words say how to add it."""
    root = _root(tmp_path)
    assert labels_runner.main(mv.labels_argv(root, labelling="z", column="zustand", mode="session")) == 0
    pd.read_parquet(root / "labels" / "z.parquet").to_parquet(root / "labels" / "loose.parquet", index=False)
    files = {f.name: f for f in mv.label_files(root)}
    assert files["z"].problem is None and not files["z"].uncatalogued
    loose = files["loose"]
    assert loose.uncatalogued and loose.problem == mv.UNCATALOGUED_WORDS
    assert "**Use your own file**" in mv.UNCATALOGUED_WORDS and "_CATALOGUE" not in mv.UNCATALOGUED_WORDS
    # Without a catalogue, a file in labels/ is read as it is.
    (root / "labels" / "_CATALOGUE.json").unlink()
    assert all(f.problem is None and not f.uncatalogued for f in mv.label_files(root))


def test_splits_are_listed_with_their_parts_subsets_and_how_they_were_made(tmp_path):
    root = _root(tmp_path)
    assert labels_runner.main(mv.labels_argv(root, labelling="z", column="zustand", mode="session")) == 0
    assert split_runner.main(mv.split_argv(root, name="mine_v1", n_folds=3, stratify_labelling="z")) == 0
    (summary,) = mv.split_summaries(root)
    assert summary.name == "mine_v1" and summary.n_participants == 12 and summary.problem is None
    assert sum(summary.parts.values()) == 12 and len(summary.parts) == 3
    assert summary.subsets == {"task_fit": 4, "task_select": 4, "task_evaluate": 4} and summary.frozen
    assert summary.how == ("drawn by RISE UP: 3 folds, the three sets made from whole folds, balanced on z, "
                           "seed 0") and summary.recorded
    assert len(summary.assignment_hash) == 16


def test_a_split_whose_file_has_no_pretrain_set_is_listed_with_everyone_held_out(tmp_path):
    """A study's own frozen file without the column: read through the gate as everyone in pretrain_held_out."""
    from riseup.preprocessing.outcomes import split_files, splits

    root = _root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")["participant_id"].astype(str).tolist()
    frame = pd.DataFrame({"participant_id": people, "task_fold": [i % 3 for i in range(len(people))]})
    (root / "splits").mkdir()
    frame.to_parquet(root / "splits" / "theirs.parquet", index=False)
    record = {"split": "theirs", "file": "splits/theirs.parquet",
              "assignment_hash": splits.assignment_hash({splits.PRETRAIN_HELD_OUT: sorted(people)}),
              "provenance": {"strategy": "supplied", "source": "theirs.parquet"}}
    (root / "splits" / split_files.frozen_record_file("theirs")).write_text(json.dumps(record), encoding="utf-8",
                                                                          newline="\n")
    (summary,) = mv.split_summaries(root)
    assert summary.problem is None and summary.sets == {splits.PRETRAIN_HELD_OUT: 12}
    assert summary.parts == {0: 4, 1: 4, 2: 4} and summary.assignment_hash == record["assignment_hash"]


def test_the_commands_are_those_the_runners_parse(monkeypatch):
    argv = mv.labels_argv("/r", labelling="x", column="c", mode="span", qualifiers=["q"], bands="a=:1",
                          description="d", overwrite=True, dry_run=True)
    args = labels_runner.get_args(argv)
    assert (args.column, args.qualifier, args.bands, args.mode, args.overwrite, args.dry_run) == (
        "c", ["q"], "a=:1", "span", True, True)
    split = split_runner.get_args(mv.split_argv("/r", name="s", n_folds=5, fractions={"fit": 0.5, "select": 0.25,
                                                                                         "evaluate": 0.25},
                                                stratify_columns=["age:q3"], missing={"age": "stratum"}))
    assert split.n_folds == 5 and split.stratify_column == ["age:q3"] and split.missing == {"age": "stratum"}
    supplied = split_runner.get_args(mv.split_file_argv("/r", name="s", path="/x/my split.csv", outside_split=True,
                                                        overwrite=True, dry_run=True))
    assert (supplied.from_file, supplied.outside_split, supplied.overwrite, supplied.dry_run) == (
        "/x/my split.csv", True, True, True)
    assert not split_runner.get_args(mv.split_file_argv("/r", name="s", path="f.tsv")).outside_split
    own = labels_runner.get_args(mv.labels_file_argv("/r", labelling="x", path="/x/my labels.csv", description="d",
                                                     overwrite=True, dry_run=True))
    assert (own.labelling, own.from_file, own.column, own.mode, own.description, own.overwrite, own.dry_run) == (
        "x", "/x/my labels.csv", None, None, "d", True, True)
    assert not labels_runner.get_args(mv.labels_file_argv("/r", labelling="x", path="f.parquet")).overwrite
    monkeypatch.setattr(processes, "python_word", lambda: "python")  # the interpreter's word: test_processes
    assert mv.command_text("labels", ["--x", "a b"]) == "python -m riseup.run.labels --x 'a b'"


def test_the_glossary_explains_every_term_the_plan_names():
    """The page's terms, each explained once from here, the Results tab's later panes' among them; and
    pre-training's parts, which a picker among a split's parts names (``split_use.SET_TERMS``)."""
    from riseup.preprocessing.outcomes import splits

    assert set(mv.GLOSSARY) == {"label", "category", "number", "group", "label file", "split", "fold",
                                "training set", "model-selection set", "evaluation set", "hold-out",
                                "nested cross-validation", "rung", "trivial baseline", "permutation control",
                                "model selection",
                                "interval",
                                "cluster", "comparing labels", "agreement", "label-free criteria", "explanation",
                                "in sample", "pre-training set", "pre-training selection set",
                                "held out from pre-training"}
    for words in mv.GLOSSARY.values():
        assert not any(term in words.lower() for term in ("shard", "store", "round id", "hash"))
        # A set is said in words, never by its identifier: the glossary is where the page's words come from.
        assert not any(name in words for name in (*splits.PRETRAIN_SETS, *splits.TASK_SETS)), words


def test_agreement_is_read_on_the_people_said_to_be_drawn_from_the_population_asked_of_each_label_file():
    """How the people were chosen is asked of each label file: on Study design for the study's own, on Results
    for any other the clusters are compared with."""
    words = mv.GLOSSARY["agreement"]
    assert "read only on the people said to be drawn from the population" in words
    assert "on Study design for the study's own, on Results for any other" in words
    assert "representative" not in words and "once per person" in words


def test_a_split_with_no_pre_training_is_said_to_reserve_nobody_for_it():
    """Everyone in a split with no pre-training is held out from it, and the glossary says so in those words,
    never by naming the part."""
    assert "nobody is reserved for pre-training" in mv.GLOSSARY["held out from pre-training"]


def test_every_choice_is_said_to_be_made_on_the_model_selection_set_never_on_selection_data():
    """The page's set, never "selection data" or a code word; under nested cross-validation each round's
    model-selection fold, or folds under cross-validation over the remaining folds; the set was used to choose, so
    the winner's score there tends to be too high, the evaluation set the honest reading."""
    assert mv.GLOSSARY["model selection"] == (
        "Every choice is made on the **model-selection set** (under nested cross-validation, each round's "
        "model-selection fold or folds). Because that set was used to choose, the winner's score there tends to be too "
        "high: picking the highest score also picks up chance differences between models. The evaluation set, people "
        "kept aside on whom nothing was chosen (under nested cross-validation, each round's evaluation fold, kept "
        "aside from that round's models and choices), says how well it really does.")
    assert "optimistic" not in mv.GLOSSARY["model selection"] and "throughout" not in mv.GLOSSARY["model selection"]
    assert mv.THRESHOLD_POLICY_WORDS["tuned"] == "chosen on the model-selection set"
    assert mv.GLOSSARY["model-selection set"] == (  # hyperparameters, never "settings"
        "Each model's hyperparameters and the best model are chosen on the people of the **model-selection set**, "
        "whom the models compared did not learn from. It is often called the validation set.")
    # The usual names, said once each, where a reader who knows them looks.
    assert mv.GLOSSARY["evaluation set"].endswith("people it has never seen. It is often called the test set.")
    assert sum("validation set" in words for words in mv.GLOSSARY.values()) == 1
    assert sum("the test set" in words for words in mv.GLOSSARY.values()) == 1
    for words in (*mv.GLOSSARY.values(), *mv.THRESHOLD_POLICY_WORDS.values()):
        assert "selection data" not in words and "task_select" not in words and "select part" not in words


def test_the_glossary_speaks_the_agreed_vocabulary():
    """The page vocabulary: a label is a category or a number; a group is what a classification
    tells apart; a clustering's results are clusters, never groups; and no term says outcome, state, target or
    class."""
    import re

    assert mv.GLOSSARY["label"] == (
        "A **label** is what is known about a person apart from the wearable data, such as their diagnosis, their "
        "symptom state when they wore the device, or their score on a rating scale. A label is either a category or "
        "a number.")
    assert "A cluster's number is only a name: cluster 0 of one model is not cluster 0 of another." in mv.GLOSSARY[
        "cluster"]
    assert "*bipolar disorder*, *schizophrenia*, *healthy control*" in mv.GLOSSARY["category"]
    assert "17 on a depression rating scale" in mv.GLOSSARY["number"] and "ranges" in mv.GLOSSARY["number"]
    assert "*patients*" in mv.GLOSSARY["group"] and "tell apart" in mv.GLOSSARY["group"]
    assert mv.GLOSSARY["label file"] == ("Labels are kept in a **label file**, one per label (e.g. one for "
                                         "diagnosis, another for depression rating-scale totals).")
    for key, words in mv.GLOSSARY.items():
        assert "\u2014" not in words, key
        assert not re.search(r"\b(outcomes?|targets?|class|classes|grouping)\b", words, flags=re.I), key
        # "symptom state" is a clinical word, not a label's value
        assert not re.search(r"\bstates?\b", words.replace("symptom state", ""), flags=re.I), key
    # "group" is what a classification tells apart: never a cluster, nor a split, its folds,
    # its three sets or the designs that use them.
    for key in ("cluster", "comparing labels", "agreement", "label-free criteria", "split", "fold", "training set",
                "model-selection set", "evaluation set", "hold-out", "nested cross-validation"):
        assert not re.search(r"\bgroups?\b", mv.GLOSSARY[key], flags=re.I), key


def test_a_permutation_control_is_said_as_the_library_draws_and_reads_it_for_every_analysis():
    """It checks the experiment itself; the labels are shuffled among the people and the
    model is trained and scored as the real one, at chance for its own reading. Each kind's chance is its control
    metric's (``pipeline.CONTROL_METRICS``, ``Metric.chance``: an AUROC only where the reading is one). Per person, each
    keeps one label and each group its number of people (``models.experiment.permute_targets``, held by
    ``tests/models/test_permute_targets.py``); per recording session or visit, a person takes all of a donor's labels.
    With no kind, the glossary's words, true of every task, name no number."""
    import re

    from riseup.analysis.metrics import get_metric
    from riseup.experiments import pipeline

    named = {"auroc": "AUROC", "auroc_ovr_macro": "AUROC", "concordance": "concordance", "ami": "AMI"}
    assert set(mv.CONTROL_CHANCE_WORDS) == set(pipeline.CONTROL_METRICS)
    for kind, metric in pipeline.CONTROL_METRICS.items():
        chance = get_metric(metric, kind).chance
        assert mv.CONTROL_CHANCE_WORDS[kind].endswith(f"{named[metric]} of {chance:g}"), kind
    assert mv.permutation_control_words("binary", level="participant") == (
        "A **permutation control** checks the experiment itself. It shuffles the labels among the people (each person "
        "still has one label, and each group keeps its number of people), so the wearable data says nothing about the "
        "label any more, then trains and scores the model exactly as the real one. It should score at chance (an AUROC "
        "of 0.5). If it clearly does better, the model is learning something other than the wearable data, such as a "
        "leak between the training and evaluation sets.")
    assert mv.GLOSSARY["permutation control"] == mv.permutation_control_words()
    assert "should score at chance. If" in mv.GLOSSARY["permutation control"]
    assert "(" not in mv.GLOSSARY["permutation control"]
    assert "(a concordance of 0.5)" in mv.permutation_control_words("regression", level="participant")
    assert "(each person takes another person's number)" in mv.permutation_control_words("regression")
    assert "(an AMI of 0)" in mv.permutation_control_words("clustering", level="participant")
    assert "each category keeps its number of people" in mv.permutation_control_words("clustering")
    for kind in pipeline.CONTROL_METRICS:
        several = mv.permutation_control_words(kind, level="session")
        assert "(each person takes all the labels of another person)" in several, kind
        assert "AUROC" not in several or kind in ("binary", "multiclass"), kind
        for level in ("participant", "session", "occasion"):
            words = mv.permutation_control_words(kind, level=level)
            assert not re.search(r"\b(outcomes?|targets?|class|classes|predict\w*)\b", words, flags=re.I), words
            assert "—" not in words


def test_a_name_is_made_from_any_text_in_the_identifier_alphabet():
    """A label file's name pre-filled from its column, and a group named by its category's code, keep to the
    alphabet a name may take (``schema.ID_PATTERN``)."""
    assert mv.name_from("hdrs_17") == "hdrs_17"
    assert mv.name_from("HDRS 17 total") == "HDRS_17_total"
    assert mv.name_from("major depressive episode") == "major_depressive_episode"
    assert mv.name_from(" (score) ") == "score"
    assert mv.name_from("été") == "t"
    assert mv.name_from("§") == ""


def test_a_prefilled_field_follows_its_source_until_the_reader_types_their_own():
    """The name and the description follow the column chosen while they hold what was pre-filled; once the reader
    types their own, a new column leaves it be."""
    assert mv.prefilled(None, None, "punkte") == "punkte"
    assert mv.prefilled("", "punkte", "zustand") == "zustand"
    assert mv.prefilled("punkte", "punkte", "zustand") == "zustand"
    assert mv.prefilled("my_name", "punkte", "zustand") == "my_name"


def test_a_column_offers_only_the_kinds_of_label_it_allows(tmp_path):
    """A column of codes or words gives categories, nothing to choose; a number is kept (per recording session
    only) or cut into ranges, the one matching the analysis preselected."""
    columns = mv.label_columns(_root(tmp_path))
    assert mv.label_kinds(columns, "zustand", analysis="regression") == ((), None)
    assert mv.label_kinds(columns, "punkte", analysis="regression") == (("values", "ranges"), "values")
    assert mv.label_kinds(columns, "punkte", analysis="classification") == (("values", "ranges"), "ranges")
    assert mv.label_kinds(columns, "punkte", analysis="clustering") == (("values", "ranges"), "ranges")
    assert set(mv.LABEL_KIND_WORDS) == {"values", "ranges"}
    assert mv.LABEL_KIND_WORDS["values"] == "Keep the numbers (for regression)"
    assert mv.LABEL_KIND_WORDS["ranges"] == "Cut into ranges, each range a category"
    no_sessions = mv.LabelColumns(states=(), numbers=("punkte",), modes={"session": "no session_id", "span": None},
                                  levels={}, problem=None)
    assert mv.label_kinds(no_sessions, "punkte", analysis="regression") == (("ranges",), "ranges")


def test_what_each_label_describes_is_offered_from_what_the_dataset_allows(tmp_path):
    """One mode: a sentence, with why the other is not offered; both: a choice. A number is kept per recording
    session only."""
    columns = mv.label_columns(_root(tmp_path))
    modes, why = mv.label_modes(columns, "categories")
    assert modes == ("session",) and "label_start" in why
    assert mv.DESCRIBES_ONE_WORDS["session"] == "Each label describes one recording session."
    both = mv.LabelColumns(states=("x",), numbers=("n",), modes={"session": None, "span": None}, levels={},
                           problem=None)
    assert mv.label_modes(both, "categories") == (("session", "span"), None)
    assert mv.label_modes(both, "ranges") == (("session", "span"), None)
    modes, why = mv.label_modes(both, "values")
    assert modes == ("session",) and "recording session" in why
    assert "predict" not in why.lower()  # the page never says it
    assert mv.DESCRIBES_WORDS == {"session": "a recording session",
                                  "span": "a period of dates (from a start date to an end date)"}


def test_label_columns_carry_their_kind_in_the_files_order_and_their_descriptions(tmp_path):
    root = _root(tmp_path)
    (root / "participants.json").write_text(json.dumps({
        "zustand": {"Levels": {"a": "Erste", "b": "Zweite"}, "Description": "the state at the visit"},
        "punkte": {"Description": "a made-up score"}}), encoding="utf-8", newline="\n")
    columns = mv.label_columns(root)
    assert list(columns.kinds) == [c for c in pd.read_parquet(root / "participants.parquet").columns
                                   if c in columns.kinds]
    assert columns.kinds["zustand"] == "categories" and columns.kinds["punkte"] == "numbers"
    assert columns.descriptions == {"zustand": "the state at the visit", "punkte": "a made-up score"}


def test_the_column_picker_names_each_columns_kind_and_puts_numbers_first_for_a_regression(tmp_path):
    """Each column with its kind as the participants file declares it; the value
    stays the bare column name. A regression's label is a number, so its numeric columns come first."""
    root = _root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")
    people["ort"] = pd.array(["Berlin"] * len(people), dtype="string")  # no Levels: text
    people.to_parquet(root / "participants.parquet", index=False)
    columns = mv.label_columns(root)
    assert {c: columns.read_as[c] for c in ("punkte", "zustand", "ort")} == {
        "punkte": "numeric", "zustand": "categorical", "ort": "text"}
    assert mv.label_column_option(columns, "punkte") == "punkte (numbers)"
    assert mv.label_column_option(columns, "zustand") == "zustand (categories)"
    assert mv.label_column_option(columns, "ort") == "ort (text)"
    # Every kind has its words (Models' demographics say a truth value's and a date's too); the label maker offers
    # only the three a label can be made from.
    from riseup.preprocessing.tables import participants as participants_table

    assert set(mv.COLUMN_KIND_WORDS) == set(participants_table.COLUMN_KINDS)
    assert {mv.COLUMN_KIND_WORDS[k] for k in set(columns.read_as.values())} <= {"numbers", "categories", "text"}
    in_file = list(columns.kinds)
    assert mv.label_column_order(columns, analysis=None) == in_file
    numbers_first = mv.label_column_order(columns, analysis="regression")
    assert sorted(numbers_first) == sorted(in_file)
    numeric = [c for c in in_file if columns.kinds[c] == "numbers"]
    assert numbers_first[:len(numeric)] == numeric and numeric and "punkte" in numeric
    assert numbers_first.index("punkte") < numbers_first.index("zustand")
    # A classification's or a clustering's label is a category, so the columns of codes or words come first, each
    # kind in the file's order, and the list never begins with a numeric column (*visit (numbers)*).
    numeric_first = pd.DataFrame({"visit": [1] * len(people)}).join(people)
    numeric_first.to_parquet(root / "participants.parquet", index=False)
    columns = mv.label_columns(root)
    in_file = list(columns.kinds)
    assert in_file[0] == "visit" and columns.kinds["visit"] == "numbers"
    categories = [c for c in in_file if columns.kinds[c] == "categories"]
    assert categories and "zustand" in categories and "ort" in categories
    for analysis in ("classification", "clustering"):
        ordered = mv.label_column_order(columns, analysis=analysis)
        assert sorted(ordered) == sorted(in_file)
        assert ordered == categories + [c for c in in_file if columns.kinds[c] != "categories"], analysis
        assert ordered.index("zustand") < ordered.index("visit")


def test_a_new_label_files_form_says_what_it_still_needs_in_its_own_words():
    """"Still to choose" is the study's line alone."""
    assert mv.new_label_file_needs(["a column"]) == "The new label file still needs: a column."
    assert mv.new_label_file_needs(["a name", "the ranges"]) == "The new label file still needs: a name, the ranges."


def test_the_own_split_file_words_say_the_pre_training_parts_are_not_the_training_set():
    """A study designed here reads the ``pretrain_held_out`` people alone, and
    ``pretrain_fit`` and ``pretrain_select`` are self-supervised pre-training's (``models.pretrain.TRAINED_SPLITS``),
    so the ``pretrain_set`` bullet says what the column is for, to write ``pretrain_held_out`` for everyone a study
    may use, and that a person given ``pretrain_fit`` or ``pretrain_select`` is left out and not in the training set; the popover says no "pre-training" (the reader meets no such step)."""
    from riseup.preprocessing.outcomes import splits

    fit, select, held_out = splits.PRETRAIN_SETS
    bullets = mv.OWN_SPLIT_FILE_WORDS.split("\n- ")
    split_bullet = next(b for b in bullets if b.startswith(f"`{splits.PRETRAIN_SET_COLUMN}` (optional):"))
    assert split_bullet == (
        f"`{splits.PRETRAIN_SET_COLUMN}` (optional): who a study may use. Write `{held_out}` for every person a "
        "study designed here may use; for most studies, that is everyone, and a file without this column says just "
        f"that. The other two values, `{fit}` and `{select}`, set a "
        "person aside for a separate step, run before any study and not from this page: a person given either is "
        "left out of every study designed here, and is **not** in the training set below. Leave the cell empty "
        "(`n/a`) for a person in none of the three, who is left out too;")
    assert "RISE UP keeps them" not in mv.OWN_SPLIT_FILE_WORDS  # it named no step a reader knows
    assert "in no set" not in mv.OWN_SPLIT_FILE_WORDS  # "set" is only ever a task set or the file's column
    assert "pre-training" not in mv.OWN_SPLIT_FILE_WORDS and "runner" not in mv.OWN_SPLIT_FILE_WORDS


def test_the_own_split_file_words_say_other_common_names_are_refused_with_the_map():
    """The gate refuses a file in names RISE UP does not read and never renames it, so the popover says so: the
    columns, then the values, each with the name RISE UP reads in its place (``splits.OLD_SPLIT_NAMES``, the gate's
    own map). It tells of no earlier names: its reader never met any."""
    import re

    from riseup.preprocessing.outcomes import splits

    last = mv.OWN_SPLIT_FILE_WORDS.split("\n\n")[-1]
    assert "refused" in last and "nothing is renamed for you" in last
    assert not re.search(r"\b(old|once|renamed (?!for you))", last), last
    for other, new in splits.OLD_SPLIT_NAMES.items():
        assert f"`{other}` to `{new}`" in last, other
    columns, values = last.split("rename the columns ")[1].split(", and the values ")
    column_names = (splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN, splits.TASK_FOLD_COLUMN)
    assert all(f"to `{name}`" in columns for name in column_names)
    assert not any(f"to `{name}`" in values for name in column_names)
    # The rest of the popover names only the columns and values RISE UP reads.
    rest = mv.OWN_SPLIT_FILE_WORDS[:-len(last)]
    assert not any(f"`{other}`" in rest for other in splits.OLD_SPLIT_NAMES)


def test_the_explanations_picker_names_each_set_in_the_glossarys_words():
    """Whom an explanation reads is a task set by its short name, shown under the glossary's term."""
    from riseup.preprocessing.outcomes import splits
    from riseup.viz.views import split_use

    for short, name in splits.TASK_SET_SHORT_NAMES.items():
        assert mv.EXPLAIN_SUBSET_WORDS[short].startswith(f"the {split_use.SET_TERMS[name]}: "), short
    assert not any(name in words for words in mv.EXPLAIN_SUBSET_WORDS.values() for name in splits.TASK_SETS)


def test_the_own_file_words_name_the_contracts_columns_and_link_sections_that_exist():
    """What the page says a label file or a split file of the user's own holds is the contract's own columns, and
    each links a section of the documentation site that exists."""
    from riseup.preprocessing import labeling
    from riseup.preprocessing.outcomes import splits
    from tests._docs_site import check_link

    for columns in (labeling.LABEL_FILE_COLUMNS, labeling.LABEL_FILE_SESSION_COLUMNS,
                    labeling.LABEL_FILE_VALUE_SESSION_COLUMNS, labeling.LABEL_FILE_OCCASION_COLUMNS):
        assert all(f"`{c}`" in mv.OWN_LABEL_FILE_WORDS for c in columns), columns
    # RISE UP adds the file itself: any of the three formats, kept anywhere, through "Use your own file".
    from riseup.preprocessing.outcomes import labels as labels_io

    assert all(fmt in mv.OWN_LABEL_FILE_WORDS for fmt in labels_io.SUPPLIED_FORMATS.values())
    assert "**Use your own file**" in mv.OWN_LABEL_FILE_WORDS and "_CATALOGUE" not in mv.OWN_LABEL_FILE_WORDS
    for word in ("participant_id", "pretrain_set", splits.TASK_FOLD_COLUMN, splits.TASK_SET_COLUMN, *splits.PRETRAIN_SETS,
                 *splits.TASK_SETS):
        assert f"`{word}`" in mv.OWN_SPLIT_FILE_WORDS, word
    assert "\u2014" not in mv.OWN_LABEL_FILE_WORDS + mv.OWN_SPLIT_FILE_WORDS + mv.UNCATALOGUED_WORDS
    for link in (mv.LABEL_FILES_PAGE, mv.OWN_SPLIT_PAGE):
        check_link(link)


def test_the_night_measures_a_root_holds_no_value_of_are_measured_on_its_table(tmp_path):
    """The stranger root's device gives no pulse and no sleep latency, so those columns are empty in every night:
    measured from the table, whatever the root is called; a root with no table of nights says nothing."""
    root = fx.write_root(tmp_path / "nk", n_participants=4)
    assert mv.night_columns_without_values(root) == ("sleep_latency", "prv_rmssd_mean", "prv_sdnn_mean")
    intervals = root / "wearables" / "intervals.parquet"
    nights = pd.read_parquet(intervals)
    nights.loc[nights.index[0], "prv_rmssd_mean"] = 42.0
    nights.to_parquet(intervals, index=False)
    assert mv.night_columns_without_values(root) == ("sleep_latency", "prv_sdnn_mean")
    assert mv.night_columns_without_values(fx.write_root(tmp_path / "bare", with_store=False)) == ()


@pytest.mark.parametrize("provenance, words", [
    ({"strategy": "hash", "seed": 3, "n_folds": 5}, "drawn by RISE UP: 5 folds, seed 3"),
    ({"strategy": "hash"}, "drawn by RISE UP: seed ?"),
    ({"strategy": "supplied", "source": "theirs.tsv"}, "supplied by the study (theirs.tsv)"),
    ({"strategy": "by clinic", "seed": 3, "n_folds": 5, "balanced_on": [{"column": "group"}]},
     'drawn by the study ("by clinic"): 5 folds, balanced on group, seed 3'),
    ({"strategy": "by clinic"}, 'drawn by the study ("by clinic")'),
    ({"n_folds": 4}, "drawn by the study: 4 folds"),
    ({}, "saved before RISE UP recorded how"),
])
def test_only_a_split_rise_up_drew_is_said_to_be_drawn_by_it(provenance, words):
    assert mv._how({"provenance": provenance}) == words


def test_one_label_files_bad_catalogue_entry_hides_no_other(tmp_path):
    root = _root(tmp_path)
    for name in ("a", "b", "c"):
        assert labels_runner.main(mv.labels_argv(root, labelling=name, column="zustand", mode="session")) == 0
    path = root / "labels" / "_CATALOGUE.json"
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    catalogue["files"]["a.parquet"] = "a text"
    catalogue["files"]["b.parquet"].update(selections=["main"], built_from="by hand, a column", state_descriptions=["x"])
    path.write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    with pytest.warns(UserWarning, match="cannot be read as it stands"):
        files = {f.name: f for f in mv.label_files(root)}
    assert list(files) == ["a", "b", "c"]
    assert "an entry is an object of keys and values" in files["a"].problem and not files["a"].uncatalogued
    assert files["b"].problem is None and files["c"].problem is None and files["c"].n_rows == 12


# --- whether the app shows the Explain tab ---------------------------------------------------------------------------


def test_the_explain_tab_is_shown_only_where_the_environment_asks_with_a_1_read_at_every_call(monkeypatch):
    assert mv.EXPLAIN_TAB_VARIABLE == "RISEUP_EXPLAIN_TAB"
    monkeypatch.delenv(mv.EXPLAIN_TAB_VARIABLE, raising=False)
    assert mv.explain_shown() is False
    for value, shown in (("1", True), (" 1 ", True), ("0", False), ("", False), ("true", False)):
        monkeypatch.setenv(mv.EXPLAIN_TAB_VARIABLE, value)
        assert mv.explain_shown() is shown, value
