"""``riseup.viz.views.split_use``: Study design ⑤, how a dataset is used.

The designs each analysis's preset allows and the protocol each names; the splits that suit a design, the one
Describe takes without asking, and what one holds in a sentence; how ②'s groups, or a participants column, spread over
a split, and the warnings where a group misses a set or a fold; how the people were recruited, in words per analysis
and as the task's ``representative``; and what a check of a new split would save.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from riseup.viz.views import model as model_view
from riseup.viz.views import split_use as view

#: Words the page never uses.
_BANNED = ("outcome", "state", "target", "class", "predict")


def _summary(name="s", *, parts=None, subsets=None, frozen=True, problem=None, sets=None, recorded=True,
             columns=None, assignment_hash=None) -> model_view.SplitSummary:
    parts = parts or {}
    subsets = subsets or {}
    n_test = sum(parts.values()) or sum(subsets.values())
    return model_view.SplitSummary(name=name, n_participants=n_test, sets=sets or {"pretrain_held_out": n_test}, parts=parts,
                                   subsets=subsets, how="drawn by RISE UP", frozen=frozen, problem=problem,
                                   columns=columns or {}, recorded=recorded,
                                   assignment_hash=assignment_hash if assignment_hash is not None else name)


# --- the designs, and the protocol each names ---------------------------------------------------------------


def test_the_protocols_named_are_the_libraries():
    from riseup.models import experiment

    assert {view.SINGLE_SPLIT, view.NESTED_CV, view.DESCRIPTIVE} <= set(experiment.PROTOCOLS)


@pytest.mark.parametrize("analysis, designs", [
    ("classification", ["hold_out", "nested_cross_validation"]),
    ("regression", ["hold_out", "nested_cross_validation"]),
    ("clustering", ["hold_out", "nested_cross_validation", "describe"]),
])
def test_each_analysis_is_offered_the_designs_its_preset_allows(analysis, designs):
    """Describe is offered where the preset allows ``descriptive``: a clustering's alone; ``apply`` is never a design
    (testing a kept model on another dataset is the command line's, ``riseup.run.apply``)."""
    from riseup.experiments import design

    assert view.designs_offered(design.protocols(analysis)) == designs
    assert view.designs_offered(["single_split"]) == ["hold_out"]
    assert view.designs_offered(["nested_cv", "single_split"]) == ["hold_out", "nested_cross_validation"]
    assert view.designs_offered(["apply"]) == []


def test_each_design_names_one_protocol_and_a_saved_protocol_opens_as_its_design():
    assert view.protocol_of("hold_out") == "single_split"
    assert view.protocol_of("nested_cross_validation") == "nested_cv"
    assert view.protocol_of("describe") == "descriptive"
    assert view.protocol_of(None) is None
    for design in view.DESIGNS:
        assert view.design_of(view.protocol_of(design)) == design
    assert view.design_of("apply") is None and view.design_of(None) is None


def test_every_presets_designs_name_only_protocols_it_allows():
    from riseup.models.tasks import presets

    for preset in presets.PRESETS.values():
        for design in view.designs_offered(preset.protocols):
            assert view.protocol_of(design) in preset.protocols and view.protocol_of(design) != "apply"


def test_the_question_is_in_plain_words():
    assert view.INTRO == ("Models are developed on some people and evaluated on others, so that results describe "
                          "people the models have never seen. A **split** fixes, once and for all, which people are "
                          "used for what. A person's recordings always stay together.")
    assert view.FOLDS_AND_SETS_WORDS == (
        "People may be dealt into **folds** of about equal size, each person in one fold only. Three "
        "**sets** have three jobs: models learn from the **training set**, the best model is chosen on the "
        "**model-selection set**, and it is evaluated once on the **evaluation set**.")
    assert view.DESIGN_QUESTION == "How is this dataset used?"
    assert view.DESIGN_WORDS == {"hold_out": "Hold-out", "nested_cross_validation": "Nested cross-validation",
                                 "describe": "Describe"}
    assert view.DESIGN_CAPTIONS["hold_out"].startswith(
        "People are split once into a training set, a model-selection set and an evaluation set.")
    # the kept model in a paragraph of its own, and the trade-off last, as Hold-out's
    assert view.DESIGN_CAPTIONS["nested_cross_validation"].endswith(
        "The rounds rotate until everyone has been evaluated once.\n\n"
        "Then a final model learns from everyone, with the hyperparameters that scored best on the rounds' "
        "model-selection folds (or, with cross-validation over the rest, chosen by one more cross-validation over "
        "every fold), and that model is kept. It costs one training per round, but everyone is evaluated once.")
    # Apply left the dashboard: no design sends the reader to apply a model anywhere.
    assert not any("apply" in words.lower() for words in view.DESIGN_CAPTIONS.values())
    assert not hasattr(view, "APPLY_ELSEWHERE_WORDS")
    assert view.DESIGN_CAPTIONS["nested_cross_validation"].count("\n") == 2
    # a comparison with labels under Describe describes and does not test
    assert view.DESIGN_CAPTIONS["describe"] == (
        "Everyone is put in clusters at once, and nobody is held out, so the clusters describe these people only. The "
        "number of clusters is the one you give on the Models tab: nothing chooses it on these people. Comparing the "
        "clusters with labels here shows how well they match on these same people; it does not test them. To test "
        "them, hold people out (Hold-out or Nested cross-validation).")
    # choosing by inner cross-validation is steadier, and the caption claims no more, as the Models tab's advice says
    assert ("(or by cross-validation over the rest, chosen on the Models tab: the steadier of the two)"
            ) in view.DESIGN_CAPTIONS["nested_cross_validation"]
    assert not [word for word in ("reliable", "better", "advised")
                if word in view.DESIGN_CAPTIONS["nested_cross_validation"]]
    # a cut-off chosen on the model-selection set turns Hold-out's refit off (``models.experiment._refit``)
    assert ("learns again from both (not when the Models tab chooses its cut-off between groups on the "
            "model-selection set too)") in view.DESIGN_CAPTIONS["hold_out"]
    # ... which a clustering, with no groups and no cut-off, never chooses: its Hold-out caption leaves that out, and
    # says the rest in the same words; every other caption, and every other analysis's, is the table's.
    assert view.design_caption("hold_out", "clustering") == (
        "People are split once into a training set, a model-selection set and an evaluation set. Models learn from "
        "the training set, the best is chosen on the model-selection set and learns again from both, and it is "
        "evaluated once on the evaluation set. Simple, but on a small dataset the evaluation set is small and its "
        "results uncertain.")
    for analysis in ("classification", "regression", None):
        assert view.design_caption("hold_out", analysis) == view.DESIGN_CAPTIONS["hold_out"]
    for design in ("nested_cross_validation", "describe"):
        assert view.design_caption(design, "clustering") == view.DESIGN_CAPTIONS[design]
    assert view.UNCERTAINTY_WORDS.startswith("On the Results tab, a score comes with an interval from resampling the "
                                             "people scored 1,000 times")
    # the clustering's own criteria carry no interval (``analysis.clustering``), said for a clustering only
    assert view.uncertainty_words("classification") == view.UNCERTAINTY_WORDS
    assert "silhouette" not in view.UNCERTAINTY_WORDS
    assert view.uncertainty_words("clustering") == (
        "On the Results tab, a score comes with an interval from resampling the people scored 1,000 times (a person's "
        "sessions together and, with groups, within each group). The scores a clustering model gives about itself, "
        "such as the silhouette, come without one. Under Hold-out and Nested cross-validation the split is drawn "
        "once, so how much a result depends on who fell in which set or fold is not measured.")
    assert view.PLAIN_CV_WORDS == ("Plain cross-validation, which chooses hyperparameters and evaluates on the same "
                                   "folds, is not offered: its results are optimistic, which is why the nested "
                                   "version exists.")
    # Study design ⑤ says hyperparameters where it means them, never "settings".
    assert "their hyperparameters are chosen on the model-selection set" in view.CLUSTERS_HELD_OUT_WORDS
    for words in (*view.DESIGN_CAPTIONS.values(), view.PLAIN_CV_WORDS, view.CLUSTERS_HELD_OUT_WORDS):
        assert not re.search(r"\bsettings?\b", words), words
    assert view.design_words("nested_cross_validation") == "Nested cross-validation"


def test_plain_cross_validation_is_not_a_protocol_the_library_runs():
    """What :data:`PLAIN_CV_WORDS` says: ``cv`` is retired, and refused naming its nested replacement."""
    from riseup.models import experiment

    assert "cv" not in experiment.PROTOCOLS and experiment.RETIRED_PROTOCOLS["cv"][0] == "nested_cv"


def test_the_designs_say_a_chosen_model_learns_again_and_nested_keeps_its_final_round():
    """The captions' claims, held to the library: under both, the chosen model is refitted on the people it was
    chosen with (``refit``, true by default and always under ``nested_cv``), and ``nested_cv``'s final round is
    fitted on every fold, scoring none."""
    from riseup.models import experiment

    assert experiment._refit({}, "single_split", inner=None, tuned=False) is True
    assert experiment._refit({}, "nested_cv", inner="holdout", tuned=False) is True
    final = experiment.rounds_for("nested_cv", 5, inner="holdout")[-1]
    assert final.outer == experiment.FINAL_ROUND and final.fit_parts == tuple(range(5))
    assert final.evaluate_part is None


def test_the_glossary_explains_a_split_its_folds_its_three_sets_and_the_two_designs():
    terms = ("split", "fold", "training set", "model-selection set", "evaluation set", "hold-out",
             "nested cross-validation")
    for term in terms:
        assert f"**{term}" in model_view.GLOSSARY[term].lower(), term  # "**folds**" for the fold
    assert model_view.GLOSSARY["split"] == view.SPLIT_TERM and view.SPLIT_TERM in view.INTRO
    assert set(view.DESIGN_TERMS.values()) <= set(model_view.GLOSSARY)
    assert not {"allocation", "parts", "training group", "model-selection group", "evaluation group"} & set(
        model_view.GLOSSARY)
    joined = " ".join(model_view.GLOSSARY[term] for term in terms).lower()
    assert "allocation" not in joined and "part" not in joined and "group" not in joined


def test_every_part_and_set_of_a_split_has_the_glossarys_words_and_a_picker_shows_them():
    """A split's six parts and sets are each one glossary term (:data:`SET_TERMS`), whose entry explains it in
    bold; a picker or a table shows the term (:func:`set_words`), never the identifier; the three task sets are the
    page's sets (:data:`PLACE_WORDS`)."""
    from riseup.preprocessing.outcomes import splits

    assert set(view.SET_TERMS) == {*splits.PRETRAIN_SETS, *splits.TASK_SETS}
    for name, term in view.SET_TERMS.items():
        assert f"**{term}**" in model_view.GLOSSARY[term], term
        shown = view.set_words(name)
        assert shown.lower() == term and shown[0].isupper() and name not in shown
    assert view.PLACE_WORDS == {"task_fit": "Training set", "task_select": "Model-selection set",
                                "task_evaluate": "Evaluation set"}
    assert [view.set_words(name) for name in splits.PRETRAIN_SETS] == [
        "Pre-training set", "Pre-training selection set", "Held out from pre-training"]
    assert view.set_words("(none)") == "(none)" and view.set_words("site_a") == "site_a"  # any other name, as it is
    # In a record's own sentence: each set, or a union of them, in words; a sentence's first word capitalised.
    assert view.sets_in_words("chosen on task_fit+task_select. task_evaluate is untouched") == (
        "chosen on the training set and the model-selection set. The evaluation set is untouched")
    assert view.sets_in_words("kept out of pretrain_fit") == "kept out of the pre-training set"
    assert view.sets_in_words("my_task_fit and task_fitness") == "my_task_fit and task_fitness"  # never inside a name


# --- the splits a design may read --------------------------------------------------------------------------------


def test_the_folds_and_the_three_sets_are_said_by_the_names_the_page_uses_for_them():
    """⑤ says what a fold and each of the three sets is, in bold, by the very names the
    sketch, the spread table and the designs' captions use (:data:`PLACE_WORDS`)."""
    lowered = view.FOLDS_AND_SETS_WORDS.lower()
    assert "**folds**" in lowered and "**sets**" in lowered
    for name in view.PLACE_WORDS.values():
        assert f"**{name.lower()}**" in lowered, name
    assert view.fold_label(0).split()[0].lower() in lowered


def test_a_split_is_offered_only_for_the_designs_it_suits():
    """Hold-out needs the three sets; nested cross-validation three folds or more; Describe any frozen split. One
    that cannot be read, or whose sets are not saved, suits none."""
    both = _summary("both", parts={0: 4, 1: 4, 2: 4}, subsets={"task_fit": 4, "task_select": 4, "task_evaluate": 4})
    shares = _summary("shares", subsets={"task_fit": 6, "task_select": 3, "task_evaluate": 3})
    two = _summary("two", parts={0: 6, 1: 6})
    plain = _summary("plain", sets={"pretrain_fit": 3, "pretrain_held_out": 9})
    unsaved = _summary("unsaved", parts={0: 4, 1: 4, 2: 4}, subsets={"task_fit": 4, "task_select": 4,
                                                                      "task_evaluate": 4}, frozen=False)
    broken = _summary("broken", problem="the file changed after it was frozen")
    every = [both, shares, two, plain, unsaved, broken]
    assert view.splits_for(every, "single_split") == ["both", "shares"]
    assert view.splits_for(every, "nested_cv") == ["both"]
    assert view.splits_for(every, "descriptive") == ["both", "shares", "two", "plain"]


def test_the_fewest_folds_are_the_libraries():
    from riseup.models import experiment
    from riseup.preprocessing.outcomes import splits

    with pytest.raises(experiment.ExperimentError, match="at least 3 parts"):
        experiment.rounds_for("nested_cv", view.MIN_FOLDS - 1, inner="holdout")
    assert len(experiment.rounds_for("nested_cv", view.MIN_FOLDS, inner="holdout")) == view.MIN_FOLDS + 1
    with pytest.raises(ValueError, match="at least 3"):
        splits.default_subset_mapping(view.MIN_FOLDS - 1)


def test_describing_a_dataset_with_no_frozen_split_needs_none():
    """The library allows ``split: null`` under ``descriptive`` alone, on a root holding no frozen split: everyone
    with recordings is put in clusters (``tasks.support``; ``tests/experiments/test_clustering_experiment.py``
    runs it)."""
    assert not view.needs_split([], "descriptive")
    assert not view.needs_split([_summary("x", problem="not frozen", recorded=False)], "descriptive")
    assert view.needs_split([_summary("x", problem="changed", recorded=True)], "descriptive")
    assert view.needs_split([], "single_split") and view.needs_split([], "nested_cv")


def test_a_split_summary_says_whether_a_freeze_record_is_in_force(tmp_path):
    from riseup.preprocessing.outcomes import split_files

    (tmp_path / split_files.SPLITS_DIRNAME).mkdir()
    pd.DataFrame({"participant_id": ["a", "b"], "pretrain_set": ["pretrain_held_out", "pretrain_held_out"]}).to_parquet(
        tmp_path / split_files.SPLITS_DIRNAME / "loose.parquet")
    (summary,) = model_view.split_summaries(tmp_path)
    assert summary.problem and not summary.recorded


# --- Describe takes a split that includes everyone without asking --------------------------------------------


def test_describe_takes_the_one_split_reserving_nobody_for_pre_training():
    everyone = _summary("everyone", parts={0: 4, 1: 4, 2: 4})
    pretraining = _summary("pre", parts={0: 4, 1: 4, 2: 4}, sets={"pretrain_fit": 5, "pretrain_select": 1, "pretrain_held_out": 12})
    assert view.reserves_nobody(everyone) and not view.reserves_nobody(pretraining)
    assert view.split_for_describe([pretraining, everyone]) == "everyone"
    assert view.split_for_describe([pretraining]) is None
    assert view.split_for_describe([]) is None
    # A split that does not suit Describe (unreadable, or its sets not saved) is never taken.
    assert view.split_for_describe([_summary("unsaved", parts={0: 4, 1: 4, 2: 4}, frozen=False)]) is None
    assert not view.reserves_nobody(_summary("empty", sets={"(none)": 3}))


def test_several_splits_are_taken_only_where_they_hold_the_same_people():
    a = _summary("a", parts={0: 4, 1: 4, 2: 4}, assignment_hash="same")
    b = _summary("b", subsets={"task_fit": 6, "task_select": 3, "task_evaluate": 3}, assignment_hash="same")
    c = _summary("c", parts={0: 4, 1: 4, 2: 4}, assignment_hash="other")
    assert view.split_for_describe([a, b]) == "a"
    assert view.split_for_describe([b, a]) == "b"  # the first in the dataset's order
    assert view.split_for_describe([a, c]) is None  # different people: the reader chooses


def test_a_split_already_chosen_is_kept_where_it_qualifies_and_asked_where_it_does_not():
    a = _summary("a", parts={0: 4, 1: 4, 2: 4}, assignment_hash="same")
    b = _summary("b", parts={0: 4, 1: 4, 2: 4}, assignment_hash="same")
    pre = _summary("pre", parts={0: 4, 1: 4, 2: 4}, sets={"pretrain_fit": 5, "pretrain_held_out": 12})
    assert view.split_for_describe([a, b, pre], kept="b") == "b"
    assert view.split_for_describe([a, b, pre], kept="pre") is None  # a saved experiment's split is never replaced
    assert view.split_for_describe([a, b, pre], kept=None) == "a"


def test_the_split_taken_is_said_with_its_exact_count():
    everyone = _summary("mine_v1", parts={0: 20, 1: 20, 2: 20, 3: 20, 4: 20})
    assert view.chosen_for_you_words(everyone) == (
        "Everyone in the split `mine_v1` is put in clusters: 100 people, so it is chosen for you.")


def test_two_frozen_splits_holding_the_same_people_share_a_membership_hash(tmp_path):
    """The rule's "same people" is ``splits.assignment_hash``, read into each summary from its frozen file."""
    from riseup.preprocessing.outcomes import split_files

    frame = pd.DataFrame({"participant_id": pd.array(["a", "b", "c"], dtype="string"),
                          "pretrain_set": pd.array(["pretrain_held_out"] * 3, dtype="string")})
    for name in ("one", "two"):
        split_files.freeze_split(tmp_path, name, frame, provenance={"strategy": "supplied"})
    split_files.freeze_split(tmp_path, "three", frame.iloc[:2], provenance={"strategy": "supplied"})
    by_name = {s.name: s for s in model_view.split_summaries(tmp_path)}
    assert by_name["one"].assignment_hash == by_name["two"].assignment_hash != by_name["three"].assignment_hash
    assert view.split_for_describe([by_name["one"], by_name["two"]]) == "one"
    assert view.split_for_describe(list(by_name.values())) is None


def test_a_chosen_split_is_said_in_a_sentence_with_exact_counts():
    sets = _summary("my_split", subsets={"task_fit": 1200, "task_select": 400, "task_evaluate": 400})
    assert view.split_facts(sets, "single_split") == (
        "`my_split` splits 2,000 people: 1,200 into the training set, 400 into the model-selection set, 400 into the "
        "evaluation set.")
    folds = _summary("mine_v1", parts={0: 4, 1: 5, 2: 4})
    assert view.split_facts(folds, "nested_cv") == "`mine_v1` deals 13 people into 3 folds of 4 to 5."
    equal = _summary("mine_v2", parts={0: 4, 1: 4, 2: 4})
    assert view.split_facts(equal, "nested_cv") == "`mine_v2` deals 12 people into 3 folds of 4."
    assert view.split_facts(equal, "descriptive") == "`mine_v2` holds 12 people, all put in clusters at once."


def _record(*, balanced_on=None, subsets=None, provenance=True) -> dict:
    """A freeze record as ``riseup.run.split`` writes it: ``provenance.balanced_on`` and the ``subsets`` source."""
    record = {"split": "s"}
    if provenance:
        record["provenance"] = {"strategy": "hash", "seed": 0}
        if balanced_on is not None:
            record["provenance"]["balanced_on"] = balanced_on
    if subsets is not None:
        record["subsets"] = subsets
    return record


_LABEL = {"labelling": "dx", "label_source_version": "sha256:0"}
_SEX = {"column": "sex", "kind": "categorical", "bins": None}
_DEFAULT = {"from": "folds", "mapping": {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}}


def test_with_its_record_a_split_says_which_folds_became_which_set_and_what_it_is_balanced_on():
    """Under Hold-out, which folds became which set, where the record made the
    sets from whole folds; under Hold-out and Nested cross-validation, what the split is balanced on, as a fact."""
    held = _summary("my_split", parts={0: 20, 1: 20, 2: 20, 3: 20, 4: 20},
                    subsets={"task_fit": 60, "task_select": 20, "task_evaluate": 20})
    record = _record(balanced_on=[_LABEL, _SEX], subsets=_DEFAULT)
    assert view.split_facts(held, "single_split", record=record) == (
        "`my_split` splits 100 people: 60 into the training set, 20 into the model-selection set, 20 into the "
        "evaluation set (fold 0 the evaluation set, fold 1 the model-selection set, the rest the training set). "
        "Balanced on `dx` and `sex`.")
    assert view.split_facts(held, "nested_cv", record=record) == (
        "`my_split` deals 100 people into 5 folds of 20. Balanced on `dx` and `sex`.")
    # Describe holds nobody out: balancing is not said there
    assert view.split_facts(held, "descriptive", record=record) == view.split_facts(held, "descriptive")
    # no record: the sentence alone, as the study's summary says it
    assert view.split_facts(held, "single_split").endswith("20 into the evaluation set.")


def test_the_folds_each_set_was_made_from_are_said_only_where_the_record_says():
    folds = {0: 4, 1: 4, 2: 4, 3: 4, 4: 4}
    assert view.folds_to_sets_words(_record(subsets=_DEFAULT), folds) == (
        "fold 0 the evaluation set, fold 1 the model-selection set, the rest the training set")
    # a mapping given at the freeze: the training set's folds named where they are not simply the rest
    other = {"from": "folds", "mapping": {"task_fit": [0, 3], "task_select": [1], "task_evaluate": [2, 4]}}
    assert view.folds_to_sets_words(_record(subsets=other), folds) == (
        "folds 2 and 4 the evaluation set, fold 1 the model-selection set, the rest the training set")
    three = {"from": "folds", "mapping": {"task_fit": [2], "task_select": [1], "task_evaluate": [0]}}
    assert view.folds_to_sets_words(_record(subsets=three), {0: 4, 1: 4, 2: 4, 3: 4}) == (
        "fold 0 the evaluation set, fold 1 the model-selection set, fold 2 the training set")
    # sets drawn by shares, or given in a file, or no record, or a split with no folds: nothing said
    for record in (_record(subsets={"from": "fractions", "fractions": {"task_fit": 0.5}}),
                   _record(subsets={"from": "supplied"}), _record(), None):
        assert view.folds_to_sets_words(record, folds) is None
    assert view.folds_to_sets_words(_record(subsets=_DEFAULT), {}) is None
    shares = _summary("shares_v1", subsets={"task_fit": 6, "task_select": 3, "task_evaluate": 3})
    assert view.split_facts(shares, "single_split", record=_record(
        balanced_on=[], subsets={"from": "fractions", "fractions": {}})) == (
        "`shares_v1` splits 12 people: 6 into the training set, 3 into the model-selection set, 3 into the "
        "evaluation set. Not balanced on any column.")


def test_what_a_split_is_balanced_on_is_said_from_its_record_and_nothing_where_it_cannot_tell():
    assert view.balanced_on_words(_record(balanced_on=[_LABEL, _SEX])) == "Balanced on `dx` and `sex`."
    assert view.balanced_on_words(_record(balanced_on=[_SEX])) == "Balanced on `sex`."
    assert view.balanced_on_words(_record(balanced_on=[])) == view.NOT_BALANCED_WORDS == "Not balanced on any column."
    # a split given in a file (``strategy: supplied``, no ``balanced_on``), saved before RISE UP recorded it, or none
    assert view.balanced_on_words({"provenance": {"strategy": "supplied", "source": "mine.csv"}}) is None
    assert view.balanced_on_words(_record(provenance=False)) is None
    assert view.balanced_on_words(None) is None


def test_a_splits_record_is_read_through_the_outcome_gate(tmp_path):
    """``riseup.run.split``'s record, read back: the folds each set was made from and what it is balanced on."""
    from riseup.preprocessing.outcomes import split_files

    frame = _split().drop(columns=["task_set"])
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance={"strategy": "hash", "balanced_on": [_SEX]})
    split_files.add_subsets(tmp_path, "mine_v1")
    record = view.read_split_record(tmp_path, "mine_v1")
    summary = next(s for s in model_view.split_summaries(tmp_path) if s.name == "mine_v1")
    assert view.split_facts(summary, "single_split", record=record) == (
        "`mine_v1` splits 6 people: 2 into the training set, 2 into the model-selection set, 2 into the evaluation "
        "set (fold 0 the evaluation set, fold 1 the model-selection set, the rest the training set). Balanced on "
        "`sex`.")
    assert view.read_split_record(tmp_path, "absent") is None


# --- the spread over a split ------------------------------------------------------------------------------------


def _split() -> pd.DataFrame:
    """Seven people: six held out from pre-training, two per fold, folds mapped whole to the three task sets; one in
    ``pretrain_fit``."""
    return pd.DataFrame({
        "participant_id": pd.array([f"p{i}" for i in range(7)], dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * 6 + ["pretrain_fit"], dtype="string"),
        "task_fold": pd.array([0, 0, 1, 1, 2, 2, None], dtype="Int64"),
        "task_set": pd.array(["task_evaluate", "task_evaluate", "task_select", "task_select", "task_fit",
                                 "task_fit", None], dtype="string"),
    })


def _labels() -> pd.DataFrame:
    """Labels per recording session: p0 holds categories a and c, c in no group; p6 is not held out from
    pre-training."""
    return pd.DataFrame({"participant_id": ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p0"],
                         "session_id": ["s1"] * 7 + ["s2"],
                         "label_state": ["a", "b", "a", "a", "a", "b", "b", "c"]})


_CLASSES = {"A": ["a"], "B": ["b"]}


def test_the_groups_spread_over_the_three_sets_under_hold_out():
    values = view.group_values(_labels(), _CLASSES)
    table = view.spread_table(_split(), values, protocol="single_split", rows=list(_CLASSES), name="group")
    assert list(table.columns) == ["Training set", "Model-selection set", "Evaluation set"]
    assert table.to_dict(orient="index") == {
        "A": {"Training set": 1, "Model-selection set": 2, "Evaluation set": 1},
        "B": {"Training set": 1, "Model-selection set": 0, "Evaluation set": 1}}
    assert view.spread_warnings(table, "single_split")[:1] == [
        "Nobody of group *B* is in the model-selection set, so the best model cannot be chosen on it, and this study "
        "would be refused when planned."]


def test_a_group_missing_from_training_or_evaluation_is_warned_in_its_own_words():
    values = view.group_values(_labels().assign(label_state=["a", "a", "a", "a", "b", "b", "b", "a"]), _CLASSES)
    table = view.spread_table(_split(), values, protocol="single_split", rows=list(_CLASSES))
    assert view.spread_warnings(table, "single_split")[:3] == [
        "Nobody of group *A* is in the training set, so no model can learn it, and this study would be refused when "
        "planned.",
        "Nobody of group *B* is in the model-selection set, so the best model cannot be chosen on it, and this study "
        "would be refused when planned.",
        "Nobody of group *B* is in the evaluation set, so the scores that compare groups cannot be measured on it, "
        "and this study would be refused when planned."]


def test_the_groups_spread_over_the_folds_under_nested_cross_validation_and_a_fold_missing_one_is_warned():
    values = view.group_values(_labels(), _CLASSES)
    table = view.spread_table(_split(), values, protocol="nested_cv", rows=list(_CLASSES), name="group")
    assert list(table.columns) == ["Fold 0", "Fold 1", "Fold 2"] and table.index.name == "group"
    assert table.loc["B"].tolist() == [1, 0, 1]
    assert view.spread_warnings(table, "nested_cv")[:1] == [
        "Group *B* has nobody in fold 1. Nested cross-validation needs every group in every fold, so this study would "
        "be refused when planned."]


def _table(columns: dict[str, list[int]]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=["patients", "healthy_control"])


def test_a_group_with_fewer_than_ten_people_in_folds_is_warned_once_naming_its_folds():
    """Nested cross-validation: one warning per group, after any refusal's, naming each fold with its count. 10 is
    RISE UP's rule of thumb, not a published threshold, so the warning says only the count and advises nothing: it
    points to step ① of the Models tab, which asks how each round chooses its model and shows how many people of each
    group one fold holds."""
    assert view.FEW_PEOPLE == 10
    table = _table({"Fold 0": [24, 8], "Fold 1": [23, 0], "Fold 2": [24, 10], "Fold 3": [24, 9]})
    warnings = view.spread_warnings(table, "nested_cv")
    assert warnings == [
        "Group *healthy_control* has nobody in fold 1. Nested cross-validation needs every group in every fold, so "
        "this study would be refused when planned.",
        "Group *healthy_control* has fewer than 10 people in fold 0 (8) and fold 3 (9). Step ① of the Models tab, "
        "which asks how each round chooses its model, shows how many people of each group one fold holds."]
    few = warnings[1]
    assert "Step ① of the Models tab" in few and "cross-validation" not in few and "unreliable" not in few
    assert "②" not in few and "fewer folds" not in few
    assert view.spread_warnings(_table({"Fold 0": [24, 10], "Fold 1": [23, 12]}), "nested_cv") == []


def test_the_public_study_design_page_states_the_few_people_number_as_a_rule_of_thumb():
    """The user guide's Study design page gives the warning's number, ``split_use.FEW_PEOPLE``, as RISE UP's rule of
    thumb; it moves with the constant."""
    from tests._docs_site import DOCS

    said = " ".join((DOCS / "user-guide" / "study-design.md").read_text(encoding="utf-8").split())
    stated = re.search(r"fewer than (\d+) people in a set or fold", said)
    assert stated is not None and int(stated.group(1)) == view.FEW_PEOPLE
    assert "rule of thumb" in said


def test_a_group_with_fewer_than_ten_people_in_a_set_is_warned_by_what_that_set_costs():
    """Hold-out: one warning per set, after any refusal's, saying what few people in that set cost."""
    table = _table({"Training set": [70, 9], "Model-selection set": [24, 1], "Evaluation set": [24, 0]})
    assert view.spread_warnings(table, "single_split") == [
        "Nobody of group *healthy_control* is in the evaluation set, so the scores that compare groups cannot be "
        "measured on it, and this study would be refused when planned.",
        "Group *healthy_control* has 9 people in the training set, fewer than 10: models learn this group from few "
        "examples. Put categories together in ②, or make a split that puts more people in that set.",
        "Group *healthy_control* has 1 person in the model-selection set, fewer than 10: the best model is chosen on "
        "few people of this group, so the choice depends heavily on who they are. Put categories together in ②, or "
        "make a split that puts more people in that set."]
    assert view.spread_warnings(table, "descriptive") == []


def test_describing_spreads_over_the_folds_else_the_three_sets_and_warns_nothing():
    values = view.group_values(_labels(), _CLASSES)
    table = view.spread_table(_split(), values, protocol="descriptive", rows=list(_CLASSES))
    assert list(table.columns) == ["Fold 0", "Fold 1", "Fold 2"] and view.spread_warnings(table, "descriptive") == []
    sets_only = _split().drop(columns="task_fold")
    assert list(view.spread_table(sets_only, values, protocol="descriptive").columns) == [
        "Training set", "Model-selection set", "Evaluation set"]
    neither = _split().drop(columns=["task_fold", "task_set"])
    assert view.spread_table(neither, values, protocol="descriptive") is None


def test_a_group_nobody_holds_is_still_a_row_and_a_category_in_no_group_is_left_out():
    values = view.group_values(_labels(), {**_CLASSES, "C": ["z"]})
    assert "c" not in set(values["value"])  # c is in no group
    table = view.spread_table(_split(), values, protocol="nested_cv", rows=["A", "B", "C"])
    assert table.loc["C"].tolist() == [0, 0, 0]


def test_a_participants_column_spreads_by_its_values_counting_a_person_once_per_value():
    people = pd.DataFrame({"participant_id": ["p0", "p0", "p1", "p2", "p6"], "session_id": ["s1", "s2", "s1", "s1",
                                                                                              "s1"],
                           "sex": ["f", "f", "m", "f", "m"], "punkte": [3.0, 9.0, 3.0, None, 4.0]})
    sex = view.spread_table(_split(), view.column_values(people, "sex"), protocol="single_split", name="sex")
    assert sex.index.name == "sex" and sex.to_dict(orient="index") == {
        "f": {"Training set": 0, "Model-selection set": 1, "Evaluation set": 1},
        "m": {"Training set": 0, "Model-selection set": 0, "Evaluation set": 1}}
    punkte = view.spread_table(_split(), view.column_values(people, "punkte"), protocol="nested_cv")
    assert punkte.index.tolist() == [3.0, 9.0] and punkte.loc[3.0].tolist() == [2, 0, 0]


# --- the spread over the people with windows in the study -------------------------------------------------------------


def _units(people: list[str], groups: list[str]) -> pd.DataFrame:
    """A study's units, one row per window: each with its person, ②'s group (``target``) and the person's fold."""
    fold_of = dict(zip(_split()["participant_id"], _split()["task_fold"]))
    return pd.DataFrame({"participant_id": pd.array(people, dtype="string"),
                         "target": pd.array(groups, dtype="string"),
                         "outer_fold": pd.array([fold_of[p] for p in people], dtype="Int64"),
                         "set_id": pd.array([pd.NA] * len(people), dtype="string")})


def test_the_people_with_windows_are_each_person_with_the_groups_their_windows_are_in():
    """One row per person and group they have a window in; without groups (a number, or no label), one per person."""
    units = _units(["p0", "p0", "p0", "p2", "p3"], ["A", "A", "B", "A", "A"])
    windows = view.people_with_windows(units, groups=True)
    assert sorted(map(tuple, windows.astype(str).to_numpy())) == [("p0", "A"), ("p0", "B"), ("p2", "A"), ("p3", "A")]
    plain = view.people_with_windows(units.assign(target=pd.array([1.5, 2.0, 3.0, 4.0, 5.0])), groups=False)
    assert sorted(plain["participant_id"]) == ["p0", "p2", "p3"] and plain["value"].isna().all()
    assert view.people_with_windows(units.drop(columns="target"), groups=True)["value"].isna().all()


def test_the_spread_over_the_windows_leaves_out_the_people_with_none_and_warns_a_group_left_with_nobody():
    """Dealt into the split, *A* has someone in every fold and *B* misses fold 1 only; p1 (*B*, fold 0) and p4 (*A*,
    fold 2) have no window in the study, so counted over the windows *A* misses fold 2 and *B* fold 0 too: the
    warnings read the counts of the people the study scores, as planning refuses them."""
    dealt = view.spread_table(_split(), view.group_values(_labels(), _CLASSES), protocol="nested_cv",
                              rows=list(_CLASSES), name="group")
    assert dealt.to_dict(orient="list") == {"Fold 0": [1, 1], "Fold 1": [2, 0], "Fold 2": [1, 1]}
    assert [w for w in view.spread_warnings(dealt, "nested_cv") if "has nobody" in w] == [
        "Group *B* has nobody in fold 1. Nested cross-validation needs every group in every fold, so this study would "
        "be refused when planned."]
    windows = view.people_with_windows(_units(["p0", "p2", "p2", "p3", "p5"], ["A", "A", "A", "A", "B"]), groups=True)
    table = view.spread_table(_split(), view.group_values(_labels(), _CLASSES, windows=windows), protocol="nested_cv",
                              rows=list(_CLASSES), name="group")
    assert table.to_dict(orient="list") == {"Fold 0": [1, 0], "Fold 1": [2, 0], "Fold 2": [0, 1]}
    assert [w for w in view.spread_warnings(table, "nested_cv") if "has nobody" in w] == [
        "Group *A* has nobody in fold 2. Nested cross-validation needs every group in every fold, so this study would "
        "be refused when planned.",
        "Group *B* has nobody in fold 0. Nested cross-validation needs every group in every fold, so this study would "
        "be refused when planned.",
        "Group *B* has nobody in fold 1. Nested cross-validation needs every group in every fold, so this study would "
        "be refused when planned."]


def test_a_person_is_counted_only_in_the_groups_their_windows_are_in():
    """p0's labels hold *A* and *B*, but every window of theirs is in *A*: over the windows, p0 is not counted in
    *B*."""
    labels = pd.concat([_labels(), pd.DataFrame({"participant_id": ["p0"], "session_id": ["s3"],
                                                 "label_state": ["b"]})], ignore_index=True)
    dealt = view.spread_table(_split(), view.group_values(labels, _CLASSES), protocol="nested_cv", rows=list(_CLASSES))
    assert dealt.loc["B", "Fold 0"] == 2
    windows = view.people_with_windows(_units(["p0", "p1"], ["A", "B"]), groups=True)
    table = view.spread_table(_split(), view.group_values(labels, _CLASSES, windows=windows), protocol="nested_cv",
                              rows=list(_CLASSES))
    assert table["Fold 0"].tolist() == [1, 1]


def test_counted_over_the_windows_the_folds_agree_with_the_librarys_class_counts():
    """The people per fold and group, counted over the windows, are the experiment's own (``tasks.units.class_counts``,
    its ``n_participants``)."""
    from riseup.models.tasks import units as task_units

    units = _units(["p0", "p0", "p1", "p2", "p3", "p3", "p5"], ["A", "A", "B", "A", "A", "A", "B"])
    counts = task_units.class_counts(units, level="participant")
    table = view.spread_table(_split(), view.people_with_windows(units, groups=True), protocol="nested_cv",
                              rows=list(_CLASSES))
    for row in counts.itertuples(index=False):
        assert table.at[row.target, view.fold_label(row.outer_fold)] == row.n_participants
    assert int(table.to_numpy().sum()) == int(counts["n_participants"].sum())


def test_a_participants_column_over_the_windows_counts_only_the_people_with_one():
    people = pd.DataFrame({"participant_id": ["p0", "p1", "p2", "p3", "p4", "p5"], "sex": ["f", "m", "f", "m", "f", "m"]})
    windows = view.people_with_windows(_units(["p0", "p2", "p5"], ["A", "A", "B"]), groups=False)
    sex = view.spread_table(_split(), view.column_values(people, "sex", windows=windows), protocol="single_split",
                            name="sex")
    assert sex.to_dict(orient="index") == {
        "f": {"Training set": 0, "Model-selection set": 1, "Evaluation set": 1},
        "m": {"Training set": 1, "Model-selection set": 0, "Evaluation set": 0}}


def test_each_spread_says_what_it_counts():
    """Before the study's windows are known, every person dealt into the split; once known, the people with windows,
    out of the split's ``pretrain_held_out`` people (p6, in ``pretrain_fit``, is never counted), and those without,
    exactly."""
    assert view.spread_caption(_split(), None) == view.SPREAD_DEALT_CAPTION == (
        "People dealt into the split; those with no usable window are included.")
    some = view.people_with_windows(_units(["p0", "p2", "p3", "p5"], ["A", "A", "A", "B"]), groups=True)
    assert view.spread_caption(_split(), some) == (
        "People with windows in this study: 4 of the 6 in the split.")
    one_out = view.people_with_windows(_units(["p0", "p1", "p2", "p3", "p5"], list("ABAAB")), groups=True)
    assert view.spread_caption(_split(), one_out) == "People with windows in this study: 5 of the 6 in the split."
    everyone = view.people_with_windows(_units([f"p{i}" for i in range(6)], list("ABAAAB")), groups=True)
    assert view.spread_caption(_split(), everyone) == "People with windows in this study: all 6 in the split."


def test_where_age_and_sex_are_handled_is_said_under_the_participants_columns():
    """Nothing adjusts here; check, balance, and compare with a model reading age
    and sex alone, which the Models tab offers (a table model's demographics, with no feature set)."""
    assert view.SPREAD_COLUMNS_CAPTION == (
        "Age, sex and other participants columns are not adjusted for here. Check their spread over the split above, "
        "balance the split on them when you make one, and on the Models tab add a model that reads age and sex alone: "
        "if the models reading the wearable data do no better, they have not shown that the wearable data add anything "
        "beyond age and sex.")
    assert view.BALANCE_LABEL.startswith("Balance the split")


def test_a_split_is_read_through_the_outcome_gate(tmp_path):
    """A split that was never frozen is refused by the gate, not read."""
    from riseup.preprocessing.outcomes import split_files

    (tmp_path / split_files.SPLITS_DIRNAME).mkdir()
    _split().to_parquet(tmp_path / split_files.SPLITS_DIRNAME / "loose.parquet")
    with pytest.raises(ValueError, match="not frozen"):
        view.read_split(tmp_path, "loose")


# --- how the people were recruited ------------------------------------------------------------------------------


def test_recruitment_is_asked_in_plain_words_and_a_marked_part_needs_a_column():
    assert view.RECRUITMENT_QUESTION == "How were the people in this dataset recruited?"
    assert view.RECRUITMENT_WORDS == {
        "none": "A number chosen for each group, as in a case-control study (for example, patients and healthy "
                "controls)",
        "all": "Drawn from the population the question is about (for example, everyone attending a clinic)",
        "column": "Only a marked part was drawn that way"}
    assert view.recruitment_options(columns=False) == ["none", "all"]
    assert view.recruitment_options(columns=True) == ["none", "all", "column"]


def test_the_first_recruitment_answer_is_worded_per_analysis_and_gives_the_same_representative():
    """A regression has no groups, a clustering compares categories; the other answers
    read right for every analysis, and every answer gives the same ``representative`` whatever its words."""
    assert view.recruitment_answers("classification") == view.RECRUITMENT_WORDS
    assert view.recruitment_answers("regression")["none"] == (
        "Across a chosen range of the number (for example, equal numbers of mild and severe cases)")
    assert view.recruitment_answers("clustering")["none"] == (
        "A number chosen for each category (for example, patients and healthy controls)")
    for analysis in ("classification", "regression", "clustering"):
        answers = view.recruitment_answers(analysis)
        assert list(answers) == ["none", "all", "column"]
        assert {k: answers[k] for k in ("all", "column")} == {k: view.RECRUITMENT_WORDS[k] for k in ("all", "column")}
    assert "group" not in view.recruitment_answers("regression")["none"] + view.recruitment_answers("clustering")[
        "none"]
    assert view.recruitment_answers(None) == view.RECRUITMENT_WORDS
    assert view.representative_of("none") == (True, None)  # unchanged: the key, not its words, gives the value


def test_the_population_answer_is_the_libraries_representative_all():
    from riseup.analysis import experiment

    assert view.POPULATION_ANSWER == experiment.REPRESENTATIVE_ALL
    assert view.representative_of(view.POPULATION_ANSWER) == (True, experiment.REPRESENTATIVE_ALL)
    assert view.recruitment_of(experiment.REPRESENTATIVE_ALL)[0] == view.POPULATION_ANSWER


def test_recruitment_gives_the_tasks_representative_unchanged_in_meaning():
    assert view.representative_of("none") == (True, None)
    assert view.representative_of("all") == (True, "all")
    assert view.representative_of("column", "site", ["clinic"]) == (
        True, {"column": "site", "values": ["clinic"]})
    assert view.representative_of("column", "site", []) == (False, None)
    assert view.representative_of(None) == (False, None)
    for value in (None, "all", {"column": "site", "values": ["clinic"]}):
        choice, column, values = view.recruitment_of(value)
        assert view.representative_of(choice, column, values) == (True, value)


def test_a_comparison_asks_the_same_question_of_its_own_label_file_with_the_same_answers():
    """A finished clustering compared with a label file on Results asks how *that* file's people were chosen,
    with ⑥'s answers for a clustering; what the answer changes is said with the words ⑥ says it, and what case-control
    shows instead."""
    assert view.COMPARISON_RECRUITMENT_QUESTION == "How were the people in `{file}` chosen?"
    assert view.comparison_recruitment_question("sex") == "How were the people in `sex` chosen?"
    shared = view.recruitment_words("clustering").split(" The scores that do not depend on it")[0]
    assert view.COMPARISON_RECRUITMENT_WORDS.startswith(shared)
    assert "cluster-score AUROC" not in view.COMPARISON_RECRUITMENT_WORDS  # a comparison reads none
    assert "odds ratios" in view.COMPARISON_RECRUITMENT_WORDS
    lowered = view.COMPARISON_RECRUITMENT_WORDS.lower() + view.COMPARISON_RECRUITMENT_QUESTION.lower()
    assert not [b for b in _BANNED if b in lowered] and "—" not in lowered


def test_what_recruitment_changes_is_said_per_analysis_naming_the_libraries_metrics():
    """The scores named are the registry's prevalence- and spread-dependent ones."""
    from riseup.analysis.metrics import registry

    registry._load()
    words = {key: view.recruitment_words(key) for key in ("classification", "clustering", "regression")}
    assert words["classification"].startswith("Some scores depend on how common each group is among the people "
                                              "evaluated: log loss, and with two groups the area under the "
                                              "precision-recall curve (AUPRC) and the Brier score.")
    assert "with the first answer, they are not computed at all" in words["classification"]
    assert words["classification"].endswith(
        "With two groups, the scores that need a cut-off between them are computed once the Models tab says where the "
        "cut-off comes from: sensitivity, specificity, balanced accuracy and the false-positive and false-negative "
        "rates always, and accuracy, precision and F1, which depend on how common each group is too, only for people "
        "drawn from the population. With more than two groups, each result is placed in its most likely group and "
        "scored there: balanced accuracy always, and accuracy, F1 and precision (the last two averaged over the "
        "groups) only for people drawn from the population.")
    assert words["clustering"].startswith("Two comparisons with your labels depend on how common each category is: "
                                          "the adjusted mutual information (AMI), the main one, and the adjusted "
                                          "Rand index (ARI).")
    assert "with the first answer, they are not computed at all" in words["clustering"]
    assert words["regression"].startswith("Two scores depend on how widely the numbers spread among the people "
                                          "evaluated: R² and skill (the share of the trivial baseline's error the "
                                          "model removes).")
    assert view.recruitment_words("ranking") is None
    dependent = {(m.name, kind) for (kind, _), m in registry._REGISTRY.items()
                 if m.prevalence_dependent or m.spread_dependent}
    names = {name for name, _ in dependent}
    assert names == {"accuracy", "f1", "f1_macro", "precision", "precision_macro", "auprc", "brier", "log_loss",
                     "ari", "ami", "r2", "skill"}


# --- the dataset's splits, and what a new one would save ---------------------------------------------------------


def test_the_splits_are_listed_in_the_pages_words():
    rows = view.splits_table([
        _summary("mine_v1", parts={0: 4, 1: 4, 2: 4}, subsets={"task_fit": 4, "task_select": 4, "task_evaluate": 4}),
        _summary("old", parts={0: 6, 1: 6, 2: 6}, subsets={"task_fit": 6, "task_select": 6, "task_evaluate": 6},
                 frozen=False),
        _summary("bad", problem="changed")])
    assert list(rows[0]) == ["split", "people", "folds", "sets", "how", "note"]
    assert rows[0]["sets"] == "training set: 4, model-selection set: 4, evaluation set: 4" and rows[0]["note"] == ""
    assert rows[1]["note"] == "⚠️ its three sets are not saved yet"
    assert rows[2]["note"] == "⚠️ changed"


def test_a_check_says_what_it_would_save_with_the_three_sets_named():
    outcome = {"n_participants": 12, "sets": {"pretrain_fit": 0, "pretrain_select": 0, "pretrain_held_out": 12}, "n_excluded": 1,
               "parts": {"0": 4, "1": 4, "2": 4}, "subsets": {"task_fit": 4, "task_select": 4, "task_evaluate": 4},
               "balance": [{"source": "z", "stratum": "a", "where": "0", "n_participants": 2},
                           {"source": "z", "stratum": "a", "where": "1", "n_participants": 2},
                           {"source": "z", "stratum": "b", "where": "0", "n_participants": 2},
                           {"source": "z", "stratum": "b", "where": "1", "n_participants": 2}],
               "warnings": ["a warning, in the runner's words"]}
    balance = view.balance_of(outcome)
    assert balance.save == "**What it would save:** 12 people, all dealt into the 3 folds."
    assert balance.notes == ("1 person has no value to balance on and is in no set.",)
    assert balance.folds == "People per fold: fold 0: 4, fold 1: 4, fold 2: 4"
    assert balance.sets == "People per set: training set: 4, model-selection set: 4, evaluation set: 4"
    ((line, table),) = balance.tables
    assert line == "Balance on **z** (people in each fold):"
    assert list(table.columns) == ["Fold 0", "Fold 1"] and table.index.name == "category"
    assert balance.warnings == ("a warning, in the runner's words",)
    by_shares = view.balance_of({**outcome, "parts": {}, "balance": [
        {"source": "z", "stratum": "a", "where": "task_fit", "n_participants": 3}]})
    assert by_shares.folds is None and list(by_shares.tables[0][1].columns) == ["Training set"]
    assert by_shares.tables[0][0] == "Balance on **z** (people in each set):"
    assert by_shares.save == "**What it would save:** 12 people, all split into the three sets."
    # Only a split made elsewhere reserves people for pre-training: they are said to be kept out, and nothing is said
    # of them where there are none.
    reserving = view.balance_of({**outcome, "sets": {"pretrain_fit": 3, "pretrain_select": 1, "pretrain_held_out": 8}})
    assert reserving.save == ("**What it would save:** 12 people: 8 dealt into the 3 folds. 4 people are kept out of "
                              "every study designed here.")
    one = view.balance_of({**outcome, "sets": {"pretrain_fit": 1, "pretrain_select": 0, "pretrain_held_out": 11}})
    assert one.save == ("**What it would save:** 12 people: 11 dealt into the 3 folds. 1 person is kept out of every "
                        "study designed here.")
    unplaced = view.balance_of({**outcome, "sets": {"pretrain_fit": 0, "pretrain_select": 0, "pretrain_held_out": 11}})
    assert unplaced.save == "**What it would save:** 12 people: 11 dealt into the 3 folds."
    for save in (balance.save, by_shares.save, reserving.save, one.save, unplaced.save):
        assert not any(word in save.lower() for word in ("pre-training", "reserve", "runner")), save


def test_a_checks_warnings_are_worded_from_their_facts_in_the_pages_vocabulary():
    """``riseup.run.split`` keeps each warning's facts beside its text; the page words them, every count kept, with
    none of the runner's words (stratum, part, participant)."""
    stratum = {"text": "stratum 'a + b | female' holds 3 participant(s), fewer than the 5 parts: ...",
               "kind": "stratum", "values": [{"name": "status", "value": "a + b"}, {"name": "sex", "value": "female"}],
               "size": 3, "places": "parts", "of": 5, "missed": [3, 4]}
    one = {**stratum, "values": [{"name": "sex", "value": "x"}], "size": 1, "missed": [1, 2, 3, 4]}
    by_shares = {**stratum, "places": "subsets", "of": 3, "missed": ["task_evaluate"]}
    category = {"text": "state 'c' ...", "kind": "category", "label_file": "status", "category": "c", "size": 2,
                "places": "parts", "of": 3, "missed": [2], "missed_sets": ["task_select"]}
    elsewhere = {"text": "2 participant(s) of the file ...", "kind": "not_in_dataset", "size": 2,
                 "places": ["parts", "subsets"]}
    unknown = {"text": "something new, in the runner's words", "kind": "new"}
    balance = view.balance_of({"n_participants": 5, "sets": {"pretrain_held_out": 5}, "warnings": ["ignored"],
                               "warning_facts": [stratum, one, by_shares, category, elsewhere,
                                                 {**elsewhere, "places": []}, unknown]})
    assert balance.warnings == (
        "Only 3 people have status a + b and sex female, fewer than the 5 folds: folds 3 and 4 have none.",
        "Only 1 person has sex x, fewer than the 5 folds: folds 1, 2, 3 and 4 have none.",
        "3 people have status a + b and sex female, and the evaluation set has none.",
        "Only 2 people have the category c of status, fewer than the 3 folds: fold 2 has none, and so the "
        "model-selection set has none. An analysis that keeps c as a group of its own is refused before it runs.",
        "2 people of the file who are not in this dataset are counted in the folds and sets shown, so a fold or set "
        "may hold fewer people here than it shows: an analysis refuses one that misses a group.",
        "something new, in the runner's words")
    for words in balance.warnings[:-1]:
        assert not any(term in words for term in ("stratum", "part", "participant")), words
    # Where the balance names the sources (``labels/status.parquet``, then the column ``sex``), a label file's value
    # is each person's every category in it, and said so after the column's: ② counts the people holding a
    # category at some label, so the stratum's people are fewer, and the words say why.
    named = view.balance_of({"n_participants": 5, "sets": {"pretrain_held_out": 5}, "warning_facts": [stratum, one,
                                                                                                       by_shares],
                             "balance": [{"source": "labels/status.parquet", "stratum": "a + b", "where": "0",
                                          "n_participants": 3},
                                         {"source": "sex", "stratum": "female", "where": "0", "n_participants": 3},
                                         {"source": "labels/status.parquet", "stratum": "a + b",
                                          "where": "task_fit", "n_participants": 3}]})
    assert named.warnings == (
        "Only 3 people have sex female and status a + b (no other category in any of their labels), fewer than the "
        "5 folds: folds 3 and 4 have none.",
        # one value where the balance names two sources: which is the label file's is not known, so said as it is
        "Only 1 person has sex x, fewer than the 5 folds: folds 1, 2, 3 and 4 have none.",
        "3 people have sex female and status a + b (no other category in any of their labels), and the evaluation "
        "set has none.")


def test_the_new_split_forms_words_are_plain():
    """The expander is titled for the splits it lists too (L-F14); balancing on the study's
    label file is said to be the usual choice (S-F16); a split by site or by period is a file of one's own (S-F15);
    and a form says what the new split still needs, "Still to choose" being the study's line alone (L-F9)."""
    assert view.NEW_LABEL == "See this dataset's splits, or make a new one"
    assert view.SAVED_WORDS == "the split is saved; it is listed above."
    assert view.BALANCE_CAPTION.endswith("Balancing on the label file your study uses is the usual choice: it keeps "
                                         "every group in every fold where its numbers allow.")
    assert view.FILE_CAPTION.endswith("A split by site or by period (each site its own fold, say) is made this way: "
                                      "give each person's fold in the file.")
    assert view.still_needs_words(["a name", "the number of folds"]) == (
        "The new split still needs: a name, the number of folds.")
    assert view.still_needs_words(["the three shares"]) == "The new split still needs: the three shares."


def test_the_draws_unasked_settings_are_the_runners_recorded_defaults():
    """:data:`DEFAULTS_CAPTION` says seed 0, ``riseup.run.split``'s default; its others hold everyone out of
    pre-training (``pretrain_held_out``) and reserve nobody for it, so the page says nothing of anyone kept out."""
    from riseup.run import split as split_runner

    defaults = split_runner.DRAW_DEFAULTS
    assert (defaults["seed"], defaults["pretrain_held_out_fraction"], defaults["pretrain_select_fraction"]) == (0, 1.0, 0.0)
    assert view.DEFAULTS_CAPTION == ("Every setting not asked here keeps RISE UP's default (seed 0), which the split "
                                     "records.")


def _pane_words() -> list[str]:
    return [view.INTRO, view.FOLDS_AND_SETS_WORDS, view.DESIGN_QUESTION, *view.DESIGN_WORDS.values(),
            *view.DESIGN_CAPTIONS.values(),
            view.PLAIN_CV_WORDS, view.CLUSTERS_HELD_OUT_WORDS,
            view.sketch_caption(n_people=20, n_folds=5, nested=True), view.SPLIT_LABEL, view.SPLIT_PLACEHOLDER,
            view.NO_SPLIT_WORDS, view.EVERYONE_WORDS, view.CHOSEN_FOR_YOU_WORDS, view.SPREAD_HEADING,
            view.SPREAD_COLUMNS_LABEL, view.SPREAD_COLUMNS_CAPTION, view.SPREAD_DEALT_CAPTION,
            view.spread_caption(_split(), view.people_with_windows(_units(["p0"], ["A"]), groups=True)),
            *view._HOLD_OUT_WARNINGS.values(), view._NESTED_WARNING,
            view.uncertainty_words("clustering"), view._HOLD_OUT_FEW_WARNING, *view._HOLD_OUT_FEW.values(), view._NESTED_FEW_WARNING,
            view.RECRUITMENT_QUESTION, *view.RECRUITMENT_WORDS.values(), view.RECRUITMENT_COLUMN_LABEL,
            *(w for a in ("regression", "clustering") for w in view.recruitment_answers(a).values()),
            view.BALANCED_ON_WORDS, view.NOT_BALANCED_WORDS, view.STILL_NEEDS_WORDS,
            view.split_facts(_summary("s", parts={0: 2, 1: 2, 2: 2}, subsets={"task_fit": 2, "task_select": 2,
                                                                                 "task_evaluate": 2}),
                             "single_split", record=_record(balanced_on=[_LABEL], subsets=_DEFAULT)),
            view.RECRUITMENT_VALUES_LABEL, *(view.recruitment_words(a) for a in ("classification", "clustering",
                                                                                 "regression")),
            view.NEW_LABEL, view.NO_SPLITS_WORDS, view.NOT_SAVED_NOTE, view.NEW_HEADING, view.OWN_FILE_LINK,
            view.NAME_LABEL, view.NAME_HELP, view.FOLDS_LABEL, view.FOLDS_CAPTION, view.SHARES_LABEL,
            *view.SHARE_LABELS.values(), view.BALANCE_LABEL, view.BALANCE_CAPTION, view.BALANCE_TABLE_LINE,
            view.DEFAULTS_CAPTION, view.CHECK_LABEL, view.CHECK_HELP, view.CHECK_FIRST_DRAW_WORDS, view.SAVE_LABEL,
            view.REPLACE_LABEL, view.REPLACE_HELP, view.SAVED_WORDS, view.FILE_CAPTION, view.CHECK_FIRST_FILE_WORDS,
            *view.PLACE_WORDS.values(), model_view.OWN_SPLIT_FILE_WORDS]


def test_no_word_of_the_pane_holds_an_em_dash_or_a_banned_word():
    words = _pane_words()
    assert not [w for w in words if "\u2014" in w]
    lowered = " ".join(words).lower()
    assert not [b for b in _BANNED if b in lowered]
    # "model selection" is always said in full.
    assert "selection" not in lowered.replace("model selection", "").replace("model-selection", "")


def test_no_word_of_the_pane_says_pre_training_or_runner():
    """① never lists pre-training, so ⑤ never names it, nor the code's *runner*."""
    lowered = " ".join(_pane_words()).lower()
    for word in ("pre-training", "pretraining", "runner", "reserve"):
        assert word not in lowered, word


def test_the_pane_says_split_folds_and_sets_never_allocation_part_or_group_for_them():
    """*split*, *folds*, the *training*, *model-selection* and *evaluation sets*; a *group* is
    only ever ②'s (in a spread warning, a recruitment answer, the scores that compare groups)."""
    import re

    lowered = " ".join(_pane_words()).lower()
    assert "allocat" not in lowered
    assert not re.search(r"\bparts?\b", lowered.replace("a marked part", ""))
    for phrase in ("training group", "model-selection group", "evaluation group", "three groups", "in turn"):
        assert phrase not in lowered, phrase


def test_what_recruitment_says_is_reported_is_what_a_composed_study_reports():
    """⑥'s words hold to what a study designed here reports: of the scores
    reading a model's scores, the prevalence-dependent ones only for a representative sample, so none with the first
    answer ("none"), the area under the ROC curve always; with two groups and a cut-off from the Models tab, the
    scores at it, those depending on how common each group is again only for a representative sample; with none, no
    score reading decisions."""
    from riseup.analysis.metrics import get_metric, registry
    from riseup.experiments import compose

    unit = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}

    def task(representative):
        return compose.task_dict(labelling="z", labelling_mode="session", level="participant", unit=unit,
                                 split="mine_v1", target_kind="classes", classes={"a": ["a"], "b": ["b"]},
                                 positive_class="b", representative=representative)

    answers = (("none", None), ("all", "all"))
    by_answer = {answer: set(compose.reported_metrics(task(value), {})) for answer, value in answers}
    decisions = {n for n in registry.metric_names("binary") if get_metric(n, "binary").reads == registry.DECISIONS}
    assert decisions and not decisions & (by_answer["none"] | by_answer["all"])
    assert by_answer["none"] == {"auroc"}
    assert by_answer["all"] == {"auroc", "auprc", "brier", "log_loss"}
    policy = {"policy": "train_prevalence"}
    with_cutoff = {answer: set(compose.reported_metrics(task(value), {}, threshold_policy=policy)) - by_answer[answer]
                   for answer, value in answers}
    assert with_cutoff["none"] == {"recall", "specificity", "balanced_accuracy", "fpr", "fnr"}
    assert with_cutoff["all"] == decisions == with_cutoff["none"] | {"accuracy", "precision", "f1"}
    assert all(get_metric(n, "binary").prevalence_dependent for n in ("accuracy", "precision", "f1"))
    for name in ("sensitivity", "specificity", "balanced accuracy", "false-positive", "false-negative", "accuracy",
                 "precision", "F1", "AUPRC", "Brier", "log loss", "ROC", "Models tab"):
        assert name in view.recruitment_words("classification"), name
