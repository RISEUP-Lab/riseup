"""``riseup.viz.views.results``: the Results tab's words and layouts, from plain data (no file, no model).

- The people holding more than one label are counted beside the result from the record's own
  ``several_states``, for a record that has one and one
  that has none; a clustering with no labelling has nothing to count.
- A ROC curve is drawn for the positive class, or for every class of a multiclass task.
- The table of every model tried names a model by its name in its experiment, a permutation control by its own,
  with the other names the model was tried under beside it.
- A permutation control is one row of each results table, its draws' mean; a trial shows the settings it tried.
- Each metric's heading says on whom it was read, which way is better, and whether it chose.
- Every metric the tab names is named in the page's words, a per-group AUROC with its group, never by the registry's
  name: in its heading, the tables, the choice and its ties and the trials.
- A clustering's agreement table names the pooled reading under ``nested_cv``.
- A Describe clustering's label-free criteria are one row per model with the number of clusters typed for it, said
  to read no label and each with its better direction; any other clustering's table is as it was.
- The tab shows experiments only: nothing points to a model applied to the dataset.
- The module imports neither ``models``, ``analysis`` nor ``experiments``.
"""

from __future__ import annotations

import ast
import json
import inspect

import numpy as np
import pandas as pd
import pytest

from riseup.viz.views import results as rv


def _record(**fields) -> dict:
    units = {"task_spec": {"labelling": "mood", "level": "session"}, "classes": ["unwell", "well"],
             "task_kind": "binary"}
    units.update(fields.pop("units", {}))
    return {"spec": {"task_spec": {"positive_class": "unwell"}, "selection": {"metric": "auroc"},
                     "metrics": {"report": ["auroc", "brier"]}}, "units": units, **fields}


def _several(n: int = 3, of: int = 36, kind: str = "classes") -> dict:
    held = ["unwell", "well"] if kind == "classes" else [1.0, 2.0]
    return {"target_kind": kind, "level": "session", "n_people": of, "n_in_several_states": n, "warning": "w",
            "people": [{"participant_id": f"p{i}", "n_keys": 2, "held": held} for i in range(n)]}


# --- the count beside the result ---------------------------------------------------------------------------


def test_a_record_with_people_in_several_states_counts_them_beside_the_result():
    words = rv.several_labels_words(_record(several_states=_several(3, 36)))
    assert words.startswith("**People holding more than one label**: 3 of the 36 people in this analysis.")
    assert "kept" in words and "listed below" in words


def test_a_value_target_counts_values_not_labels():
    words = rv.several_labels_words(_record(several_states=_several(1, 1200, kind="value"),
                                            units={"target_kind": "value"}))
    assert words.startswith("**People holding more than one value**: 1 of the 1,200 people")


def test_a_record_without_several_states_says_nobody_holds_more_than_one():
    assert rv.several_labels_words(_record()) == (
        "**People holding more than one label**: none; everyone in this analysis holds one throughout.")


def test_a_task_with_no_labelling_has_nothing_to_count():
    assert rv.several_labels_words(_record(units={"task_spec": {"labelling": None}})) is None


# --- (b), (c): the judgements moved out of the tab ----------------------------------------------------------


def test_a_roc_is_drawn_for_the_positive_class_or_for_every_class():
    assert rv.roc_classes(_record()) == ["unwell"]
    multiclass = _record(units={"classes": ["a", "b", "c"]})
    multiclass["spec"]["task_spec"] = {"positive_class": None}
    assert rv.roc_classes(multiclass) == ["a", "b", "c"]
    assert rv.positive_class(multiclass) is None


def test_the_calibration_curve_starts_inside_its_own_bounds():
    low, high = rv.CALIBRATION_BIN_RANGE
    assert low <= rv.CALIBRATION_BINS <= high and rv.CALIBRATION_STRATEGY == "quantile"


def _task(**columns) -> pd.DataFrame:
    base = {"learner": ["learner-hgb-0123456789abcdef", "learner-dummy_prior-0123456789abcdef",
                        "learner-logreg-fedcba9876543210"],
            "model": ["hgb", "dummy_prior", "logreg"], "rung": ["hgb", "dummy_prior", "logreg_permuted"],
            "role": ["learner", "reference", "control"], "protocol": "single_split", "target": "auroc",
            "score": [0.8, 0.5, 0.49], "n_settings": [4, 1, 1], "analysis_id": "ex-1",
            "chosen_overall": [True, False, False]}
    base.update(columns)
    return pd.DataFrame(base)


def test_a_model_is_named_as_the_rest_of_the_page_names_it():
    shown = rv.task_table(_task())
    # Its name in its experiment, never its registry key: a permutation control is never named as its model.
    assert shown["model"].tolist() == ["hgb", "dummy_prior", "logreg_permuted"]
    assert shown["chosen by"].tolist() == ["area under the ROC curve (AUROC)"] * 3
    assert shown["is"].tolist() == ["model", "trivial baseline", "permutation control"]
    assert shown["its winner"].tolist() == ["yes", "", ""]
    assert shown["design"].tolist() == ["Hold-out"] * 3  # Study design's name for it, never single_split
    assert rv.ALSO_TRIED_COLUMN not in shown.columns  # nothing tried under another name: no column
    clusters = rv.task_table(_task(model=["gaussian_mixture", "dummy_cluster", "kmeans"],
                                   rung=["gmm", "floor", "kmeans"], role=["learner", "reference", "learner"]))
    assert clusters["model"].tolist() == ["gmm", "floor", "kmeans"]


def test_a_model_tried_under_other_names_is_one_row_saying_them():
    """One learner is one row of the task view: a second experiment's ``hgb_random`` is the same model reading
    the same data as ``hgb``, its settings counted in hgb's row, and the row says the other name."""
    hgb = "learner-hgb-0123456789abcdef"
    records = {
        "ex-1": {"overall_choice": {"rungs": {"hgb": {"learner": hgb}, "dummy_prior": {"learner": "learner-d"}}}},
        "ex-2": {"overall_choice": {"rungs": {"hgb_random": {"learner": hgb},
                                              "dummy_prior": {"learner": "learner-d"}}}},
        "ex-3": {"described": {"kmeans": {"learner": "learner-k"}}},
    }
    tried = rv.tried_as(records)
    assert tried[hgb] == [("ex-1", "hgb"), ("ex-2", "hgb_random")]
    assert tried["learner-k"] == [("ex-3", "kmeans")]
    shown = rv.task_table(_task(learner=[hgb, "learner-d", "learner-c"]), tried=tried)
    assert shown.columns[1] == rv.ALSO_TRIED_COLUMN
    assert shown[rv.ALSO_TRIED_COLUMN].tolist() == ["hgb_random (ex-2)", "dummy_prior (ex-2)", ""]
    assert "settings tried" in rv.TASK_TABLE_WORDS and rv.ALSO_TRIED_COLUMN in rv.TASK_TABLE_WORDS



def test_the_experiment_a_model_was_tried_in_is_said_by_its_name_not_its_id():
    experiments = {"ex-1": "tell-cases-from-controls", "ex-2": "spot-mood-episodes"}
    shown = rv.task_table(_task(), experiments=experiments)
    assert set(shown["in experiment"]) == {"tell-cases-from-controls"}
    assert rv.task_shown(shown)[1].startswith("Every model here was tried in experiment `tell-cases-from-controls`")
    hgb = "learner-hgb-0123456789abcdef"
    tried = {hgb: [("ex-1", "hgb"), ("ex-2", "hgb_random")]}
    also = rv.task_table(_task(), tried=tried, experiments=experiments)[rv.ALSO_TRIED_COLUMN].tolist()
    assert also[0] == "hgb_random (spot-mood-episodes)"
    assert rv.task_table(_task())["in experiment"].tolist() == ["ex-1"] * 3  # no name given: its id


def test_a_novelty_experiments_winner_is_marked_with_its_across_detectors_label():
    """The label a caller hands in, by experiment id, for a novelty experiment follows its winner's mark; another
    experiment's winner on the same table, and every row with no label given, read as before."""
    label = "across detectors, while each detector is read on its own choice"
    task = _task(analysis_id=["ex-1", "ex-1", "ex-2"], chosen_overall=[True, False, True])
    assert rv.task_table(task, across_detectors={"ex-1": label})["its winner"].tolist() == [
        "yes (across detectors, while each detector is read on its own choice)", "", "yes"]
    assert rv.task_table(task)["its winner"].tolist() == ["yes", "", "yes"]
    assert rv.task_table(task, across_detectors={})["its winner"].tolist() == ["yes", "", "yes"]

def test_an_experiment_that_chose_no_model_is_listed_saying_so():
    view = pd.DataFrame({"analysis_id": ["ex-1", "ex-2"], "protocol": ["nested_cv", "descriptive"],
                         "inner": ["holdout", None], "chosen": [pd.NA, None]}).astype({"chosen": "string"})
    assert rv.experiment_label(view, "ex-1") == (
        "ex-1: Nested cross-validation, each round choosing on the next fold, no model chosen overall")
    assert rv.experiment_label(view, "ex-2") == "ex-2: Describe, choosing nothing: it describes"
    assert "<NA>" not in rv.experiment_label(view, "ex-1") and "None" not in rv.experiment_label(view, "ex-2")


def test_an_experiment_is_listed_by_its_design_and_how_its_rounds_chose_in_words():
    view = pd.DataFrame({"analysis_id": ["ex-1", "ex-2", "ex-3"], "protocol": ["nested_cv", "single_split", "x"],
                         "inner": ["holdout", None, None], "chosen": ["logreg", "hgb", "a"]})
    assert rv.experiment_label(view, "ex-1") == (
        "ex-1: Nested cross-validation, each round choosing on the next fold, chose logreg")
    assert rv.experiment_label(view, "ex-2") == "ex-2: Hold-out, chose hgb"
    assert rv.experiment_label(view, "ex-3") == "ex-3: x, chose a"  # a protocol no design names, as recorded


def test_a_novelty_experiments_choice_is_listed_with_its_across_detectors_label():
    """The label a caller hands in for a novelty experiment follows what it chose; an experiment that chose nothing
    says so, label or not."""
    view = pd.DataFrame({"analysis_id": ["ex-1", "ex-2"], "protocol": ["single_split", "single_split"],
                         "inner": [None, None], "chosen": ["median", pd.NA]}).astype({"chosen": "string"})
    label = "across detectors, while each detector is read on its own choice"
    assert rv.experiment_label(view, "ex-1", across_detectors=label) == (
        "ex-1: Hold-out, chose median (across detectors, while each detector is read on its own choice)")
    assert rv.experiment_label(view, "ex-2", across_detectors=label) == "ex-2: Hold-out, no model chosen overall"
    assert rv.experiment_label(view, "ex-1", across_detectors=None) == "ex-1: Hold-out, chose median"



def test_an_experiment_is_listed_by_the_name_it_was_saved_under_where_one_is_given():
    view = pd.DataFrame({"analysis_id": ["ex-1"], "protocol": ["nested_cv"], "inner": ["cv"], "chosen": ["logreg"]})
    assert rv.experiment_label(view, "ex-1", name="tell-cases-from-controls") == (
        "tell-cases-from-controls: Nested cross-validation, each round choosing by cross-validation over the "
        "remaining folds, chose logreg")

def test_each_metrics_heading_says_whom_which_way_and_whether_it_chose():
    assert rv.metric_heading("auroc", on_everyone=True, greater_is_better=True, is_selection=True) == (
        "**Results on area under the ROC curve (AUROC)**: everyone scored; higher is better; the choice was made on "
        "it (on the model-selection set).")
    assert rv.metric_heading("brier", on_everyone=False, greater_is_better=False, is_selection=False) == (
        "**Results on Brier score**: the representative people; lower is better.")
    assert "neither direction is better" in rv.metric_heading("mean_error", on_everyone=None,
                                                             greater_is_better=None, is_selection=False)


def test_a_model_a_score_has_no_value_for_is_named_with_its_folds():
    assert rv.undefined_words({}) is None
    assert rv.undefined_words({"dummy_prior": 5, "logreg": 1}) == (
        "No value for dummy_prior (in 5 folds) and logreg (in 1 fold): the score is undefined there, for example "
        "precision where nobody is placed in some group, and no number stands in for it.")
    assert rv.metric_heading("precision_macro", on_everyone=None, greater_is_better=True, is_selection=False) == (
        "**Results on precision (averaged over the groups)**: no model has a value; higher is better.")


def test_the_scores_computed_at_a_cut_off_are_named_in_words():
    """Every metric counting the results placed in each group has its words (a binary one computed at a threshold, a
    multiclass one at each result's most likely group)."""
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.metrics.registry import DECISIONS, metric_names

    at_a_cut_off = {n for n in metric_names("binary") if get_metric(n, "binary").needs_threshold}
    most_likely = {n for n in metric_names("multiclass") if get_metric(n, "multiclass").reads == DECISIONS}
    assert set(rv.SCORE_NAMES) == at_a_cut_off | most_likely
    assert rv.score_name("recall") == "sensitivity (recall)" and rv.score_name("auroc") == "auroc"
    assert rv.score_name("f1_macro") == "F1 (averaged over the groups)"
    assert rv.metric_name("precision_macro") == "precision (averaged over the groups)"
    assert rv.metric_heading("recall", on_everyone=True, greater_is_better=True, is_selection=False) == (
        "**Results on sensitivity (recall)**: everyone scored; higher is better.")
    rows = pd.DataFrame({"rung": ["hgb"], "role": ["learner"], "choice": ["chosen"], "task_set": [None],
                         "value": [0.7], "ci_low": [0.6], "ci_high": [0.8], "n_participants": [24]})
    headline = rv.headline_table(rows, "fpr")
    assert "false-positive rate" in headline.columns
    assert list(headline.columns[:3]) == ["best", "model", "is"] and headline["model"].tolist() == ["hgb"]


def test_every_metric_the_tab_can_report_has_a_name_in_the_pages_words():
    """Every metric a two-group, many-group, number or clustering task reports (the registry's; a per-group one for
    each group) is named in words, never by its registry name. A novelty experiment is not
    read on this tab."""
    from riseup.analysis.metrics import registry
    from riseup.viz.views import model as model_view

    named = set(rv.METRIC_NAMES) | set(rv.SCORE_NAMES) | set(model_view.CRITERIA_WORDS)
    for kind in ("binary", "multiclass", "regression", "clustering"):
        for name in registry.metric_names(kind):
            family, _, group = name.partition(registry.ONE_VS_REST_SEPARATOR)
            assert (family in rv.PER_GROUP_NAMES) if group else (name in named), (
                f"{name!r} ({kind}) reaches the page by its registry name")
    assert rv.ONE_VS_REST_SEPARATOR == registry.ONE_VS_REST_SEPARATOR
    registry._load()
    assert set(rv.PER_GROUP_NAMES) == set(registry._ONE_VS_REST)


def test_a_per_group_auroc_is_named_with_its_group():
    name = f"auroc_ovr{rv.ONE_VS_REST_SEPARATOR}mild"
    assert rv.metric_name(name) == "area under the ROC curve (AUROC), mild against the rest"
    assert rv.metric_name(name, markdown=True) == "area under the ROC curve (AUROC), *mild* against the rest"
    assert rv.metric_heading(name, on_everyone=True, greater_is_better=True, is_selection=False) == (
        "**Results on area under the ROC curve (AUROC), *mild* against the rest**: everyone scored; higher is better.")
    rows = pd.DataFrame({"rung": ["hgb"], "role": ["learner"], "choice": ["chosen"], "task_set": ["task_evaluate"],
                         "value": [0.7], "ci_low": [0.6], "ci_high": [0.8], "n_participants": [24]})
    assert "area under the ROC curve (AUROC), mild against the rest" in rv.headline_table(rows, name).columns
    assert rv.metric_name("auroc_ovr_macro").endswith("averaged over the groups")  # not read as a per-group one


def test_the_choice_and_its_ties_name_the_score_in_the_pages_words():
    """The choice's sentence names its score in words, and the record's own sentences on a tie
    (``analysis.leaderboard.overall_choice``'s ``says``) do too; every other word stays the record's."""
    from riseup.analysis import leaderboard

    def draw(scores, *, greater_is_better, seed):
        best = max(scores) if greater_is_better else min(scores)
        tied = tuple(i for i, v in enumerate(scores) if v == best)
        return tied[0], tied

    rungs = {"a": {"role": "learner", "model": "logreg", "competes": True, "seeds": ["a"]},
             "floor": {"role": "reference", "model": "dummy_prior", "competes": True, "seeds": ["floor"]}}
    rows = [{"rung": r, "outer_round": 0, "score": 0.2, "status": "ok", "reason": None, "setting": "0" * 16,
             "learner": f"learner-{r}", "task": "task-t-" + "0" * 16} for r in ("a", "floor")]
    choice = leaderboard.overall_choice(rows, rungs=rungs, target={"name": "brier", "level": "person",
                                                                   "greater_is_better": False},
                                        protocol="single_split", seed=0, draw=draw, selection_data="task_select")
    said = rv.choice_says(choice)
    assert said == ["a, floor tied on the model-selection set, at Brier score 0.2; a was drawn at random, with the "
                    "experiment's seed (0)."]
    assert not any("brier" in line for line in said)
    # The record's line on there being no permutation control is said under the results instead.
    assert any(line.startswith("no permutation control was run") for line in choice["says"])
    assert rv.choice_words(choice) == (
        f"**The choice**: {choice['chosen']} was chosen, on the model-selection set, where its Brier score was 0.200, "
        "among a, floor.")
    assert rv.choice_says({"says": ["nothing was chosen"]}) == ["nothing was chosen"]  # unknown: as recorded
    # A novelty experiment's choice is across detectors: its label, handed in, follows the model's name; given none,
    # the words are as above.
    label = "across detectors, while each detector is read on its own choice"
    assert rv.choice_words(choice, across_detectors=label) == (
        f"**The choice**: {choice['chosen']} (across detectors, while each detector is read on its own choice) was "
        "chosen, on the model-selection set, where its Brier score was 0.200, among a, floor.")
    assert rv.choice_words(choice, across_detectors=None) == rv.choice_words(choice)


def _nested_choice(scores: dict, *, rungs: dict | None = None, inner: str = "holdout", name: str = "auroc",
                   greater: bool = True) -> dict:
    """``analysis.leaderboard.overall_choice`` under ``nested_cv``, over ``scores`` (rung -> one score per round, a
    ``None`` a round it could not be scored in), with the experiments' own words for what it chose on."""
    from riseup.analysis import leaderboard
    from riseup.experiments import pipeline
    from riseup.models import search

    rungs = rungs or {r: {"role": "reference" if r.startswith("dummy") else "learner",
                          "model": r if r.startswith("dummy") else "logreg", "competes": True, "seeds": [r]}
                      for r in scores}
    rows = [{"rung": r, "outer_round": k, "score": v, "status": "ok" if v is not None else "failed",
             "reason": None if v is not None else "its model-selection fold held one group", "setting": "0" * 16,
             "learner": f"learner-{r}", "task": "task-t-" + "0" * 16}
            for r, per in scores.items() for k, v in enumerate(per)]
    return leaderboard.overall_choice(rows, rungs=rungs, target={"name": name, "level": "participant",
                                                                 "greater_is_better": greater},
                                      protocol="nested_cv", seed=0, draw=search.choose,
                                      selection_data=pipeline.SELECTION_DATA[("nested_cv", inner)], inner=inner)


def test_under_nested_cross_validation_the_choice_says_what_each_round_chose():
    """A record where logreg has the best AUROC averaged over five rounds, but round 4 chose the trivial
    baseline. The page says the average as the average, and which model each round chose, never that the model was
    chosen in every round at one score."""
    choice = _nested_choice({"dummy_prior": [0.5] * 5, "logreg": [0.7, 0.66, 0.6, 0.62, 0.4]})
    assert [r["chosen"] for r in choice["per_round"]] == ["logreg"] * 4 + ["dummy_prior"]
    words = rv.choice_words(choice)
    assert words == (
        "**The choice**: logreg, among dummy_prior, logreg, for the best area under the ROC curve (AUROC) averaged "
        "over the 5 rounds, each read on that round's model-selection fold: 0.596. Round by round, each round "
        "choosing on its own: logreg in 4 of the 5 (rounds 0, 1, 2 and 3), dummy_prior in 1 (round 4).")
    assert f"{choice['score']:.3f}" == "0.596"  # the average over the rounds, the one score said
    assert "select part" not in words and "outer round" not in words
    # Every round agreeing is said so; a round that could choose nothing is said as nothing.
    agreed = _nested_choice({"dummy_prior": [0.5] * 3, "logreg": [0.7, 0.66, 0.6]}, inner="cv")
    assert rv.choice_words(agreed).endswith("each read on a cross-validation over that round's remaining folds: "
                                            "0.653. Round by round, each round choosing on its own: logreg in all 3.")
    assert rv.per_round_words({"chosen": "a", "per_round": [{"outer_round": 0, "chosen": None},
                                                            {"outer_round": 1, "chosen": "b"},
                                                            {"outer_round": 2, "chosen": "b"}]}) == (
        "Round by round, each round choosing on its own: a in none of the 3, nothing in 1 (round 0), b in 2 (rounds 1 "
        "and 2).")
    # A readout is named by its name.
    assert "probe's name in 4 of the 5" in rv.choice_words(
        _nested_choice({"dummy_prior": [0.5] * 5, "probe": [0.7, 0.66, 0.6, 0.62, 0.4]}),
        names={"probe": "probe's name"})


def test_what_a_nested_choice_was_made_on_is_said_for_every_inner_scheme_the_experiments_record():
    """``experiments.pipeline.SELECTION_DATA``'s ``nested_cv`` words, said again in ``viz``: the same keys."""
    from riseup.experiments import pipeline

    recorded = {words for (protocol, _), words in pipeline.SELECTION_DATA.items() if protocol == "nested_cv"}
    assert set(rv.NESTED_SELECTION_WORDS) == recorded


#: Words of the library's sentences on a choice that the page never shows: they name the code's parts.
_INTERNAL = ("rung", "learner", "the selection data", "chance floor", "(b)", "permute_targets", "NO_INPUT_MODELS",
             "outer round", "evaluate part", "select part", "reads no input", "auroc ")


def test_every_sentence_the_record_says_on_a_choice_is_said_in_the_pages_words():
    """Every case of ``analysis.leaderboard.overall_choice``'s ``says``, run through the page: each line in the
    page's words (none of :data:`_INTERNAL`, none as the record has it), and the two the page says elsewhere (no
    permutation control; under nested cross-validation, what the choice's results are) left out."""
    from riseup.analysis import leaderboard

    floor = {"role": "reference", "model": "dummy_prior", "competes": True, "seeds": ["dummy_prior"]}
    learner = {"role": "learner", "model": "logreg", "competes": True, "seeds": ["logreg"]}
    cases = [
        _nested_choice({"dummy_prior": [0.5] * 3, "logreg": [0.5, None, 0.6]}),  # a tie, an unscored round, the floor
        _nested_choice({"dummy_prior": [0.5] * 3, "logreg": [0.6, 0.4, 0.4]}),  # the floor wins on average
        _nested_choice({"logreg": [0.6, 0.6, 0.6], "other": [0.6, 0.6, 0.6]}),  # a tie overall, no floor
        _nested_choice({"dummy_prior": [0.5] * 3}, rungs={"dummy_prior": floor}),  # only floors compete
        _nested_choice({"logreg": [None, None, None]}, rungs={"logreg": learner}),  # nothing chosen
        _nested_choice({"logreg": [None, 0.6, 0.6], "other": [0.6, None, 0.6]}),  # each round chose, none overall
    ]
    seen: list[str] = []
    for choice in cases:
        said = rv.choice_says(choice)
        for line in said:
            assert line not in choice["says"], line
            assert not any(word in line for word in _INTERNAL), line
            assert line[:1].isupper() or line.startswith(("logreg", "dummy_prior", "other")), line
        kept = [line for line in choice["says"] if not line.startswith(rv._SAID_ELSEWHERE)]
        # A model not scored in some rounds is said once, with its rounds.
        unscored = [line for line in kept if line.startswith("rung ") and " has no selection score in round " in line]
        assert len(said) == len(kept) - len(unscored) + len({line.split(" ", 2)[1] for line in unscored})
        seen += choice["says"]
    # Every kind of sentence overall_choice writes was met.
    for start in ("round 0: a tie", "rung logreg has no selection score", "the rung chosen, dummy_prior",
                  "no learner beat the chance floor", "a tie at auroc 0.6 among", "no chance floor was run",
                  "nothing was chosen", "nothing was chosen overall", "no permutation control was run",
                  "the overall choice's performance is estimated by the procedure's row"):
        assert any(line.startswith(start) for line in seen), start
    # A record written before the sentence said "estimated" is still said elsewhere, not twice.
    assert "the overall choice's expected performance is the procedure's: (b)'s row".startswith(rv._SAID_ELSEWHERE)
    assert rv.PROCEDURE_NAME in rv.OVERALL_ROW_WORDS and rv.OVERALL_ROW not in rv.OVERALL_ROW_WORDS
    assert leaderboard.OVERALL_RUNG == rv.OVERALL_ROW


def test_every_row_of_the_results_tables_says_what_it_is_and_where_it_stands_in_words():
    """The results tables' *is* and *choice* columns say each of ``models.schema``'s roles and choices in words, never
    as the record codes them (``chosen_on_its_evaluation_parts``, ``overall_choice``)."""
    from riseup.models import schema as models_schema

    assert set(rv.ROW_ROLE_WORDS) == set(models_schema.RESULT_ROLES)
    assert set(rv.CHOICE_WORDS) == set(models_schema.RESULT_CHOICES)
    rows = pd.DataFrame({"rung": ["dummy_prior", "logreg", rv.OVERALL_ROW],
                         "role": ["reference", "learner", "overall_choice"],
                         "choice": ["not_chosen", "chosen_on_its_evaluation_parts", "chosen"],
                         "task_set": [None] * 3, "value": [0.5, 0.72, 0.72], "ci_low": [0.5, 0.6, 0.6],
                         "ci_high": [0.5, 0.8, 0.8], "n_participants": [151] * 3})
    table = rv.headline_table(rows, "auroc")
    assert table["is"].tolist() == ["trivial baseline", "model", "each round's choice"]
    assert table["choice"].tolist() == ["not chosen", "chosen on the rounds' average", "chosen"]
    assert table["model"].tolist() == ["dummy_prior", "logreg", rv.PROCEDURE_NAME]  # the row in words


def test_a_kept_models_paragraph_is_in_the_pages_words():
    """What a kept model is and where its expected performance comes from, from its ``kept.json``'s facts: no
    *nested_cv*, *final round*, *rung*, *leaderboard (b)*, *inner holdout*, *select parts* or *mean_probability*."""
    internal = ("nested_cv", "single_split", "final round", "rung", "leaderboard", "(b)", "inner holdout",
                "select part", "mean_probability", "task_fit", "task_select", "task_evaluate", "refit")

    def kept(protocol, *, role="refit", inner=None, aggregation="mean_probability"):
        return {"learner": {"model": "logreg"},
                "provenance": {"protocol": protocol, "role": role, "inner": inner, "split": {"name": "s"},
                               "evaluation": "The kept model is nested_cv's final round ..."},
                "decision_rule": {"aggregation": aggregation, "level": "participant", "threshold": None}}

    nested = rv.kept_evaluation_words(kept("nested_cv", role="final", inner="holdout"), setting_chosen=True)
    assert nested.startswith("This kept model was trained on everyone in the split")
    assert "no result of its own says how well it does on new people" in nested
    assert f"the row **{rv.PROCEDURE_NAME}**" in nested
    # under the next-fold choice, what the rounds measure, and no claim of which way they err
    assert "a choice made on fewer people than this model's" in nested
    assert not any(w in nested for w in ("cautious", "flattering", "conservative", "optimistic"))
    assert "fewer people" not in rv.kept_evaluation_words(kept("nested_cv", role="final", inner="cv"),
                                                          setting_chosen=True)
    refit = rv.kept_evaluation_words(kept("single_split"), setting_chosen=True)
    assert refit.startswith("This kept model is the chosen setting trained again on the training set and the "
                            "model-selection set together.")
    assert refit.endswith("so its results there say how well it does on people it never saw.")
    assert "not trained again" in rv.kept_evaluation_words(kept("single_split", role="select"), setting_chosen=True)
    words = [nested, refit, rv.kept_words(kept("nested_cv"))]
    assert not [(w, i) for w in words for i in internal if i in w]
    assert rv.kept_words(kept("nested_cv")) == (
        "Fitted as **logreg**, on the split `s`; it scores one person by the mean of its windows' probabilities.")
    assert "the mean of its windows' numbers" in rv.kept_words(kept("single_split", aggregation="mean_value"))


def test_a_kept_model_with_no_setting_chosen_is_not_said_to_have_had_one():
    """``dummy_prior`` has no settings, and a model given one fixed setting has none to choose: the record's spec gives
    neither a ``search``, so neither reads "Its setting was chosen on every model-selection fold".
    A model whose rung searched settings, or whose training length early stopping chose, is said as before."""
    record = _record()
    record["spec"]["rungs"] = {"dummy_prior": {"model": "dummy_prior", "sources": []},
                               "logreg": {"model": "logreg", "sources": ["features:f"]},
                               "xgb": {"model": "xgb", "sources": ["features:f"],
                                       "search": {"method": "grid", "space": [{"max_depth": [2, 3]}]}},
                               "mlp": {"model": "mlp", "channels": ["enmo"]}}
    fixed = {"chosen_iteration": None}
    assert not rv.setting_chosen(record, "dummy_prior", fixed)
    assert not rv.setting_chosen(record, "logreg", fixed)
    assert rv.setting_chosen(record, "xgb", fixed) and rv.setting_chosen(record, "xgb@seed1", fixed)
    assert rv.setting_chosen(record, "mlp", {"chosen_iteration": 40})  # early stopping chose how long it trained

    def kept(protocol, role, inner=None):
        return {"provenance": {"protocol": protocol, "role": role, "inner": inner}}

    for inner in ("holdout", "cv"):
        nested = rv.kept_evaluation_words(kept("nested_cv", "final", inner), setting_chosen=False)
        assert "setting" not in nested and "cautious" not in nested
        assert nested.startswith("This kept model was trained on everyone in the split: no one is left")
        assert f"for this model, its own row; for the experiment's choice of model, the row **{rv.PROCEDURE_NAME}**" in (
            nested)
    assert rv.kept_evaluation_words(kept("single_split", "refit"), setting_chosen=False).startswith(
        "This kept model was trained again on the training set and the model-selection set together. The evaluation "
        "set took no part")
    select = rv.kept_evaluation_words(kept("single_split", "select"), setting_chosen=False)
    assert select.startswith("This kept model is the one trained on the training set, not trained again.")
    assert "setting" not in select and "chosen on" not in select


def test_each_model_in_detail_opens_on_the_experiments_choice():
    """It opened on ``dummy_prior``, the first listed, when the experiment chose ``logreg``."""
    rungs = ["dummy_prior", "logreg", "xgb@seed0", "xgb@seed1"]
    assert rv.detail_first(rungs, {"overall_choice": {"chosen": "logreg"}}) == 1
    assert rv.detail_first(rungs, {"overall_choice": {"chosen": "xgb"}}) == 2  # its first seed's fit
    assert rv.detail_first(rungs, {"overall_choice": {"chosen": None}}) == 0  # nothing could be chosen
    assert rv.detail_first(rungs, {}) == 0  # a record with no choice (a clustering's Describe)
    assert rv.detail_first(rungs, {"overall_choice": {"chosen": "gone"}}) == 0


def test_with_no_choice_a_model_picker_opens_on_the_first_model_that_is_not_the_trivial_baseline():
    """Under Describe nothing is chosen, and the tables of who is in which cluster opened on ``dummy``, listed first:
    the first clusters a reader saw were drawn at random. The one rule (``detail_first``) now passes over a trivial
    baseline, by the role the record gives it; the choice, where there is one, still comes first."""
    described = {"described": {"dummy": {"role": "reference"}, "kmeans": {"role": "learner"},
                               "ward": {"role": "learner"}}}
    assert rv.detail_first(["dummy", "kmeans", "ward"], described) == 1
    assert rv.detail_first(["dummy@seed0", "dummy@seed1", "ward"], described) == 2  # a baseline's seeds too
    assert rv.detail_first(["dummy"], described) == 0  # only a baseline: it is what there is
    chose = {"overall_choice": {"chosen": "dummy_prior", "rungs": {"dummy_prior": {"role": "reference"},
                                                                    "logreg": {"role": "learner"}}}}
    assert rv.detail_first(["dummy_prior", "logreg"], chose) == 0  # the experiment's choice, whatever it is
    unchosen = {"overall_choice": {"chosen": None, "rungs": chose["overall_choice"]["rungs"]}}
    assert rv.detail_first(["dummy_prior", "logreg"], unchosen) == 1


def test_the_seed_separator_is_the_models_own():
    from riseup.models import schema

    assert rv._base_rung(schema.seed_rung("logreg_permuted", 3)) == "logreg_permuted"


def test_where_the_cut_off_came_from_is_said_from_the_records_policy_and_its_rounds():
    """The record's spec's ``metrics.threshold_policy`` in words, and the cut-off each model was scored at per round
    (the record's ``thresholds``); a record with no policy says neither, and its caption keeps "needs no cut-off"."""
    plain = _record()
    assert rv.cutoff_words(plain) is None and rv.cutoff_table(plain) is None
    assert "for every metric the experiment reports that needs no cut-off." in rv.found_caption(
        plain, clustering=False, intervals=True, baseline=True)

    def with_policy(policy, protocol="nested_cv", thresholds=()):
        record = _record(thresholds=list(thresholds))
        record["spec"]["metrics"]["threshold_policy"] = policy
        record["spec"]["protocol"] = protocol
        record["spec"]["task_spec"]["level"] = "participant"
        return record

    fixed = with_policy({"policy": "fixed", "value": 0.4})
    assert "for every metric the experiment reports. The model-selection set is where" in rv.found_caption(
        fixed, clustering=False, intervals=True, baseline=True)
    assert rv.cutoff_words(fixed).endswith("computed at 0.4, the number the experiment gives: a score at or above it "
                                           "counts a person in *unwell*.")
    assert rv.cutoff_table(fixed) is None  # its one number is in the words
    rounds = [{"rung": "hgb", "fold": 0, "output": "unwell", "threshold": 0.25, "policy": "train_prevalence"},
              {"rung": "hgb", "fold": 1, "output": "unwell", "threshold": 0.3, "policy": "train_prevalence"}]
    share = with_policy({"policy": "train_prevalence"}, thresholds=rounds)
    assert "the share of *unwell* among the people each model learned from" in rv.cutoff_words(share)
    table = rv.cutoff_table(share)
    assert table.to_dict(orient="list") == {"model": ["hgb", "hgb"], "scored on": ["held-out part 0",
                                                                                  "held-out part 1"],
                                            "cut-off": [0.25, 0.3]}
    tuned = with_policy({"policy": "tuned", "objective": "youden"}, protocol="single_split",
                        thresholds=[{**rounds[0], "policy": "tuned", "task_set": "task_evaluate"}])
    words = rv.cutoff_words(tuned)
    assert "to make Youden's J (sensitivity + specificity − 1) largest" in words
    assert "chosen for each model in each round on its model-selection set" in words
    assert words.endswith("On the model-selection set, where it was chosen, they are in sample.")
    assert "selection data" not in words
    assert rv.cutoff_table(tuned)["scored on"].tolist() == ["evaluation set"]
    assert "in sample" not in rv.cutoff_words(with_policy({"policy": "tuned", "objective": "f1"}))


def test_where_a_result_was_scored_is_said_in_the_glossarys_words_never_by_its_identifier():
    """Every set a result may be scored on (``models.schema.SCORED_SETS``), a null (scored over the outer folds) and
    one held-out part are said in words, in the tables, the captions and the sentences."""
    from riseup.models import schema as models_schema
    from riseup.preprocessing.outcomes import splits

    names = (*splits.PRETRAIN_SETS, *splits.TASK_SETS)
    said = {s: rv.scored_on_words(s) for s in models_schema.SCORED_SETS}
    assert said == {"task_select": "model-selection set", "task_evaluate": "evaluation set",
                    "descriptive": "everyone", "task_fit+task_select": "training set and model-selection set"}
    assert rv.scored_on_words(None) == rv.scored_on_words(float("nan")) == rv.scored_on_words(pd.NA) == (
        "held-out parts")
    assert rv.scored_on_words(None, fold=2) == "held-out part 2"
    for words in (*said.values(), *rv.SCORED_ON_WORDS.values(), rv.found_caption(_record(), clustering=False, intervals=True, baseline=True),
                  rv.found_caption(_record(), clustering=True, intervals=True, baseline=True),
                  rv.held_out_words(pd.DataFrame({"task_set": ["task_evaluate"]})),
                  rv.held_out_words(pd.DataFrame({"task_set": [None]}))):
        assert not any(name in words for name in names), words
    assert rv.held_out_words(pd.DataFrame({"task_set": ["task_evaluate"]})) == "the evaluation set"
    assert rv.held_out_words(pd.DataFrame({"task_set": [None]})) == "the held-out parts"
    assert rv.SCORED_ON_WORDS["task_evaluate"].startswith("on **the evaluation set**: ")
    readings = [{"control": "c", "task_set": "task_evaluate", "mean": 0.5, "sd": 0.1, "n_draws": 20},
                {"control": "c", "task_set": None, "mean": 0.5, "sd": 0.1, "n_draws": 20}]
    assert rv.controls_table(readings)["scored on"].tolist() == ["evaluation set", "held-out parts"]


def test_a_records_own_sentences_say_each_set_in_words():
    """A kept model's statement and a count keyed by set are the library's own words, each set they name said in the
    glossary's words (``split_use.sets_in_words``); every other word is the record's."""
    statement = ("The kept model is single_split's deployable model: the chosen setting refitted on task_fit and "
                 "task_select. task_evaluate is untouched by its fit and its choice: its scores there are its "
                 "expected performance.")
    assert rv.kept_evaluation_words({"provenance": {"evaluation": statement}}, setting_chosen=True) == (
        "The kept model is single_split's deployable model: the chosen setting refitted on the training set and the "
        "model-selection set. The evaluation set is untouched by its fit and its choice: its scores there are its "
        "expected performance.")
    assert rv.kept_evaluation_words({"provenance": {}}, setting_chosen=True) is None
    assert rv.undefined_words({"dummy_mean on task_select": 1, "dummy_mean on task_evaluate": 2}).startswith(
        "No value for dummy_mean on the model-selection set (in 1 fold) and dummy_mean on the evaluation set (in 2 "
        "folds): ")
    assert rv.undefined_words({"logreg": 1}).startswith("No value for logreg (in 1 fold): ")


def _trials(**columns) -> pd.DataFrame:
    """A trials table as ``analysis.leaderboard.trials_table`` stores it (``models.schema.EXPERIMENT_TRIALS_COLUMNS``),
    one trial a row unless ``columns`` say otherwise."""
    n = len(next(iter(columns.values())))
    base = {"analysis_id": ["ex-1"] * n, "rung": ["hgb"] * n, "outer_round": ["0"] * n, "trial": list(range(n)),
            "setting": ["0123456789abcdef"] * n, "inner_round": [pd.NA] * n, "status": ["ok"] * n,
            "metric": ["auroc"] * n, "value": [0.5] * n, "is_target": [True] * n, "chosen": [False] * n,
            "tied": [False] * n, "chosen_iteration": [pd.NA] * n, "seconds": [0.25] * n}
    base.update(columns)
    return pd.DataFrame(base).astype({"inner_round": "Int64", "chosen_iteration": "Int64", "chosen": "boolean",
                                      "tied": "boolean"})


def test_the_trials_are_read_on_the_selection_metric():
    trials = _trials(metric=["auroc", "brier", "auroc"], value=[0.7, 0.2, 0.8], trial=[0, 0, 1])
    shown = rv.trials_rows(trials, _record())
    assert shown["area under the ROC curve (AUROC)"].tolist() == [0.7, 0.8]
    assert trials["metric"].tolist() == ["auroc", "brier", "auroc"]  # the stored table is left as it was
    assert "rung" not in shown.columns and shown["model"].tolist() == ["hgb", "hgb"]  # the page's word
    unchosen = _record()
    unchosen["spec"]["selection"] = None
    every = rv.trials_rows(trials, unchosen)  # an experiment that chose nothing: every row, each metric named
    assert len(every) == 3 and every["metric"].tolist()[1] == "Brier score" and "score" in every.columns


def test_a_trial_shows_the_settings_it_tried_never_the_stored_identifiers():
    record = _record(runs={"hgb_random": [{"outer": 0, "chosen": {"trial": 2, "tied_trials": [1, 2]}, "trials": [
        {"trial": 0, "params": json.dumps({"learning_rate": 0.1336687598, "max_depth": 3}), "score": 0.77},
        {"trial": 1, "params": json.dumps({"learning_rate": 0.2269532740, "max_depth": 3}), "score": 0.78},
        {"trial": 2, "params": json.dumps({"learning_rate": 0.1327307457, "max_depth": 3}), "score": 0.78}]}],
        "dummy_prior": [{"outer": 0, "chosen": {"trial": 0}, "trials": [{"trial": 0, "params": "{}", "score": 0.5}]}]})
    trials = _trials(rung=["hgb_random"] * 3 + ["dummy_prior"], trial=[0, 1, 2, 0], value=[0.77, 0.78, 0.78, 0.5],
                     chosen=[False, False, True, True], tied=[False, True, True, False])
    shown = rv.trials_rows(trials, record)
    assert shown.columns.tolist() == ["model", "trial", rv.SETTING_COLUMN, "area under the ROC curve (AUROC)",
                                      "chosen", "tied at the best", "seconds"]
    assert shown[rv.SETTING_COLUMN].tolist() == ["learning_rate 0.133669, max_depth 3",
                                                 "learning_rate 0.226953, max_depth 3",
                                                 "learning_rate 0.132731, max_depth 3", rv.ONE_SETTING]
    assert shown["chosen"].tolist() == ["", "", rv.BEST_MARK, rv.BEST_MARK]
    assert shown["tied at the best"].tolist() == ["", "yes", "yes", ""]
    # Several rounds, an inner fold, early stopping and a trial not scored each add their column, in words.
    nested = rv.trials_rows(_trials(outer_round=["0", "1", "final"], inner_round=[0, 1, 0],
                                    chosen_iteration=[12, pd.NA, 30], status=["ok", "failed", "ok"]), _record())
    assert nested["round"].tolist() == ["0", "1", rv.FINAL_ROUND_WORDS]
    assert nested["inner fold"].tolist() == [0, 1, 0]
    assert nested["iterations (early stopping)"].tolist()[0] == 12
    assert nested["status"].tolist() == ["scored", "not scored", "scored"]
    assert nested[rv.SETTING_COLUMN].tolist() == ["", "", ""]  # the record holds none of these trials


def test_a_value_tasks_point_is_its_level_never_a_session_by_default():
    assert rv.point_words("participant").startswith("Each point is one scored person:")
    assert rv.point_words("session").startswith("Each point is one scored recording session:")


def test_the_agreement_table_names_the_pooled_reading_under_nested_cv():
    rows = pd.DataFrame({"rung": "km", "fold": ["0", "1", "all"] * 2, "metric": ["ami"] * 3 + ["ari"] * 3,
                         "value": [0.1, 0.2, 0.15, 0.3, 0.4, 0.35], "ci_low": [0.0] * 6, "ci_high": [0.5] * 6,
                         "n_participants": 12, "pooled": [False, False, True] * 2})
    per_part = rv.agreement_table(rows, per_part=True)
    assert per_part["part"].tolist() == ["0", "1", "mean over the parts"]
    assert per_part["AMI interval"].tolist() == ["0.000 to 0.500"] * 3
    one_side = rv.agreement_table(rows.loc[rows["pooled"]], per_part=False)
    assert "part" not in one_side.columns and one_side["ARI"].tolist() == [0.35]
    assert per_part.columns.tolist() == ["model", "part", "AMI", "AMI interval", "ARI", "ARI interval", "people read"]


def test_a_clusterings_cluster_auroc_gets_the_interval_across_the_parts_and_a_criterion_it_reports_none():
    """A clustering under ``nested_cv`` shows the interval across the parts beside its cluster AUROC's people interval,
    computed from the parts' values (0.6, 0.7 and 0.8: 0.307 to 1.093 by hand, t(0.975, 2) = 4.303); its silhouette,
    which the fitted model reports with no people interval, gets none, though its parts' values give one."""
    from riseup.experiments import results as experiment_results
    from riseup.models import schema as models_schema

    everyone, reading = rv.HEADLINE_STRATA[True], rv.HEADLINE_READING
    results = pd.DataFrame(
        [("kmeans", None, everyone, reading, metric, fold, value)
         for metric, values in (("cluster_auroc", [0.6, 0.7, 0.8, 0.7]), ("silhouette", [0.4, 0.5, 0.6, 0.5]))
         for fold, value in zip(["0", "1", "2", models_schema.FOLD_ALL], values)],
        columns=[*rv.ACROSS_PARTS_KEY, "fold", "value"])
    record = {"spec": {"protocol": "nested_cv"}}
    assert rv.shows_across_parts(record)
    corrected = experiment_results.corrected_intervals(results, by=list(rv.ACROSS_PARTS_KEY), round_column="fold",
                                                       pooled=models_schema.FOLD_ALL,
                                                       alpha=experiment_results.record_level(record))
    auroc = _headline(["kmeans"], ["learner"]).assign(task_set=None, value=0.7, ci_low=0.6, ci_high=0.8)
    shown = rv.with_across_parts(rv.without_empty_intervals(rv.headline_table(auroc, "cluster_auroc")), auroc,
                                 corrected, metric="cluster_auroc", on_everyone=True)
    low, high = rv.ACROSS_PARTS_COLUMNS
    assert (round(shown[low].iloc[0], 3), round(shown[high].iloc[0], 3)) == (0.307, 1.093)
    silhouette = _headline(["kmeans"], ["learner"]).assign(task_set=None, value=0.5, ci_low=np.nan, ci_high=np.nan)
    criterion = rv.without_empty_intervals(rv.headline_table(silhouette, "silhouette"))
    assert np.isfinite(corrected.loc[corrected["metric"] == "silhouette", rv.CORRECTED_LOW]).all()
    assert rv.with_across_parts(criterion, silhouette, corrected, metric="silhouette", on_everyone=True) is criterion


def test_the_agreement_over_every_part_shows_its_interval_across_the_parts_beside_its_people_interval():
    rows = pd.DataFrame({"rung": ["km"] * 6 + ["floor"] * 6, "fold": ["0", "1", "all"] * 4,
                         "metric": (["ami"] * 3 + ["ari"] * 3) * 2, "value": [0.1, 0.2, 0.15, 0.3, 0.4, 0.35] * 2,
                         "ci_low": [0.0] * 6 + [0.0, 0.0, float("nan")] * 2, "ci_high": [0.5] * 6 +
                         [0.5, 0.5, float("nan")] * 2, "n_participants": 12, "pooled": [False, False, True] * 4})
    corrected = pd.DataFrame({"rung": ["km", "km", "floor", "floor"], "metric": ["ami", "ari", "ami", "ari"],
                              rv.CORRECTED_LOW: [-0.3, 0.05, -0.3, 0.05], rv.CORRECTED_HIGH: [0.6, 0.65, 0.6, 0.65]})
    table = rv.agreement_table(rows, per_part=True, corrected=corrected)
    assert table.columns.tolist() == ["model", "part", "AMI", "AMI interval", rv.AGREEMENT_ACROSS_PARTS["ami"], "ARI",
                                      "ARI interval", rv.AGREEMENT_ACROSS_PARTS["ari"], "people read"]
    # The km reading over every part has both; its parts, and the floor's reading with no people interval, none.
    assert table[rv.AGREEMENT_ACROSS_PARTS["ami"]].tolist() == ["", "", "-0.300 to 0.600", "", "", ""]
    assert table[rv.AGREEMENT_ACROSS_PARTS["ari"]].tolist() == ["", "", "0.050 to 0.650", "", "", ""]
    unshown = corrected.assign(**{rv.CORRECTED_LOW: float("nan")})
    assert rv.AGREEMENT_ACROSS_PARTS["ami"] not in rv.agreement_table(rows, per_part=True, corrected=unshown).columns
    # Captioned wherever the column is: the two intervals' words, those the found tables' caption uses.
    assert rv.agreement_across_parts_words(table) == rv.AGREEMENT_ACROSS_PARTS_WORDS
    assert rv.agreement_across_parts_words(rv.agreement_table(rows, per_part=True)) is None
    assert "re-draws people only" in rv.AGREEMENT_ACROSS_PARTS_WORDS
    assert "(Nadeau and Bengio's)" in rv.AGREEMENT_ACROSS_PARTS_WORDS
    assert rv.agreement_table(rows.loc[rows["pooled"]], per_part=False, corrected=corrected).columns.tolist() == [
        "model", "AMI", "AMI interval", "ARI", "ARI interval", "people read"]  # read on one side: nothing added


# --- Describe: comparing typed numbers of clusters --------------------------------------------------------------------


def _criteria(rungs: dict[str, dict[str, float]], *, subset: str | None = "descriptive",
              folds: tuple[int, ...] = (0,)) -> pd.DataFrame:
    """Rows as ``readers.clustering_criteria`` returns them: one per rung, scored side, fold and criterion."""
    rows = [{"rung": rung, "task_set": subset, "fold": fold, "criterion": name, "value": value}
            for rung, values in rungs.items() for fold in folds for name, value in sorted(values.items())]
    return pd.DataFrame(rows).astype({"rung": "string", "task_set": "string", "fold": "int64",
                                      "criterion": "string", "value": "float64"})


def _clustering_record(protocol: str, rungs: dict) -> dict:
    return {"spec": {"protocol": protocol, "rungs": rungs, "selection": None}}


_TWO_NUMBERS = {"kmeans": {"silhouette": 0.6, "davies_bouldin": 0.5, "calinski_harabasz": 80.0},
                "kmeans_k3": {"silhouette": 0.4, "davies_bouldin": 0.9, "calinski_harabasz": 60.0}}
_TWO_RUNGS = {"dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}},
              "kmeans": {"model": "kmeans", "sources": ["s"], "params": {"n_clusters": 2}},
              "kmeans_k3": {"model": "kmeans", "sources": ["s"], "params": {"n_clusters": 3}}}


def test_a_describe_clustering_compares_its_typed_numbers_one_row_per_model():
    record = _clustering_record("descriptive", _TWO_RUNGS)
    assert rv.describes(record)
    assert rv.typed_clusters(record) == {"dummy": 2, "kmeans": 2, "kmeans_k3": 3}
    table, caption = rv.criteria_reading(_criteria(_TWO_NUMBERS), record)
    # The criteria in the order the caption says them, the silhouette first.
    assert list(table.columns) == ["model", "number of clusters", "silhouette", "Davies–Bouldin",
                                   "Calinski–Harabasz"]
    assert table["model"].tolist() == ["kmeans", "kmeans_k3"]  # one row per model, in the order the run records
    assert table["number of clusters"].tolist() == [2, 3]
    assert table["silhouette"].tolist() == [0.6, 0.4] and table["Davies–Bouldin"].tolist() == [0.5, 0.9]
    assert caption.startswith(rv.DESCRIBE_CRITERIA_WORDS + " ")
    assert "typed for it on **Models**: nothing chose it" in caption and "never a label" in caption
    # Each criterion's better direction, in the words the criteria's own caption uses.
    assert "silhouette: from −1 to 1; higher means" in caption
    assert "Davies–Bouldin: 0 or more; lower means" in caption
    assert "Calinski–Harabasz: 0 or more; higher means" in caption


def test_a_models_seeded_fits_read_its_number_and_a_searched_number_is_not_invented():
    record = _clustering_record("descriptive", {"kmeans": {"model": "kmeans", "params": {"n_clusters": 4}}})
    table, _ = rv.criteria_reading(_criteria({"kmeans@1": {"silhouette": 0.5}}), record)
    assert table["number of clusters"].tolist() == [4]
    searched = _clustering_record("single_split", {"kmeans": {"model": "kmeans", "search": {"method": "grid"}}})
    assert rv.typed_clusters(searched) == {"kmeans": None}


def test_any_other_clusterings_criteria_read_as_they_did():
    for protocol, subset, folds in (("single_split", "task_evaluate", (0,)), ("nested_cv", None, (0, 1))):
        criteria = _criteria(_TWO_NUMBERS, subset=subset, folds=folds)
        record = _clustering_record(protocol, _TWO_RUNGS)
        assert not rv.describes(record)
        table, caption = rv.criteria_reading(criteria, record)
        pd.testing.assert_frame_equal(table, rv.criteria_table(criteria))
        assert caption == rv.criteria_caption(criteria["criterion"])
        assert "number of clusters" not in table.columns


def test_the_describe_criteria_words_hold_no_em_dash_and_none_of_the_words_the_page_avoids():
    import re

    words = rv.DESCRIBE_CRITERIA_WORDS
    assert "\u2014" not in words
    assert not re.search(r"\b(outcomes?|targets?|class|classes|states?|predict\w*)\b", words, flags=re.I)


# --- experiments only ------------------------------------------------------------------------------------------


def test_the_tab_points_to_no_applied_model():
    """Testing a kept model on another dataset left the dashboard: Results reads experiments only."""
    for words in (rv.INTRO, rv.NO_EXPERIMENT):
        assert "Applied models" not in words and "applied" not in words.lower()


# --- the layering ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("package", ["riseup.models", "riseup.analysis", "riseup.experiments"])
def test_the_module_imports_none_of_the_layers_above_viz(package):
    names = set()
    for node in ast.walk(ast.parse(inspect.getsource(rv))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not {n for n in names if n == package or n.startswith(package + ".")}


# --- the procedure's row under nested cross-validation --------------------------------------------------------------


def test_the_procedures_row_is_said_in_plain_words_where_the_results_hold_it():
    from riseup.analysis import leaderboard

    assert rv.OVERALL_ROW == leaderboard.OVERALL_RUNG  # said again, since viz may not import analysis
    words = rv.overall_row_words({"auroc": ["dummy_prior", "hgb", leaderboard.OVERALL_RUNG],
                                  "brier": ["dummy_prior", "hgb", leaderboard.OVERALL_RUNG]})
    assert words == rv.OVERALL_ROW_WORDS
    # The row is named in words, never by its internal name.
    assert f"**{rv.PROCEDURE_NAME}** is the honest score of the whole procedure" in words
    assert leaderboard.OVERALL_RUNG not in words
    assert "a little flattering, because it was picked after seeing these same results" in words
    # Under a single split there is no such row: the chosen model's own row is the choice's.
    assert rv.overall_row_words({"auroc": ["dummy_prior", "hgb"]}) is None
    # A row the results hold but no table shows (kept only to count who went unscored) is never described.
    assert rv.overall_row_words({}) is None
    # Where only some tables hold it (a criterion the fitted model reports itself holds none), they are named.
    some = rv.overall_row_words({"silhouette": ["kmeans"], "ami": ["kmeans", leaderboard.OVERALL_RUNG],
                                 "ari": ["kmeans", leaderboard.OVERALL_RUNG]})
    assert some == rv.OVERALL_ROW_WORDS + rv.OVERALL_ROW_WHERE.format(
        tables=f"{rv.metric_name('ami', markdown=True)} and {rv.metric_name('ari', markdown=True)}")


def test_a_clusterings_captions_hold_its_baseline_as_a_check_not_a_level_to_beat():
    """A clustering's trivial baseline (clusters drawn at random) is a check, and AMI and ARI are already
    corrected for chance; no classification example (a patient, a sensitivity) is said of it."""
    record = _record()
    for words in (rv.marks_words(clustering=True, baseline=True), rv.found_caption(record, clustering=True, intervals=True, baseline=True)):
        assert "sensitivity" not in words and "patient" not in words and "beats" not in words, words
    assert "a check, never ticked, and not a level to beat" in rv.marks_words(clustering=True, baseline=True)
    assert rv.marks_words(clustering=False, baseline=True) == rv.MARKS_WORDS
    record["spec"]["protocol"] = "descriptive"
    assert rv.found_caption(record, clustering=True, intervals=True, baseline=True).endswith("nobody is held out, and nothing is chosen.")
    assert "model-selection set" not in rv.found_caption(record, clustering=True, intervals=True, baseline=True)


def test_a_mean_over_held_out_parts_says_its_interval_is_too_narrow():
    """Under ``nested_cv`` a model's caption that shows an interval says the interval over the held-out parts
    re-draws people only and is too narrow, what the interval across the parts beside it counts where a table shows
    it, and that chance is read from a permutation control; with no interval shown, for a clustering, or under
    ``single_split`` (one round, nothing pooled) it says nothing of either. A clustering holding a permutation control
    gets the model's words; one holding none says the caution and what the interval across the parts counts only
    where a table shows that interval, and nothing of a permutation control. The words name no task set and no
    fold."""
    from riseup.preprocessing.outcomes import splits

    record = _record()
    record["spec"]["protocol"] = "nested_cv"
    words = rv.found_caption(record, clustering=False, intervals=True, baseline=True, across_parts=True)
    assert words.endswith(rv.POOLED_INTERVAL_WORDS) and "permutation control" in words
    assert "A model worth having beats its trivial baseline there. Over the held-out parts" in words
    assert "re-draws people only" in words and "narrower than it should be" in words
    assert "a standard correction for the overlap between training sets (Nadeau and Bengio's)" in words
    assert "an approximation, not an exact interval" in words and "another training run" in words
    # Usually wider, never said to be always: it rests on the parts' scores alone and can come out narrower.
    assert "usually wider" in words and "K − 1 degrees of freedom" in words and "can also come out narrower" in words
    assert "so it is wider" not in words
    assert words.endswith("of at least 20 draws.")
    # No interval across the parts shown: the people interval's caution and the control, nothing of the other.
    alone = rv.found_caption(record, clustering=False, intervals=True, baseline=True)
    assert "narrower than it should be" in alone and alone.endswith("of at least 20 draws.")
    assert "Nadeau" not in alone and "across the parts" not in alone
    assert rv.POOLED_INTERVAL_WORDS not in rv.found_caption(record, clustering=False, intervals=False, baseline=True,
                                                            across_parts=True)
    assert rv.POOLED_INTERVAL_WORDS not in rv.found_caption(record, clustering=True, intervals=True, baseline=True,
                                                            across_parts=True)
    clusters = rv.found_caption(record, clustering=True, intervals=True, baseline=True, across_parts=True)
    assert "narrower than it should be" in clusters and "(Nadeau and Bengio's)" in clusters
    assert clusters.endswith("it can also come out narrower.") and "permutation control" not in clusters
    unchanged = rv.found_caption(record, clustering=True, intervals=True, baseline=True)
    assert "narrower" not in unchanged and "Nadeau" not in unchanged  # no interval across the parts shown: as before
    # Holding a permutation control, a clustering's caption reads as a model's: the same interval beside the same kind
    # of chance level gets the same words.
    controlled = {**record, "overall_choice": {"rungs": {"kmeans": {"role": "learner"},
                                                         "kmeans_permuted": {"role": "control"}}}}
    assert rv.found_caption(controlled, clustering=True, intervals=True, baseline=True,
                            across_parts=True).endswith(rv.POOLED_INTERVAL_WORDS)
    alone_controlled = rv.found_caption(controlled, clustering=True, intervals=True, baseline=True)
    assert alone_controlled.endswith(alone[alone.index(" Over the held-out parts"):])
    assert "Nadeau" not in alone_controlled
    record["spec"]["protocol"] = "single_split"
    single = rv.found_caption(record, clustering=False, intervals=True, baseline=True, across_parts=True)
    assert "narrower" not in single and "Nadeau" not in single
    for said in (rv.POOLED_INTERVAL_WORDS, alone):
        assert not any(name in said for name in (*splits.PRETRAIN_SETS, *splits.TASK_SETS))
        assert "fold" not in said.lower()


def _corrected(rows: list[tuple]) -> pd.DataFrame:
    """A corrected interval frame in ``experiments.results.corrected_intervals``' shape, by
    ``rv.ACROSS_PARTS_KEY`` (the model, the set scored on, the stratum, the reading, the metric), then the low and
    high ends."""
    return pd.DataFrame(rows, columns=[*rv.ACROSS_PARTS_KEY, rv.CORRECTED_LOW, rv.CORRECTED_HIGH])


def test_a_mean_over_held_out_parts_shows_the_interval_across_the_parts_a_clusterings_too():
    record = _record()
    record["spec"]["protocol"] = "nested_cv"
    assert rv.shows_across_parts(record)  # a model's or a clustering's: the protocol alone decides
    record["spec"]["protocol"] = "single_split"
    assert not rv.shows_across_parts(record)
    assert not rv.shows_across_parts(_record())


def test_the_interval_across_the_parts_sits_beside_the_people_interval_of_its_own_reading():
    """Each model's row gets the corrected interval of its own metric, headline reading and stratum, right after the
    people interval; a row with none (a control's mean over its draws; the trivial baseline, whose parts all score
    0.5, so ``experiments.results.corrected_intervals`` gives it empty bounds) is left empty, never "0.500 to 0.500",
    and the people interval is untouched."""
    rows = _headline(["logreg", "prior", "logreg_permuted@seeds"], ["learner", "reference", "control"])
    rows["task_set"] = None  # scored over held-out parts
    rows["ci_low"] = [0.62, 0.5, np.nan]
    rows["ci_high"] = [0.74, 0.5, np.nan]
    table = rv.without_empty_intervals(rv.headline_table(rows, "auroc"))
    reading, everyone = rv.HEADLINE_READING, rv.HEADLINE_STRATA[True]
    corrected = _corrected([
        ("logreg", None, everyone, reading, "auroc", 0.55, 0.81),
        ("prior", None, everyone, reading, "auroc", np.nan, np.nan),
        # Other strata, readings and metrics of the same model: never joined.
        ("logreg", None, rv.HEADLINE_STRATA[False], reading, "auroc", 0.1, 0.2),
        ("logreg", None, everyone, "matched", "auroc", 0.3, 0.4),
        ("logreg", None, everyone, reading, "brier", 0.15, 0.25),
    ])
    shown = rv.with_across_parts(table, rows, corrected, metric="auroc", on_everyone=True)
    columns = list(shown.columns)
    at = columns.index(rv.INTERVAL_COLUMNS[1])
    assert columns[at + 1:at + 3] == list(rv.ACROSS_PARTS_COLUMNS)
    assert [c for c in columns if c not in rv.ACROSS_PARTS_COLUMNS] == list(table.columns)
    low, high = rv.ACROSS_PARTS_COLUMNS
    assert shown[low].iloc[0] == 0.55 and shown[high].iloc[0] == 0.81
    assert shown[low].iloc[1:].isna().all() and shown[high].iloc[1:].isna().all()
    for column in table.columns:
        assert shown[column].equals(table[column]), column  # the people interval and the rest untouched
    assert rv.has_across_parts([table, shown]) and not rv.has_across_parts([table])
    # On the representative people: that stratum's rows.
    representative = rv.with_across_parts(table, rows, corrected, metric="auroc", on_everyone=False)
    assert representative[low].iloc[0] == 0.1 and np.isnan(representative[low].iloc[1])


def test_no_interval_across_the_parts_is_added_where_there_is_none_to_add():
    """Unchanged: no corrected frame (a single split), no people interval shown, no stratum read, no row with a
    finite interval (one part's value not finite gives none), another set scored on; and a row without a people
    interval gets none beside it."""
    rows = _headline(["logreg"], ["learner"])
    table = rv.headline_table(rows, "auroc")
    everyone, reading = rv.HEADLINE_STRATA[True], rv.HEADLINE_READING
    some = _corrected([("logreg", "task_evaluate", everyone, reading, "auroc", 0.4, 0.6)])
    assert rv.with_across_parts(table, rows, None, metric="auroc", on_everyone=True) is table
    assert rv.with_across_parts(table, rows, some, metric="auroc", on_everyone=None) is table
    not_finite = _corrected([("logreg", "task_evaluate", everyone, reading, "auroc", np.nan, np.nan)])
    assert rv.with_across_parts(table, rows, not_finite, metric="auroc", on_everyone=True) is table
    assert rv.with_across_parts(table, rows, _corrected([]), metric="auroc", on_everyone=True) is table
    elsewhere = _corrected([("logreg", "task_select", everyone, reading, "auroc", 0.4, 0.6)])
    assert rv.with_across_parts(table, rows, elsewhere, metric="auroc", on_everyone=True) is table
    bare = table.drop(columns=list(rv.INTERVAL_COLUMNS))
    assert rv.with_across_parts(bare, rows, some, metric="auroc", on_everyone=True) is bare
    # Only beside a people interval: a row without one gets none, though its parts' values give one.
    two = _headline(["logreg", "net"], ["learner", "learner"])
    two["ci_low"], two["ci_high"] = [0.4, np.nan], [0.6, np.nan]
    both = _corrected([("logreg", "task_evaluate", everyone, reading, "auroc", 0.3, 0.7),
                       ("net", "task_evaluate", everyone, reading, "auroc", 0.2, 0.8)])
    shown = rv.with_across_parts(rv.headline_table(two, "auroc"), two, both, metric="auroc", on_everyone=True)
    assert shown[rv.ACROSS_PARTS_COLUMNS[0]].iloc[0] == 0.3 and np.isnan(shown[rv.ACROSS_PARTS_COLUMNS[0]].iloc[1])


def test_the_headline_reading_and_strata_are_the_analysis_ones():
    """The reading and strata the headline rows are read from, said again in ``viz``, are the library's; the key a
    corrected interval frame is read by is the results' key without the fold, and its columns are the statistic's."""
    import inspect

    from riseup.analysis import experiment, leaderboard
    from riseup.models import schema

    assert rv.HEADLINE_READING == inspect.signature(leaderboard.headline).parameters["analysis"].default
    assert rv.HEADLINE_STRATA == {True: experiment.STRATUM_ALL, False: experiment.STRATUM_REPRESENTATIVE}
    assert set(rv.ACROSS_PARTS_KEY) == set(schema.EXPERIMENT_RESULT_KEY) - {"fold", "analysis_id"}
    from riseup.experiments import results as experiment_results

    assert (rv.CORRECTED_LOW, rv.CORRECTED_HIGH) == (experiment_results.CORRECTED_LOW,
                                                     experiment_results.CORRECTED_HIGH)


def test_the_draws_a_control_is_read_on_are_the_libraries():
    """The caption's "at least 20 draws" is the fewest draws a permutation control is read on as more than weak, said
    again in ``viz`` and held to ``analysis.permutation.MIN_DRAWS``."""
    from riseup.analysis import permutation

    assert rv.CONTROL_MIN_DRAWS == permutation.MIN_DRAWS
    assert rv.POOLED_INTERVAL_WORDS.endswith(f"of at least {permutation.MIN_DRAWS} draws.")


def test_the_captions_say_no_baseline_row_and_no_interval_that_no_table_shows():
    """A clustering of everyone whose baseline gives no silhouette, read by criteria with no interval: the captions
    describe neither."""
    record = _record()
    for clustering in (True, False):
        assert rv.marks_words(clustering=clustering, baseline=False) == rv.BEST_MARKS_WORDS
        words = rv.found_caption(record, clustering=clustering, intervals=False, baseline=False)
        assert words.startswith("Each model's score, on ") and "interval" not in words and "baseline" not in words
    assert rv.found_caption(record, clustering=False, intervals=True, baseline=True).startswith("Each model's score with its interval, on ")
    assert rv.found_caption(record, clustering=False, intervals=True, baseline=True).endswith(
        "A model worth having beats its trivial baseline there.")
    criteria = pd.DataFrame({"model": ["kmeans"], "score": [0.41], "interval from": [np.nan], "to": [np.nan]})
    assert list(rv.without_empty_intervals(criteria).columns) == ["model", "score"]
    assert not rv.has_intervals([rv.without_empty_intervals(criteria), criteria])
    some = pd.DataFrame({"model": ["a", "b"], "interval from": [0.5, np.nan], "to": [0.7, np.nan]})
    assert rv.without_empty_intervals(some).equals(some) and rv.has_intervals([criteria, some])


def test_the_table_of_every_model_tried_says_once_what_every_row_shares():
    """One experiment's question: its experiment, design and score chosen by are said once above the table, their
    columns left out so the model's name keeps its width."""
    table = pd.DataFrame({"model": ["logreg_hr", "dummy_prior"], "is": ["model", "trivial baseline"],
                          "design": ["Nested cross-validation"] * 2,
                          "chosen by": ["area under the ROC curve (AUROC)"] * 2, "best score": [0.759, 0.5],
                          "settings tried": [1, 1], "in experiment": ["ex-91d0bc0f4001c882"] * 2,
                          "its winner": ["yes", ""]})
    shown, words = rv.task_shown(table)
    assert list(shown.columns) == ["model", "is", "best score", "settings tried", "its winner"]
    assert words == ("Every model here was tried in experiment `ex-91d0bc0f4001c882`, under Nested cross-validation, "
                     "with the choice made on area under the ROC curve (AUROC).")
    two = table.assign(**{"in experiment": ["ex-1", "ex-2"]})
    shown, words = rv.task_shown(two)
    assert "in experiment" in shown.columns and words.startswith("Every model here was tried under Nested")


def test_a_results_table_scored_on_one_set_says_it_once_and_leaves_its_column_out():
    """Under nested cross-validation and Describe every row is scored on one set: said above the table, its column left
    out so the model, what it is and the choice keep their width; a hold-out's two sets keep the column."""
    table = pd.DataFrame({"model": ["a", "b"], "scored on": ["held-out parts"] * 2, "score": [0.5, 0.7]})
    shown, where = rv.one_set(table)
    assert list(shown.columns) == ["model", "score"] and where == "Every row is scored on the held-out parts."
    _, everyone = rv.one_set(table.assign(**{"scored on": ["everyone"] * 2}))
    assert everyone == "Every row is scored on everyone."
    both = table.assign(**{"scored on": ["model-selection set", "evaluation set"]})
    kept, none = rv.one_set(both)
    assert none is None and kept.equals(both)
    assert rv.one_set(table.iloc[0:0])[1] is None


def test_a_score_with_no_interval_shows_empty_interval_cells():
    """A criterion the fitted model reports has no interval: its cells are missing numbers (shown empty), never None."""
    rows = pd.DataFrame({"rung": ["kmeans"], "role": ["learner"], "choice": ["chosen"], "task_set": [None],
                         "value": [0.41], "ci_low": [None], "ci_high": [None], "n_participants": [120]})
    table = rv.headline_table(rows, "silhouette", greater_is_better=True)
    assert table["interval from"].isna().all() and table["to"].isna().all()
    assert table["interval from"].dtype.kind == "f"


def test_the_roc_and_calibration_captions_name_what_the_task_scores():
    rows = pd.DataFrame({"task_set": [None]})
    assert rv.roc_words("session", rows).startswith("How well the scores rank recording sessions, on the held-out")
    assert rv.calibration_words("occasion").endswith("Visits are put in bins of equal size.")
    assert rv.calibration_words("participant").endswith("People are put in bins of equal size.")
    assert rv.level_plural("session") == "recording sessions" and rv.level_plural(None) == "people"


def test_the_calibration_caption_says_a_marked_part_is_the_people_it_is_drawn_on():
    """Under a marked part the curve reads the marked people alone, and the caption says which; drawn from the
    population (``"all"``) or under case-control (where no curve is drawn), it says nothing more."""
    marked = {"column": "subsample", "values": ["random", "walk-in"]}
    words = rv.calibration_words("participant", marked)
    assert words.startswith(rv.calibration_words("participant"))
    assert "Drawn on those marked random and walk-in in `subsample`, the people drawn from the population" in words
    assert rv.calibration_words("participant", "all") == rv.calibration_words("participant", None)


def test_where_no_calibration_curve_is_drawn_the_page_says_why_by_the_studys_answer():
    """Under case-control it is not drawn, as the Brier score is not reported, the group named where the study names
    it; under a marked part with nobody scored in it, the part is named."""
    case_control = rv.calibration_not_drawn_words(None, "unwell")
    assert case_control.startswith("**No calibration curve**: this study chose how many people to recruit in each "
                                   "group, so the share of *unwell*")
    assert case_control.endswith("as the Brier score is not reported.")
    assert "the share of the group" in rv.calibration_not_drawn_words(None, None)
    none_marked = rv.calibration_not_drawn_words({"column": "subsample", "values": ["random"]}, "unwell")
    assert "those marked random in `subsample`, and none of the people scored here is" in none_marked


def test_the_task_representative_is_read_from_the_records_task_spec():
    marked = {"column": "subsample", "values": ["random"]}
    assert rv.task_representative({"spec": {"task_spec": {"representative": marked}}}) == marked
    assert rv.task_representative({"spec": {"task_spec": {"representative": "all"}}}) == "all"
    assert rv.task_representative({"spec": {"task_spec": {}}}) is None


def test_the_roc_caption_says_a_pooled_curves_area_may_differ_from_the_tables_mean():
    """Under nested_cv (no task set) the curve pools the held-out parts, while the table's AUROC is the mean of each
    part's own: the caption says the two may differ. On the evaluation set they read the same scores."""
    nested = rv.roc_words("participant", pd.DataFrame({"task_set": [None]}))
    assert nested.endswith("the area under it is that of the held-out parts' scores pooled together, which may "
                           "differ from the AUROC above, the mean of each part's own.")
    single = rv.roc_words("participant", pd.DataFrame({"task_set": ["task_evaluate"]}))
    assert single.endswith("the area under it is the AUROC above.")


def _search_record(chosen_by_round, *, final=2):
    """A nested record whose kmeans tried 2-5 clusters; each round's chosen number given, scores falling away from it."""
    import json as _json

    def entry(outer, chosen_k):
        trials = []
        for t_, k in enumerate((2, 3, 4, 5)):
            for inner in (0, 1):
                trials.append({"trial": t_, "inner_round": inner, "params": _json.dumps({"n_clusters": k}),
                               "score": 0.41 - 0.15 * abs(k - chosen_k)})
        return {"outer": outer, "trials": trials, "chosen": {"trial": (2, 3, 4, 5).index(chosen_k)}}

    runs = [entry(i, k) for i, k in enumerate(chosen_by_round)]
    if final is not None:
        runs.append(entry("final", final))
    return {"spec": {"selection": {"metric": "silhouette"}}, "runs": {"kmeans": runs, "dummy": [
        {"outer": 0, "trials": [{"trial": 0, "inner_round": 0, "params": "{}", "score": 0.0}], "chosen": {"trial": 0}}]}}


def test_a_search_says_what_was_tried_and_what_won_in_every_round():
    """The page says the model chose its own number of clusters, which, and by how much."""
    (line,) = rv.search_words(_search_record([2, 2, 2]))
    assert line.startswith("kmeans tried 2, 3, 4 and 5 clusters; 2 clusters scored best in every round (")
    assert "0.41 on average, the next best 0.26)" in line
    assert "so the results below use 2 clusters." in line
    assert "The kept model, trained on everyone, uses 2 clusters" in line


def test_a_search_chosen_by_a_rule_says_the_rule_and_no_best_score():
    """Where the best value of the measure alone did not decide, the winner is not said to have scored best: another
    setting may show a larger value in the trials table."""
    (line,) = rv.search_words(_search_record([2, 2, 2]), rule="Chosen by a rule.")
    assert "2 clusters won in every round, so the results below use 2 clusters." in line
    assert line.endswith(" Chosen by a rule.")
    assert "0.41" not in line and "best" not in line


def test_rounds_that_chose_differently_are_each_said_with_their_rounds():
    (line,) = rv.search_words(_search_record([2, 3, 2], final=None))
    assert "the rounds chose differently: 2 clusters in 2 (rounds 0 and 2) and 3 clusters in 1 (round 1)" in line
    assert "Each round's results below use its own choice." in line
    assert "kept model" not in line


def test_the_best_model_is_marked_on_each_set_and_never_the_baseline_or_the_procedure():
    """The best model of each table is marked; the trivial baseline, the procedure's row and a control
    never are, even on top; ties are all marked; a score with no direction marks nothing."""
    rows = pd.DataFrame({
        "rung": ["dummy_prior", "logreg", "hgb", rv.OVERALL_ROW, "logreg_permuted", "logreg", "hgb"],
        "role": ["reference", "learner", "learner", "overall_choice", "control", "learner", "learner"],
        "task_set": ["evaluate", "evaluate", "evaluate", "evaluate", "evaluate", "select", "select"],
        "value": [1.0, 0.7, 0.8, 0.9, 0.95, 0.6, 0.6]})
    assert rv.best_rows(rows, greater_is_better=True).tolist() == [False, False, True, False, False, True, True]
    assert rv.best_rows(rows, greater_is_better=False).tolist() == [False, True, False, False, False, True, True]
    assert not rv.best_rows(rows, greater_is_better=None).any()
    assert rv.baseline_rows(rows).tolist() == [True] + [False] * 6
    full = rows.assign(choice="unmarked", ci_low=0.0, ci_high=1.0, n_participants=30)
    table = rv.headline_table(full, "auroc", greater_is_better=True)
    assert table.columns[0] == "best" and table["best"].tolist()[:3] == ["", "", rv.BEST_MARK]
    assert table["model"].tolist()[3] == rv.PROCEDURE_NAME


# --- what each score's number can be held to --------------------------------------------------------------


def test_an_auroc_and_the_silhouette_carry_their_published_rule_of_thumb_and_its_source():
    for metric in ("auroc", "auroc_ovr_macro", "auroc_ovr:depressed"):
        words = rv.scale_words(metric)
        assert words == rv.AUROC_SCALE, metric
    assert "Hosmer and Lemeshow" in rv.AUROC_SCALE and "0.5 is chance" in rv.AUROC_SCALE
    assert "0.7 to 0.8 acceptable, 0.8 to 0.9 excellent, 0.9 or more outstanding" in rv.AUROC_SCALE
    assert rv.AUROC_SCALE.endswith("a convention for discrimination, not a judgement of clinical usefulness.")
    assert rv.scale_words("silhouette") == rv.SILHOUETTE_SCALE
    assert "Kaufman and Rousseeuw" in rv.SILHOUETTE_SCALE and "1990" in rv.SILHOUETTE_SCALE
    assert "above 0.70 a strong structure, 0.51 to 0.70 a reasonable one" in rv.SILHOUETTE_SCALE


def test_the_cluster_score_auroc_ranks_with_no_published_scale_as_harrells_c_does():
    """Its cluster is identified on the model-selection set, so Hosmer and Lemeshow's scale, published for a
    model's own AUROC, is not held to it; it ranks the models between chance (0.5) and a perfect ranking (1)."""
    words = rv.scale_words("cluster_auroc")
    assert words == rv.RANKS_BETWEEN_CHANCE_AND_PERFECT == rv.scale_words("concordance")
    assert words == ("**No published scale**: 0.5 is chance and 1 a perfect ranking; between them it ranks the "
                     "models.")
    assert "Hosmer" not in words


def test_every_other_score_says_it_has_no_published_scale():
    for metric in ("davies_bouldin", "calinski_harabasz", "log_likelihood"):
        assert rv.scale_words(metric) == rv.RANKS_ONLY
    for metric in rv.SCORE_NAMES:  # a score at a cut-off: good enough is the study's to say
        assert rv.scale_words(metric) == rv.DEPENDS_ON_USE
    published = {rv.AUROC_SCALE, rv.SILHOUETTE_SCALE}
    for metric, words in rv.SCALE_WORDS.items():
        if words not in published:
            assert words.startswith("**No published scale**"), metric
    assert rv.scale_words("not_a_metric") is None


def test_every_metric_a_supervised_or_clustering_experiment_can_report_is_given_its_scale():
    from riseup.analysis import metrics
    from riseup.models import schema

    # Novelty's metrics are read by its own scripts, never on this tab.
    for kind in (k for k in schema.TASK_KINDS if k != schema.NOVELTY):
        missing = [m for m in metrics.metric_names(kind) if rv.scale_words(m.replace("<class>", "a group")) is None]
        assert not missing, (kind, missing)


def test_the_criteria_caption_gives_the_silhouettes_scale_and_says_the_others_only_rank():
    caption = rv.criteria_caption(["silhouette", "davies_bouldin", "calinski_harabasz"])
    assert rv.SILHOUETTE_SCALE in caption
    assert caption.endswith("Davies–Bouldin and Calinski–Harabasz have **no published scale**: they only rank the "
                            "models fitted on the same people.")
    assert "Kaufman" not in rv.criteria_caption(["davies_bouldin"])
    assert rv.criteria_caption(["davies_bouldin"]).endswith("Davies–Bouldin has **no published scale**: it only ranks "
                                                            "the models fitted on the same people.")


# --- a model that could not be scored on the model-selection data ----------------------------------------------


def _unscored_rung_record(*, protocol: str = "nested_cv") -> dict:
    """A record shaped as ``models.experiment`` writes one where ``gmm`` could not be scored in round 1 (no setting of
    it could), so it has no model there and keeps none; ``kmeans`` is scored everywhere; the floor ``floor`` gives no
    silhouette, so never competes, and has a model in every round."""
    from riseup.models import fit

    undefined = fit.TARGET_UNDEFINED_ON_KEYS.format(target="silhouette")
    no_model = fit.NOT_CHOSEN.format(key="gaussian_mixture", n=2, reasons=undefined)
    no_floor_score = fit.TARGET_NOT_FINITE.format(target="silhouette", value=None)
    final = fit.FINAL_NOT_CHOSEN.format(rounds="1")
    outers = [0, 1, 2] if protocol == "nested_cv" else [0]
    bad = 1 if protocol == "nested_cv" else 0  # the round gmm could not be scored in

    def trials(scores):
        return [{"trial": i, "inner_round": None, "params": json.dumps({"n_clusters": k}), "score": v}
                for i, (k, v) in enumerate(scores)]

    def entry(outer, *, failed_at=None, reason=None, scores=((2, 0.8), (3, 0.6))):
        failed = reason is not None
        return {"outer": outer, "state": "failed" if failed else "complete", "run_id": None if failed else "r",
                "chosen": None if failed else {"trial": 0}, "search": None, "trials": trials(scores),
                **({"reason": reason} if failed else {}), **({"failed_at": failed_at} if failed_at else {})}

    gmm = [entry(k, failed_at="selection", reason=no_model, scores=((2, None), (3, None))) if k == bad else entry(k)
           for k in outers]
    record = {
        "spec": {"protocol": protocol, "selection": {"metric": "silhouette"}},
        "units": {"task_spec": {"level": "participant"}},
        "runs": {"kmeans": [entry(k) for k in outers], "gmm": gmm,
                 "floor": [entry(k, scores=((2, None),)) for k in outers]},
        "overall_choice": {
            "chosen": "kmeans", "target": {"name": "silhouette"},
            "per_round": [{"outer_round": k, "chosen": "kmeans"} for k in outers],
            "rungs": {"kmeans": {"rounds": [{"outer_round": k, "status": "ok", "reason": None} for k in outers]},
                      "gmm": {"rounds": [{"outer_round": k, "status": "failed" if k == bad else "ok",
                                          "reason": no_model if k == bad else None} for k in outers]},
                      "floor": {"rounds": [{"outer_round": k, "status": "failed", "reason": no_floor_score}
                                           for k in outers]}},
            "says": [f"rung {r} has no selection score in round {k} ({why}): it does not compete there"
                     for k in outers for r, why in (("gmm", no_model), ("floor", no_floor_score))
                     if r == "floor" or k == bad]},
    }
    if protocol == "nested_cv":
        record["runs"]["gmm"].append({**entry("final", reason=final)})
        record["final_round"] = {"failed": {"gmm": final}}
    return record


#: The reasons the library writes, by module, each the page says in its words.
_REASON_CONSTANTS = {"fit": ("TARGET_UNDEFINED_ON_KEYS", "TARGET_NOT_FINITE", "DIVERGED", "TOO_FEW_KEYS",
                             "NOT_SCORED_ON_SELECTION", "NOT_CHOSEN", "NOT_FITTED", "FINAL_NOT_CHOSEN"),
                     "search": ("TARGET_NOT_FINITE", "NO_SUCCESSFUL_TRIAL"),
                     "apply": ("NOBODY_NESTED_CV", "NOBODY_DESCRIPTIVE", "NOBODY_UNSAID", "NOBODY_SPLIT_UNREADABLE",
                               "NOBODY_SPLIT_DIFFERS", "NOBODY_UNLABELLED", "NOBODY_RECORD_UNREADABLE",
                               "NOBODY_NONE_LABELLED")}


def test_each_reason_the_page_says_is_the_librarys_own_constant():
    import importlib

    expected = {f"{module}.{name}" for module, names in _REASON_CONSTANTS.items() for name in names}
    assert set(rv.REASON_TEMPLATES) == expected
    for key, template in rv.REASON_TEMPLATES.items():
        module, name = key.split(".")
        assert getattr(importlib.import_module(f"riseup.models.{module}"), name) == template, key


def test_every_reason_is_said_in_the_pages_words():
    inner = rv.REASON_TEMPLATES["fit.TARGET_UNDEFINED_ON_KEYS"].format(target="silhouette")
    fields = {"target": "silhouette", "value": None, "key": "gaussian_mixture", "n": 2, "what": "the select part",
              "k": 3, "reason": inner, "reasons": f"{inner}; {inner}", "rounds": "0 and 2", "path": "runs/s-0",
              "protocol": "single_split", "role": "fit", "split": "my_split", "error": "no split file"}
    for key, template in rv.REASON_TEMPLATES.items():
        said = rv.reason_words(template.format(**fields))
        assert said != template.format(**fields), key
        for word in ("'", "rung", "keys", "selection data", "outer round", "gaussian_mixture", "runs/", "{",
                     "nested_cv", "single_split", "descriptive", "kept task", "root"):
            assert word not in said, (key, word, said)
    assert rv.reason_words(rv.REASON_TEMPLATES["fit.NOT_CHOSEN"].format(**fields)) == (
        "none of the 2 settings it tried could be scored: it put these people all in one cluster, or each in a "
        "cluster of their own, where the silhouette is undefined")
    assert rv.reason_words(rv.REASON_TEMPLATES["fit.TARGET_NOT_FINITE"].format(**fields)) == "it gives no silhouette"
    assert rv.reason_words("something new happened") == "something new happened"  # unknown: as recorded
    assert "sessions" in rv.reason_words(rv.REASON_TEMPLATES["fit.TOO_FEW_KEYS"].format(**fields), level="session")


def test_an_experiment_applying_kept_models_says_whom_each_was_scored_on():
    """From the record's ``scored_on`` alone: the evaluation set of the experiment a model was kept from, with the
    count; everyone labelled, an external check; nobody, and why in the page's words; nothing for any other
    experiment. The words for how each was scored are the library's own (``models.apply``)."""
    from riseup.models import apply as apply_mod

    assert (rv.APPLY_HELD_OUT, rv.APPLY_EXTERNAL_CHECK) == (apply_mod.HELD_OUT, apply_mod.EXTERNAL_CHECK)
    record = {"scored_on": {
        "own": {"labelled": True, "same_cohort": True, "scoring": "held_out", "n_people_scored": 12, "reason": None},
        "elsewhere": {"labelled": True, "same_cohort": False, "scoring": "external_check", "n_people_scored": 1,
                      "reason": None},
        "final": {"labelled": True, "same_cohort": True, "scoring": None, "n_people_scored": None,
                  "reason": apply_mod.NOBODY_NESTED_CV},
        "split": {"labelled": True, "same_cohort": True, "scoring": None, "n_people_scored": None,
                  "reason": apply_mod.NOBODY_SPLIT_DIFFERS.format(split="my_split")}}}
    own, elsewhere, final, split = rv.applied_scoring_words(record, names={"own": "Gradient boosting"})
    assert own == ("**Gradient boosting** was kept on this dataset, so it is scored on the evaluation set of the "
                   "experiment it was kept from only (12 people): the people that experiment never fitted or chose on. "
                   "Everyone else here gets its predictions but no score.")
    assert elsewhere == ("**elsewhere** was kept on another dataset, so it is scored on everyone labelled here "
                         "(1 person): an external check.")
    assert final.startswith("**final** is scored on nobody here: its model is the final one of a nested "
                            "cross-validation") and "nested_cv" not in final
    assert split == ("**split** is scored on nobody here: the split my_split here holds other people than when its "
                     "model was kept, so whom it held out for evaluation cannot be told.")
    assert rv.applied_scoring_words({"spec": {"protocol": "single_split"}}) == []


def test_a_model_not_scored_in_some_round_is_read_from_the_record_with_what_follows():
    found = {u.rung: u for u in rv.unscored_rungs(_unscored_rung_record())}
    assert set(found) == {"gmm", "floor"}  # kmeans was scored everywhere
    gmm, floor = found["gmm"], found["floor"]
    assert gmm.unscored_rounds == (1,) and gmm.no_model_rounds == (1,)
    assert not gmm.has_results and not gmm.keeps_model
    assert gmm.final_reason.startswith("it has no model in round 1, so it keeps no model")
    assert floor.unscored_rounds == (0, 1, 2) and floor.no_model_rounds == () and floor.reasons == (
        "it gives no silhouette",)
    assert floor.has_results and floor.keeps_model  # the floor never competes, and has its results all the same
    assert rv.left_out(_unscored_rung_record()) == {"gmm"}
    assert rv.unscored_rungs({"spec": {}, "runs": {"a": [{"outer": 0, "state": "complete"}]}}) == []  # an old record


def test_the_banner_says_each_model_without_results_once_and_that_it_keeps_no_model():
    banner = rv.unscored_banner(_unscored_rung_record())
    assert banner.startswith("**Not every model has results.** **gmm** could not be scored on the model-selection "
                             "data in round 1, so it has no model there: it is left out of the results below, and it "
                             "keeps no model.")
    assert banner.count("gmm") == 1 and "floor" not in banner  # the floor has its results
    assert rv.unscored_banner(_unscored_rung_record(protocol="single_split")).startswith(
        "**Not every model has results.** **gmm** could not be scored on the model-selection set")
    clean = _unscored_rung_record()
    clean["runs"]["gmm"] = clean["runs"]["kmeans"]
    clean["overall_choice"]["rungs"]["gmm"] = clean["overall_choice"]["rungs"]["kmeans"]
    clean.pop("final_round")
    assert rv.unscored_banner(clean) is None
    # A model with results that keeps no model (its final round not fitted) is said too, with why.
    final_only = {**clean, "final_round": {"failed": {"kmeans": rv.REASON_TEMPLATES["fit.FINAL_NOT_CHOSEN"].format(
        rounds="2")}}}
    assert rv.unscored_banner(final_only).startswith("**Not every model has results.** **kmeans** keeps no model: it "
                                                     "has no model in round 2")


def test_the_choice_says_a_model_not_scored_once_with_its_rounds_and_its_reason_in_words():
    said = rv.choice_says(_unscored_rung_record()["overall_choice"])
    assert said == [
        "floor could not be scored in any of the 3 rounds (it gives no silhouette), so it did not compete.",
        "gmm could not be scored in round 1 (none of the 2 settings it tried could be scored: it put these people all "
        "in one cluster, or each in a cluster of their own, where the silhouette is undefined), so it did not "
        "compete there."]


def test_the_search_sentence_says_the_rounds_no_setting_could_be_scored_in():
    words = rv.search_words(_unscored_rung_record())
    gmm = next(w for w in words if w.startswith("gmm"))
    assert gmm == ("gmm tried 2 and 3 clusters; 2 clusters scored best in rounds 0 and 2 (silhouette 0.80 on average, "
                   "the next best 0.60), and none could be scored in round 1, so it has no results below.")
    never = _unscored_rung_record(protocol="single_split")
    assert next(w for w in rv.search_words(never) if w.startswith("gmm")) == (
        "gmm tried 2 and 3 clusters; none could be scored on the model-selection set, so it has no results.")


def test_the_trials_say_why_a_failed_trial_was_not_scored():
    from riseup.models import fit

    trials = _trials(rung=["gmm", "gmm", "kmeans"], outer_round=["1", "1", "1"], trial=[0, 1, 0],
                     status=["failed", "failed", "ok"], metric=["silhouette"] * 3, value=[None, None, 0.8])
    reason = fit.NOT_SCORED_ON_SELECTION.format(reason=fit.TARGET_UNDEFINED_ON_KEYS.format(target="silhouette"))
    reasons = pd.DataFrame({"rung": ["gmm", "gmm"], "outer_round": ["1", "1"], "trial": [0, 1],
                            "reason": [reason, reason]})
    shown = rv.trials_rows(trials, _unscored_rung_record(), reasons=reasons)
    assert list(shown[rv.WHY_COLUMN]) == ["it put these people all in one cluster, or each in a cluster of their own, "
                                          "where the silhouette is undefined"] * 2 + [""]
    assert rv.WHY_COLUMN not in rv.trials_rows(trials, _unscored_rung_record()).columns  # nothing failed: no column


def test_a_model_left_out_is_left_out_of_every_reading_pooled_over_the_rounds_and_said():
    record = _unscored_rung_record()
    rows = pd.DataFrame({"rung": ["kmeans", "gmm", "gmm@1", "floor"], "value": [1, 2, 3, 4]})
    assert list(rv.listed(rows, record)["rung"]) == ["kmeans", "floor"]
    assert rv.absent_words(record, ["kmeans", "floor"]) == (
        "Not listed: gmm, which has no results: it could not be scored on the model-selection data in some round "
        "(above).")
    assert rv.absent_words(record, ["kmeans", "gmm", "floor"]) is None  # listed after all: nothing to say


# --- a control's row, the seed summary, a tie at the best score, the kept model's cut-off --------------------------


def _headline(rungs: list[str], roles: list[str]) -> pd.DataFrame:
    n = len(rungs)
    return pd.DataFrame({"rung": rungs, "role": roles, "choice": ["unmarked"] * n, "task_set": ["task_evaluate"] * n,
                         "value": [0.5] * n, "ci_low": [0.4] * n, "ci_high": [0.6] * n, "n_participants": [40] * n})


def test_a_permutation_control_is_one_row_the_mean_over_its_draws():
    rows = _headline(["logreg", "logreg_permuted@seed0", "logreg_permuted@seed1", "logreg_permuted@seeds",
                      "net@seed0", "net@seed1", "net@seeds"],
                     ["learner", "control", "control", "control", "learner", "learner", "learner"])
    kept = rv.without_draws(rows)
    # The control's draws go; its summary stays, and a model's own seeds are kept.
    assert kept["rung"].tolist() == ["logreg", "logreg_permuted@seeds", "net@seed0", "net@seed1", "net@seeds"]
    shown = rv.headline_table(kept.reset_index(drop=True), "auroc")
    assert shown["model"].tolist() == ["logreg", "logreg_permuted, the mean over its draws", "net@seed0",
                                       "net@seed1", "net, the mean over its seeds"]
    assert "Permutation controls" in rv.DRAWS_WORDS
    # A control with no summary row (one draw) is left as it is.
    alone = _headline(["logreg", "logreg_permuted@seed0"], ["learner", "control"])
    assert rv.without_draws(alone)["rung"].tolist() == ["logreg", "logreg_permuted@seed0"]


def test_the_seed_summary_suffix_is_the_analysis_ones():
    from riseup.analysis import experiment

    assert rv.SEED_SUMMARY_SUFFIX == experiment.SEED_SUMMARY_SUFFIX


def _tie_record(rounds: list[tuple[int, list[int]]]) -> dict:
    params = [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]
    scores = [0.71, 0.78, 0.78]
    return _record(runs={"logreg": [{"outer": outer, "chosen": {"trial": 2, "tied_trials": tied}, "trials": [
        {"trial": k, "params": json.dumps(params[k]), "score": scores[k]} for k in range(3)]}
        for outer, tied in rounds]})


def test_a_tie_at_the_best_score_is_said_with_how_it_was_settled():
    """``models.search.choose`` draws one of the trials tied at the best score with the rung's seed."""
    (one,) = rv.search_words(_tie_record([(0, [1, 2])]))
    assert one.endswith(" The best score was a tie between 2 settings, equal up to rounding; the one used was drawn at "
                        "random with the model's seed, so a rerun draws the same.")
    assert "the next best 0.78" in one
    (none,) = rv.search_words(_tie_record([(0, [2])]))
    assert "tie" not in none
    (rounds,) = rv.search_words(_tie_record([(0, [2]), (1, [1, 2]), (2, [2])]))
    assert rounds.endswith(" In round 1, the best score was a tie between settings, settled by a draw with the "
                           "model's seed, so a rerun draws the same.")


def test_the_kept_models_cut_off_names_the_group_as_the_page_does():
    kept = {"learner": {"model": "logreg"}, "provenance": {"split": {"name": "demo_v1"}},
            "decision_rule": {"level": "participant", "aggregation": "mean_probability",
                              "threshold": {"policy": "train_prevalence", "value": 0.25}}}
    words = rv.kept_words(kept, positive="case")
    assert "deciding at 0.25 (the share of *case* among the people it was fitted on)" in words
    assert "positives" not in words and "positives" not in rv.kept_words(kept)
    # The share counts what the task scores: at the session level, recording sessions (not people).
    kept["decision_rule"]["level"] = "session"
    assert "(the share of *case* among the recording sessions it was fitted on)" in rv.kept_words(kept, positive="case")


def test_a_kept_vote_says_how_its_windows_vote_and_the_cut_off_each_is_compared_with():
    kept = {"learner": {"model": "logreg"}, "provenance": {"split": {"name": "demo_v1"}},
            "decision_rule": {"level": "participant", "aggregation": "majority_vote",
                              "threshold": {"policy": "fixed", "value": 0.5}}}
    assert rv.kept_words(kept, positive="case") == (
        "Fitted as **logreg**, on the split `demo_v1`; it scores one person by a vote of its windows, each window at "
        "or above the cut-off voting for *case* and the result being that group when at least half do, deciding at "
        "0.5 (fixed in the experiment).")
    assert "voting for the group a high score points to and the result being that group" in rv.kept_words(kept)


def _vote_record(level: str = "session", cut: float = 0.3) -> dict:
    record = _record()
    record["spec"]["metrics"]["threshold_policy"] = {"policy": "fixed", "value": cut}
    record["spec"]["level_aggregation"] = {"units": "majority_vote", "blocks": "mean"}
    record["spec"]["task_spec"]["level"] = level
    return record


def test_under_a_vote_the_cut_off_is_said_as_each_windows_and_every_score_reads_it():
    """0.3 is compared with each window's probability, a session is counted at a share of one half, and every score
    reads the cut-off, the AUROC too, as the kept model's sentence says the vote."""
    words = rv.cutoff_words(_vote_record())
    assert words == ("**The cut-off**: 0.3, the number the experiment gives, is compared with each window's "
                     "probability: a window at or above it votes for *unwell*, and a recording session is counted in "
                     "*unwell* when at least half its windows do. So every score reads it, the AUROC too, which ranks "
                     "recording sessions by their share of windows voting for *unwell*.")
    mean = _vote_record()
    mean["spec"]["level_aggregation"]["units"] = "mean_probability"
    assert "each window" not in rv.cutoff_words(mean)


def test_under_a_vote_no_calibration_curve_is_drawn_and_the_page_says_why():
    """A session's score under a vote is a share of windows, not a probability: the curve is not drawn, as the Brier
    score is refused for a vote. Under a mean nothing is said here; the curve's other conditions decide."""
    words = rv.vote_calibration_words(_vote_record(), "unwell")
    assert words == rv.VOTE_CALIBRATION_NOT_DRAWN.format(group="*unwell*", unit="recording session")
    assert "not a probability" in words and "No calibration curve" in words
    mean = _vote_record()
    mean["spec"]["level_aggregation"]["units"] = "mean_probability"
    assert rv.vote_calibration_words(mean, "unwell") is None
    assert rv.vote_calibration_words({"spec": {"level_aggregation": None}}, "unwell") is None  # a novelty record


def test_every_aggregator_a_kept_model_of_groups_or_numbers_carries_has_its_words():
    """A kept model's sentence never falls back to an aggregator's code name; a clustering's rule is its nearest
    cluster, said elsewhere."""
    from riseup.analysis import aggregate
    from riseup.models import schema

    carried = {name for name, a in aggregate.AGGREGATORS.items() if set(a.kinds) - {schema.CLUSTERING}}
    assert carried == {"mean_probability", "majority_vote", "mean_value"}
    assert carried <= set(rv.AGGREGATION_WORDS)


# --- a clustering compared with a label file afterwards (a cluster comparison) --------------------------------------


def test_the_instant_tables_agreement_withheld_is_worded_from_the_readers_note_and_points_to_the_comparison():
    """A label file the experiment did not name, or one whose people it does not say were drawn from the
    population, points to the comparison below; the study's own file under its case-control answer does not (the
    runner refuses a comparison with it); fewer than two categories says so."""
    assert not hasattr(rv, "NOT_READ")
    unnamed = rv.agreement_withheld_words([rv.UNNAMED_GROUPING], own=False)
    assert unnamed == rv.AGREEMENT_WITHHELD_WORDS["unnamed"] and rv.COMPARE_HEADING in unnamed
    not_drawn = rv.agreement_withheld_words([None, rv.NO_REPRESENTATIVE_GROUPING], own=False)
    assert not_drawn.startswith("AMI and ARI are not computed here") and rv.COMPARE_HEADING in not_drawn
    own = rv.agreement_withheld_words([rv.NO_REPRESENTATIVE_GROUPING], own=True)
    assert "⑥ on Study design" in own and rv.COMPARE_HEADING not in own
    assert rv.agreement_withheld_words(["AMI and ARI need two states among the keys read; fewer are held here"],
                                       own=False) == rv.AGREEMENT_WITHHELD_WORDS["few_categories"]
    for words in rv.AGREEMENT_WITHHELD_WORDS.values():
        assert words.startswith("AMI and ARI are not computed")
    assert rv.own_labelling({"spec": {"task_spec": {"labelling": "mood"}}}) == "mood"
    assert rv.own_labelling({"spec": {"task_spec": {"labelling": None}}}) is None


def test_the_readers_notes_are_copied_word_for_word():
    from riseup.analysis import clustering

    assert rv.NO_REPRESENTATIVE_GROUPING == clustering.NO_REPRESENTATIVE_GROUPING
    assert rv._NOT_READ_ROWS == {clustering.MIXED, clustering.UNLABELLED}
    assert rv.UNNAMED_GROUPING == clustering.UNNAMED_GROUPING


def _overlap(cells: dict[tuple, int], *, ami=None, ari=None, ami_interval=None, ari_interval=None, mixed=0,
             unlabelled=0, split=0, enrichment=(), column_shares=(), odds_ratios=(), note=None,
             n_representative=None) -> dict:
    """An ``Overlap.record()`` as a comparison's record holds it: ``cells`` maps ``(cluster, category)`` to people,
    wholly in one category and one cluster; the mixed, unlabelled and split people are counted apart. Intervals
    absent where none."""
    contingency = [{"cluster": c, "state": s, "n": n} for (c, s), n in cells.items()]
    contingency += [{"cluster": 0, "state": "mixed", "n": mixed}] if mixed else []
    contingency += [{"cluster": 0, "state": "unlabelled", "n": unlabelled}] if unlabelled else []
    contingency += [{"cluster": "split across clusters", "state": "well", "n": split}] if split else []
    mix: dict[str, int] = {}
    for (_, category), n in cells.items():
        mix[category] = mix.get(category, 0) + n
    read = sum(cells.values())
    out = {"contingency": contingency, "class_mix": mix, "ami": ami, "ari": ari, "enrichment": list(enrichment),
           "column_shares": list(column_shares), "odds_ratios": list(odds_ratios), "n_keys": read + mixed + unlabelled,
           "n_mixed": mixed, "n_unlabelled": unlabelled, "n_read": read, "n_participants": read,
           "participants_by_state": mix, "note": note, "n_people": read + mixed + unlabelled + split,
           "n_split": split, "read_per": "participant", "n_representative": n_representative}
    if ami_interval:
        out["ami_interval"] = list(ami_interval)
    if ari_interval:
        out["ari_interval"] = list(ari_interval)
    return out


_CELLS = {(0, "unwell"): 8, (0, "well"): 3, (1, "unwell"): 2, (1, "well"): 12}


def _comparison(**fields) -> dict:
    """A comparison's record (single_split, drawn from the population), as ``readers.cluster_comparisons`` returns it."""
    base = {
        "comparison_id": "cc-0123456789abcdef", "kind": "cluster_comparison", "created": "2026-11-20T14:03:07+00:00",
        "analysis_id": "ex-00000000000000aa", "task": "trait_unsupervised", "experiment": "single",
        "protocol": "single_split", "units_hash": "u", "labelling": "sex_again", "label_source_version": "v1",
        "labelling_mode": "session", "sampling": "population", "representative": "all", "reference_category": None,
        "side": "evaluate", "funnel": {"in_file": 36, "clustered": 25, "on_side": 25},
        "readings": [{"rung": "gmm", "model": "gaussian_mixture", "fold": 0,
                      "overlap": _overlap(_CELLS, ami=0.31, ari=0.28, ami_interval=(0.1, 0.5))},
                     {"rung": "kmeans", "model": "kmeans", "fold": 0,
                      "overlap": _overlap(_CELLS, ami=0.31, ari=0.28, ami_interval=(0.1, 0.5),
                                          ari_interval=(0.05, 0.45))},
                     {"rung": "dummy", "model": "dummy_cluster", "fold": 0,
                      "overlap": _overlap(_CELLS, ami=0.0, ari=-0.01, ami_interval=(-0.02, 0.03),
                                          ari_interval=(-0.03, 0.02))}],
        "scores": [{"rung": r, "fold": "all", "metric": m, "value": v, "ci_low": lo, "ci_high": hi,
                    "n_participants": 25}
                   for r, m, v, lo, hi in [("gmm", "ami", 0.31, 0.1, 0.5), ("gmm", "ari", 0.28, None, None),
                                           ("kmeans", "ami", 0.31, 0.1, 0.5), ("kmeans", "ari", 0.28, 0.05, 0.45),
                                           ("dummy", "ami", 0.0, -0.02, 0.03), ("dummy", "ari", -0.01, -0.03, 0.02)]],
        "notes": [], "software": {}, "bootstrap": {"n": 20, "seed": 0, "alpha": 0.05},
        "label_file": "current", "stale": False}
    return {**base, **fields}


def _experiment(chosen: str | None = "kmeans", **fields) -> dict:
    rungs = {"gmm": {"role": "learner"}, "kmeans": {"role": "learner"}, "dummy": {"role": "reference"}}
    return {"spec": {"protocol": "single_split", "task_spec": {"labelling": "mood", "split": "demo"}},
            "overall_choice": {"chosen": chosen, "rungs": rungs}, **fields}


def _table(comparison: dict, experiment: dict) -> pd.DataFrame:
    from riseup.experiments import results as experiment_results

    rows = experiment_results.agreement_rows(pd.DataFrame(comparison["scores"]),
                                             per_part=rv.read_per_part(comparison))
    return rv.comparison_table(rv.agreement_table(rows, per_part=rv.read_per_part(comparison)), experiment)


def test_a_comparison_is_listed_by_its_file_its_answer_and_its_date_and_marked_when_its_file_moved():
    assert rv.comparison_label(_comparison()) == "sex_again · drawn from the population · 2026-11-20 14:03 UTC"
    case_control = _comparison(representative=None, sampling="case-control")
    assert rv.sampling_words(case_control) == "a number chosen for each category"
    column = _comparison(representative={"column": "site", "values": ["A", "B"]}, sampling="column")
    assert rv.sampling_words(column) == "those marked A and B in `site` drawn from the population"
    changed = _comparison(label_file="changed", stale=True)
    assert rv.comparison_label(changed).endswith(" · the label file has changed since")
    assert rv.label_file_words(changed).startswith("**The label file has changed since**: `sex_again` was rewritten")
    missing = _comparison(label_file="missing", stale=True)
    assert rv.comparison_label(missing).endswith(" · the label file is gone")
    assert rv.label_file_words(missing).startswith("**The label file is gone**")
    assert rv.label_file_words(_comparison()) is None


def test_who_could_be_read_and_who_each_model_read_are_said_exactly():
    comparison = _comparison()
    assert rv.funnel_words(comparison) == (
        "**Who could be read**: 36 people hold a category in `sex_again`; this experiment put 25 people in clusters "
        "where it read them, and 25 of them are among the file's.")
    assert rv.side_words(comparison) == "Read " + rv.SCORED_ON_WORDS["task_evaluate"] + "."
    assert rv.side_words(_comparison(side="outer_rounds")) == "Read " + rv.SCORED_ON_WORDS[None] + "."
    assert rv.side_words(_comparison(side="in_sample")) == "Read " + rv.SCORED_ON_WORDS["descriptive"] + "."
    words = rv.reading_words(_overlap(_CELLS, mixed=2, unlabelled=3, split=1))
    assert words == ("Of the 31 people of this file this model put in clusters, 25 are read: wholly in one category and in one "
                     "cluster. Not read: 2 whose windows carry two categories (*mixed*), 3 with a window carrying none "
                     "(*unlabelled*) and 1 whose recordings fall as often in one cluster as in another (*split across "
                     "clusters*).")
    marked = rv.reading_words(_overlap(_CELLS, n_representative=20), representative={"column": "site", "values": ["A"]})
    assert "and marked in `site` as drawn from the population (20 marked)" in marked


def test_the_comparison_table_puts_the_experiments_own_choice_first_and_marks_no_best_model():
    comparison, experiment = _comparison(), _experiment("kmeans")
    table = _table(comparison, experiment)
    assert table["model"].tolist() == ["kmeans", "gmm", "dummy"]
    assert table[rv.CHOICE_COLUMN].tolist() == [rv.CHOICE_MARK, "", ""]
    assert table["is"].tolist() == ["model", "model", "trivial baseline"]
    assert rv.BEST_MARK not in table.to_string() and "best" not in table.columns
    assert table["AMI interval"].tolist()[0] == "0.100 to 0.500"
    # A Describe experiment chooses nothing: nothing is marked, the order kept.
    nothing = _table(comparison, _experiment(None))
    assert nothing["model"].tolist() == ["gmm", "kmeans", "dummy"] and set(nothing[rv.CHOICE_COLUMN]) == {""}
    # A seeded fit is its model's.
    seeded = _comparison(scores=[{**r, "rung": "kmeans@seed1"} for r in comparison["scores"] if r["rung"] == "kmeans"])
    assert _table(seeded, experiment)[rv.CHOICE_COLUMN].tolist() == [rv.CHOICE_MARK]


def test_a_value_without_an_interval_says_why():
    comparison = _comparison()
    assert rv.no_interval_words(comparison, _table(comparison, _experiment())) == rv.NO_INTERVAL_WORDS["cannot_vary"]
    none_drawn = _comparison(bootstrap={"n": 0, "seed": 0, "alpha": 0.05})
    assert rv.no_interval_words(none_drawn, _table(comparison, _experiment())) == rv.NO_INTERVAL_WORDS["no_draws"]
    every = _comparison(scores=[r for r in comparison["scores"] if r["rung"] != "gmm"])
    assert rv.no_interval_words(every, _table(every, _experiment())) is None


def test_a_model_the_experiment_left_out_is_left_out_of_the_comparison_too():
    """``left_out``: a model with a round it could not be scored in has no results over the rounds."""
    experiment = _experiment("kmeans", runs={"gmm": [{"outer": 0, "state": "failed", "failed_at": "selection"}]})
    assert [r["rung"] for r in rv.readings_of(_comparison(), experiment)] == ["kmeans", "dummy"]
    assert [r["rung"] for r in rv.readings_of(_comparison(), _experiment("gmm"))] == ["gmm", "kmeans", "dummy"]


def test_case_control_shows_no_ami_and_says_what_it_shows_instead_with_its_reference_category():
    shares = [{"cluster": 0, "category": "unwell", "n": 8, "n_category": 10, "share": 0.8},
              {"cluster": 1, "category": "unwell", "n": 2, "n_category": 10, "share": 0.2},
              {"cluster": 0, "category": "well", "n": 3, "n_category": 15, "share": 0.2},
              {"cluster": 1, "category": "well", "n": 12, "n_category": 15, "share": 0.8}]
    odds = [{"cluster": 0, "category": "unwell", "reference": "well", "a": 8, "b": 2, "c": 3, "d": 12,
             "odds_ratio": 16.0, "ci_low": 2.2, "ci_high": 116.0},
            {"cluster": 1, "category": "unwell", "reference": "well", "a": 2, "b": 8, "c": 12, "d": 3,
             "odds_ratio": None, "ci_low": None, "ci_high": None}]
    overlap = _overlap(_CELLS, column_shares=shares, odds_ratios=odds, note=rv.NO_REPRESENTATIVE_GROUPING)
    comparison = _comparison(representative=None, sampling="case-control", reference_category="well", scores=[],
                             readings=[{"rung": "kmeans", "model": "kmeans", "fold": 0, "overlap": overlap}])
    words = rv.case_control_words(comparison)
    assert words.startswith("**AMI and ARI are not computed**: you said the people in `sex_again` were recruited")
    assert "against *well*" in words
    assert rv.case_control_words(_comparison()) is None
    assert rv.reference_of({**comparison, "reference_category": None}) == "well"
    table = rv.odds_ratio_table(overlap)
    assert table.columns.tolist() == ["cluster", "category", "against", "odds ratio", "95% interval",
                                      *rv.ODDS_RATIO_COUNT_COLUMNS]
    # The four counts, two to a cell, in this cluster / in the others: the caption says which is which.
    category, against = rv.ODDS_RATIO_COUNT_COLUMNS
    assert table[category].tolist() == ["8 / 2", "2 / 8"] and table[against].tolist() == ["3 / 12", "12 / 3"]
    assert "*in this cluster / in the other clusters*" in rv.ODDS_RATIO_WORDS
    assert rv._pair_words(1030, 4) == "1,030 / 4"
    # An undefined odds ratio is an empty cell, as the caption says, never a gap a table draws as "None".
    assert table["odds ratio"].tolist() == ["16.000", ""] and table["95% interval"].tolist() == ["2.200 to 116.000", ""]
    assert "empty" in rv.ODDS_RATIO_WORDS.lower() and "empty" in rv.ENRICHMENT_WORDS.lower()
    spread = rv.shares_table(overlap)
    assert spread.loc["cluster 0", "unwell"] == "8 of 10 (80%)" and spread.loc["cluster 1", "well"] == "12 of 15 (80%)"
    assert rv.enrichment_table(overlap) is None
    assert "hold if the people were chosen by these categories alone" in rv.ODDS_RATIO_WORDS
    # Drawn from the population: the enrichment, and neither of case-control's tables.
    enriched = _overlap(_CELLS, enrichment=[{"cluster": 0, "class": "unwell", "n": 8, "n_cluster": 11,
                                            "share": 8 / 11, "odds_ratio": 16.0},
                                           {"cluster": 1, "class": "unwell", "n": 0, "n_cluster": 14,
                                            "share": 0.0, "odds_ratio": None}])
    assert rv.enrichment_table(enriched)["people"].tolist() == [8, 0]
    assert rv.enrichment_table(enriched)["odds ratio against the other clusters"].tolist() == ["16.000", ""]
    assert rv.ratio_words(float("nan")) == "" and rv.ratio_words(float("inf")) == "" and rv.ratio_words(0.0) == "0.000"
    assert rv.shares_table(enriched) is None and rv.odds_ratio_table(enriched) is None
    # Every number these tables write as text is named, for a table to align it right as it does its numbers.
    as_text = {c for frame in (table, rv.enrichment_table(enriched)) for c in frame.columns
               if c not in {"cluster", "category", "against", "95% interval"} and frame[c].map(type).eq(str).all()}
    assert as_text == rv.NUMBERS_AS_TEXT


def test_a_readings_people_by_category_are_said_read_by_ami_only_where_they_were():
    """Under case-control the reader fills ``class_mix`` with the people in one category and one cluster, which AMI and
    ARI do not read: the page says so."""
    read = rv.class_mix_words(_overlap(_CELLS, ami=0.3, ari=0.2))
    assert read == "People read by AMI and ARI, by category: unwell 10, well 15."
    case_control = rv.class_mix_words(_overlap(_CELLS))
    assert case_control == "People in one category and one cluster, by category: unwell 10, well 15."
    assert rv.class_mix_words({"class_mix": {}}) is None


def test_beside_a_reading_its_case_control_tables_or_each_cluster_against_the_rest():
    odds = [{"cluster": 0, "category": "unwell", "reference": "well", "a": 8, "b": 2, "c": 3, "d": 12,
             "odds_ratio": 16.0, "ci_low": 2.2, "ci_high": 116.0}]
    shares = [{"cluster": 0, "category": "unwell", "n": 8, "n_category": 10, "share": 0.8}]
    case_control = _overlap(_CELLS, column_shares=shares, odds_ratios=odds)
    assert rv.overlap_reference(case_control) == "well"
    beside = rv.beside_tables(case_control)
    assert [h for h, _, _ in beside] == [rv.SHARES_HEADING, rv.ODDS_RATIO_HEADING]
    assert beside[1][2] == rv.ODDS_RATIO_WORDS.format(reference="well")
    population = _overlap(_CELLS, enrichment=[{"cluster": 0, "class": "unwell", "n": 8, "n_cluster": 11,
                                              "share": 8 / 11, "odds_ratio": 16.0}])
    assert [h for h, _, _ in rv.beside_tables(population)] == [rv.ENRICHMENT_HEADING]
    assert rv.beside_tables(population, enrichment=False) == [] and rv.overlap_reference(population) is None


def test_the_notes_are_worded_from_the_records_facts_never_from_its_own_sentences():
    plain = rv.comparison_notes(_comparison(), _experiment())
    assert plain == [rv.BASELINE_CHECK_WORDS]  # the trivial baseline is read: a check, never the reference
    # Under case-control neither AMI nor ARI is computed: its odds ratios are the check.
    assert rv.comparison_notes(_comparison(representative=None), _experiment()) == [rv.BASELINE_CHECK_CASE_CONTROL_WORDS]
    one_to_one = _overlap({(0, "unwell"): 11, (1, "well"): 14}, ami=1.0, ari=1.0, mixed=1, unlabelled=2)
    few = _overlap({(0, "unwell"): 4, (1, "well"): 14, (1, "unwell"): 1}, ami=0.4, ari=0.3)
    comparison = _comparison(side="in_sample", labelling_mode="span", notes=["the engine's own sentence"],
                             readings=[{"rung": "kmeans", "model": "kmeans", "fold": 0, "overlap": one_to_one},
                                       {"rung": "gmm", "model": "gaussian_mixture", "fold": 0, "overlap": few}])
    notes = rv.comparison_notes(comparison, _experiment())
    assert notes == [rv.IN_SAMPLE_WORDS, rv.SPAN_WORDS, rv.WHOLLY_IN_ONE_WORDS.format(file="sex_again"),
                     rv.FEW_PEOPLE_WORDS.format(category="unwell", few=10, where="5"),
                     rv.ONE_TO_ONE_WORDS.format(model="kmeans", file="sex_again")]
    assert "the engine's own sentence" not in notes
    assert "split page" not in notes[3] and "fewer than 10 people read (5), so any number" in notes[3]
    assert "interval" not in rv.FEW_PEOPLE_WORDS  # under case-control a zero cell leaves no interval


def test_a_permutation_control_not_compared_is_said_from_the_experiment_never_in_the_engines_words():
    """The engine records why a control is not read in its own words (its rung, the task's classes); the page says
    it from the fact: a model of the experiment in the role ``control`` that the comparison holds no reading of."""
    from riseup.analysis import clustering

    experiment = _experiment()
    experiment["overall_choice"]["rungs"]["kmeans_permuted"] = {"role": "control"}
    engine = [clustering._CONTROL_LEFT_OUT.format(rung="kmeans_permuted")]  # the record's note, as written
    assert "rung" in engine[0] and "classes" in engine[0]
    notes = rv.comparison_notes(_comparison(notes=engine), experiment)
    assert notes == [rv.BASELINE_CHECK_WORDS, rv.CONTROL_NOT_COMPARED_WORDS.format(model="kmeans_permuted")]
    assert not any("rung" in n or "classes" in n for n in notes)
    # A model of another role, or a control the comparison read, is not said to be left out.
    assert rv.comparison_notes(_comparison(notes=engine), _experiment()) == [rv.BASELINE_CHECK_WORDS]
    read = _comparison(readings=[*_comparison()["readings"],
                                 {"rung": "kmeans_permuted", "model": "kmeans", "fold": 0,
                                  "overlap": _overlap(_CELLS, ami=0.0, ari=0.0)}])
    assert rv.CONTROL_NOT_COMPARED_WORDS.format(model="kmeans_permuted") not in rv.comparison_notes(read, experiment)


def test_a_table_one_to_one_is_said_only_where_ami_was_read_on_people_drawn_from_the_population():
    """Under case-control no AMI is read, so nothing reads 1; under a marked part AMI reads the marked people only,
    while the table holds everyone, so the table cannot say it. Only drawn from the population is it said."""
    cells = {(0, "unwell"): 11, (1, "well"): 14}
    said = rv.ONE_TO_ONE_WORDS.format(model="kmeans", file="sex_again")

    def notes(representative, overlap):
        reading = [{"rung": "kmeans", "model": "kmeans", "fold": 0, "overlap": overlap}]
        return rv.comparison_notes(_comparison(representative=representative, readings=reading), _experiment())

    assert said in notes("all", _overlap(cells, ami=1.0, ari=1.0))
    assert said not in notes(None, _overlap(cells))  # case-control: "AMI and ARI are not computed"
    assert said not in notes({"column": "site", "values": ["A"]}, _overlap(cells, ami=1.0, ari=1.0,
                                                                            n_representative=12))
    assert said not in notes("all", _overlap(cells))  # drawn from the population, but no AMI read on it


def test_an_ami_of_one_is_said_from_a_table_one_to_one_never_from_the_number():
    """A reading whose AMI rounds to 1 but whose table is not one to one is not said; one that is, is."""
    assert rv.one_to_one(_overlap({(0, "a"): 5, (1, "b"): 7}, mixed=3, unlabelled=2, split=1))
    assert not rv.one_to_one(_overlap({(0, "a"): 5, (1, "b"): 7, (1, "a"): 1}, ami=1.0))
    assert not rv.one_to_one(_overlap({(0, "a"): 5}))  # one cluster and one category: nothing to agree on
    assert not rv.one_to_one(_overlap({(0, "a"): 5, (0, "b"): 7}))


def test_few_people_under_nested_cv_names_the_parts():
    readings = [{"rung": "kmeans", "fold": k, "overlap": _overlap({(0, "a"): n, (1, "b"): 12})}
                for k, n in ((0, 3), (1, 12), (2, 4))]
    (words,) = rv.few_people_words(readings, per_part=True)
    assert words == rv.FEW_PEOPLE_WORDS.format(category="a", few=10, where="part 0: 3 and part 2: 4")


def test_every_new_word_of_the_comparison_speaks_the_pages_vocabulary_and_calls_nothing_significant():
    import re

    said = [*rv.AGREEMENT_WITHHELD_WORDS.values(), rv.COMPARE_HEADING, rv.COMPARE_BUTTON, rv.COMPARE_WORDS,
            rv.OWN_LABELLING_WORDS, rv.CHOOSES_NOTHING_WORDS, rv.KEPT_HEADING, rv.NO_COMPARISONS_WORDS,
            *rv.SAMPLING_WORDS.values(), *rv.LABEL_FILE_MARKS.values(), *rv.LABEL_FILE_WORDS.values(),
            rv.SPAN_WORDS, rv.WHOLLY_IN_ONE_WORDS, rv.IN_SAMPLE_WORDS, rv.CASE_CONTROL_WORDS, rv.ODDS_RATIO_WORDS,
            rv.SHARES_WORDS, rv.ENRICHMENT_WORDS, rv.ONE_TO_ONE_WORDS, rv.BASELINE_CHECK_WORDS, rv.BASELINE_CHECK_CASE_CONTROL_WORDS,
            rv.FEW_PEOPLE_WORDS,
            *rv.CLASS_MIX_WORDS.values(),
            *rv.NO_INTERVAL_WORDS.values(), rv.CHOICE_COLUMN, rv.CHOICE_MARK,
            rv.funnel_words(_comparison()), rv.reading_words(_overlap(_CELLS))]
    banned = re.compile(r"\b(outcomes?|states?|targets?|class|classes|predict\w*|floors?|rungs?|significant\w*|"
                        r"representative|grouping)\b", flags=re.I)
    for words in said:
        assert not banned.search(words), words
        assert "—" not in words, words
