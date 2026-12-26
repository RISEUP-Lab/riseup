"""``riseup.viz.views.models_view``: the Models tab's words, from the registries' answers as plain data."""

from __future__ import annotations

import copy
import re

import pandas as pd
import pytest

from riseup.experiments import pipeline
from riseup.models import registry
from riseup.models import schema
from riseup.models.tasks import presets
from riseup.viz.views import models_view as view

#: An invented session-level task with two classes, the shape of a study's own task spec.
_TASK = {
    "task": "trait_supervised",
    "labelling": "status",
    "labelling_mode": "session",
    "level": "session",
    "classes": {"cases": ["condition_a/active", "condition_b/active"], "controls": ["condition_a/remitted", "control"]},
    "positive_class": "cases",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0},
    "split": "my_split",
    "mixed_participants": "refuse",
    "report_groups": {"control": {"states": ["control"]}, "remitted": {"states": ["condition_a/remitted"]}},
}


def test_model_selection_states_no_fact_of_the_design_and_says_what_is_chosen_where_nothing_is_asked():
    """Models ①: the design is Study design ⑤'s, so ① states no fact of it; under
    Hold-out and Describe it says what is chosen and asks nothing; under nested cross-validation it asks the question."""
    from riseup.viz.views import split_use

    assert not hasattr(view, "protocol_fact")
    hold_out, nested, describe = (split_use.protocol_of(d) for d in split_use.DESIGNS)
    assert view.selection_words(hold_out) == view.HOLD_OUT_SELECTION_WORDS == (
        "Each model's hyperparameters and the best model are chosen on the model-selection set, as set out in step ⑤ "
        "of the Study design tab. Nothing to choose here.")
    # ③ under Describe, and ③'s help: hyperparameters, never "settings".
    assert view.DESCRIBE_SCORE_WORDS == ("Nothing is chosen: each combination of hyperparameters is a model of its "
                                         "own, and every model is read.")
    assert "each model's hyperparameters, and the overall winner" in view.METRIC_HELP
    for words in (view.HOLD_OUT_SELECTION_WORDS, view.DESCRIBE_SCORE_WORDS, view.METRIC_HELP,
                  view.CLUSTERING_METRIC_HELP, *view.inner_captions(clustering=False, tuned_cutoff_refused=True),
                  *view.inner_captions(clustering=True, tuned_cutoff_refused=False)):
        assert not re.search(r"\bsettings?\b", words), words
    assert view.selection_words(describe) == view.DESCRIBE_SELECTION_WORDS == (
        "Nothing is chosen: every model is read on everyone.")
    assert view.selection_words(nested) is None and view.selection_words(None) is None
    assert view.INNER_QUESTION == "How should each round choose its best model?"
    assert view.INNER_WORDS == {"holdout": "On the next fold, as its model-selection set",
                                "cv": "By cross-validation over the remaining folds"}


def test_the_nested_glossary_entry_says_the_kept_model_in_study_design_fives_words_under_either_answer():
    """The entry says the final model in Study design ⑤'s own words (``split_use.DESIGN_CAPTIONS``), never "the same
    is then done once more on everyone", exact under cross-validation over the rest only."""
    from riseup.viz.views import model as model_view
    from riseup.viz.views import split_use

    entry = model_view.GLOSSARY["nested cross-validation"]
    kept = ("Then a final model learns from everyone, with the hyperparameters that scored best on the rounds' "
            "model-selection folds (or, with cross-validation over the rest, chosen by one more cross-validation over "
            "every fold), and that model is kept")
    assert kept in entry and kept in split_use.DESIGN_CAPTIONS[split_use.NESTED].split("\n\n")[1]
    assert "once more on everyone" not in entry


def test_each_answer_says_what_it_costs_and_what_it_takes_for_labels_and_for_clusters():
    """A network under the next fold only; the cut-off chosen on the model-selection set refused there, said only
    where ③ asks it, the term defined at this, its first use; for a clustering, a model's own label-free score
    instead of a network (no clustering model is one)."""
    nxt, cv = view.inner_captions(clustering=False, tuned_cutoff_refused=True)
    assert nxt == ("Quicker: fewer models to train. Takes every model, deep-learning ones included. With this answer, "
                   "③ cannot choose the cut-off (the score that separates the two groups) on the model-selection "
                   "set.")
    assert cv == ("Every combination of hyperparameters is tried on each remaining fold in turn, so the choice rests "
                  "on more people and is steadier. Slower: each combination is trained once per remaining fold (the "
                  "plan in ⑤ counts every model trained). Deep-learning models are not available with it: they need "
                  "the first answer, on the next fold.")
    # "steadier", as the advice above the question says it (``INNER_ADVICE``), and no more
    assert "steadier" in view.INNER_ADVICE and not [w for w in ("reliable", "better") if w in cv]
    nxt, cv_again = view.inner_captions(clustering=False, tuned_cutoff_refused=False)
    assert "cut-off" not in nxt and cv_again == cv
    nxt, cv = view.inner_captions(clustering=True, tuned_cutoff_refused=False)
    assert nxt == ("Quicker: fewer models to train. Takes every model, one choosing its own hyperparameters by a score "
                   "that reads no label included.")
    assert cv.endswith("Slower: each combination is trained once per remaining fold (the plan in ⑤ counts every model "
                       "trained). A model choosing its own hyperparameters by a score that reads no label is not "
                       "available with it: it needs the first answer, on the next fold.")
    assert not [c for c in (nxt, cv) if "deep-learning" in c.lower() or "fit" in c.lower()]
    # ⑤'s plan counts the same models trained (``n_fits``), in the same words.
    assert "9 models trained in all" in view.plan_sentence({"protocol": "nested_cv", "rounds": 3, "n_fits": 9})


def test_under_cross_validation_each_setting_is_trained_once_per_remaining_fold():
    """Against the library: under ``inner: "cv"`` each outer round's inner rounds are one per remaining fold
    (each the model-selection fold of one), so a setting is trained once per remaining fold; under ``"holdout"`` once
    per round (``models.experiment.rounds_for``)."""
    from riseup.models import experiment

    for k in (3, 5):
        for spec in experiment.rounds_for("nested_cv", k, inner="cv")[:-1]:
            assert len(spec.inner) == k - 1 == len(spec.fit_parts)
            assert sorted(select for _, select in spec.inner) == sorted(spec.fit_parts)
        for spec in experiment.rounds_for("nested_cv", k, inner="holdout")[:-1]:
            assert spec.inner is None and spec.select_part is not None


def test_each_rounds_model_selection_is_worded_as_the_library_runs_and_loads_it():
    """``inner: "holdout"`` selects on fold (k + 1) mod K; ``inner: "cv"`` runs inner rounds over every fold but the
    one evaluated (``models.experiment.rounds_for``). What each caption says each answer refuses is the loader's:
    a network under ``cv``, a cut-off chosen on the model-selection set under ``holdout``, and a clustering model
    choosing its own setting by a label-free score under ``cv``; no clustering model is a network."""
    from riseup.experiments import compose
    from riseup.models import experiment

    assert set(view.INNER_WORDS) == set(experiment.INNERS)
    for spec in experiment.rounds_for("nested_cv", 5, inner="holdout")[:-1]:
        assert spec.select_part == (spec.evaluate_part + 1) % 5
    for spec in experiment.rounds_for("nested_cv", 5, inner="cv")[:-1]:
        assert {j for _, j in spec.inner} == set(range(5)) - {spec.evaluate_part}

    task = copy.deepcopy(_TASK)

    def refusal(experiment_dict: dict, task_dict: dict) -> str | None:
        experiment_dict["task"] = task_dict
        try:
            experiment.load_experiment(experiment_dict)
        except ValueError as error:
            return str(error)
        return None

    network = {"mlp": compose.rung_body("mlp", channels=["enmo"], params={"max_epochs": 2})}
    for inner, refused in (("holdout", False), ("cv", True)):
        spec = compose.experiment_dict(target_kind="classes", protocol="nested_cv", inner=inner, seed=0,
                                       metric="auroc", rungs=network, task=task)
        assert (refusal(spec, task) is not None) == refused, inner
    tuned = {inner: compose.threshold_refusals(task, protocol="nested_cv", inner=inner)["tuned"]
             for inner in experiment.INNERS}
    assert tuned["holdout"] and tuned["cv"] is None
    clustering = compose.clustering_task_dict(
        labelling=None, labelling_mode=None, level="participant",
        unit={"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}, split="mine_v1", classes=None,
        positive_class=None, representative=None, mixed_participants=None)
    own = compose.clustering_rung_body("kmeans", sources=["features:E60_L1_S1_enmo[descriptive]"], chosen_by="silhouette",
                                       search={"method": "grid", "seed": 0,
                                               "parameters": {"n_clusters": {"values": [2, 3]}}})
    for inner, refused in (("holdout", False), ("cv", True)):
        spec = compose.clustering_experiment_dict(protocol="nested_cv", inner=inner, seed=0, metric="silhouette",
                                                  rungs={"kmeans": own}, groupings=[], labelled=False, n_classes=0)
        assert (refusal(spec, clustering) is not None) == refused, inner
    networks = {key for key, d in compose.models_for("binary").items() if d.get("input_kind") == "array"}
    assert networks and not networks & set(compose.clustering_models("nested_cv"))


def _units(rows: list[tuple[str, int | None, str]]) -> pd.DataFrame:
    """A study's units as the plan builds them, one row per window: ``(participant_id, outer_fold, target)``."""
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "outer_fold": pd.array([r[1] for r in rows], dtype="Int64"),
                         "target": pd.array([r[2] for r in rows], dtype="string")})


def test_one_folds_sizes_count_each_groups_people_from_the_studys_units():
    """People, never windows: a person with three windows counts once; a person with windows in two groups counts in
    both, as the plan counts the people per part; every group is a column in ②'s order, 0 where a fold holds nobody of
    it; a unit with no fold is nobody's; without groups, one column of people; ``None`` where no unit has a fold."""
    units = _units([("p1", 0, "cases"), ("p1", 0, "cases"), ("p1", 0, "cases"), ("p2", 0, "controls"),
                    ("p3", 1, "cases"), ("p3", 1, "controls"), ("p4", 1, "controls"),
                    ("p5", 2, "controls"), ("p6", None, "cases")])
    table = view.fold_sizes(units, groups=["cases", "controls"])
    assert table.index.name == "fold" and list(table.index) == [0, 1, 2]
    assert table.to_dict(orient="index") == {0: {"cases": 1, "controls": 1}, 1: {"cases": 1, "controls": 2},
                                             2: {"cases": 0, "controls": 1}}
    assert list(view.fold_sizes(units, groups=["controls", "cases"]).columns) == ["controls", "cases"]
    people = view.fold_sizes(units, groups=None)
    assert list(people.columns) == [view.FOLD_PEOPLE] and people[view.FOLD_PEOPLE].tolist() == [2, 2, 1]
    assert view.fold_sizes(units.assign(outer_fold=pd.array([None] * len(units), dtype="Int64")), groups=None) is None
    assert view.fold_sizes(units.drop(columns="outer_fold"), groups=["cases", "controls"]) is None


def test_the_sizes_sentence_gives_each_group_by_name_and_a_range_where_the_folds_differ():
    same = pd.DataFrame({"patients": [8, 8, 8], "controls": [7, 7, 7]})
    assert view.fold_sizes_words(same) == "Here, one fold holds 8 *patients* and 7 *controls*."
    differ = pd.DataFrame({"patients": [7, 8, 8], "controls": [7, 7, 7], "unsure": [1, 1, 1]})
    assert view.fold_sizes_words(differ) == "Here, one fold holds 7 to 8 *patients*, 7 *controls* and 1 *unsure*."
    assert view.fold_sizes_words(pd.DataFrame({view.FOLD_PEOPLE: [15, 15]})) == "Here, one fold holds 15 people."
    assert view.fold_sizes_words(pd.DataFrame({view.FOLD_PEOPLE: [1, 1]})) == "Here, one fold holds 1 person."
    assert view.fold_sizes_words(pd.DataFrame({view.FOLD_PEOPLE: [1, 2]})) == "Here, one fold holds 1 to 2 people."
    assert view.fold_sizes_words(None) is None


def test_the_advice_is_one_fixed_line_with_the_studys_own_sizes_and_no_answer_marked_as_recommended():
    """The line is the same for every study of labels or values, its last sentence the study's own numbers; without
    them, the line alone. A clustering is given its sizes only: the line speaks of groups and of deep-learning
    models, and no clustering model is a network. Nothing says *recommended*."""
    assert view.INNER_ADVICE == (
        "Each round chooses its model on people it was not trained on. Choosing on a single fold is quicker, but with "
        "few people in it the choice depends heavily on who happens to be there. Averaging over the remaining folds is "
        "steadier and is the usual choice when groups are small; it takes longer and is not yet available for "
        "deep-learning models.")
    sizes = pd.DataFrame({"patients": [8, 8], "controls": [7, 7]})
    assert view.inner_advice_words(sizes, clustering=False) == (
        f"{view.INNER_ADVICE} Here, one fold holds 8 *patients* and 7 *controls*.")
    assert view.inner_advice_words(None, clustering=False) == view.INNER_ADVICE
    people = pd.DataFrame({view.FOLD_PEOPLE: [15, 16]})
    assert view.inner_advice_words(people, clustering=True) == "Here, one fold holds 15 to 16 people."
    assert view.inner_advice_words(None, clustering=True) is None
    said = " ".join([view.INNER_ADVICE, view.CANDIDATES_LATER, view.candidates_words(7),
                     *view.inner_captions(clustering=False, tuned_cutoff_refused=True)]).lower()
    assert "recommend" not in said


def test_the_candidate_settings_are_counted_once_the_models_are_chosen():
    assert view.candidates_words(None) == view.CANDIDATES_LATER == (
        "How many candidate settings each round compares is known once the models are chosen in ②.")
    assert view.candidates_words(7) == ("Each round compares 7 candidate settings: each model chosen in ②, once for "
                                        "each combination of hyperparameters it tries.")
    assert view.candidates_words(1).startswith("Each round compares 1 candidate setting:")


def test_the_advices_last_clause_is_the_loaders_refusal_of_a_network_under_cross_validation():
    """*Not yet available for deep-learning models*: a model of the kind the page calls deep learning (an array model,
    a network) is refused under ``inner: "cv"`` and accepted under ``"holdout"``."""
    from riseup.experiments import compose
    from riseup.models import experiment

    assert "not yet available for deep-learning models" in view.INNER_ADVICE
    networks = [key for key, d in compose.models_for("binary").items() if d.get("input_kind") == "array"]
    assert networks and view.KIND_WORDS["array"] == "Deep learning"
    assert all(view.model_kind(compose.models_for("binary")[key]) == "array" for key in networks)
    task = copy.deepcopy(_TASK)
    for key in networks:
        rungs = {key: compose.rung_body(key, channels=["enmo"], params={"max_epochs": 2})}
        for inner, refused in (("holdout", False), ("cv", True)):
            spec = compose.experiment_dict(target_kind="classes", protocol="nested_cv", inner=inner, seed=0,
                                           metric="auroc", rungs=rungs, task=task)
            spec["task"] = task
            try:
                experiment.load_experiment(spec)
                said = None
            except ValueError as error:
                said = str(error)
            refused_here = said is not None and "inner rounds under inner \"cv\" are not built" in said
            assert refused_here == refused, (key, inner)


def test_the_model_selection_words_hold_no_em_dash_and_none_of_the_words_the_page_avoids():
    words = [view.HOLD_OUT_SELECTION_WORDS, view.DESCRIBE_SELECTION_WORDS, view.INNER_QUESTION,
             *view.INNER_WORDS.values(), *view.inner_captions(clustering=False, tuned_cutoff_refused=True),
             *view.inner_captions(clustering=True, tuned_cutoff_refused=False),
             view.INNER_ADVICE, view.CANDIDATES_LATER, view.candidates_words(7)]
    assert not [w for w in words if "\u2014" in w]
    found = [w for w in words if re.search(r"\b(outcomes?|targets?|class|classes|states?|predict\w*)\b", w,
                                           flags=re.I)]
    assert not found, found
    lowered = " ".join(words).lower()
    assert "selection" not in lowered.replace("model selection", "").replace("model-selection", "")


# --- the seeds the page picks --------------------------------------------------------------------------------------


def _rows(fixed, **kwargs) -> dict[str, tuple[str, str]]:
    """The read-only table as ``{setting: (value, what it does)}``, its columns checked."""
    rows = view.read_only_settings(fixed, **kwargs)
    assert all(tuple(row) == view.READ_ONLY_COLUMNS == ("setting", "value", "what it does") for row in rows)
    return {row["setting"]: (row["value"], row["what it does"]) for row in rows}


def test_the_seeds_are_picked_for_the_reader_and_listed_read_only_apart_from_the_bootstraps():
    """No seed is asked: both are 0, shown in rows of their own beside the bootstrap's, each saying in its third column
    what it draws; the composer's fixed fields are never changed (Study design reads them)."""
    import copy

    from riseup.experiments import compose

    assert view.EXPERIMENT_SEED == 0 and view.SEARCH_SEED == 0
    for fixed in (compose.FIXED_FIELDS["classes"], compose.FIXED_FIELDS["value"], compose.CLUSTERING_FIXED):
        before = copy.deepcopy(fixed)
        shown = _rows(fixed, protocol="nested_cv", level="participant", seed=7)
        assert fixed == before
        assert list(shown) == [*fixed, view.SEED_ROW, view.SEARCH_SEED_ROW] and view.SEED_ROW == "seed"
        assert shown[view.SEED_ROW] == ("7", view.SEED_WORDS)
        assert shown[view.SEARCH_SEED_ROW] == ("0", view.SEARCH_SEED_WORDS) and view.SEARCH_SEED_ROW == "search seed"
        assert shown["bootstrap"][0] == '{"n": 1000, "seed": 0}' and fixed["bootstrap"] == {"n": 1000, "seed": 0}
    # Describe chooses nothing: no search seed, and no selection level (the experiment writes no selection).
    shown = _rows(compose.CLUSTERING_FIXED, protocol="descriptive", level="participant", seed=0)
    assert view.SEARCH_SEED_ROW not in shown and "selection_level" not in shown and shown[view.SEED_ROW][0] == "0"
    # Apart from the bootstrap's seed, each saying what it draws; how to change one is the table's caption.
    assert view.SEED_WORDS.startswith("What each model draws at random")
    assert "which of equally good settings a search keeps" in view.SEED_WORDS
    assert view.SEARCH_SEED_WORDS.startswith("Which combinations a random or Bayesian search tries (a grid tries "
                                             "every combination)")
    assert "a model opened from a saved experiment keeps the seed in its file" in view.SEARCH_SEED_WORDS
    for row in (view.SEED_WORDS, view.SEARCH_SEED_WORDS):
        assert "bootstrap" not in row and "edit" not in row and "\u2014" not in row


def test_every_setting_the_page_does_not_ask_says_what_it_does_in_study_designs_words_where_it_says_them():
    """Every row has a plain line; how a result is made and how each person counts are Study design's own lines
    (``study_design.fixed_field_words``, one definition), and the intervals Study design ⑤'s sentence."""
    from riseup.experiments import compose
    from riseup.viz.views import split_use
    from riseup.viz.views import study_design

    for fixed, level in ((compose.FIXED_FIELDS["classes"], "participant"), (compose.FIXED_FIELDS["value"], "session"),
                         (compose.CLUSTERING_FIXED, "session")):
        shown = _rows(fixed, protocol="single_split", level=level, seed=0)
        assert all(does for _, does in shown.values()), shown
        lines = study_design.how_results_made(fixed, levels=[level])
        said = " ".join(shown[field][1] for field in ("level_aggregation", "weighting") if field in shown)
        assert all(line in said for line in lines)
        assert shown["bootstrap"][1].startswith(split_use.INTERVAL_WORDS) and "1,000" in shown["bootstrap"][1]
        assert fixed["bootstrap"]["n"] == 1000
    classes = _rows(compose.FIXED_FIELDS["classes"], protocol="single_split", level="participant", seed=0)
    assert classes["weighting"][1] == study_design.WEIGHTING_WORDS["per_person"]
    assert classes["level_aggregation"][1] == (f"{study_design.UNITS_WORDS['mean_probability']} "
                                              f"{study_design.BLOCKS_WORDS['length_weighted']}")
    clusters = _rows(compose.CLUSTERING_FIXED, protocol="single_split", level="session", seed=0)
    assert clusters["level_aggregation"][1] == study_design.CLUSTER_WORDS["session"]
    assert set(view.FIXED_WORDS) == {"bootstrap", "selection_level", "weighting", "threshold_policy", "pool"}
    # The study's unit, never *result*.
    assert clusters["weighting"][1] == ("Each recording session counts once: a clustering reads one row per "
                                        "recording session.")
    assert clusters["threshold_policy"][1] == ("No cut-off: a clustering puts each recording session in a cluster "
                                               "without one.")
    assert clusters["pool"][1] == "Each feature is averaged over a recording session's windows before a model reads it."
    assert classes["selection_level"][1] == ("Each choice is made on scores computed over one score per person, not "
                                             "over single windows.")
    for rows in (classes, clusters):
        assert not any(re.search(r"\bresults?\b", does) for field, (_, does) in rows.items()
                       if field in view.FIXED_WORDS), rows


def test_the_draws_are_said_as_the_library_reads_them_and_the_p_value_they_give():
    """A draw is one shuffle with the model trained again (``compose.control_body``: one
    seed each); fewer than ``permutation.MIN_DRAWS`` are marked weak and one is not read; the draws give the model
    the control copies a p-value no smaller than 1 / (draws + 1) (``permutation.permutation_p_value``), which
    Results says (``results.p_value_words``)."""
    from riseup.analysis import permutation
    from riseup.experiments import compose
    from riseup.viz.views import results as results_view

    assert view.DRAWS_WORDS == (
        "Draws: how many times the labels are shuffled, each with the model trained again. 20 or more give a full "
        "reading; fewer are marked weak, and one alone is not read. The draws also give the real model a p-value on "
        "Results, which can be no smaller than 1 / (draws + 1).")
    assert permutation.MIN_DRAWS == compose.CONTROL_DRAWS == 20
    assert compose.control_body({"model": "hgb"}, n_draws=5)["seeds"] == [0, 1, 2, 3, 4]
    assert permutation.read_draws([0.5, 0.6, 0.4], family_size=1)["mark"] == permutation.WEAK
    assert permutation.read_draws([0.5], family_size=1)["mark"] == permutation.NOT_READ
    for n in (1, 5, 20):
        smallest = permutation.permutation_p_value(1.0, [0.5] * n)  # no draw reaches the real model's score
        assert smallest["p_value"] == smallest["p_floor"] == 1 / (n + 1)
    said = results_view.p_value_words([{"rung": "logreg", "task_set": "task_evaluate", "n_reaching": 0,
                                        "n_draws": 20, "p_value": 1 / 21}])
    assert "a p-value" in said and "p = 0.048" in said and "logreg on the evaluation set: 0 of 20" in said


def test_what_each_seed_row_says_it_draws_is_what_the_library_draws_with_it():
    """The experiment's seed is every rung's seed but a permutation control's, whose draws carry seeds of their own
    (``compose.control_body``): it fixes a trivial baseline's guesses (``dummy_random``) and breaks ties among search
    trials (``search.choose``). The search's own seed moves a random search, never a grid."""
    import pandas as pd

    from riseup.experiments import compose
    from riseup.models import search
    from riseup.models.tabular import models as tabular

    assert compose.control_body({"model": "hgb"}, n_draws=3)["seeds"] == [0, 1, 2]
    keys = pd.DataFrame({"participant_id": ["p1", "p2", "p3"],
                         "window_start": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
                         "window_end": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-04"])})
    assert (tabular.unit_uniforms(keys, seed=0, class_index=1)
            != tabular.unit_uniforms(keys, seed=1, class_index=1)).any()
    tied = [search.choose([0.9, 0.9, 0.9, 0.9], greater_is_better=True, seed=s)[0] for s in range(8)]
    assert len(set(tied)) > 1

    def tried(spec: dict, seed: int) -> list[dict]:
        stream = search._Stream(search.normalise({**spec, "seed": seed}), greater_is_better=True)
        return list(iter(stream.next, None))

    random = {"method": "random", "n_trials": 3, "parameters": {"x": {"values": list(range(20))}}}
    assert tried(random, 0) != tried(random, 1)
    grid = {"method": "grid", "parameters": {"x": {"values": [1, 2, 3]}}}
    assert tried(grid, 0) == tried(grid, 5) and len(tried(grid, 0)) == 3


def test_every_role_a_rung_takes_and_every_reason_a_model_cannot_run_has_its_words():
    """The roles ``pipeline.rung_role`` gives a rung (``schema.RESULT_ROLES`` holds two more, for result rows)."""
    roles = {pipeline.rung_role("dummy_prior"), pipeline.rung_role("hgb"), pipeline.rung_role("hgb", permuted=True)}
    assert set(view.ROLE_WORDS) == roles and roles <= set(schema.RESULT_ROLES)
    assert set(view.UNAVAILABLE_WORDS) == set(registry.UNAVAILABLE_REASONS)


def test_a_model_reads_in_one_line_by_its_plain_name_with_its_role_from_the_one_rule():
    """The line names the model by its plain name (``MODEL_WORDS``) with its key, a trivial
    baseline or a permutation control said so, its name where it is not its key, and what it reads in words, from the
    source grammar's own parser (``design.source_parts``)."""
    from riseup.experiments import design

    def line(name, body, permuted=False):
        parts = [design.source_parts(text) for text in body.get("sources") or []]
        return view.rung_line(name, body, pipeline.rung_role(body["model"], permuted=permuted), parts)

    body = {"model": "hgb", "sources": ["features:S[descriptive]"], "params": {"max_depth": 3},
            "search": {"method": "grid", "seed": 0, "parameters": {"learning_rate": {"values": [0.1, 0.3]}}}}
    assert line("hgb", body) == ("**Gradient boosting** (`hgb`): reads the feature set `S` (descriptive) (fixed "
                                 "max_depth=3; a grid search over learning_rate in [0.1, 0.3])")
    assert line("dummy_prior", {"model": "dummy_prior", "sources": []}) == (
        "**Frequency of each group** (`dummy_prior`), a trivial baseline: reads neither the wearable data nor any "
        "other table")
    assert line("floor", {"model": "dummy_prior", "sources": []}) == (
        "**Frequency of each group** (`dummy_prior`), a trivial baseline named `floor`: reads neither the wearable "
        "data nor any other table")
    control = {"model": "logreg", "sources": ["demographics[age=alter,sex=geschlecht]"],
               "permute_targets": "persons", "seeds": [0, 1]}
    assert line("logreg_permuted", control, permuted=True) == (
        "**Logistic regression** (`logreg`), a permutation control named `logreg_permuted`: reads age (`alter`) and "
        "sex (`geschlecht`) (2 draws)")
    several = {"model": "random_forest", "sources": ["features:S", "window_qc:S", "nights:rf_nights"]}
    assert line("rf", several) == (
        "**Random forest** (`random_forest`), named `rf`: reads the feature set `S` (cosinor, descriptive and "
        "nonparametric); the quality measures of the windows of `S`; a summary of their nights (`rf_nights`)")
    network = {"model": "cnn", "channels": ["enmo", "hr_avg"]}
    assert line("cnn", network) == ("**Convolutional network** (`cnn`): reads the recording's movement (`enmo`) and "
                                    "pulse rate (`hr_avg`)")
    # Without the parts a source is shown as written; a model the words do not name, by its key.
    assert view.rung_line("x", {"model": "naive", "sources": ["calendar"]}, "learner") == (
        "`naive`, named `x`: reads `calendar`")


def test_a_plan_reads_in_words_and_small_tables():
    plan = {"protocol": "single_split", "rounds": 1, "n_fits": 4, "units": [{"class": "a", "n_units": 10,
                                                                            "n_participants": 3}],
            "people": [{"where": "task_fit", "class": "a", "n_participants": 2},
                       {"where": "task_select", "class": "a", "n_participants": 1}],
            "rungs": [{"rung": "hgb", "model": "hgb", "role": "learner", "n_fits": 3, "search": "random",
                       "n_trials": 3}]}
    assert view.plan_sentence(plan) == (
        "**The plan**: one round on the training, model-selection and evaluation sets. With 1 model, that is 1 model "
        "round (one model in one round each), counted as *model rounds* while it runs, and 4 models trained in all: a "
        "model round may train its model several times, once for each setting it tries and again with the one "
        "chosen.")
    assert view.plan_units(plan) == "Units: a: 10 windows of 3 people."
    heading, table = view.plan_people(plan)
    assert heading == "People per set:" and table.loc["Training set", "a"] == 2  # the page's words, never task_fit
    assert table.columns.name is None  # the plan's word "class" is never a header: the columns are the groups
    assert view.plan_rungs(plan) == [{"model": "hgb", "what it is": "Gradient boosting (hgb)", "models trained": 3,
                                      "tries": "3 combinations per round (random)"}]
    floor = {**plan, "rungs": [{"rung": "dummy_prior", "model": "dummy_prior", "role": "reference", "n_fits": 1,
                                "search": None, "n_trials": None}]}
    assert view.plan_rungs(floor)[0]["what it is"] == "Frequency of each group (dummy_prior), a trivial baseline"
    assert view.plan_people({"people": []}) is None
    # A clustering reading no label file has no group: one column, headed in words as the table of splits heads it,
    # never by the plan's key.
    unlabelled = {"protocol": "nested_cv", "people": [{"where": "0", "class": None, "n_participants": 4},
                                                      {"where": "1", "class": None, "n_participants": 5}]}
    heading, table = view.plan_people(unlabelled)
    assert heading == "People per part:" and list(table.columns) == ["people"]
    assert table.loc["1", "people"] == 5 and "n_participants" not in table.columns


def test_the_plans_counts_say_what_each_counts_as_the_running_count_does():
    """Two models under nested cross-validation over five folds, then the final round. The running
    count (``models.experiment``'s progress bar: one model in one round) is 12, the models trained 22 (each outer
    round trains a model once on its training folds and again with the model-selection fold); the plan says both, each
    with what it counts, and names the running count as the bar does."""
    from riseup.models import experiment as ex

    rungs = [{"rung": r, "model": r, "role": "learner", "n_fits": 11, "n_rounds": 5, "search": None,
              "n_trials": None} for r in ("dummy_prior", "logreg")]
    plan = {"protocol": "nested_cv", "rounds": 5, "final_round": True, "n_fits": 22, "rungs": rungs}
    words = view.plan_sentence(plan)
    assert words.startswith("**The plan**: 5 rounds, each holding one part out, then a final round fitted on everyone "
                            "to keep. With 2 models, that is 12 model rounds (one model in one round each), counted as "
                            f"*{ex.PROGRESS_LABEL}* while it runs, and 22 models trained in all")
    assert "fits" not in words


#: Settings as ``experiments.design.settings`` gives them, written out: a choice, its own setting, a plain number.
_SETTINGS = [
    {"name": "optimiser", "default": "adamw", "required": False, "kind": "choice", "choices": ("adamw", "sgd"),
     "searchable": True, "read_when": None},
    {"name": "momentum", "default": 0.9, "required": False, "kind": "float", "choices": (), "searchable": True,
     "read_when": ("optimiser", ("sgd",))},
    {"name": "lr", "default": 0.001, "required": False, "kind": "float", "choices": (), "searchable": True,
     "read_when": None},
    {"name": "max_epochs", "default": None, "required": True, "kind": "int", "choices": (), "searchable": False,
     "read_when": None},
]


def test_how_a_models_hyperparameters_are_set_is_asked_one_value_each_searched_or_in_yaml():
    """One value each (first, so preselected: a search is never forced),
    searched by a method of the library's (``models.search.METHODS``), each trying combinations, or written in YAML;
    where no search is offered, each hyperparameter is fixed and the YAML is a toggle instead."""
    from riseup.models import search
    from riseup.viz.views import split_use

    assert view.SEARCH_QUESTION == "How are its hyperparameters set?"
    assert view.SEARCH_CHOICES == {"as_given": "Give each one value", "search": "Search for the best combination",
                                   view.WRITE_YAML: "Write them in YAML"}
    assert view.YAML_TOGGLE == "Write them in YAML instead"
    assert not hasattr(view, "SEARCH_HELP")  # the explanation under the heading says it
    assert set(view.METHOD_WORDS) == set(search.METHODS) and view.NO_SEARCH not in view.METHOD_WORDS
    assert [w.split(":")[0] for w in view.METHOD_WORDS.values()] == ["Grid", "Random", "Bayesian"]
    # A random or Bayesian search tries as many combinations as the reader says (its trials), a grid every one.
    assert view.METHOD_WORDS == {"grid": "Grid: every combination of the values listed",
                                 "random": "Random: combinations drawn at random, as many as you say",
                                 "bayes": "Bayesian: each combination chosen from how the earlier ones scored, as many "
                                          "as you say"}
    assert "trials" not in " ".join(view.METHOD_WORDS.values())
    assert view.TRIALS_HELP == "How many combinations are tried in each round."
    describe = split_use.protocol_of(split_use.DESCRIBE)
    assert view.no_search_words(describe) == ("Under **Describe** nothing is chosen, so there is no search: each "
                                              "hyperparameter is fixed, at the value given here.")
    assert view.no_search_words("single_split").startswith("None of its hyperparameters can be searched")
    assert view.NO_HYPERPARAMETERS == "It has no hyperparameter to choose."
    assert view.REFUSED_LEAD == "The checks refuse these hyperparameters, and say why:"
    assert "A hyperparameter commented out" in view.YAML_CAPTION
    words = [view.SEARCH_QUESTION, *view.SEARCH_CHOICES.values(), *view.METHOD_WORDS.values(),
             view.no_search_words(describe), view.no_search_words("nested_cv"), view.YAML_TOGGLE, view.YAML_HELP,
             view.YAML_CAPTION, view.YAML_LABEL, view.NO_HYPERPARAMETERS, view.REFUSED_LEAD, view.TRIALS_HELP,
             view.OWN_SCORE_LABEL, view.OWN_SCORE_HELP,
             *(view.settings_explanation(p, i, asked=True, clustering=c) for p in ("single_split", "nested_cv")
               for i in (None, "holdout", "cv") for c in (False, True))]
    assert not [w for w in words if "\u2014" in w]
    assert not re.search(r"\b(outcomes?|targets?|class|classes|states?|predict\w*)\b", " ".join(words), flags=re.I)


def test_a_choices_own_setting_is_shown_only_while_its_choice_reads_it():
    assert view.settings_shown(_SETTINGS, {}) == ["optimiser", "lr", "max_epochs"]
    sgd = {"optimiser": {"how": "fixed", "value": "sgd"}}
    assert view.settings_shown(_SETTINGS, sgd) == ["optimiser", "momentum", "lr", "max_epochs"]
    searched = {"optimiser": {"how": "values", "values": ["adamw", "sgd"]}}
    assert "momentum" not in view.settings_shown(_SETTINGS, searched)


def test_how_a_setting_may_be_given_follows_the_method():
    optimiser, _, lr, epochs = _SETTINGS
    assert view.settings_hows(lr, "none") == ["default", "fixed"]
    assert view.settings_hows(lr, "grid") == ["default", "fixed", "values"]
    assert view.settings_hows(lr, "bayes") == ["default", "fixed", "values", "range"]
    assert view.settings_hows(optimiser, "random") == ["default", "fixed", "values"]
    assert view.settings_hows(epochs, "random") == ["fixed"]


def test_the_form_becomes_a_search_files_two_keys_and_never_sends_an_unread_setting():
    entries = {"optimiser": {"how": "fixed", "value": "adamw"}, "momentum": {"how": "fixed", "value": 0.5},
               "lr": {"how": "range", "low": 0.0001, "high": 0.01, "log": True},
               "max_epochs": {"how": "fixed", "value": 5}}
    body, missing = view.settings_body(_SETTINGS, entries, method="random", seed=3, n_trials=6)
    assert missing == []
    assert body == {"params": {"optimiser": "adamw", "max_epochs": 5},
                    "search": {"method": "random", "seed": 3, "n_trials": 6, "parameters": {
                        "lr": {"distribution": "log_uniform_values", "min": 0.0001, "max": 0.01}}}}
    body, missing = view.settings_body(_SETTINGS, {}, method="bayes", seed=0, n_trials=None)
    assert body == {"params": {}} and missing == ["max_epochs", "a hyperparameter to try several values of",
                                                  "the number of combinations to try"]


# --- one path: the introduction, and no Apply ---------------------------------------------------------------------


def test_the_introduction_is_one_sentence_one_path_one_results_table():
    """Drawn before the design is known, so one clause says what holds under Describe, which holds nobody out."""
    from riseup.viz.views import split_use

    assert view.INTRO == (
        "Train models for the study designed on **Study design**: choose the models to compare and how the best is "
        "chosen, then check and launch. Every model reads the study's same windows and is evaluated on the "
        "people this study held out, so they appear together in one results table on **Results** (under "
        "**Describe**, which holds nobody out, the models describe everyone).")
    assert "\u2014" not in view.INTRO and "apply" not in view.INTRO.lower()
    assert f"**{split_use.design_words(split_use.DESCRIBE)}**" in view.INTRO  # the design by its name on the page
    assert "nobody is held out" in split_use.DESIGN_CAPTIONS[split_use.DESCRIBE]  # the fact the clause states


def test_testing_a_kept_model_elsewhere_has_no_words_left_on_the_dashboard():
    """Apply left the dashboard: its path, its form's words and its helpers are gone from the
    views; the library and ``riseup.run.apply`` keep it."""
    from riseup.viz.views import results as results_view
    from riseup.viz.views import split_use
    from riseup.viz.views import study_design

    gone = {
        view: ("PATH_WORDS", "APPLY_INTRO", "NO_KEPT_WORDS", "UNVALIDATED_WORDS", "OTHER_ROOT_WORDS",
               "OTHER_KEPT_HEADING", "OTHER_KEPT_INTRO", "analysis_names", "kept_table", "kept_label",
               "recruitment_asked", "recruitment_question", "apply_argv"),
        results_view: ("APPLIED_INTRO", "NO_APPLICATION", "application_label", "application_words",
                       "application_cutoff_words", "application_recruitment_words", "application_scores_table",
                       "predictions_table", "same_cohort_words", "scored_words", "not_scored_words"),
        split_use: ("APPLY_ELSEWHERE_WORDS",),
        study_design: ("kept_offered", "kept_table", "kept_label"),
    }
    for module, names in gone.items():
        for name in names:
            assert not hasattr(module, name), f"{module.__name__}.{name}"
    assert "apply" not in view.STEP_WORDS
    said = [view.INTRO, results_view.INTRO, results_view.NO_EXPERIMENT, *split_use.DESIGN_CAPTIONS.values()]
    assert not [w for w in said if re.search(r"\bappl(y|ied)\b", w, flags=re.I)]


# --- Describe: the number of clusters ------------------------------------------------------------------------------


def test_under_describe_the_number_of_clusters_is_typed_and_compared_one_model_per_number():
    """Describe chooses nothing, so the page says the number is the one typed, how to
    compare several (one model per number) and that Results reads them by scores reading no label."""
    from riseup.viz.views import split_use

    describe = split_use.protocol_of(split_use.DESCRIBE)
    words = view.clusters_number_words(describe)
    assert words == view.DESCRIBE_CLUSTERS_WORDS
    assert words.startswith("Under **Describe**, each model puts everyone in the number of clusters typed for it: "
                            "nothing chooses that number on these people.")
    assert "add one model per number" in words and "each under its own name" in words
    assert "**Results** then shows, for each model, the scores that read no label" in words
    for criterion in ("silhouette", "Davies–Bouldin", "Calinski–Harabasz"):
        assert criterion in words
    assert "never uses a label" in words
    for protocol in ("single_split", "nested_cv", None):
        assert view.clusters_number_words(protocol) is None  # a search may choose it there


def test_under_describe_the_form_offers_no_search_as_the_experiment_refuses_one():
    """The experiment refuses a search under ``descriptive`` (``models.experiment._check_descriptive``); the form
    offers none there, and says so in its heading."""
    from riseup.models import experiment
    from riseup.viz.views import split_use

    from riseup.experiments import compose

    describe = split_use.protocol_of(split_use.DESCRIBE)
    assert describe in experiment.PROTOCOLS
    assert not view.search_offered(describe) and view.settings_heading(describe) == "**Its hyperparameters**"
    for protocol in ("single_split", "nested_cv", None):
        assert view.search_offered(protocol)
        assert view.settings_heading(protocol) == "**Its hyperparameters: set them, or search for the best**"
        # A model with no hyperparameter a search may try offers no search either.
        assert view.settings_heading(protocol, searchable=False) == "**Its hyperparameters**"
    # The gate the form reads its settings through refuses a search there, and takes the number typed.
    task = compose.clustering_task_dict(
        labelling=None, labelling_mode=None, level="participant",
        unit={"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}, split="mine_v1", classes=None,
        positive_class=None, representative=None, mixed_participants=None)
    source = ["features:E60_L1_S1_enmo[descriptive]"]
    searched = "search:\n  method: grid\n  seed: 0\n  parameters:\n    n_clusters: {values: [2, 3]}\n"
    search, _, refusal = compose.read_search("kmeans", searched, task=task, protocol=describe, sources=source)
    assert search is None and "search is refused under protocol 'descriptive'" in refusal
    _, params, refusal = compose.read_search("kmeans", "params:\n  n_clusters: 3\n", task=task, protocol=describe,
                                             sources=source)
    assert refusal is None and params == {"n_clusters": 3}


def test_a_permutation_control_is_offered_exactly_where_the_experiment_accepts_one():
    """The page never offers what the loader refuses: a labelled clustering with a permutation
    control, loaded by the experiment's own check (``specs.check_specs``) under every protocol a clustering may run,
    is refused exactly where ④ offers none (``models.experiment._check_descriptive``: under ``descriptive`` nothing is
    held out), and the same experiment without the control loads everywhere."""
    from riseup.experiments import compose
    from riseup.experiments import design as design_reads
    from riseup.experiments import specs

    task = compose.clustering_task_dict(
        labelling="z", labelling_mode="session", level="participant",
        unit={"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}, split="mine_v1",
        classes={"a": ["a"], "b": ["b"]}, positive_class="b", representative="all")
    kmeans = compose.clustering_rung_body("kmeans", sources=["features:E60_L1_S1_enmo[descriptive]"],
                                          params={"n_clusters": 2})
    protocols = [p for p in design_reads.protocols("clustering") if p != "apply"]
    assert "descriptive" in protocols and len(protocols) > 1
    for protocol in protocols:
        def experiment(rungs):
            return compose.clustering_experiment_dict(
                protocol=protocol, inner="holdout" if protocol == "nested_cv" else None, seed=0,
                metric=None if protocol == "descriptive" else "ami", rungs=rungs, labelled=True, n_classes=2)

        specs.check_specs(task, experiment({"kmeans": kmeans}))  # loads under every protocol without the control
        with_control = experiment({"kmeans": kmeans, "kmeans_permuted": compose.control_body(kmeans, n_draws=2)})
        if view.controls_offered(protocol):
            specs.check_specs(task, with_control)
        else:
            with pytest.raises(specs.SpecsRefused, match="permute_targets is refused under protocol 'descriptive'"):
                specs.check_specs(task, with_control)
    assert not view.controls_offered("descriptive")
    assert view.NO_CONTROL_UNDER_DESCRIBE == ("Describe holds nobody out, so a permutation control would have no one "
                                              "to be scored on: none is offered.")


def test_what_a_hyperparameter_is_and_how_a_search_chooses_them_is_said_under_the_design():
    """A search's target is the experiment's
    ``selection.metric`` (``models.search``), chosen in Models ③; each combination is scored on the model-selection
    set, in each round on the round's under nested cross-validation, or by cross-validation over the remaining folds
    under ``inner: "cv"`` (``models.experiment.rounds_for``), said only there; under Describe, and wherever no search
    is asked, only what a hyperparameter is."""
    head = ("A model learns its **parameters** from the training set (e.g. a linear regression's weights). Its "
            "**hyperparameters** are fixed before it learns (e.g. the degree of a polynomial in polynomial "
            "regression).")
    methods = ("A search needs the values to try and a way to try them. **Grid** tries every combination of the "
               "values listed. **Random** draws as many combinations as you say. **Bayesian** chooses each next "
               "combination from how the earlier ones scored.")
    assert view.HYPERPARAMETER_WORDS == head and view.SEARCH_METHODS_WORDS == methods
    assert view.settings_explanation("single_split", None, asked=True) == (
        f"{head} Give each hyperparameter one value, or search for the best combination: the model learns once for "
        f"each combination tried, each is scored on the model-selection set with the score chosen in ③, and the best "
        f"is kept. {methods}")
    assert view.settings_explanation("nested_cv", "holdout", asked=True) == (
        f"{head} Give each hyperparameter one value, or search for the best combination: in each round the model "
        f"learns once for each combination tried, each is scored on the round's model-selection set with the score "
        f"chosen in ③, and the best is kept. {methods}")
    assert view.settings_explanation("nested_cv", "cv", asked=True) == (
        f"{head} Give each hyperparameter one value, or search for the best combination: in each round the model "
        f"learns once per remaining fold for each combination tried, each is scored by cross-validation over the "
        f"remaining folds, as ① chose, with the score chosen in ③, and the best is kept. {methods}")
    for protocol, inner in (("single_split", None), ("nested_cv", "holdout"), ("nested_cv", None)):
        assert "cross-validation" not in view.settings_explanation(protocol, inner, asked=True)
    # A clustering model may choose by a score of its own below the form, except under cross-validation.
    assert "(or one of its own, chosen below)" in view.settings_explanation("single_split", None, asked=True,
                                                                           clustering=True)
    assert "of its own" not in view.settings_explanation("nested_cv", "cv", asked=True, clustering=True)
    # Under Describe nobody is held out, so a model learns from everyone.
    assert view.settings_explanation("descriptive", None, asked=False) == (
        "A model learns its **parameters** (e.g. a linear regression's weights) from everyone. Its "
        "**hyperparameters** are fixed before it learns (e.g. the degree of a polynomial in polynomial regression).")
    assert view.settings_explanation("single_split", None, asked=False) == head
    assert view.hyperparameter_words("nested_cv") == head
    assert view.OWN_SCORE_LABEL == "Choose its hyperparameters by"


def test_the_hyperparameters_check_waits_for_the_answers_the_models_panes_still_owe():
    """The experiment loader refuses ``nested_cv`` with no ``inner``, so the check waits for
    ①'s answer under nested cross-validation and lists it as still to choose, never as a refusal of the
    hyperparameters; ③'s score is not waited for, the check reading the task kind's first score while none is chosen,
    and no answer changes a refusal of a model's hyperparameters (``compose.read_search``)."""
    from riseup.experiments import compose

    assert view.check_waits("nested_cv", None) == ["how each round chooses its best model (①)"]
    for protocol, inner in (("nested_cv", "holdout"), ("nested_cv", "cv"), ("single_split", None),
                            ("descriptive", None)):
        assert view.check_waits(protocol, inner) == [], protocol
    assert view.check_waits(None, None) == [view.CHECK_WAITS_PROTOCOL]
    # The loader's own answers, on the experiment read_search composes.
    task = compose.clustering_task_dict(
        labelling=None, labelling_mode=None, level="participant",
        unit={"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}, split="mine_v1", classes=None,
        positive_class=None, representative=None, mixed_participants=None)
    source = ["features:E60_L1_S1_enmo[descriptive]"]
    _, _, refusal = compose.read_search("kmeans", "params:\n  n_clusters: 3\n", task=task, protocol="nested_cv",
                                        inner=None, sources=source)
    assert 'needs "inner"' in refusal
    for inner in ("holdout", "cv"):
        for metric in (None, *compose.clustering_selection_metrics(labelled=False)):
            _, _, refusal = compose.read_search("kmeans", "params:\n  n_clusters: 3\n", task=task,
                                                protocol="nested_cv", inner=inner, sources=source, metric=metric)
            assert refusal is None, (inner, metric, refusal)


def test_a_new_models_suggested_name_is_free_and_carries_its_number_of_clusters():
    assert view.free_name("kmeans", []) == "kmeans"
    assert view.free_name("kmeans", ["dummy"], {"n_clusters": 2}) == "kmeans"
    assert view.free_name("kmeans", ["kmeans"], {"n_clusters": 3}) == "kmeans_k3"
    assert view.free_name("kmeans", ["kmeans", "kmeans_k3"], {"n_clusters": 3}) == "kmeans_k3_2"
    assert view.free_name("kmeans", ["kmeans", "kmeans_k3", "kmeans_k3_2"], {"n_clusters": 3}) == "kmeans_k3_3"
    assert view.free_name("kmeans", ["kmeans"], {"n_clusters": 4}) == "kmeans_k4"
    # No number fixed (still to type, or searched): numbered from 2.
    assert view.free_name("kmeans", ["kmeans"]) == "kmeans_2"
    assert view.free_name("ward", ["ward", "ward_2"], {"n_clusters": None}) == "ward_3"
    # A name the experiment's gate accepts ([A-Za-z0-9._-]).
    assert re.fullmatch(r"[A-Za-z0-9._-]+", view.free_name("gaussian_mixture", ["gaussian_mixture"],
                                                           {"n_clusters": 5}))


def test_the_describe_words_hold_no_em_dash_and_none_of_the_words_the_page_avoids():
    words = [view.DESCRIBE_CLUSTERS_WORDS, view.settings_heading("descriptive")]
    assert not [w for w in words if "\u2014" in w]
    found = [w for w in words if re.search(r"\b(outcomes?|targets?|class|classes|states?|predict\w*)\b", w,
                                           flags=re.I)]
    assert not found, found


# --- ③ where the cut-off between the two groups comes from ---------------------------------------------------------

_BANNED = ("outcome", "state", "target", "class", "predict")

#: Every threshold policy accepted, as ``compose.threshold_refusals`` gives them for a binary task under Hold-out.
_ACCEPTED: dict[str, str | None] = dict.fromkeys(schema.THRESHOLD_POLICIES)

#: The scores at the most likely group, as ``compose.most_likely_group_metrics("multiclass")`` gives them.
_MOST_LIKELY: dict[str, bool] = {"accuracy": True, "balanced_accuracy": False, "f1_macro": True,
                                 "precision_macro": True}

#: What a chosen cut-off may make largest for a study with a number chosen for each group, as
#: ``compose.threshold_objectives`` gives them: the gate refuses those depending on how common each group is.
_OBJECTIVES_CHOSEN_NUMBERS: dict[str, dict] = {
    "youden": {"prevalence_dependent": False, "refusal": None},
    "accuracy": {"prevalence_dependent": True, "refusal": "depends on the share of positives"},
    "balanced_accuracy": {"prevalence_dependent": False, "refusal": None},
    "f1": {"prevalence_dependent": True, "refusal": "depends on the share of positives"},
}

#: What a chosen cut-off may never make largest, on any design, as ``compose.extreme_objectives`` gives them.
_EXTREME: list[str] = ["recall", "specificity", "precision"]


def _cutoff_words() -> list[str]:
    refusals = {"fixed": None, "train_prevalence": None, "tuned": "refused"}
    words = [view.CUTOFF_QUESTION, view.CUTOFF_VALUE_LABEL, view.CUTOFF_OBJECTIVE_QUESTION,
             view.cutoff_intro("patients"), view.cutoff_intro(None),
             view.cutoff_intro("patients", negative="healthy_control", level="session"),
             view.cutoff_value_help("patients"), view.cutoff_value_help("patients", level="occasion"),
             view.reported_words(asked=True), view.reported_words(asked=False),
             view.cutoff_not_asked_words(3, scores=_MOST_LIKELY, representative=False),
             view.cutoff_not_asked_words(3, scores=_MOST_LIKELY, representative=True),
             view.objectives_missing_words(_OBJECTIVES_CHOSEN_NUMBERS, extreme=_EXTREME, positive="patients"),
             view.objectives_missing_words(_OBJECTIVES_CHOSEN_NUMBERS, extreme=_EXTREME),
             view.SAME_CUTOFF_WORDS,
             view.cutoff_scores_words(["auroc", "recall", "fpr"], ["auroc"])]
    for level in ("participant", "session"):
        words += [*view.cutoff_answers("patients", level=level, refusals=refusals).values()]
    for protocol, inner in (("single_split", None), ("nested_cv", None), ("nested_cv", "cv"),
                            ("nested_cv", "holdout")):
        words += view.cutoff_captions("patients", level="participant", protocol=protocol, inner=inner,
                                      refusals=refusals if inner == "holdout" else _ACCEPTED)
    words += [view.objective_words(n, prevalence_dependent=d) for n, d in
              (("youden", False), ("balanced_accuracy", False), ("f1", True), ("recall", False))]
    words += [m for _, m in (view.cutoff_choice(a, refusals=_ACCEPTED) for a in (None, "fixed", "tuned")) if m]
    words.append(view.cutoff_choice("tuned", objective="youden", refusals=refusals)[1])
    return words


def test_what_is_reported_is_said_once_shortly_and_exactly_for_every_analysis():
    """One paragraph says what the score picked does (it chooses, on the
    model-selection set) and what Results reports instead (the study's scores, ``compose.reported_metrics``, on the
    evaluation set), never that the score picked is itself reported (AUPRC is not, in a study with a
    number chosen for each group); with the cut-off question, those needing a cut-off once it is answered. The
    set was used to choose, so it cannot also say how good the choice is; its people kept aside, never "throughout",
    which ``nested_cv`` would contradict."""
    plain = view.reported_words(asked=False)
    assert plain == (
        "The score you pick only chooses the model, on the model-selection set (under nested cross-validation, each "
        "round's model-selection fold or folds). Because this set was used to choose, it cannot also say fairly how "
        "good the choice is: picking the highest score also picks up chance differences between models, so the "
        "winner's score there tends to be too high. Results therefore reports this study's scores on the evaluation "
        "set: people kept aside, whom no model learned from and on whom nothing was chosen (under nested "
        "cross-validation, each round's evaluation fold, kept aside from that round's models and choices).")
    assert "optimistic" not in plain and "throughout" not in plain
    assert view.reported_words(asked=True) == (
        f"{plain} Scores that need a cut-off (explained below) are reported once you say where it comes from.")
    assert "held out" not in plain and "can report" not in plain
    assert "whichever you choose" not in plain and "never the one that won" not in plain


def test_the_scores_to_choose_by_are_named_in_full_one_name_per_score():
    """Each score ③ offers, for every analysis, by its name in full (``results.metric_name``): the words Study
    design ⑥ says them in, a clustering's label-free criteria in ``model.CRITERIA_WORDS``' words, the registry's
    name for none."""
    from riseup.experiments import compose
    from riseup.viz.views import model as model_view
    from riseup.viz.views import results as results_view
    from riseup.viz.views import split_use

    assert [view.metric_option(m) for m in compose.selection_metrics("binary")] == [
        "Area under the precision-recall curve (AUPRC)", "Area under the ROC curve (AUROC)", "Brier score", "Log loss"]
    offered = [*compose.selection_metrics("multiclass"), *compose.selection_metrics("regression"),
               *compose.clustering_selection_metrics(labelled=True)]
    for metric in offered:
        name = view.metric_option(metric)
        assert name != metric and name[:1].isupper() and "_" not in name, metric
    assert view.metric_option("silhouette") == "Silhouette"
    assert view.metric_option("log_likelihood") == "Mean log-likelihood"
    assert model_view.CRITERIA_WORDS["silhouette"][0] == results_view.metric_name("silhouette")
    # the words Study design ⑥ already says them in
    explained = " ".join(split_use.recruitment_words(a) or "" for a in ("classification", "regression"))
    for metric in ("auprc", "brier", "log_loss", "mae"):
        assert results_view.METRIC_NAMES[metric] in explained, metric
    assert not set(results_view.METRIC_NAMES) & set(results_view.SCORE_NAMES)
    assert not set(results_view.METRIC_NAMES) & set(model_view.CRITERIA_WORDS)


def test_the_cut_off_answers_are_the_policies_the_library_holds_and_none():
    """The policies come in as ``compose.threshold_refusals``' keys, ``models.schema.THRESHOLD_POLICIES`` in its order
    (the one definition, ``tests/analysis/test_thresholds.py``); the page lists none of its own, and words each."""
    from riseup.experiments import compose

    task = copy.deepcopy(_TASK)
    refusals = compose.threshold_refusals(task, protocol="single_split", inner=None)
    assert tuple(refusals) == schema.THRESHOLD_POLICIES
    assert view.cutoff_answer_keys(refusals) == ("none", "fixed", "train_prevalence", "tuned")
    assert view.CUTOFF_QUESTION == "Where does the cut-off between groups come from?"
    answers = view.cutoff_answers("patients", level="participant", refusals=refusals)
    assert answers == {"none": "None: report only the scores that need no cut-off", "fixed": "A number you give",
                       "train_prevalence": "The share of *patients* among the people each model learned from",
                       "tuned": "Chosen on the model-selection set"}
    assert "recording sessions each model learned from" in view.cutoff_answers("b", level="session",
                                                                                refusals=_ACCEPTED)["train_prevalence"]


def test_a_cut_off_is_said_as_the_library_applies_it_at_or_above():
    """A person (or recording session, or visit: the study's unit) is counted in the group a high score points to when
    its score is at or above the cut-off (``analysis.metrics.classification``: ``score >= threshold``)."""
    from riseup.analysis.metrics import classification

    assert "at or above" in classification.__doc__
    assert "at or above it, the person is counted in *patients*" in view.cutoff_intro("patients")
    captions = dict(zip(view.cutoff_answer_keys(_ACCEPTED),
                        view.cutoff_captions("patients", level="participant", protocol="single_split", inner=None,
                                             refusals=_ACCEPTED)))
    assert captions["fixed"] == ("Each person's score is compared with your number: at or above it, the person is "
                                 "counted in *patients*.")
    assert captions["train_prevalence"] == ("For example, with 30% of the people a model learned from in *patients*, "
                                            "a score of 0.3 or more counts a person in it. It reads no label of the "
                                            "people evaluated.")
    session = dict(zip(view.cutoff_answer_keys(_ACCEPTED),
                       view.cutoff_captions("patients", level="session", protocol="single_split", inner=None,
                                            refusals=_ACCEPTED)))
    assert session["fixed"].startswith("Each recording session's score is compared with your number: at or above "
                                       "it, the recording session is counted in *patients*.")
    assert view.cutoff_value_help("patients", level="occasion") == (
        "A visit whose score is at or above this number is counted in *patients*. Most models give a probability, "
        "from 0 to 1.")


def test_a_score_and_a_cut_off_are_said_of_the_studys_unit_and_its_two_groups():
    """Each person (the unit at the study's level, ``results.LEVEL_WORDS``, never
    *result*) gets a score; a cut-off, defined, turns it into a group, the other one named where the study names it
    (``other_group``, from the task's ``classes``); AUROC needs none, since it reads every cut-off at once."""
    assert view.other_group({"healthy_control": ["hc"], "patients": ["bd", "mdd"]}, "patients") == "healthy_control"
    assert view.other_group(["patients", "healthy_control"], "healthy_control") == "patients"
    assert view.other_group({"a": [], "b": [], "c": []}, "a") is None
    assert view.other_group({"a": [], "b": []}, None) is None and view.other_group({"a": [], "b": []}, "z") is None
    assert view.cutoff_intro("patients", negative="healthy_control", level="participant") == (
        "For each person, a model gives a score, usually its probability, from 0 to 1, that the person is in "
        "*patients*. A **cut-off** (or decision threshold) turns that score into a group: at or above it, the person "
        "is counted in *patients*; below it, in *healthy_control*. Sensitivity, specificity and the other scores that "
        "count people in each group need a cut-off. The area under the ROC curve looks at every cut-off at once, so "
        "it needs none.")
    session = view.cutoff_intro("b", negative="a", level="session")
    assert session.startswith("For each recording session, a model gives a score")
    assert "count recording sessions" in session
    assert "below it, in the other group." in view.cutoff_intro("b", level="occasion")
    assert view.cutoff_intro("b", level="occasion").startswith("For each visit,")
    for level in ("participant", "session", "occasion"):
        words = view.cutoff_intro("b", negative="a", level=level)
        assert not re.search(r"\bresults?\b", words), words


def test_a_cut_off_chosen_on_the_model_selection_set_says_what_it_does_to_the_refit_under_each_design():
    """Under Hold-out the chosen model is not refitted (``refit`` false under a tuned policy); under nested
    cross-validation over the remaining folds it is chosen on the inner rounds and used for the refit model."""
    def tuned(protocol, inner, refusals=None):
        refusals = {**_ACCEPTED, **(refusals or {})}
        return view.cutoff_captions("p", level="participant", protocol=protocol, inner=inner,
                                    refusals=refusals)[view.cutoff_answer_keys(refusals).index("tuned")]

    assert ("The chosen model then does not learn again from the model-selection set before it is evaluated"
            in tuned("single_split", None))
    assert "cross-validation over the remaining folds" in tuned("nested_cv", "cv")
    assert "learns from all of those folds" in tuned("nested_cv", "cv")
    refused = {"fixed": None, "train_prevalence": None, "tuned": "the loader's words"}
    # Each round's model is kept as it was (no refit) while the kept model is a refit.
    assert tuned("nested_cv", "holdout", refused) == (
        "Not available while each round chooses on the next fold: each round's model would not learn again from that "
        "fold once its cut-off is chosen, but the kept model does, so the rounds would not test the way the kept model "
        "is made. Choose cross-validation in ① to use it.")
    from riseup.models import experiment

    # A cut-off chosen with the model keeps the model as it was (no refit), which nested_cv never does.
    assert experiment._refit({}, "single_split", inner=None, tuned=True) is False
    assert experiment._refit({}, "nested_cv", inner="holdout", tuned=False) is True
    assert view.cutoff_answers("p", level="participant", refusals=refused)["tuned"].endswith(
        "(not available with this design)")
    # A refusal the page has no words for is said in the loader's own.
    assert tuned("single_split", None, {"tuned": "because"}) == "Not available with this design: because"


def test_the_answers_become_the_experiments_threshold_policy_and_back():
    assert view.cutoff_choice("none", refusals=_ACCEPTED) == (None, None)
    assert view.cutoff_choice(None, refusals=_ACCEPTED) == (None, "where the cut-off between groups comes from")
    assert view.cutoff_choice("fixed", refusals=_ACCEPTED) == (None, "the cut-off's number")
    assert view.cutoff_choice("tuned", refusals=_ACCEPTED) == (None, "what the cut-off makes largest")
    refused = {**_ACCEPTED, "tuned": "no"}
    assert view.cutoff_choice("tuned", objective="youden", refusals=refused)[0] is None
    # An answer that is none of the library's policies is still to choose, never written.
    assert view.cutoff_choice("median", refusals=_ACCEPTED) == (None, "where the cut-off between groups comes from")
    for policy in ({"policy": "fixed", "value": 0.25}, {"policy": "train_prevalence"},
                   {"policy": "tuned", "objective": "f1"}, None):
        answer, value, objective = view.cutoff_of(policy)
        assert view.cutoff_choice(answer, value=value, objective=objective, refusals=_ACCEPTED) == (policy, None)
    assert view.cutoff_of(None) == ("none", None, None)


def test_every_policy_the_answers_give_is_read_by_the_librarys_parser():
    from riseup.analysis import thresholds

    for answer, value, objective in (("fixed", 0.3, None), ("train_prevalence", None, None),
                                     ("tuned", None, "youden"), ("tuned", None, "balanced_accuracy")):
        policy, missing = view.cutoff_choice(answer, value=value, objective=objective, refusals=_ACCEPTED)
        assert missing is None and thresholds.parse_policy(policy).to_dict() == policy


def test_the_question_is_asked_only_where_the_loader_accepts_a_policy():
    assert view.cutoff_asked({"fixed": None, "train_prevalence": None, "tuned": "no"})
    assert not view.cutoff_asked({"fixed": "binary only", "train_prevalence": "binary only", "tuned": "binary only"})
    assert not view.cutoff_asked({})
    for n_groups in (0, 2):
        assert view.cutoff_not_asked_words(n_groups, scores=_MOST_LIKELY, representative=False) is None


def test_with_more_than_two_groups_the_page_says_what_is_reported_at_the_most_likely_group():
    """No one cut-off, each unit counted in its most likely group (named by the
    task's level, never *result*), and the scores reported
    there under this study's answer to Study design ⑥."""
    chosen = view.cutoff_not_asked_words(3, scores=_MOST_LIKELY, representative=False, level="participant")
    assert chosen == (
        "With more than two groups there is no one cut-off between them, so none is asked: each person is counted in "
        "its most likely group. There, this study reports balanced accuracy. Accuracy, F1 (averaged over the groups) and "
        "precision (averaged over the groups) are not reported: they depend on how common each group is, and this "
        "study chose how many people to recruit in each group. Their values would change with that choice even when "
        "the model does not, and say nothing of a clinic or the population.")
    drawn = view.cutoff_not_asked_words(4, scores=_MOST_LIKELY, representative=True)
    assert drawn.endswith("There, this study reports accuracy, balanced accuracy, F1 (averaged over the groups) and "
                          "precision (averaged over the groups).")


def test_only_the_objectives_the_gate_allows_are_offered_with_why_the_others_are_missing():
    """With a number chosen for each group a cut-off may not be chosen on a score depending on
    the mix; and on any design sensitivity, specificity and precision are never offered, each largest alone at an
    extreme cut-off."""
    assert view.objectives_offered(_OBJECTIVES_CHOSEN_NUMBERS) == ["youden", "balanced_accuracy"]
    on_the_mix = ("Accuracy and F1 are not offered: they depend on how common each group is, so a cut-off chosen on "
                  "them would suit the mix of groups this study chose to recruit, not the people the model is later "
                  "used on.")
    never = ("Sensitivity (recall), specificity and precision are never offered: on its own, each is largest at an "
             "extreme cut-off (sensitivity at one low enough that every score in *patients* reaches it; specificity at "
             "one high enough that no score outside *patients* reaches it; precision usually at a very high one, "
             "which only the few highest scores reach).")
    assert view.objectives_missing_words(_OBJECTIVES_CHOSEN_NUMBERS, extreme=_EXTREME, positive="patients") == (
        f"{on_the_mix} {never}")
    assert view.objectives_missing_words(_OBJECTIVES_CHOSEN_NUMBERS, extreme=[]) == on_the_mix
    every = {n: {**o, "refusal": None} for n, o in _OBJECTIVES_CHOSEN_NUMBERS.items()}
    assert view.objectives_offered(every) == list(every)
    assert view.objectives_missing_words(every, extreme=_EXTREME, positive="patients") == never
    assert view.objectives_missing_words(every, extreme=[]) is None
    assert view.objectives_missing_words(every, extreme=["precision"]) == (
        "Precision is never offered: on its own, it is largest at an extreme cut-off (precision usually at a very high "
        "one, which only the few highest scores reach).")
    other = {"youden": {"prevalence_dependent": False, "refusal": "the design refuses it"}}
    assert view.objectives_missing_words(other, extreme=[]) == (
        "Youden's J (sensitivity + specificity − 1) is not offered: the design refuses it")


def test_every_objective_never_offered_has_its_words():
    """``compose.extreme_objectives`` is the library's list (``analysis.thresholds.EXTREME_OBJECTIVES``): a metric
    added to it without words here is caught, never shown unexplained."""
    from riseup.experiments import compose

    assert compose.extreme_objectives() == _EXTREME
    assert view.objectives_missing_words({}, extreme=compose.extreme_objectives())


def test_youdens_j_and_balanced_accuracy_are_said_to_choose_the_same_cut_off_where_both_are_offered():
    """Balanced accuracy is (J + 1) / 2, so both choose one cut-off, ties included; both stay
    offered (``analysis.thresholds.tune_threshold`` holds it, ``test_thresholds``)."""
    assert view.SAME_CUTOFF_WORDS == (
        "Youden's J and balanced accuracy choose the same cut-off: balanced accuracy is (J + 1) / 2, so the cut-off "
        "that makes one largest makes the other largest too, and where several cut-offs tie, both take the highest.")
    assert view.objectives_same_cutoff_words(["youden", "balanced_accuracy"]) == view.SAME_CUTOFF_WORDS
    assert view.objectives_same_cutoff_words(["youden", "balanced_accuracy", "f1"]) == view.SAME_CUTOFF_WORDS
    assert view.objectives_same_cutoff_words(["youden"]) is None
    assert view.objectives_same_cutoff_words([]) is None


def test_the_scores_a_cut_off_adds_are_named_in_words():
    words = view.cutoff_scores_words(["auroc", "balanced_accuracy", "fnr", "fpr", "recall", "specificity"], ["auroc"])
    assert words.startswith("With this cut-off, also reported: balanced accuracy, false-negative rate, "
                            "false-positive rate, sensitivity (recall), specificity.")
    assert view.cutoff_scores_words(["auroc"], ["auroc"]) is None
    assert view.objective_words("youden", prevalence_dependent=False) == "Youden's J (sensitivity + specificity − 1)"
    assert view.objective_words("f1", prevalence_dependent=True) == "F1, which depends on how common each group is"


def test_the_cut_off_words_hold_no_em_dash_no_banned_word_and_selection_only_in_model_selection():
    words = _cutoff_words()
    assert all(isinstance(w, str) and w for w in words)
    assert not [w for w in words if "—" in w]
    lowered = " ".join(words).lower()
    assert not [b for b in _BANNED if b in lowered]
    assert "selection" not in lowered.replace("model selection", "").replace("model-selection", "")


# --- the steps of the tab -----------------------------------------------------------------------------------------


def _states(steps) -> list[str]:
    return [step.state for step in steps]


def test_the_five_steps_take_their_states_from_the_answers():
    """``models_steps``: ① by the protocol, ② by the models, ③ by the score, ④ optional, ⑤ done once ready; each
    answer a few words that make sense beside the step's short title."""
    from riseup.viz.views import steps as sv

    assert view.STEP_TITLES == ("Selection", "Models", "Score", "Controls", "Launch")
    base = dict(protocol="single_split", inner=None, n_models=2, score_asked=True, metric="auroc", cutoff="none")
    steps = view.models_steps(**base, ready=True)
    assert [s.number for s in steps] == [1, 2, 3, 4, 5] and [s.title for s in steps] == list(view.STEP_TITLES)
    assert _states(steps) == [sv.DONE, sv.DONE, sv.DONE, sv.OPTIONAL, sv.DONE]
    assert [s.answer for s in steps] == ["on the model-selection set", "2 models", "AUROC", "none added", None]
    assert view.models_steps(**{**base, "n_models": 1})[1].answer == "1 model"
    assert sv.progress_words(steps) == "All 4 needed steps done"
    for step in steps:  # the wording rule: two to four words, no state's word before them, no full stop
        if step.answer is not None:
            assert 1 <= len(step.answer.split()) <= 4 and not step.answer.endswith(".")


def test_launch_says_not_yet_then_to_check_and_ready_only_once_the_checks_passed():
    """⑤ chooses nothing, so it never says *To choose*: *Not yet* while a step before it is to do, *To check* once
    none is, and *Ready* (done) only where the tab says the plan was read and passed."""
    from riseup.viz.views import steps as sv

    base = dict(protocol="single_split", inner=None, n_models=2, score_asked=True, metric="auroc")
    waiting = view.models_steps(**{**base, "metric": None}, score_missing=[view.WAIT_SCORE])[4]
    assert (waiting.state, waiting.words, waiting.answer) == (sv.TODO, view.LAUNCH_NOT_YET, None)
    to_check = view.models_steps(**base)[4]
    assert (to_check.state, to_check.words) == (sv.TODO, view.LAUNCH_TO_CHECK)
    ready = view.models_steps(**base, ready=True)[4]
    assert (ready.state, ready.words) == (sv.DONE, view.LAUNCH_READY)
    assert sv.status_lines(waiting) == (":orange[:material/radio_button_unchecked: Not yet]", None)
    assert sv.status_lines(to_check) == (":orange[:material/radio_button_unchecked: To check]", None)
    assert sv.status_lines(ready) == (":green[:material/check_circle: Ready]", None)
    # Never ready while a step before it is to do, whatever the tab says of the plan.
    refused = view.models_steps(**base, problems={2: "the checks said no"}, ready=True)[4]
    assert (refused.state, refused.words) == (sv.TODO, view.LAUNCH_NOT_YET)
    assert len({waiting.reason, to_check.reason, ready.reason}) == 3  # each says its own tooltip


def test_a_score_s_short_name_is_read_from_its_name_in_full():
    from riseup.viz.views import model as model_view
    from riseup.viz.views import results as results_view

    assert view.metric_short("auroc") == "AUROC" and view.metric_short("auprc") == "AUPRC"
    assert view.metric_short("auroc_ovr_macro") == "AUROC" and view.metric_short("ami") == "AMI"
    assert view.metric_short("brier") == "Brier score" and view.metric_short("skill") == "skill"
    assert view.metric_short("concordance") == "concordance" and view.metric_short("r2") == "R²"
    assert view.metric_short("recall_macro") == "sensitivity" and view.metric_short("silhouette") == "silhouette"
    for name in [*results_view.METRIC_NAMES, *model_view.CRITERIA_WORDS, *results_view.SCORE_NAMES]:
        short = view.metric_short(name)
        assert short and len(short.split()) <= 4 and short in results_view.metric_name(name)


def test_nested_cross_validation_waits_for_the_rounds_choice_and_describe_needs_no_first_step():
    from riseup.viz.views import steps as sv

    nested = dict(protocol="nested_cv", n_models=1, score_asked=True, metric="auroc")
    waiting = view.models_steps(**nested, inner=None, selection_missing=[view.WAIT_INNER])
    assert waiting[0].state == sv.TODO and waiting[0].reason == f"Still to choose: {view.WAIT_INNER}."
    assert view.models_steps(**nested, inner="cv")[0].answer == "by cross-validation"
    assert view.models_steps(**nested, inner="holdout")[0].answer == "on one fold"
    describe = view.models_steps(protocol="descriptive", inner=None, n_models=2, score_asked=False, metric=None,
                                 controls_not_offered=view.CONTROLS_NEED_HELD_OUT)
    assert _states(describe) == [sv.NOT_NEEDED, sv.DONE, sv.NOT_NEEDED, sv.NOT_NEEDED, sv.TODO]
    assert describe[0].reason == view.DESCRIBE_SELECTION_WORDS.rstrip(".")
    assert describe[3].reason == view.CONTROLS_NEED_HELD_OUT
    assert [s.answer for s in describe[:4]] == ["nothing is chosen", "2 models", "nothing is chosen",
                                                "nobody held out"]
    assert describe[4].words == view.LAUNCH_TO_CHECK and sv.progress_words(describe) == "1 of 2 needed steps done"
    unlabelled = view.models_steps(protocol="descriptive", inner=None, n_models=2, score_asked=False, metric=None,
                                   controls_not_offered=view.CONTROLS_NEED_LABELS)
    assert unlabelled[3].answer == "no labels read" and unlabelled[3].reason == view.CONTROLS_NEED_LABELS


def test_a_step_with_something_missing_or_refused_is_to_choose_with_the_reason():
    from riseup.viz.views import steps as sv

    base = dict(protocol="single_split", inner=None, n_models=0, score_asked=True, metric=None)
    steps = view.models_steps(**base, models_missing=[view.WAIT_MODEL],
                              score_missing=[view.WAIT_SCORE, "the cut-off's number"])
    assert _states(steps)[1:3] == [sv.TODO, sv.TODO]
    assert steps[1].reason == "Still to choose: a model."
    assert steps[2].reason == "Still to choose: the score to choose by, the cut-off's number."
    refused = view.models_steps(**{**base, "n_models": 2, "metric": "auroc"}, problems={2: "the checks said no"},
                                ready=False)
    assert refused[1].state == sv.TODO and refused[1].reason == "the checks said no"
    with_control = view.models_steps(**{**base, "n_models": 2, "metric": "auroc"}, controls=["hgb_permuted"])
    assert with_control[3].state == sv.DONE and with_control[3].answer == "1 control"
    assert view.controls_answer(["a", "b"]) == "2 controls"
    assert view.waiting_words([view.WAIT_MODEL, view.WAIT_PROTOCOL], 2) == ["a model (②)", view.WAIT_PROTOCOL]


# --- what a night set may ask, and a score a clustering model cannot be chosen by ----------------------------------


def test_a_night_sets_limits_are_said_in_the_pages_words():
    refused = {"sd": "the task's unit is one day: a one-day unit holds one night; name mean (and n) only"}
    assert view.night_statistics_left_out_words({}) is None and view.night_columns_left_out_words({}) is None
    assert view.night_statistics_left_out_words(refused) == (
        "Not offered with this study's windows: standard deviation (a window of one day holds one night, so there "
        "is no spread across nights to measure).")
    assert view.night_statistics_left_out_words({"other": "the library's why"}).endswith("other (the library's why).")
    assert "At most 1: this study's windows are 1 day long, so each holds at most 1 night." in view.night_min_help(1)
    assert "At most 7: this study's windows are 7 days long, so each holds at most 7 nights." in view.night_min_help(7)
    assert view.night_columns_left_out_words({"sleep_latency": "not measured."}).endswith(
        f"{view.night_option('sleep_latency')} (not measured).")
    body = {"columns": ["TST", "sleep_latency"], "statistics": ["mean", "sd"], "min_nights": 2}
    assert view.night_set_problems(body, refused={}, max_min_nights=7, unusable={}) == []
    problems = view.night_set_problems(body, refused=refused, max_min_nights=1, unusable={"sleep_latency": "no."})
    assert problems == [
        "it summarises nights by their standard deviation, and a window of one day holds one night, so there is no "
        "spread across nights to measure",
        "it asks for at least 2 nights in a window, and this study's windows are 1 day long",
        f"it reads {view.night_option('sleep_latency')}, which the dataset declares unusable (no)"]


def test_a_model_the_score_cannot_score_is_said_not_to_compete():
    one = view.wont_compete_words("silhouette", ["dummy"], baseline="dummy")
    assert one == ("The trivial baseline won't compete: it gives no silhouette, so it is never the model chosen. It "
                   "is still trained, and Results shows the size of its clusters.")  # it has no other score
    two = view.wont_compete_words("log_likelihood", ["dummy", "kmeans"], baseline="dummy")
    assert two.startswith("The trivial baseline and `kmeans` won't compete: they give no mean log-likelihood, so "
                          "they are never the model chosen.")
    card = view.card_wont_compete_words("log_likelihood")
    assert card.startswith("**Won't compete.** This model gives no mean log-likelihood, the score chosen in ③")
    assert view.card_wont_compete_words("silhouette", baseline=True).startswith(
        "**Won't compete.** The trivial baseline gives no silhouette")
    assert two.endswith("They are still trained, and Results shows the size of their clusters, with any other score "
                        "they give.")
    assert card.endswith("It is still trained, and Results shows the size of its clusters, with any other score it "
                         "gives.")
    assert view.card_wont_compete_words("silhouette", baseline=True).endswith(
        "It is still trained, and Results shows the size of its clusters.")
    said = one + two + card
    assert "lists the other scores" not in said  # Results lists no score for the baseline
    assert "floor" not in said and "rung" not in said and "would stop" not in said


def test_a_clusterings_third_step_names_no_cut_off_and_its_help_only_the_scores_offered():
    """A clustering has no cut-off between groups, so ③'s heading names none; and the help of its score says what
    AMI asks only where AMI is offered (with a label file)."""
    assert view.step_heading(3) == view.STEP_HEADINGS[2] == "③ Criterion for model selection, and the cut-off"
    assert view.step_heading(3, clustering=True) == "③ Criterion for model selection"
    assert [view.step_heading(n, clustering=True) for n in (1, 2, 4, 5)] == [
        view.STEP_HEADINGS[n - 1] for n in (1, 2, 4, 5)]
    unlabelled = view.clustering_metric_help(["log_likelihood", "silhouette"])
    assert unlabelled == ("The score every choice is made on, on the model-selection set. The silhouette asks how "
                          "well the clusters are separated, with no label.")
    labelled = view.clustering_metric_help(["ami", "ari", "cluster_auroc", "log_likelihood", "silhouette"])
    assert labelled == ("The score every choice is made on, on the model-selection set. AMI asks how well the "
                        "clusters match the categories compared; the silhouette asks how well the clusters are "
                        "separated, with no label.")
    assert view.clustering_metric_help([]) == view.CLUSTERING_METRIC_HELP


# --- two models reading overlapping inputs ------------------------------------------------------------------------


def test_a_card_gathers_a_feature_sets_families_from_all_its_sources_and_names_its_night_sets_together():
    """An experiment whose models share a family is written with one source per family
    (``compose.disjoint_inputs``); the card says what the reader chose: one feature set with its families."""
    from riseup.experiments import design

    store = "E3600_L7_S7_steps"
    split = {"model": "hgb", "sources": [f"features:{store}[cosinor]", f"features:{store}[descriptive]",
                                         f"window_qc:{store}", "nights:TST.mean.min2", "nights:WASO.mean.min2",
                                         "demographics[sex=geschlecht]"]}
    parts = [design.source_parts(text) for text in split["sources"]]
    gathered = view.gathered_sources(parts)
    assert [p["kind"] for p in gathered] == ["features", "window_qc", "nights", "demographics"]
    assert gathered[0]["families"] == ("cosinor", "descriptive")
    assert view.rung_line("hgb", split, "learner", parts) == (
        f"**Gradient boosting** (`hgb`): reads the feature set `{store}` (cosinor and descriptive); the quality "
        f"measures of the windows of `{store}`; a summary of their nights (`TST.mean.min2`, `WASO.mean.min2`); sex "
        "(`geschlecht`)")
    # A model written with one source reads as before (the grammar reads its families sorted).
    whole = {"model": "hgb", "sources": [f"features:{store}[descriptive,cosinor]", "nights:hgb_nights"]}
    assert view.rung_line("hgb", whole, "learner", [design.source_parts(t) for t in whole["sources"]]).endswith(
        f"reads the feature set `{store}` (cosinor and descriptive); a summary of their nights (`hgb_nights`)")


def test_a_clash_between_two_models_nights_is_said_naming_the_other_model_and_how_to_make_it_work():
    from riseup.experiments import compose

    conflicts = [compose.NightConflict("TST", "mean", (("sleep_a", 2), ("sleep_b", 3))),
                 compose.NightConflict("WASO", "sd", (("sleep_b", 3), ("other", 1)))]
    adding = view.night_conflict_words(conflicts, model="sleep_b", adding=True)
    assert adding.startswith("This model would read the mean of Total sleep (TST) from at least 3 nights, and "
                             "`sleep_a` from at least 2; the standard deviation of")
    assert "`other` from at least 1" in adding
    assert adding.endswith("Give “from at least (nights)” the same number as the other model, or choose another "
                           "measure or summary here.")
    on_card = view.night_conflict_words(conflicts, model="sleep_a", adding=False)
    assert on_card.startswith("This model reads the mean of Total sleep (TST) from at least 2 nights, and `sleep_b` "
                              "from at least 3.")
    assert "Remove one of them and add it again" in on_card
    assert view.night_conflict_words(conflicts, model="hgb", adding=False) is None


# --- a night set half chosen, and a measure the dataset holds no value of ------------------------------------------


def test_a_night_set_half_chosen_is_still_to_choose_in_the_forms_words():
    assert view.night_set_missing([], [], None) == [] and view.night_set_missing([], ["mean"], 3) == []
    assert view.night_set_missing(["TST"], [], None) == [view.NIGHT_STATISTICS_MISSING, view.NIGHT_MIN_MISSING]
    assert view.night_set_missing(["TST"], ["mean"], None) == [view.NIGHT_MIN_MISSING]
    assert view.night_set_missing(["TST"], [], 2) == [view.NIGHT_STATISTICS_MISSING]
    assert view.night_set_missing(["TST"], ["mean"], 2) == []
    assert view.night_set_begun([view.FAMILIES_MISSING, view.NIGHT_MIN_MISSING])
    assert not view.night_set_begun([view.FAMILIES_MISSING, view.INPUTS_MISSING])


def test_a_measure_the_datasets_nights_hold_no_value_of_is_left_out_and_said():
    columns = ["TST", "sleep_latency", "prv_rmssd_mean", "prv_sdnn_mean"]
    assert view.night_columns_offered(columns, unusable={"sleep_latency": "no."}, empty=["prv_rmssd_mean"]) == [
        "TST", "prv_sdnn_mean"]
    assert view.night_columns_empty_words([]) is None
    assert view.night_columns_empty_words(["prv_rmssd_mean", "prv_sdnn_mean"]) == (
        "Not offered on this dataset, whose nights hold no value of them: "
        f"{view.night_option('prv_rmssd_mean')}; {view.night_option('prv_sdnn_mean')}.")
    body = {"columns": ["TST", "prv_rmssd_mean"], "statistics": ["mean"], "min_nights": 1}
    assert view.night_set_problems(body, refused={}, max_min_nights=7, unusable={}, empty=["prv_rmssd_mean"]) == [
        f"it reads {view.night_option('prv_rmssd_mean')}, and this dataset's nights hold no value of it"]


# --- the experiments recorded on a dataset, in a row ---------------------------------------------------------------


def _record(analysis_id="ex-0000000000000001", *, task="../tasks/tell-cases-from-controls.json", chosen="logreg",
            labelling="group", protocol="nested_cv"):
    """An invented record, the fields the table reads."""
    return {"analysis_id": analysis_id,
            "spec_source": {"task": task, "description": "Can a week of steps tell cases from controls?"},
            "spec": {"protocol": protocol, "task_spec": {"labelling": labelling, "split": "my_split"},
                     "rungs": {"dummy_prior": {"model": "dummy_prior"}, "logreg": {"model": "logreg"},
                               "my_forest": {"model": "random_forest_regressor"}}},
            "overall_choice": {"chosen": chosen}}


def test_a_recorded_experiment_is_named_and_worded_not_keyed():
    row = view.recorded_row(_record())
    assert tuple(row) == view.RECORDED_COLUMNS
    assert row["experiment"] == "tell-cases-from-controls"
    assert row["what it asks"] == "Can a week of steps tell cases from controls?"
    assert row["model chosen"] == "Logistic regression"
    assert row["models"] == 3 and row["labels"] == "group" and row["split"] == "my_split"
    assert row["id"] == "ex-0000000000000001"
    assert not any(isinstance(v, str) and (".json" in v or "/" in v) for v in row.values())


def test_a_chosen_model_the_reader_named_keeps_its_name_beside_the_plain_one():
    assert view.chosen_words(_record(chosen="my_forest")) == "Random forest (my_forest)"


def test_a_clustering_reads_no_labels_and_a_record_with_no_choice_says_why():
    row = view.recorded_row(_record(labelling=None, chosen=None, protocol="descriptive"))
    assert row["labels"] == view.NO_LABELS_WORDS
    assert row["model chosen"] in view.results_view.NOTHING_CHOSEN_WORDS.values()


def test_an_inline_task_is_named_by_its_record_id_and_a_windows_path_by_its_file():
    assert view.results_view.recorded_name(_record(task={"task": "trait_supervised"})) == "ex-0000000000000001"
    assert view.results_view.recorded_name(_record(task=r"..\tasks\spot-mood-episodes.json")) == "spot-mood-episodes"


def test_the_picker_names_each_experiment_and_adds_the_id_only_to_tell_two_apart():
    one, two, three = (_record(f"ex-000000000000000{i}") for i in (1, 2, 3))
    three["spec_source"]["task"] = "../tasks/find-activity-patterns.json"
    options = view.results_view.recorded_options({r["analysis_id"]: r for r in (one, two, three)})
    assert options["ex-0000000000000003"] == "find-activity-patterns"
    assert options["ex-0000000000000001"] == "tell-cases-from-controls (ex-0000000000000001)"


# --- the options an experiment is planned and launched with ------------------------------------------------------


@pytest.mark.parametrize("question, protocol, keeps", [
    (None, "nested_cv", True), ("prediction", "single_split", True), ("prediction", "descriptive", False),
    ("clustering", "nested_cv", False), ("novelty", "single_split", False)])
def test_each_rounds_model_is_kept_where_the_question_has_a_label_and_people_are_held_out(
        monkeypatch, question, protocol, keeps):
    monkeypatch.setenv(view.model_view.EXPLAIN_TAB_VARIABLE, "1")
    task = {} if question is None else {"question": question}
    assert view.keeps_scoring_models(task, {"protocol": protocol}) is keeps
    flags = view.launch_flags(task, {"protocol": protocol})
    assert ("--keep-scoring-models" in flags) is keeps
    assert flags[-2:] == ["--weights-budget-gib", "5"] and view.LAUNCH_WEIGHTS_BUDGET_GIB == 5
    assert view.KEEPS_SCORING_WORDS == ("Each round's trained model is kept, so the model can be explained on the "
                                        "people each round held out.")


def test_no_rounds_model_is_kept_for_an_explain_tab_the_app_does_not_show(monkeypatch):
    """Kept for that tab alone, so without it an experiment is planned and launched without them."""
    for shown in (None, "", "0", "true"):
        if shown is not None:
            monkeypatch.setenv(view.model_view.EXPLAIN_TAB_VARIABLE, shown)
        assert view.keeps_scoring_models({}, {"protocol": "nested_cv"}) is False
        assert view.launch_flags({}, {"protocol": "nested_cv"}) == ["--weights-budget-gib", "5"]


def test_the_launch_options_are_the_runners(monkeypatch):
    """The experiment runner parses every option the Models tab plans and launches with."""
    from riseup.run import experiment as runner

    monkeypatch.setenv(view.model_view.EXPLAIN_TAB_VARIABLE, "1")
    args = runner.get_args(["--data-root", "/r", "--experiment", "/r/specs/experiments/x.json",
                            *view.launch_flags({}, {"protocol": "nested_cv"})])
    assert args.keep_scoring_models is True and args.weights_budget_gib == 5
