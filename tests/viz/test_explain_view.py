"""``riseup.viz.views.explain``: what the Explain tab shows of an explanation, and its words. **No streamlit.**

On explanation runs written through the real writers (:mod:`tests.viz._explanation_runs`), read back by the readers:

- the names it says again are its sources' (the pooled round, what is explained, every output, the methods);
- the fixed words: what is explained with the people counted, the sample, the scope, the reproduction words (a
  second fit named as such), never "SHAP value" alone on an axis;
- the summary at the top of the page (what is explained, the task, the study design, the model, the score), and what
  the expander under it holds; every technique said in a reader's words, with no formula;
- which views (sub-tabs) apply to a table model and to a network;
- the importance view's rows: the pooled reading largest first with each round's beside it, the evidence an input is
  relied on in three states (both intervals' lower ends above zero, one, none), the control's reading (one draw of
  chance); its numbers rounded; the per-round scores and ranks of the checks;
- the deciles read from a pooled ALE curve, by hand;
- a control's pairing (same kept model, people and settings), and ``control_agreement``: the Spearman correlation of
  the pooled mean absolute attributions, per input for a table model and per (channel, hour) cell for a network,
  against ``scipy.stats.spearmanr``; ``None`` where it cannot be computed; a network's read from its hour rows alone,
  through the reader handed to it.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from riseup.experiments import readers
from riseup.models.explain import explanations
from riseup.models import schema as models_schema
from riseup.models.explain import tables
from riseup.viz.views import explain as view
from riseup.viz.views import results as results_view
from tests.viz import _explanation_runs as er


@pytest.fixture
def root(tmp_path):
    er.write_split(tmp_path)
    er.table_run(tmp_path)
    er.table_run(tmp_path, run_id="explain-00000000000000c1", control="hgb_permuted@seed0",
                 created="2031-02-03T10:00:00+00:00")
    er.network_run(tmp_path)
    er.network_run(tmp_path, run_id="explain-00000000000000d1", control="cnn_permuted@seed0",
                   created="2031-02-04T10:00:00+00:00")
    return tmp_path


def test_the_names_said_again_are_their_sources():
    assert view.POOLED == models_schema.FOLD_ALL == tables.ROUND_ALL
    assert view.ALL_OUTPUTS == tables.ALL_OUTPUTS
    assert set(view.METHOD_WORDS) == set(tables.METHODS)
    if not hasattr(explanations, "EXPLANANDA"):
        pytest.skip("models.explain.explanations.EXPLANANDA lands with the pooled explanations")
    assert view.EXPLANANDA == explanations.EXPLANANDA
    assert set(view.BUTTON_WORDS) == set(explanations.EXPLANANDA)


def test_what_is_explained_is_said_with_the_people_counted():
    words = {e: view.explanandum_words(e, n_rounds=3, n_people=90, n_units=410) for e in view.EXPLANANDA}
    assert words["scoring_rounds"] == ("Each of the 3 copies of this model the experiment trained and scored, one per "
                                       "round, on the people its round held out (90 people, 410 windows).")
    assert words["in_sample"] == "The kept model, on people it was fitted on: in sample (90 people)."
    assert "not the models the experiment scored" in words["select_rounds"]
    assert "evaluation set" in words["held_out"] and "(90 people, 410 windows)" in words["held_out"]
    control = view.explanandum_words("scoring_rounds", n_rounds=3, n_people=90, n_units=410, control="x@seed0")
    assert control.startswith("Its permutation control, trained and scored on shuffled labels: each of the 3 copies")
    # A control explained on one split is its own model, never "the kept model".
    single = view.explanandum_words("held_out", n_rounds=1, n_people=41, n_units=41, control="classical_permuted")
    assert single == ("Its permutation control, trained and scored on shuffled labels, on the people it was judged "
                      "on and never fitted on, the evaluation set (41 people, 41 windows).")
    for explanandum in ("held_out", "in_sample", "another_root", None):
        said = view.explanandum_words(explanandum, n_rounds=1, n_people=41, n_units=41, control="x@seed0")
        assert "kept model" not in said and said.startswith("Its permutation control"), said
    assert view.button_words({"explanandum": "held_out"}, control=True) == "Explain its control, on the evaluation set"
    assert view.sample_words({"max_people": 200, "n_people": {"0": 30, "1": 31}}, n_rounds=2) == (
        "Each window's pushes were computed for a sample of up to 200 people per round (61 people in all).")
    assert view.sample_words({"max_people": 200, "n_people": {"all": 30}}, n_rounds=1) == (
        "Each window's pushes were computed for a sample of up to 200 people (30 people in all).")
    assert view.sample_words(None, n_rounds=3) is None
    # Said only where a round had more people than the limit: otherwise nobody was left out.
    sample = {"max_people": 30, "n_people": {"0": 30, "1": 25}}
    assert view.sample_words(sample, n_rounds=2, pieces=[{"n_people": 30}, {"n_people": 25}]) is None
    assert view.sample_words(sample, n_rounds=2, pieces=[{"n_people": 41}, {"n_people": 25}]).startswith(
        "Each window's pushes were computed for a sample of up to 30 people per round")
    assert view.sample_words(sample, n_rounds=2, pieces=[{}, {}]) is not None  # counts unknown: said


def test_one_rule_says_which_kept_models_are_not_explained():
    """A novelty experiment or a clustering is explained in a later version; a readout says why it is not explained,
    its foundation models named; any other rung is explained (``None``)."""
    from riseup.viz.views import readouts as readouts_view

    readout = {"model_names": ["Chronos-2"], "learner": "logreg"}
    assert view.not_explained_words(None, later_version=False) is None
    assert view.not_explained_words(None, later_version=True) == view.LATER_VERSION_WORDS
    assert view.not_explained_words(readout, later_version=True) == view.LATER_VERSION_WORDS
    assert view.not_explained_words(readout, later_version=False) == readouts_view.explain_words(readout)
    assert "Chronos-2" in view.not_explained_words(readout, later_version=False)


def test_the_reproduction_words_are_said_where_it_is_not_true():
    assert view.reproduction_words(True) is None
    second = view.reproduction_words(False, max_error=0.003, fitted_again=True)
    assert "a second fit of the same rows and seed, which does not reproduce the scored model's predictions" in second
    assert "0.003" in second
    assert "close to, but not exactly" in view.reproduction_words(False, max_error=0.003)
    assert view.reproduction_words(None).startswith("Not checked")


def test_an_axis_is_in_plain_units_and_never_shap_value_alone():
    said = [view.axis_words(method=m, statistic=s, scale=c, output_scale="log_odds")
            for m, s, c in (("permutation", "loss_of_score", "auroc"), ("shap", "mean_abs", "log_odds"),
                            ("linear", "mean_abs", "log_odds"), ("linear", "coefficient", "standardised_input"),
                            ("integrated_gradients", "mean_abs", "probability"),
                            ("occlusion", "mean_abs", "probability"), ("ale", "", "probability"),
                            ("ice", "", "target_units"))]
    assert said[0] == "drop in AUROC when shuffled"
    assert view.axis_words(method="permutation", statistic="loss_of_score", scale="mae",
                           scoring={"greater_is_better": False}) == "rise in mean absolute error when shuffled"
    assert said[3] == "change in the predicted log-odds per standard deviation of the input"
    assert said[6] == "change in the predicted probability"
    assert not any("shap value" in s.lower() for s in said)
    assert "path-dependent" in view.tree_shap_words("log_odds") and "log-odds" in view.tree_shap_words("log_odds")
    assert "training mean" in view.GRADIENTS_BASELINE_WORDS and "training mean" in view.REMOVAL_WORDS[
        "integrated_gradients"]
    assert view.REMOVAL_WORDS["occlusion"] == "each block marked missing"
    # Occlusion's reading is a mean of changes either way, in plain words.
    assert said[5] == "mean change in the predicted probability, either way, when the channel is hidden"
    # The output picked is named where the prediction is a group's probability or log-odds, never for a number.
    assert view.axis_words(method="ale", statistic="", scale="probability", output="case") == (
        "change in the predicted probability of case")  # a figure's words: no Markdown
    assert view.axis_words(method="shap", statistic="local", scale="log_odds", output="case") == (
        "push on the predicted log-odds of case (SHAP)")
    assert view.axis_words(method="ale", statistic="", scale="target_units", output="phq") == (
        "change in the predicted value, in the label's units")
    assert view.axis_words(method="ale", statistic="", scale="probability", output=view.ALL_OUTPUTS) == (
        "change in the predicted probability")


def test_the_controls_readings_are_one_draw_of_chance_on_its_own_shuffled_labels():
    """A permutation control is scored on the shuffled labels it was fitted on, as the experiment scores one: its
    readings are one draw of chance, read as a rough guide, never "the chance level" nor a rule about zero."""
    for words in (view.CONTROL_CHANCE_WORDS, view.CONTROL_OWN_WORDS):
        assert "a model trained on shuffled labels and scored on those same shuffled labels" in words
        assert "one draw of what chance gives: they lie around zero, more tightly with more people" in words
        assert "one draw can sit away from zero by chance" in words
        assert f"with {results_view.CONTROL_MIN_DRAWS} or more permutation controls" in words and "rough guide" in words
        assert "chance level" not in words and "should sit" not in words
    metrics = {"metric": "auroc", "value": 0.512, "ci_low": 0.43, "ci_high": 0.59, "n_people": 41, "n_units": 41}
    model = view.score_words(metrics, control=False)
    control = view.score_words(metrics, control=True)
    assert model.startswith("On these 41 people the model's ") and model.endswith(
        "is 0.512 (95 % interval over re-drawn people: 0.430 to 0.590).")
    rounds = view.score_words({**metrics, "rounds": {"0": metrics}}, control=False)
    assert rounds.endswith(f"Each round's is under **{view.SECTION_TITLES['checks']}**.")
    assert "the control's " in control and "scored on the shuffled labels it was fitted on, is 0.512" in control
    assert view.score_words(None, control=True) is None
    assert view.score_words(metrics, control=False, across=(0.41, 0.62)).endswith(
        "is 0.512 (95 % interval over re-drawn people: 0.430 to 0.590; across the parts, which also counts how the "
        "score would move with another training run: 0.410 to 0.620).")
    for nothing in (None, (float("nan"), 0.6)):
        assert view.score_words(metrics, control=False, across=nothing) == model  # nothing said without both ends
    alone = {**metrics, "ci_low": None, "ci_high": None}
    assert "across the parts" not in view.score_words(alone, control=False, across=(0.41, 0.62))  # beside one only
    assert "scored on the shuffled labels it was fitted on" in view.round_scores_words("auroc", control=True)
    assert "shuffled" not in view.round_scores_words("auroc", control=False)
    governed = view.governed_words("single_split")["control"]
    assert "scored on the shuffled labels it was fitted on" in governed


def test_permutation_importance_is_said_plainly_with_its_caveats_behind_the_expander():
    """On the face: what the technique does, what a bar, a whisker and a dot are, and what the colours mean, in two
    states or, where the interval across the parts is shown, three. Behind the expander: whom the input is shuffled
    among, the whiskers, that pooled they are too narrow, what the interval across the parts counts (usually wider, can
    come out narrower), and the states' rule. No rule reads an input against the control's marks."""
    scoring = {"metric": "auroc", "greater_is_better": True}
    face = view.permutation_words(scoring, n_rounds=5, across_rounds=True)
    assert face.startswith(view.TECHNIQUE_WORDS["permutation"])
    assert "Each bar is the drop in AUROC, the mean over the rounds" in face and "each dot one round's" in face
    # The colours by the states' names, the hatching said, and both intervals named as they are drawn.
    assert "lighter and hatched, **mixed evidence**" in face and "full colour, **relied on**" in face
    assert "grey, **no evidence**" in face
    assert "the whisker is its 95 % interval over people, the dashed line its interval across the parts" in face
    one = view.permutation_words(scoring, n_rounds=1)
    assert "Each bar is the drop in AUROC, with its 95 % interval over people as a whisker." in one
    assert "lighter" not in one and "dot" not in one
    assert "rise in" in view.permutation_words({"metric": "mae", "greater_is_better": False})
    # Said of what one bar is: a set of inputs shuffled together, a network's channel.
    sets = view.permutation_words(scoring, kind="group")
    assert sets.startswith("Shuffle a set of inputs together") and "relies on the set" in sets
    channels = view.permutation_words(scoring, kind="group", network=True)
    assert channels.startswith("Shuffle one channel") and "relies on the channel" in channels
    assert "relies on the input" in one
    assert view.permutation_words(None) is None
    for words in (face, one):  # nothing a careful reader alone needs
        assert "degrees of freedom" not in words and "Nadeau" not in words and "re-draw" not in words
    pooled = " ".join(view.interval_details(scoring, explanandum="scoring_rounds", n_rounds=5, across_rounds=True))
    assert "shuffled among the windows of the people its round held out" in pooled
    assert "The whiskers are a 95 % interval over re-drawn people." in pooled
    assert "re-draw people only" in pooled and "narrower than they should be" in pooled
    assert view.ACROSS_PARTS_WORDS in pooled and "interval across the parts, as on the Results tab" in pooled
    assert "an approximation, not an exact interval" in pooled and "another training run" in pooled
    # Usually wider, never said to be always: it rests on the rounds' values alone and can come out narrower.
    assert "usually wider" in pooled and "K − 1 degrees of freedom" in pooled and "can also come out narrower" in pooled
    assert "so it is wider" not in pooled and "near zero" not in pooled
    assert "Lighter and hatched, mixed evidence" in pooled and "reliably below zero" in pooled
    # No interval across the parts shown: the whiskers' caution, nothing of the other, and two states.
    alone = " ".join(view.interval_details(scoring, explanandum="scoring_rounds", n_rounds=5))
    assert "each round's people also trained the other rounds' models." in alone
    assert view.ACROSS_PARTS_WORDS not in alone and "lighter" not in alone
    single = " ".join(view.interval_details(scoring, explanandum="held_out", n_rounds=1, across_rounds=True))
    assert "shuffled among the windows of the people explained" in single
    assert "narrower" not in single and view.ACROSS_PARTS_WORDS not in single
    assert view.interval_details(None, explanandum="scoring_rounds", n_rounds=5) == []
    assert "fold" not in pooled.lower() and "fold" not in face.lower()


def test_every_technique_is_said_in_a_readers_words():
    """Each technique the brief names has its sentence or three: no formula, no implementation detail, never "SHAP
    value"; the detail a careful reader may want is behind the expander."""
    for technique in ("permutation", "linear", "shap", "ale", "ice", "integrated_gradients", "occlusion", "control",
                      "floor", "reproduction", "ranks", "coefficients", "shap_dependence"):
        # SHAP's name is spelled out once, so its expansion is not the detail kept off the face.
        words = view.TECHNIQUE_WORDS[technique].replace("SHAP (Shapley additive explanations)", "SHAP")
        assert 40 < len(words) < 480, technique
        for detail in ("path-dependent", "TreeSHAP", "Shapley", "gradient of", "integral", "degrees of freedom",
                       "Spearman", "standardised", "SHAP value"):
            assert detail not in words, (technique, detail)
    assert "path-dependent" in " ".join(view.technique_details("shap", scale="log_odds"))
    assert view.OCCLUSION_CAUTION in view.technique_details("occlusion")
    assert view.GRADIENTS_BASELINE_WORDS in view.technique_details("integrated_gradients")
    assert view.ICE_WORDS in view.technique_details("ice") and view.technique_details("ale") == []
    assert view.kind_words("group", network=True) == "each channel"
    assert view.kind_words("group") == "each set of inputs" and view.kind_words("input") == "each input"


def test_the_summary_says_what_is_explained_on_one_screen(root):
    """What is explained and on whom, then the task (the groups told apart and their label file), the study design
    (its name, split and rounds), the model (its name and kind) and the score; each line where it is known."""
    found = readers.explanation(root, "explain-00000000000000a1")
    record = {"spec": {"protocol": "nested_cv", "task_spec": {
        "labelling": "dx", "classes": {"case": ["mdd"], "control": ["control"]}, "level": "participant",
        "split": "s1"}}}
    lines = view.summary_lines(found.run, record=record, metrics=found.metrics, output_kind="probability",
                               output="case")
    assert lines[0] == ("**Task**: tell **case** (mdd) from **control**, from the label file `dx`; one result per "
                        "person.")
    assert lines[1] == ("**Study design**: Nested cross-validation on the split `s1`: 3 rounds, each holding out one "
                        "part of the people.")
    assert lines[2].startswith("**Model**: `hgb`, gradient boosting")
    assert lines[3].startswith("**Explained**: each of the 3 copies of this model the experiment trained and scored")
    assert lines[4].startswith("**Prediction**: the model's predicted probability of `case`; a push up means "
                               "towards `case`.")
    assert "SHAP's pushes are on the model's own scale, the log-odds" in lines[4]  # the run holds SHAP
    assert lines[5].startswith("**Score**: on these 9 people the model's")
    assert "(95 % interval over re-drawn people: " in lines[5]
    assert len(view.summary_lines(found.run)) == 2  # no record, no score: the model and what is explained
    # Log-odds are said only where a chart is drawn in them (SHAP, a logistic regression's terms); a number and a
    # score say which way is up.
    assert "log-odds" not in view.prediction_words("probability", "case", methods=["permutation", "ale"])
    assert view.prediction_words("probability", "case", methods=["permutation", "linear"]).endswith(
        "The linear terms are on the model's own scale, the log-odds: compare them with one another.")
    assert "SHAP's pushes and the linear terms are" in view.prediction_words("probability", "case",
                                                                             methods=["linear", "shap"])
    assert view.prediction_words("regression", view.ALL_OUTPUTS).startswith("the model's predicted number")
    assert view.prediction_words(None, "case") is None
    assert view.task_words({"labelling": "phq", "target_kind": "value", "level": "session"}) == (
        "predict the number in the label file `phq`; one result per recording session")
    assert view.task_words({"labelling": None}) is None
    assert view.design_words({"spec": {"protocol": "single_split"}}, n_rounds=1) == "Hold-out"
    about = view.about_lines(found.run, found)
    assert about[0] == "Explained with 3 models, one per round: rounds 0, 1 and 2." and about[1].startswith(
        "Methods:")
    assert view.earlier_words(1) == ("1 older explanation was made by another version of RISE UP and can't be shown "
                                     "by this one; they are left out of the list above, and nothing needs doing.")
    assert "2 older explanations were made" in view.earlier_words(2)


def _corrected(rows: list[tuple]) -> pd.DataFrame:
    """A corrected interval frame in ``experiments.results.corrected_intervals``' shape, by
    ``view.IMPORTANCE_POOLED_KEY`` (method, kind, input, output, statistic), then the low and high ends."""
    return pd.DataFrame(rows, columns=[*view.IMPORTANCE_POOLED_KEY, results_view.CORRECTED_LOW,
                                       results_view.CORRECTED_HIGH])


def _chart(values: dict[str, tuple[float, float, float]], rounds: dict[str, list[float]]):
    """``importance_view``'s ``pooled`` and ``rounds`` frames by hand: each input's pooled value and people interval,
    and its rounds' values (rounds 0, 1, 2)."""
    pooled = pd.DataFrame([{"input": name, "value": v, "ci_low": lo, "ci_high": hi, "n_people": 9, "n_units": 40,
                            "scale": "auroc", "evidence": view.RELIED_ON if lo > 0 else view.NO_EVIDENCE}
                           for name, (v, lo, hi) in values.items()])
    each = pd.DataFrame([{"input": name, "round": str(part), "value": value}
                         for name, per in rounds.items() for part, value in enumerate(per)])
    return pooled, each


def test_only_the_scoring_rounds_show_the_interval_across_the_rounds():
    """The correction's ratio, 1 / (K - 1), is the scoring rounds': each round's chosen model (``select_rounds``) was
    fitted on K - 2 parts, so its explanation shows none, however many pieces it pools; a single piece none."""
    assert view.shows_across_rounds([{"part": 0}, {"part": 1}], explanandum="scoring_rounds")
    assert not view.shows_across_rounds([{"part": 0}, {"part": 1}], explanandum="select_rounds")
    assert not view.shows_across_rounds([{"part": None}], explanandum="scoring_rounds")
    assert not view.shows_across_rounds([], explanandum="scoring_rounds")
    for single in ("held_out", "in_sample", "another_root", None):
        assert not view.shows_across_rounds([{"part": 0}, {"part": 1}], explanandum=single)


def test_section_ones_numbers_set_the_interval_across_the_rounds_beside_the_people_interval():
    """Each input drawn, in the chart's order: its mean over rounds, the people interval (the whiskers), the corrected
    interval of the same chart's row beside it, then each round's value; another chart's rows never join."""
    pooled, rounds = _chart({"steps": (0.08, 0.05, 0.11), "hr": (0.01, -0.02, 0.04)},
                            {"steps": [0.06, 0.08, 0.10], "hr": [0.03, -0.01, 0.01]})
    corrected = _corrected([
        ("permutation", "input", "steps", "*", "loss_of_score", 0.02, 0.14),
        ("permutation", "input", "hr", "*", "loss_of_score", -0.05, 0.07),
        ("shap", "input", "steps", "*", "mean_abs", 9.0, 9.5),  # another method's chart
        ("permutation", "group", "steps", "*", "loss_of_score", 7.0, 8.0),  # another kind's chart
    ])
    numbers = view.importance_numbers(pooled, rounds, corrected, method="permutation", kind="input",
                                      statistic="loss_of_score", output="*")
    assert list(numbers.columns) == ["input", view.NUMBERS_POOLED, view.NUMBERS_INTERVAL, view.NUMBERS_ACROSS_PARTS,
                                     view.NUMBERS_EVIDENCE, "round 0", "round 1", "round 2"]
    assert list(numbers["input"]) == ["steps", "hr"]
    assert list(numbers[view.NUMBERS_POOLED]) == [0.08, 0.01]
    assert list(numbers[view.NUMBERS_INTERVAL]) == ["0.050 to 0.110", "-0.020 to 0.040"]
    assert list(numbers[view.NUMBERS_ACROSS_PARTS]) == ["0.020 to 0.140", "-0.050 to 0.070"]
    assert list(numbers["round 1"]) == [0.08, -0.01]
    assert list(numbers[view.NUMBERS_EVIDENCE]) == ["relied on", "no evidence"]
    assert list(pooled["evidence"]) == [view.RELIED_ON, view.NO_EVIDENCE]  # the chart's frame untouched
    group = view.importance_numbers(pooled, rounds, corrected, method="permutation", kind="group",
                                    statistic="loss_of_score", output="*")
    assert list(group.columns)[0] == "set of inputs"
    assert list(group[view.NUMBERS_ACROSS_PARTS]) == ["7.000 to 8.000", ""]


def test_no_numbers_are_shown_where_there_is_no_interval_to_set_beside_another():
    """None: no corrected frame (a single piece), a chart with no people interval (a mean absolute attribution's), no
    finite interval across the rounds, or nothing drawn. An input with no people interval gets empty cells."""
    pooled, rounds = _chart({"steps": (0.08, 0.05, 0.11)}, {"steps": [0.06, 0.08, 0.10]})
    corrected = _corrected([("permutation", "input", "steps", "*", "loss_of_score", 0.02, 0.14)])
    choice = dict(method="permutation", kind="input", statistic="loss_of_score", output="*")
    assert view.importance_numbers(pooled, rounds, None, **choice) is None
    no_people = pooled.assign(ci_low=np.nan, ci_high=np.nan)
    assert view.importance_numbers(no_people, rounds, corrected, **choice) is None
    not_finite = _corrected([("permutation", "input", "steps", "*", "loss_of_score", np.nan, np.nan)])
    assert view.importance_numbers(pooled, rounds, not_finite, **choice) is None
    assert view.importance_numbers(pooled.iloc[:0], rounds, corrected, **choice) is None
    two, rounds2 = _chart({"steps": (0.08, 0.05, 0.11), "hr": (0.01, np.nan, np.nan)},
                          {"steps": [0.06, 0.08, 0.10], "hr": [0.0, 0.01, 0.02]})
    both = _corrected([("permutation", "input", "steps", "*", "loss_of_score", 0.02, 0.14),
                       ("permutation", "input", "hr", "*", "loss_of_score", -0.01, 0.03)])
    numbers = view.importance_numbers(two, rounds2, both, **choice)
    assert list(numbers[view.NUMBERS_ACROSS_PARTS]) == ["0.020 to 0.140", ""]
    assert list(numbers[view.NUMBERS_INTERVAL]) == ["0.050 to 0.110", ""]


def test_the_corrected_frame_read_is_the_libraries(root):
    """The names said again are the statistic's, and a pooled explanation's numbers hold its corrected interval of the
    rounds' values."""
    from riseup.analysis import bootstrap
    from riseup.experiments import results as experiment_results

    assert results_view.CORRECTED_LOW == experiment_results.CORRECTED_LOW
    assert results_view.CORRECTED_HIGH == experiment_results.CORRECTED_HIGH
    assert list(view.IMPORTANCE_POOLED_KEY) == [c for c in tables.IMPORTANCE_KEY if c != "round"]
    found = readers.explanation(root, "explain-00000000000000a1")
    corrected = experiment_results.corrected_intervals(found.importance, by=list(view.IMPORTANCE_POOLED_KEY),
                                                       round_column="round", pooled=tables.ROUND_ALL, alpha=0.05)
    choice = dict(method="permutation", kind="input", statistic="loss_of_score", output="*")
    pooled, rounds, _ = view.importance_view(found.importance, **choice)
    numbers = view.importance_numbers(pooled, rounds, corrected, **choice)
    first = numbers.iloc[0]
    values = rounds.loc[rounds["input"] == first["input"]].sort_values("round")["value"].to_numpy(dtype=float)
    low, high = bootstrap.corrected_t_interval(values, 0.05)
    assert first[view.NUMBERS_ACROSS_PARTS] == results_view.interval_words(low, high)


def test_which_sections_apply(root):
    table = readers.explanation(root, "explain-00000000000000a1")
    assert view.sections(table.importance, table.attributions, table.effects) == [
        "relies_on", "direction", "person", "checks"]
    network = readers.explanation(root, "explain-00000000000000b1")
    # The views over everyone come before one person.
    assert view.sections(network.importance, network.attributions, network.effects) == [
        "relies_on", "day_week", "person", "checks"]
    assert view.outputs(table.importance, table.attributions) == ["case"]


def test_the_importance_view_draws_the_pooled_reading_each_round_and_the_evidence(root):
    found = readers.explanation(root, "explain-00000000000000a1")
    control = readers.explanation(root, "explain-00000000000000c1")
    choices = view.importance_choices(found.importance)
    assert [c["kind"] for c in choices][:1] == ["group"] and choices[0]["method"] == "permutation"
    pooled, rounds, chance = view.importance_view(found.importance, method="permutation", kind="input",
                                                  statistic="loss_of_score", output="*", top_n=5,
                                                  control=control.importance)
    assert list(pooled["input"]) == list(er.INPUTS[:5])  # largest first, the top five
    mine = found.importance.loc[(found.importance["method"] == "permutation") & (found.importance["kind"] == "input")]
    for row in pooled.itertuples():
        per_round = mine.loc[(mine["input"] == row.input) & (mine["round"] != "all"), "value"]
        assert row.value == pytest.approx(per_round.mean())  # the pooled value is the rounds' mean
    assert len(rounds) == 5 * 3 and set(rounds["round"]) == {"0", "1", "2"}
    assert set(chance["input"]) == set(pooled["input"]) and chance["value"].abs().max() < 0.05
    # The evidence: steps_f0's interval is above zero; hr_f2's is not. One interval: two states.
    everyone, _, _ = view.importance_view(found.importance, method="permutation", kind="input",
                                          statistic="loss_of_score", output="*")
    state = dict(zip(everyone["input"], everyone["evidence"]))
    assert state["steps_f0"] == view.RELIED_ON and state["hr_f2"] == view.NO_EVIDENCE
    shap = found.importance.loc[(found.importance["method"] == "shap") & (found.importance["kind"] == "input")]
    shap, _, _ = view.importance_view(found.importance, method="shap", kind="input", statistic="mean_abs",
                                      output=str(shap["output"].iloc[0]))
    assert len(shap) and set(shap["evidence"]) == {view.NO_INTERVAL}  # no interval: no claim
    assert view.n_more(found.importance, method="permutation", kind="input", statistic="loss_of_score", output="*",
                       top_n=5) == 3
    assert list(view.evidence([-1.0, 0.1, np.nan])) == [view.NO_EVIDENCE, view.RELIED_ON, view.NO_INTERVAL]


def test_the_evidence_is_in_three_states_one_sided_on_each_interval():
    """Relied on where every interval shown has its lower end above zero; mixed where two are shown and exactly one
    does; no evidence where none does (a loss reliably below zero too); no claim where none is shown. With one interval,
    two states."""
    relied, mixed, none, blank = view.RELIED_ON, view.MIXED, view.NO_EVIDENCE, view.NO_INTERVAL
    assert list(view.evidence([-0.0176, 0.0, 0.01, np.nan])) == [none, none, relied, blank]
    assert list(view.evidence([0.05, 0.05, -0.01, np.nan, np.nan, -0.02],
                              [0.01, -0.02, 0.03, -0.01, 0.02, -0.01])) == [relied, mixed, mixed, none, relied, none]
    assert list(view.evidence([0.05], None)) == [relied]
    # The demo's top input: whiskers above zero, the interval across the parts reaching below it: mixed.
    assert list(view.evidence([0.128], [-0.014])) == [mixed]
    both = view.evidence_words(across_rounds=True)
    assert set(both) == {relied, mixed, none} and both[mixed].startswith("mixed evidence")
    assert "both intervals above zero" in both[relied] and "neither interval above zero" in both[none]
    one = view.evidence_words()
    assert set(one) == {relied, none} and "its interval above zero" in one[relied]


def test_the_interval_across_the_parts_makes_an_input_mixed_where_it_is_shown(root):
    """With the corrected frame (the tab passes it where it shows the interval across the parts), an input whose
    whiskers stay above zero but whose interval across the parts reaches zero is mixed, and nothing else moves; a
    reliably negative loss is no evidence."""
    found = readers.explanation(root, "explain-00000000000000a1")
    choice = dict(method="permutation", kind="input", statistic="loss_of_score", output="*")
    alone, _, _ = view.importance_view(found.importance, **choice)
    clear = alone.loc[alone["evidence"] == view.RELIED_ON, "input"].iloc[-1]  # the smallest relied on, whiskers alone
    corrected = _corrected([("permutation", "input", clear, "*", "loss_of_score", -0.001, 0.2)])
    both, _, _ = view.importance_view(found.importance, corrected=corrected, **choice)
    assert dict(zip(both["input"], both["evidence"]))[clear] == view.MIXED
    assert (both["evidence"] == view.MIXED).sum() == 1
    assert (both["evidence"] == view.NO_EVIDENCE).sum() == (alone["evidence"] == view.NO_EVIDENCE).sum()
    negative = found.importance.copy()
    mine = (negative["input"] == clear) & (negative["method"] == "permutation") & (negative["kind"] == "input")
    negative.loc[mine, ["value", "ci_low", "ci_high"]] = [-0.03, -0.05, -0.01]
    below, _, _ = view.importance_view(negative, **choice)
    assert dict(zip(below["input"], below["evidence"]))[clear] == view.NO_EVIDENCE


def test_the_numbers_are_rounded_like_their_intervals():
    pooled, rounds = _chart({"steps": (0.22003217344249953, 0.05, 0.11)},
                            {"steps": [0.123456789, 0.2, 0.3]})
    corrected = _corrected([("permutation", "input", "steps", "*", "loss_of_score", 0.02, 0.14)])
    numbers = view.importance_numbers(pooled, rounds, corrected, method="permutation", kind="input",
                                      statistic="loss_of_score", output="*")
    assert numbers[view.NUMBERS_POOLED].iloc[0] == 0.22 and numbers["round 0"].iloc[0] == 0.123
    assert view.NUMBERS_DECIMALS == 3


def _losses(pooled: dict[str, tuple[float, float, float]], rounds: dict[str, list[float]],
            statistic: str = "loss_of_score") -> pd.DataFrame:
    """An importance table by hand: each input's pooled row (value, people interval) and its rounds' values."""
    rows = [{"method": "permutation", "kind": "input", "statistic": statistic, "output": "*", "input": name,
             "round": "all", "value": v, "ci_low": lo, "ci_high": hi, "n_people": 30, "n_units": 90, "scale": "auroc"}
            for name, (v, lo, hi) in pooled.items()]
    rows += [{"method": "permutation", "kind": "input", "statistic": statistic, "output": "*", "input": name,
              "round": str(part), "value": v, "ci_low": np.nan, "ci_high": np.nan, "n_people": 10, "n_units": 30,
              "scale": "auroc"} for name, per in rounds.items() for part, v in enumerate(per)]
    return pd.DataFrame(rows)


def test_a_loss_below_zero_ranks_below_every_loss_above_it_whatever_its_size():
    """Largest first is the largest loss: a loss below zero (the score improved when the input was shuffled) is no
    evidence of reliance, so it sorts, and ranks in each round, below every loss above zero, however large its size.
    The ranks shown are those of the inputs drawn relied on or mixed; with none, there is no order to compare."""
    importance = _losses({"steps": (0.46, 0.39, 0.53), "hr": (-0.12, -0.20, -0.04), "noise": (0.01, -0.01, 0.03)},
                         {"steps": [0.45, 0.47, 0.46], "hr": [-0.02, -0.30, 0.01], "noise": [0.0, 0.02, 0.01]})
    choice = {"method": "permutation", "kind": "input", "statistic": "loss_of_score", "output": "*"}
    pooled, _, _ = view.importance_view(importance, **choice)
    assert list(pooled["input"]) == ["steps", "noise", "hr"]
    assert list(pooled["evidence"]) == [view.RELIED_ON, view.NO_EVIDENCE, view.NO_EVIDENCE]
    ranks = view.round_ranks(importance, **choice)
    assert list(ranks["input"]) == ["steps", "noise", "hr"]
    assert list(ranks.loc[ranks["input"] == "hr", "round 1"]) == [3]  # by size it would be 1
    shown = view.ranked_inputs(pooled)
    assert shown == ["steps"]
    kept = view.round_ranks(importance, inputs=shown, **choice)
    assert list(kept["input"]) == ["steps"] and list(kept.iloc[0, 1:]) == [1, 1, 1, 1]
    # Nothing relied on: no ranks to show, and the sentence that says so.
    flat = _losses({"a": (0.0, 0.0, 0.0), "b": (0.0, 0.0, 0.0)}, {"a": [0.0, 0.0], "b": [0.0, 0.0]})
    assert view.ranked_inputs(view.importance_view(flat, **choice)[0]) == []
    assert "no order of inputs to compare" in view.NO_RANKS_WORDS
    # A chart with no interval (a mean absolute attribution) ranks every input, by size.
    shap = _losses({"a": (0.3, np.nan, np.nan), "b": (0.1, np.nan, np.nan)}, {}, statistic="mean_abs")
    assert view.ranked_inputs(view.importance_view(shap, **{**choice, "statistic": "mean_abs"})[0]) is None
    # A coefficient keeps its order by size, its sign kept.
    coefficients = _losses({"up": (0.2, np.nan, np.nan), "down": (-0.5, np.nan, np.nan)}, {}, statistic="coefficient")
    assert list(view.importance_view(coefficients, **{**choice, "statistic": "coefficient"})[0]["input"]) == [
        "down", "up"]


def test_the_answer_of_a_permutation_chart_is_said_in_one_line():
    """Relied on and mixed evidence by name, then how many have none; nothing where the rows carry no evidence."""
    pooled = pd.DataFrame({"input": ["a", "b", "c", "d", "e", "f"],
                           "evidence": [view.RELIED_ON, view.MIXED, *[view.NO_EVIDENCE] * 4]})
    assert view.reading_line(pooled) == ("**Relied on**: `a`. **Mixed evidence**: `b`. **No evidence**: the other 4. "
                                         + view.MIXED_WORDS)  # mixed evidence, then what it means
    assert view.reading_line(pooled.iloc[:3]) == ("**Relied on**: `a`. **Mixed evidence**: `b`. **No evidence**: `c`. "
                                                  + view.MIXED_WORDS)
    assert view.MIXED_WORDS not in view.reading_line(pooled.iloc[[0, 2]])
    none = pooled.assign(evidence=view.NO_EVIDENCE)
    assert view.reading_line(none) == "**No evidence** for all 6 inputs drawn: nothing is relied on."
    assert view.reading_line(none, noun="channels") == "**No evidence** for all 6 channels drawn: nothing is relied on."
    assert view.reading_line(pooled.assign(evidence=view.NO_INTERVAL)) is None
    assert view.reading_line(pooled.iloc[:1], {"a": "steps features"}) == "**Relied on**: `steps features`."


def test_a_set_of_inputs_gets_a_short_name_on_the_chart():
    """A feature set by its signal and families, demographics by their roles; two sources that would share a short
    name keep theirs as written; a source of any other kind as written."""
    parts = {
        "features:E3600_L7_S7_steps__my_split-pretrain_held_out[descriptive]": {
            "kind": "features", "name": "E3600_L7_S7_steps__my_split-pretrain_held_out", "families": ("descriptive",)},
        "features:E3600_L7_S7_hr_avg[circadian]": {"kind": "features", "name": "E3600_L7_S7_hr_avg",
                                                   "families": ("circadian",)},
        "demographics[age=alter,sex=sex]": {"kind": "demographics", "roles": {"age": "alter", "sex": "sex"}},
        "something odd": {"kind": None, "text": "something odd"},
    }
    labels = view.set_labels(parts)
    assert labels["features:E3600_L7_S7_steps__my_split-pretrain_held_out[descriptive]"] == (
        "steps features (descriptive)")
    assert labels["features:E3600_L7_S7_hr_avg[circadian]"] == "hr_avg features (circadian)"
    assert labels["demographics[age=alter,sex=sex]"] == "demographics (age, sex)"
    assert labels["something odd"] == "something odd"
    twins = {"features:E3600_L7_S7_steps[descriptive]": {"kind": "features", "name": "E3600_L7_S7_steps",
                                                         "families": ("descriptive",)},
             "features:E60_L1_S1_steps[descriptive]": {"kind": "features", "name": "E60_L1_S1_steps",
                                                       "families": ("descriptive",)}}
    assert view.set_labels(twins) == {name: name for name in twins}
    assert view.set_labels({"features:custom[descriptive]": {"kind": "features", "name": "custom",
                                                             "families": ("descriptive",)}}) == {
        "features:custom[descriptive]": "custom features (descriptive)"}


def test_no_number_is_written_as_minus_zero():
    """An interval end that rounds to zero is written 0.000, never −0.000; so is a rounded value."""
    pooled, rounds = _chart({"steps": (-0.0001, -0.018, -0.0002)}, {"steps": [-0.0004, 0.2, 0.3]})
    corrected = _corrected([("permutation", "input", "steps", "*", "loss_of_score", -0.02, -0.0001)])
    numbers = view.importance_numbers(pooled, rounds, corrected, method="permutation", kind="input",
                                      statistic="loss_of_score", output="*")
    assert numbers[view.NUMBERS_INTERVAL].iloc[0] == results_view.interval_words(-0.018, 0.0)
    assert "-0.000" not in numbers[view.NUMBERS_INTERVAL].iloc[0] and "−0.000" not in numbers[
        view.NUMBERS_ACROSS_PARTS].iloc[0]
    assert str(numbers[view.NUMBERS_POOLED].iloc[0]) == "0.0" and str(numbers["round 0"].iloc[0]) == "0.0"
    # A network's sets are its channels.
    channels = view.importance_numbers(pooled, rounds, _corrected([("permutation", "group", "steps", "*",
                                                                     "loss_of_score", -0.02, 0.01)]),
                                       method="permutation", kind="group", statistic="loss_of_score", output="*",
                                       network=True)
    assert channels.columns[0] == "channel"


def test_the_checks_say_their_verdicts_in_plain_numbers():
    """The trivial baseline's verdict, reproduction's, and a check's difference never in scientific notation."""
    zero = _losses({"a": (0.0, 0.0, 0.0)}, {})
    assert view.floor_words(zero) == "Shuffling any input costs it exactly nothing, as it should: the check passes."
    some = _losses({"a": (0.02, 0.0, 0.03)}, {})
    assert "the check fails" in view.floor_words(some)
    assert "the check passes" in view.REPRODUCED_WORDS
    table = view.checks_table({"reproduction_max_error": 0.0, "additivity_max_error": 1.2e-14,
                               "completeness_max_delta": 0.0123})
    assert list(table["value"]) == ["0", "below 0.000001", "0.012300"]


def test_a_networks_channels_are_offered_by_their_push():
    importance = pd.DataFrame([
        {"method": "integrated_gradients", "kind": "group", "statistic": "mean_abs", "output": "case",
         "input": name, "round": "all", "value": v} for name, v in (("hr_avg", 0.02), ("steps", 0.15))])
    assert view.by_push(["hr_avg", "steps", "temp"], importance, method="integrated_gradients", output="case") == [
        "steps", "hr_avg", "temp"]
    assert view.towards_words("case") == "towards `case`" and view.towards_words(view.ALL_OUTPUTS) == "up"


def test_the_spread_across_rounds_in_numbers(root):
    found = readers.explanation(root, "explain-00000000000000a1")
    scores = view.round_scores(found.metrics)
    assert list(scores["round"]) == ["round 0", "round 1", "round 2", "the mean over rounds"]
    assert scores["score"].iloc[-1] == pytest.approx(0.72) and scores["people"].iloc[-1] == 9
    assert view.SCORE_ACROSS_PARTS not in scores.columns  # no interval across the parts handed in: none shown
    across = view.round_scores(found.metrics, across=(0.6414, 0.7986))
    assert list(across.columns) == ["round", "score", "interval", view.SCORE_ACROSS_PARTS, "people", "windows"]
    assert list(across[view.SCORE_ACROSS_PARTS]) == ["", "", "", "0.641 to 0.799"]  # the pooled row alone
    unbounded = view.round_scores({**found.metrics, "ci_low": None, "ci_high": None}, across=(0.6414, 0.7986))
    assert view.SCORE_ACROSS_PARTS not in unbounded.columns  # shown only beside a people interval
    ranks = view.round_ranks(found.importance, method="permutation", kind="input", statistic="loss_of_score",
                             output="*", top_n=3)
    assert list(ranks.columns) == ["input", "all rounds", "round 0", "round 1", "round 2"]
    assert list(ranks["input"]) == list(er.INPUTS[:3]) and list(ranks["all rounds"]) == [1, 2, 3]
    assert view.round_scores(None) is None
    checks = view.checks_table(found.checks, found.pieces)
    assert {"round 0", "round 1", "round 2", "the largest"} <= set(checks["round"])


def test_the_deciles_are_read_from_the_pooled_curve_by_hand():
    effects = er.table_effects()
    # Grid 1000..9000 in steps of 2000; 3 units in each of the four bins: the share at the edges is 0, 1/4, .. 1.
    found = view.deciles(effects, input=er.INPUTS[0], output="case")
    expected = [float(np.interp(q, [0, 0.25, 0.5, 0.75, 1.0], [1000, 3000, 5000, 7000, 9000]))
                for q in np.arange(1, 10) / 10]
    assert found == pytest.approx(expected)
    assert view.effect_inputs(effects, output="case") == list(er.INPUTS[:2])


def test_an_input_whose_curve_points_are_whole_numbers_one_apart_is_marked_at_them_and_the_rest_at_deciles():
    effects = er.counted(er.table_effects(), er.INPUTS[0])
    assert view.whole_number_points(effects, input=er.INPUTS[0], output="case") == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert view.whole_number_points(effects, input=er.INPUTS[1], output="case") == []  # 1000 to 9000 by 2000
    deciles, points = view.ale_ticks(effects, inputs=list(er.INPUTS[:2]), output="case")
    assert points == {er.INPUTS[0]: [0.0, 1.0, 2.0, 3.0, 4.0]}
    assert deciles == {er.INPUTS[1]: view.deciles(effects, input=er.INPUTS[1], output="case")}
    flag = er.table_effects()
    flag = flag.loc[flag["position"] <= 1].assign(x=lambda f: f["position"].astype("float64"))
    assert view.whole_number_points(flag, input=er.INPUTS[0], output="case") == [0.0, 1.0]  # a flag: 0 and 1
    assert view.deciles(flag, input=er.INPUTS[0], output="case")[0] == pytest.approx(0.1)  # a decile no one has


def test_the_attributions_values_confirm_the_points_or_send_the_input_back_to_its_deciles():
    flag = er.table_effects()
    flag = flag.loc[flag["position"] <= 1].assign(x=lambda f: f["position"].astype("float64"))  # the grid [0, 1]
    shap = er.table_attributions()
    held = shap.copy()
    held.loc[held["input"] == er.INPUTS[0], "input_value"] = [0.0, 1.0] * int((held["input"] == er.INPUTS[0]).sum() // 2)
    held.loc[held.index[held["input"] == er.INPUTS[0]][0], "input_value"] = np.nan  # a missing value says nothing
    assert view.whole_number_points(flag, input=er.INPUTS[0], output="case", attributions=held) == [0.0, 1.0]
    share = held.copy()
    share.loc[share.index[share["input"] == er.INPUTS[0]][1], "input_value"] = 0.37  # a share from 0 to 1: [0, 1]
    assert view.whole_number_points(flag, input=er.INPUTS[0], output="case", attributions=share) == []  # quantiles
    deciles, points = view.ale_ticks(flag, inputs=[er.INPUTS[0]], output="case", attributions=share)
    assert points == {} and deciles[er.INPUTS[0]] == view.deciles(flag, input=er.INPUTS[0], output="case")
    none = shap.loc[shap["input"] != er.INPUTS[0]]  # no attribution holds the input: the points stand
    assert view.whole_number_points(flag, input=er.INPUTS[0], output="case", attributions=none) == [0.0, 1.0]
    assert "every value" in view.ALE_POINTS_WORDS and "usually" in view.ALE_POINTS_WORDS  # no more than is known


@pytest.mark.parametrize("grid", [[25.0, 31.0, 36.0, 40.0, 47.0], [0.0, 0.5, 1.0, 1.5, 2.0],
                                  [0.11, 0.42, 1.3, 2.2, 5.0], [3.0, 4.0, 5.0, 7.0, 8.0]],
                         ids=["whole-numbers-apart", "halves", "continuous", "a-gap"])
def test_an_input_whose_grid_could_skip_values_keeps_its_deciles(grid):
    effects = er.table_effects()
    rows = effects["input"] == er.INPUTS[0]
    effects.loc[rows, "x"] = np.array(grid)[effects.loc[rows, "position"].astype(int).to_numpy()]
    assert view.whole_number_points(effects, input=er.INPUTS[0], output="case") == []
    deciles, points = view.ale_ticks(effects, inputs=[er.INPUTS[0]], output="case")
    assert points == {} and len(deciles[er.INPUTS[0]]) == 9


def test_a_control_is_paired_on_the_same_people_and_settings(root):
    own, control = (readers.explanations(root, kept_id="kept-hgb", control=c)[0] for c in (False, True))
    assert view.pair_control(own, readers.explanations(root, control=True)) == control
    other = dataclasses.replace(control, settings={**control.settings, "max_people": 50})
    assert view.pair_control(own, [other]) is None
    assert view.pair_control(own, [dataclasses.replace(control, subset="all")]) is None
    assert view.pair_control(own, [dataclasses.replace(control, kept_id="another")]) is None
    elsewhere = "in_sample" if own.explanandum != "in_sample" else "scoring_rounds"
    assert view.pair_control(own, [dataclasses.replace(control, explanandum=elsewhere)]) is None  # other rounds read


def test_control_agreement_is_spearmans_on_the_pooled_mean_push(root):
    model = readers.explanation(root, "explain-00000000000000a1")
    control = readers.explanation(root, "explain-00000000000000c1")
    got = view.control_agreement(model, control, method="shap", output="case")

    def pooled(found):
        rows = found.importance
        rows = rows.loc[(rows["method"] == "shap") & (rows["round"] == "all")].set_index("input")["value"]
        return rows.sort_index()

    assert got.value == pytest.approx(stats.spearmanr(pooled(model), pooled(control)).statistic)
    assert got.n_items == len(er.INPUTS)
    assert got.rounds == pytest.approx(1.0)  # the model's three rounds rank its inputs alike
    words = view.agreement_words(got, method="shap")
    assert f"over {len(er.INPUTS)} inputs" in words and "against 1.00 among the model's own rounds" in words
    # The verdict: lower than the rounds' own agreement passes; as high or higher does not.
    assert words.endswith(f"{view.AGREEMENT_LOWER}.") == (got.value < got.rounds)
    high = dataclasses.replace(got, value=0.99, rounds=0.5)
    assert view.agreement_words(high, method="shap").endswith(f"{view.AGREEMENT_NOT_LOWER}.")
    below = dataclasses.replace(got, value=-0.75, rounds=0.9)
    assert "−0.75 between the model and its control" in view.agreement_words(below, method="integrated_gradients")
    assert "should be low;" not in words
    assert "should match the model's less closely than the model's own rounds match one another" in (
        view.TECHNIQUE_WORDS["control"])


def test_the_rounds_agreement_is_the_mean_over_each_pair_of_rounds(root):
    """The reference beside the control's agreement: each pair of the model's rounds, Spearman's correlation of
    their own mean absolute attributions on the same items, averaged; none for a single piece."""
    model = readers.explanation(root, "explain-00000000000000a1")
    control = readers.explanation(root, "explain-00000000000000c1")
    rows = control.importance.loc[(control.importance["method"] == "shap")]
    each = {r: rows.loc[rows["round"] == r].set_index("input")["value"].sort_index()
            for r in rows["round"].unique() if r != "all"}
    pairs = [stats.spearmanr(each[a], each[b]).statistic for a, b in itertools.combinations(sorted(each), 2)]
    assert len(pairs) == 3
    got = view.control_agreement(control, model, method="shap", output="case")
    assert got.rounds == pytest.approx(float(np.mean(pairs)))
    single = dataclasses.replace(model, importance=model.importance.loc[model.importance["round"] == "all"])
    alone = view.control_agreement(single, control, method="shap", output="case")
    assert alone.rounds is None and alone.value == pytest.approx(
        view.control_agreement(model, control, method="shap", output="case").value)
    assert "one round, so there is no agreement among rounds to set it beside" in view.agreement_words(
        alone, method="shap")


def test_control_agreement_on_a_network_reads_each_channel_and_hour_cell(root):
    model = readers.explanation(root, "explain-00000000000000b1")
    control = readers.explanation(root, "explain-00000000000000d1")
    got = view.control_agreement(model, control, method="integrated_gradients", output="case")

    def cells(found):
        rows = found.attributions
        rows = rows.loc[(rows["method"] == "integrated_gradients") & (rows["axis"] == "hour")].dropna(subset=["value"])
        rows = rows.assign(size=rows["value"].abs(), round=rows["participant_id"].map(found.people_rounds))
        return rows.groupby(["round", "input", "position"])["size"].mean().groupby(["input", "position"]).mean()

    a, b = cells(model), cells(control)
    assert len(a) == 2 * 24 - 1  # hr_avg at 3 o'clock observed nothing: no cell
    assert got.value == pytest.approx(stats.spearmanr(a, b.reindex(a.index)).statistic)
    assert got.n_items == len(a) and got.rounds == pytest.approx(1.0)
    same = view.control_agreement(model, model, method="occlusion", output="case")
    assert same.value == pytest.approx(1.0)
    assert "over 47 channel-and-hour cells" in view.agreement_words(got, method="integrated_gradients")


def test_the_agreement_reads_only_a_networks_hour_rows_through_the_reader_it_is_handed(root):
    """A network's agreement reads each explanation's hour rows of the method and output, and of them only the
    columns it reads (``view.AGREEMENT_COLUMNS``), nothing else of its attributions, through the reader handed to it
    (the tab's cached slices), by default the explanation's own ``attribution_rows``: the same reading either way. A
    table model's reads its importance rows only."""
    model = readers.explanation(root, "explain-00000000000000b1")
    control = readers.explanation(root, "explain-00000000000000d1")
    asked = []

    def rows(found, *, columns=None, **equal):
        asked.append((found.run.run_id, {**equal, "columns": columns}))
        return found.attribution_rows(columns=columns, **equal)

    got = view.control_agreement(model, control, method="integrated_gradients", output="case", rows=rows)
    assert got == view.control_agreement(model, control, method="integrated_gradients", output="case")
    hour = {"method": "integrated_gradients", "axis": "hour", "output": "case", "columns": view.AGREEMENT_COLUMNS}
    assert asked == [(model.run.run_id, hour), (control.run.run_id, hour)]
    asked.clear()
    assert view.agreement_items(model, control, method="integrated_gradients", output="case", rows=rows) == got.n_items
    table = readers.explanation(root, "explain-00000000000000a1")
    table_control = readers.explanation(root, "explain-00000000000000c1")
    asked.clear()
    assert view.control_agreement(table, table_control, method="shap", output="case", rows=rows) is not None
    assert asked == []


def test_a_pooled_networks_agreement_is_not_given_where_its_rounds_cannot_be_told(root):
    """A network's cells are pooled round by round; where a pooled explanation holds no record of which round read
    each person (the split unreadable, or no longer the run's), no value is given rather than one pooled over every
    window, and the words say why. A table model's agreement, read from the run's pooled rows, is unaffected; so is a
    single piece, which has one round."""
    model = readers.explanation(root, "explain-00000000000000b1")
    control = readers.explanation(root, "explain-00000000000000d1")
    assert view.control_agreement(model, control, method="integrated_gradients", output="case") is not None
    unread = dataclasses.replace(model, people_rounds={})
    assert view.agreement_unread(unread, control, method="occlusion")
    assert view.control_agreement(unread, control, method="integrated_gradients", output="case") is None
    assert view.control_agreement(control, unread, method="occlusion", output="case") is None
    words = view.agreement_words(None, method="occlusion", rounds_unread=True)
    assert "which round read each person could not be read back" in words and "too few" not in words
    assert "too few" in view.agreement_words(None, method="occlusion")
    one = [dict(model.pieces[0], part=None)]
    single = dataclasses.replace(model, people_rounds={}, pieces=one)
    assert not view.agreement_unread(single, dataclasses.replace(control, people_rounds={}, pieces=one),
                                     method="occlusion")
    table = readers.explanation(root, "explain-00000000000000a1")
    table_control = readers.explanation(root, "explain-00000000000000c1")
    unread_table = dataclasses.replace(table, people_rounds={})
    assert not view.agreement_unread(unread_table, table_control, method="shap")
    assert view.control_agreement(unread_table, table_control, method="shap", output="case") == (
        view.control_agreement(table, table_control, method="shap", output="case"))


def test_control_agreement_is_none_where_it_cannot_be_computed(root):
    model = readers.explanation(root, "explain-00000000000000a1")
    assert view.MIN_AGREEMENT_ITEMS == 5
    for n, given in ((2, False), (view.MIN_AGREEMENT_ITEMS - 1, False), (view.MIN_AGREEMENT_ITEMS, True)):
        few = dataclasses.replace(model, importance=model.importance.loc[
            model.importance["input"].isin(er.INPUTS[:n])])
        assert (view.control_agreement(few, model, method="shap", output="case") is not None) is given
    flat = model.importance.assign(value=np.where(model.importance["method"] == "shap", 0.5,
                                                  model.importance["value"]))
    assert view.control_agreement(dataclasses.replace(model, importance=flat), model, method="shap",
                                  output="case") is None  # one side the same everywhere
    assert "too few inputs in common (under 5)" in view.agreement_words(None, method="shap")


def test_the_words_of_a_plan_come_from_its_dry_run():
    plan = {"explanandum": "scoring_rounds", "control": None, "n_people": 90, "n_units": 400,
            "methods": ["permutation", "shap", "ale"], "pieces": [{}, {}, {}],
            "sample": {"max_people": 200, "n_people": {"0": 30, "1": 30, "2": 30}},
            "scoring": {"metric": "auroc", "n_repeats": 10, "n_draws": 1000},
            "estimate": {"n_predictions": 1200, "n_attribution_rows": 5000, "n_ale_predictions": 800}}
    lines = view.plan_words(plan)
    assert lines[0].startswith("Each of the 3 copies of this model the experiment trained and scored")
    assert any("sample of up to 200 people per round" in line for line in lines)
    # The counts of the work are behind the check's expander, not on its face.
    assert not any(line.startswith("The work:") for line in lines)
    assert view.plan_details(plan)[0].startswith("The work: about 1,200 predictions")
    assert not any("should take" in line for line in lines)  # no time estimated: none said
    assert view.button_words(plan) == "Explain the models the experiment scored"
    assert view.button_words({**plan, "explanandum": "in_sample"}) == (
        "Explain the kept model, on everyone it was trained on (in sample)")
    assert view.button_words(plan, control=True) == "Explain its control: the models the experiment scored"


def test_the_commands_shown_alone_say_whom_they_explain_by_the_kept_models_protocol():
    """Where the page shows the commands only, the default's words follow the runner's order for the protocol: a
    single split's kept model on its evaluation set; under nested cross-validation the scoring rounds, else each
    round's chosen model, else in sample; any other protocol left to the dry run."""
    single = view.governed_words("single_split")
    assert set(single) == set(view.PLANS)
    assert single["scored"] == view.explanandum_words("held_out", n_rounds=1, n_people=None, n_units=None)
    assert "evaluation set" in single["scored"] and "scored" not in single["scored"]
    nested = view.governed_words("nested_cv")["scored"]
    assert nested.index("models the experiment scored") < nested.index("each model its rounds chose") < nested.index(
        "in sample")
    unknown = view.governed_words(None)["scored"]
    assert "dry run" in unknown and "in sample" in unknown and "kept model" not in unknown
    assert single["everyone"] == view.governed_words("nested_cv")["everyone"] == (
        "The kept model, on everyone it was trained on (in sample).")


def test_a_plan_says_the_scores_it_computes_and_how_long_they_should_take():
    """The metric evaluations are counted; ``metric_seconds``, where the dry run timed one, is said in a reader's
    words; ``None`` or no key says no time."""
    from riseup.viz.views import build_estimate

    plan = {"explanandum": "held_out", "n_people": 40, "n_units": 160, "methods": ["permutation"], "pieces": [{}],
            "scoring": {"metric": "auroc", "n_repeats": 10, "n_draws": 1000},
            "estimate": {"n_predictions": 320, "n_metric_evaluations": 320_320, "metric_seconds": 5400.0}}
    lines = view.plan_words(plan)
    assert view.plan_details(plan) == [
        "The work: about 320 predictions to shuffle the inputs and about 320,320 scores to compute."]
    timed = [line for line in lines if "should take" in line]
    assert timed == [f"Computing those scores alone should take {build_estimate.duration_words(5400.0)} on this "
                     "computer, timed from one of them; the predictions and the other methods add to it."]
    assert "1½ hours" in timed[0]
    for estimate in ({**plan["estimate"], "metric_seconds": None}, {"n_predictions": 320}):
        assert not any("should take" in line for line in view.plan_words({**plan, "estimate": estimate}))
    quick = view.plan_words({**plan, "estimate": {"metric_seconds": 12.5}})
    assert any("should take under a minute" in line for line in quick)


def test_a_run_is_labelled_by_what_it_explains_or_as_an_earlier_versions(root):
    er.earlier_run(root)
    runs = {r.run_id: r for r in readers.explanations(root)}
    assert view.run_label(runs["explain-00000000000000a1"]).startswith("the models the experiment scored · ")
    assert view.run_label(runs["explain-00000000000000c1"]).startswith("its control: ")
    assert view.EARLIER_VERSION_WORDS in view.run_label(runs["explain-00000000000000e1"])


def test_the_view_imports_no_page_and_nothing_above_viz():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(view))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m.split(".")[0] == "streamlit"
                or m.startswith(("riseup.models", "riseup.analysis", "riseup.experiments", "riseup.dashboard"))}


def test_the_feature_effects_say_which_inputs_were_drawn_from_the_runs_rule(root):
    """The inputs named when it was made, or the default rule with its own numbers (up to N, at most P from each set
    of inputs, ranked by permutation importance); nothing more without a rule. The run's own record is read."""
    named = view.effects_words({"inputs_rule": {"named": ["steps__mean", "hr_avg__cv"]}})
    assert named == "The inputs drawn are those named when the explanation was made."
    assert "relies on most" not in named
    by = view.effects_words({"inputs_rule": {"by": "permutation", "n": 6, "per_group": 3}})
    assert by == ("The inputs drawn: up to 6, at most 3 from each set of inputs, ranked by permutation importance, "
                  "first their set's, then their own.")
    # The face says what a curve is; the detail says only which inputs, and nothing without a rule.
    assert view.effects_words(None) is None and view.effects_words({"inputs": {}}) is None
    # The face says how many are drawn where some are left out.
    assert view.effects_count_words(4, 6) == ("4 of the 6 inputs are drawn; **More detail** says how they were "
                                             "chosen.")
    assert view.effects_count_words(6, 6) is None and view.effects_count_words(1, 0) is None
    found = readers.explanation(root, "explain-00000000000000a1")
    assert "up to 10, at most 2 from each set of inputs" in view.effects_words(found.effects_record)


def test_what_the_feature_effects_left_out_is_said_per_input():
    record = {"inputs_rule": {"by": "permutation"},
              "inputs": {"b": {"n_units_missing": 0, "rounds_without_curve": []},
                         "a": {"n_units_missing": 12, "rounds_without_curve": [2, 0]}}}
    assert view.effects_gaps_words(record) == ["a: 12 windows missing it, left out of its curves; no curve in rounds "
                                               "0 and 2."]
    assert view.effects_gaps_words(None) == []
