"""Threshold policies, and the helpers the runner computes the side table with."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from riseup.analysis import thresholds
from riseup.analysis.metrics import registry
from riseup.models import schema
from tests.analysis._rows import scored_rows


def test_a_policy_is_parsed_with_no_default_for_any_value():
    assert thresholds.parse_policy({"policy": "fixed", "value": 0.3}).value == 0.3
    assert thresholds.parse_policy({"policy": "train_prevalence"}).policy == "train_prevalence"
    assert thresholds.parse_policy({"policy": "tuned", "objective": "youden"}).objective == "youden"
    assert thresholds.parse_policy(None) is None
    for bad, match in (({"policy": "fixed"}, "finite 'value'"),
                       ({"policy": "tuned"}, "objective"),
                       ({"policy": "tuned", "objective": "auroc"}, "threshold metric"),
                       ({"policy": "median"}, "unknown threshold policy"),
                       ({"policy": "train_prevalence", "value": 1}, "takes no")):
        with pytest.raises(schema.SchemaError, match=match):
            thresholds.parse_policy(bad)


def test_sensitivity_specificity_and_precision_alone_are_not_objectives():
    """Decision a, and precision, on any design: made largest alone,
    each is largest at an extreme cut-off (sensitivity at the lowest score of any positive, specificity at the highest
    score, precision usually at a very high one), so the choice says nothing about the model. Youden's J and balanced
    accuracy weigh both groups and stay."""
    assert set(thresholds.EXTREME_OBJECTIVES) == {"recall", "specificity", "precision"}
    for name in thresholds.EXTREME_OBJECTIVES:
        with pytest.raises(schema.SchemaError, match="extreme|largest at"):
            thresholds.parse_policy({"policy": "tuned", "objective": name})
        with pytest.raises(schema.SchemaError, match="largest at"):
            thresholds.tune_threshold(_tuning_rows(), positive_class="case", objective=name, level="participant")
    for name in (thresholds.YOUDEN, "balanced_accuracy"):
        assert thresholds.parse_policy({"policy": "tuned", "objective": name}).objective == name


def test_the_extreme_cut_offs_are_where_the_reasons_say():
    """On the tuning people (cases 0.8, 0.6; controls 0.7, 0.3, 0.2), each refused metric, made largest with the
    highest cut-off among ties as ``tune_threshold`` breaks them, lands where its reason says."""
    import numpy as np

    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.8, 0.6, 0.7, 0.3, 0.2])
    candidates = np.unique(s)[::-1]

    def best(name):
        fn = registry.get_metric(name, schema.BINARY).fn
        return float(candidates[int(np.argmax([fn(y, s, threshold=c) for c in candidates]))])

    assert best("recall") == 0.6  # the lowest score of any positive
    assert best("specificity") == 0.8  # the highest score
    assert best("precision") == 0.8  # the highest score, one positive's: precision 1, with that one person called


def test_whether_an_objective_depends_on_the_share_of_positives_is_the_registrys():
    assert thresholds.prevalence_dependent(thresholds.YOUDEN) is False
    assert thresholds.prevalence_dependent("balanced_accuracy") is False
    for name in ("accuracy", "f1"):
        assert thresholds.prevalence_dependent(name) is registry.get_metric(name, schema.BINARY).prevalence_dependent
        assert thresholds.prevalence_dependent(name) is True
    for refused in ("auroc", "precision"):
        with pytest.raises(schema.SchemaError):
            thresholds.prevalence_dependent(refused)


def test_a_fixed_value_is_any_finite_number_on_the_scale_of_the_output_it_cuts():
    # A policy is read before the output kind is known, so no range is checked: a score's cut-off may be any number.
    for value in (-2, 0.5, 1.5):
        assert thresholds.parse_policy({"policy": "fixed", "value": value}).value == float(value)
    for bad in (float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(schema.SchemaError, match="finite 'value'"):
            thresholds.parse_policy({"policy": "fixed", "value": bad})


def test_train_prevalence_counts_each_person_once():
    units = pd.DataFrame({"participant_id": ["a", "a", "a", "b", "c", "d"],
                          "target": ["case", "case", "case", "control", "control", "control"]})
    assert thresholds.train_prevalence_threshold(units, positive_class="case", level="participant") == 0.25


def _tuning_rows():
    # Person scores: cases 0.8, 0.6; controls 0.7, 0.3, 0.2.
    values = {"c1": ("case", 0.8), "c2": ("case", 0.6), "k1": ("control", 0.7),
              "k2": ("control", 0.3), "k3": ("control", 0.2)}
    return scored_rows([{"fold": 1, "participant_id": p, "target": t, "value": v}
                        for p, (t, v) in values.items()])


def test_a_tuned_threshold_maximises_youdens_j_on_person_scores():
    # At 0.6: sensitivity 1, specificity 2/3 -> J = 2/3, the best; at 0.8: J = 0.5 - 0 = 0.5.
    assert thresholds.tune_threshold(_tuning_rows(), positive_class="case", objective="youden", level="participant") == 0.6


def test_a_tuned_threshold_can_maximise_a_named_metric():
    assert thresholds.tune_threshold(
        _tuning_rows(), positive_class="case", objective="balanced_accuracy", level="participant") == 0.6


def test_youdens_j_and_balanced_accuracy_choose_the_same_cut_off_ties_included():
    """Balanced accuracy is (J + 1) / 2, so the cut-off making one largest makes the other largest, and the highest
    wins a tie in both. Equal values computed by different routes (J from ``roc_curve``, balanced accuracy from its
    own counts) differ in the last bits, so a tie is two values ``models.schema.scores_tie`` counts as one score: on
    these people, J is 1/6 at 0.6 and at
    0.1, and without the tolerance balanced accuracy took 0.1."""
    import numpy as np

    def rows(y, s):
        return scored_rows([{"fold": 1, "participant_id": f"p{i}", "target": "case" if t else "control", "value": v}
                            for i, (t, v) in enumerate(zip(y, s))])

    def both(frame):
        return [thresholds.tune_threshold(frame, positive_class="case", objective=o, level="participant")
                for o in (thresholds.YOUDEN, "balanced_accuracy")]

    tied = rows([0, 0, 1, 0, 1, 0, 1, 0, 0, 1], [0.7, 0.3, 0.8, 0.0, 0.2, 0.2, 0.1, 0.1, 0.8, 0.6])
    assert both(tied) == [0.6, 0.6]
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(4, 30))
        y = rng.permutation(np.r_[[0, 1], rng.integers(0, 2, n - 2)])
        s = rng.integers(0, int(rng.integers(2, 12)), n) / 10  # coarse scores: many ties
        youden, balanced = both(rows(y, s))
        assert youden == balanced, (y.tolist(), s.tolist())


def test_a_tuned_threshold_skips_a_cut_off_at_which_its_objective_is_undefined(monkeypatch):
    """No objective admitted today is undefined anywhere on a tuning fold of both classes (precision, undefined where
    nobody is called positive, is refused), so a stand-in for balanced accuracy, undefined from a cut-off up, holds
    the rule for a metric admitted later."""
    # Balanced accuracy on the tuning people: 3/4 at 0.8, 7/12 at 0.7, 5/6 at 0.6, 2/3 at 0.3, 1/2 at 0.2.
    tune = dict(positive_class="case", objective="balanced_accuracy", level="participant")
    assert thresholds.tune_threshold(_tuning_rows(), **tune) == 0.6
    real = registry.get_metric("balanced_accuracy", schema.BINARY)

    def undefined_from(top):
        def fn(y, s, *, sample_weight=None, threshold=None):
            if threshold >= top:
                raise ValueError("undefined at this threshold")
            return real.fn(y, s, sample_weight=sample_weight, threshold=threshold)
        return dataclasses.replace(real, fn=fn)

    # Undefined from 0.6 up: those cut-offs are skipped, never scored as a number, and 0.3 is the best defined one.
    monkeypatch.setattr(thresholds.registry, "get_metric", lambda name, kind, **kw: undefined_from(0.6))
    assert thresholds.tune_threshold(_tuning_rows(), **tune) == 0.3
    monkeypatch.setattr(thresholds.registry, "get_metric", lambda name, kind, **kw: undefined_from(0.0))
    with pytest.raises(schema.SchemaError, match="undefined at every candidate"):
        thresholds.tune_threshold(_tuning_rows(), **tune)


def test_resolving_a_table_policy_requires_every_round():
    policy = thresholds.parse_policy({"policy": "tuned", "objective": "youden"})
    table = thresholds.make_thresholds([
        {"rung": "m", "fold": 0, "output": "case", "threshold": 0.4, "policy": "tuned"}])
    assert thresholds.resolve_thresholds(policy, table, [("m", 0)], output="case") == {("m", 0): 0.4}
    with pytest.raises(schema.SchemaError, match="no row for 1"):
        thresholds.resolve_thresholds(policy, table, [("m", 0), ("m", 1)], output="case")
    with pytest.raises(schema.SchemaError, match="needs the experiment's thresholds table"):
        thresholds.resolve_thresholds(policy, None, [("m", 0)], output="case")
    wrong = table.assign(policy=pd.Series(["train_prevalence"], dtype="string"))
    with pytest.raises(schema.SchemaError, match="holds policy"):
        thresholds.resolve_thresholds(policy, wrong, [("m", 0)], output="case")


def test_a_fixed_policy_refuses_a_second_source_for_its_value():
    policy = thresholds.parse_policy({"policy": "fixed", "value": 0.5})
    table = thresholds.make_thresholds([
        {"rung": "m", "fold": 0, "output": "case", "threshold": 0.4, "policy": "fixed"}])
    with pytest.raises(schema.SchemaError, match="second source"):
        thresholds.resolve_thresholds(policy, table, [("m", 0)], output="case")


def test_the_threshold_policies_are_the_contracts_one_definition():
    # The planner checks a spec against them and the scorer resolves them: one list, in models.schema.
    import ast
    from pathlib import Path

    from riseup.models import experiment

    assert thresholds.POLICIES is experiment.THRESHOLD_POLICIES is schema.THRESHOLD_POLICIES
    assert thresholds.TABLE_POLICIES is schema.TABLE_POLICIES
    package = Path(schema.__file__).resolve().parents[1]

    def spells(node) -> bool:
        return (isinstance(node, ast.Tuple) and all(isinstance(e, ast.Constant) for e in node.elts)
                and tuple(e.value for e in node.elts) == schema.THRESHOLD_POLICIES)

    spelled = sorted(path.relative_to(package.parent).as_posix() for path in package.rglob("*.py")
                     if any(spells(node) for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))))
    assert spelled == ["riseup/models/schema.py"]


def test_two_objective_values_a_rounding_error_apart_are_a_tie_the_highest_cut_off_wins():
    """Two values of an objective that are one score (``models.schema.scores_tie``) tie, and the highest cut-off,
    listed first, wins; a real difference does not tie."""
    import numpy as np

    assert thresholds._highest_best(np.array([0.5, 0.5 + 5e-13, 0.2])) == 0
    assert thresholds._highest_best(np.array([np.nan, 0.5, 0.5 + 5e-13])) == 1
    assert thresholds._highest_best(np.array([0.5, 0.5 + 1e-9])) == 1
