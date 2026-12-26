"""The experiment spec's protocols and the rounds of each, in memory.

What it pins:

- **the protocols**: ``single_split``, ``nested_cv`` with ``inner`` ``holdout``
  or ``cv``, and ``apply`` (and clustering's ``descriptive``); the retired ``holdout``, ``cv``, ``cv_tuned`` and ``nested``
  refused, each naming its replacement;
- **the spec's fields**: ``inner`` required under ``nested_cv`` and refused
  otherwise; ``selection`` required under ``single_split`` and ``nested_cv`` and
  refused under ``apply``; ``choose_among`` optional, an unknown rung or a control
  refused in it; a rung under ``apply`` is ``{"kept": <reference>}`` and nothing
  else (the reference's form is ``<analysis_id>/<rung>``);
- **``refit`` resolved and recorded** under every protocol but ``apply``:
  ``single_split`` true, false under a ``tuned`` threshold and ``true`` refused there;
  ``nested_cv`` with ``inner: "cv"`` always true (``false`` refused); with
  ``inner: "holdout"`` true. A redundant ``refit: true`` changes nothing recorded, so
  the experiment ids are alike;
- **the rounds** (``rounds_for``) for *K* = 3, 5 and 10: the outer rounds in
  order, then ``nested_cv``'s final round; *K* >= 3 for ``nested_cv``;
  ``single_split`` reads no parts.

What a refusal says is asserted by its substance -- refused, and the message names
the field or the replacement -- never by its wording. The plans and the runs on a
root are ``tests/models/test_protocols_on_a_root.py``'s.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from riseup.models import experiment as ex
from riseup.models import fit
from tests.models.tasks._frames import PRIMARY

pytest.importorskip("sklearn")

HGB = {"max_iter": 20, "early_stopping": False}
SELECTION = {"metric": "auroc", "level": "person"}
TUNED = {"report": ["auroc"], "threshold_policy": {"policy": "tuned", "objective": "youden"}}
#: A kept reference: ``<analysis_id>/<rung>``.
KEPT = "ex-0123456789abcdef/classical"
#: The single split's subsets (the pinned ``RoundSpec.subsets``).
SUBSETS = {"fit": "task_fit", "select": "task_select", "evaluate": "task_evaluate"}

_DROP = object()


def _raw(protocol="nested_cv", *, inner="holdout", **changes):
    """A spec that loads under ``protocol``; ``inner`` given only under ``nested_cv``; ``_DROP`` removes a field."""
    raw = {
        "task": dict(PRIMARY),
        "protocol": protocol,
        "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {
            "dummy": {"model": "dummy_random", "seeds": [0, 1], "sources": []},
            "classical": {"model": "hgb", "params": dict(HGB), "sources": ["calendar"]},
            "classical_permuted": {"model": "hgb", "params": dict(HGB), "sources": ["calendar"],
                                   "permute_targets": "persons"},
        },
        "selection": dict(SELECTION),
        "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0},
        "seed": 0,
    }
    if protocol == "nested_cv" and inner is not None:
        raw["inner"] = inner
    raw.update(changes)
    return {k: v for k, v in raw.items() if v is not _DROP}


def _apply_raw(**changes):
    """An ``apply`` spec: each rung a kept model, nothing fitted, nothing chosen."""
    raw = _raw("apply", rungs={"classical": {"kept": KEPT}}, selection=_DROP)
    raw.update(changes)
    return {k: v for k, v in raw.items() if v is not _DROP}


def _refused(raw, *, loads) -> str:
    """The message refusing ``raw``; ``loads``, the same spec without the change under test, must load first,
    so the refusal is the change's and never another field's."""
    ex.load_experiment(loads)
    with pytest.raises(ex.ExperimentError) as error:
        ex.load_experiment(raw)
    return str(error.value)


#: How a message names an inner: ``inner: "cv"``, ``"inner": "holdout"``, ``inner='cv'`` ...
def _names_inner(message: str, inner: str) -> bool:
    return re.search(rf"inner\W{{1,6}}{inner}\b", message) is not None


# --- the protocols ---------------------------------------------------------------------


def test_four_protocols_and_two_inners():
    # The clustering task adds a fourth, "descriptive", its own alone.
    assert ex.PROTOCOLS == ("single_split", "nested_cv", "descriptive", "apply")
    assert ex.INNERS == ("holdout", "cv")


@pytest.mark.parametrize("old, protocol, inner", [
    ("holdout", "single_split", None),
    ("cv", "nested_cv", "holdout"),
    ("cv_tuned", "nested_cv", "holdout"),
    ("nested", "nested_cv", "cv"),
])
def test_a_retired_protocol_is_refused_naming_its_replacement(old, protocol, inner):
    """One name per scientific regime; an old record must never answer for a changed meaning."""
    message = _refused(_raw(old, inner=None), loads=_raw(protocol, inner=inner))
    assert protocol in message, message
    if inner is not None:
        assert _names_inner(message, inner), message


def test_an_unknown_protocol_is_refused_naming_the_three():
    message = _refused(_raw("loo"), loads=_raw())
    assert all(name in message for name in ("single_split", "nested_cv", "apply")), message


@pytest.mark.parametrize("old", ["holdout", "cv", "cv_tuned", "nested"])
def test_the_rounds_of_a_retired_protocol_are_refused(old):
    with pytest.raises(ex.ExperimentError):
        ex.rounds_for(old, 5)


# --- inner ----------------------------------------------------------------------------


@pytest.mark.parametrize("inner", ["holdout", "cv"])
def test_nested_cv_records_its_inner(inner):
    spec = ex.load_experiment(_raw("nested_cv", inner=inner))
    assert spec.protocol == "nested_cv" and spec.raw["inner"] == inner


def test_the_two_inners_are_two_questions():
    holdout = ex.load_experiment(_raw("nested_cv", inner="holdout"))
    cv = ex.load_experiment(_raw("nested_cv", inner="cv"))
    assert holdout.raw != cv.raw


def test_inner_is_required_under_nested_cv():
    assert "inner" in _refused(_raw("nested_cv", inner=None), loads=_raw("nested_cv", inner="holdout"))


@pytest.mark.parametrize("protocol", ["single_split", "apply"])
@pytest.mark.parametrize("inner", ["holdout", "cv"])
def test_inner_is_refused_outside_nested_cv(protocol, inner):
    valid = _raw(protocol) if protocol == "single_split" else _apply_raw()
    assert "inner" in _refused({**valid, "inner": inner}, loads=valid)


def test_an_unknown_inner_is_refused_naming_the_two():
    message = _refused(_raw("nested_cv", inner="loo"), loads=_raw("nested_cv", inner="holdout"))
    assert "inner" in message and "holdout" in message and re.search(r"\bcv\b", message), message


def test_single_split_records_no_inner():
    assert "inner" not in ex.load_experiment(_raw("single_split")).raw


# --- selection --------------------------------------------------------------------------


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout"), ("nested_cv", "cv")])
@pytest.mark.parametrize("value", [_DROP, None])
def test_selection_is_required_where_something_is_chosen(protocol, inner, value):
    """They always choose, at least among learners, so the target has no default -- even with no search."""
    message = _refused(_raw(protocol, inner=inner, selection=value), loads=_raw(protocol, inner=inner))
    assert "selection" in message, message


def test_selection_is_refused_under_apply():
    assert "selection" in _refused(_apply_raw(selection=dict(SELECTION)), loads=_apply_raw())


# --- apply ------------------------------------------------------------------------------


def test_an_apply_spec_names_kept_models_and_resolves_no_refit():
    """Refit is resolved under every protocol but apply, which fits nothing."""
    spec = ex.load_experiment(_apply_raw())
    assert spec.protocol == "apply"
    assert "refit" not in spec.raw and "inner" not in spec.raw
    assert spec.raw.get("selection") is None


@pytest.mark.parametrize("extra", [{"model": "hgb"}, {"seeds": [0, 1]}, {"params": {"max_iter": 5}},
                                   {"sources": ["calendar"]}])
def test_a_rung_under_apply_is_its_kept_model_and_nothing_else(extra):
    message = _refused(_apply_raw(rungs={"classical": {"kept": KEPT, **extra}}), loads=_apply_raw())
    assert "classical" in message, message


def test_a_rung_under_apply_names_its_kept_model():
    message = _refused(_apply_raw(rungs={"classical": {"model": "hgb", "params": dict(HGB),
                                                       "sources": ["calendar"]}}), loads=_apply_raw())
    assert "kept" in message, message


@pytest.mark.parametrize("reference", [KEPT, f"{KEPT}@seed3", "/a/root/runs/task-x/learner-y/setting-z/round-w"],
                         ids=["reference", "replicate", "round-path"])
def test_a_rung_under_apply_reads_its_reference_with_the_resolvers_grammar(reference):
    """One grammar of a kept reference (``kept.parse_reference``): the spec's rung reads what ``kept.resolve`` does,
    the rung without a replicate's ``@seed<k>``, and nothing of a round directory's path."""
    from riseup.models import kept

    (rung,) = ex.load_experiment(_apply_raw(rungs={"applied": {"kept": reference}})).kept
    parsed = kept.parse_reference(reference)
    assert (rung.analysis_id, rung.rung) == ((parsed[0], parsed[1]) if parsed else (None, None)), rung


# --- choose_among ----------------------------------------------------------------------


def test_choose_among_narrows_the_overall_choice_by_rung_name():
    """Rung names as the spec writes them: a rung with seeds competes by its replicates' mean."""
    spec = ex.load_experiment(_raw(choose_among=["classical", "dummy"]))
    assert sorted(spec.raw["choose_among"]) == ["classical", "dummy"]


def test_choose_among_enters_the_record_only_when_set():
    """A new spec field enters an id only when set."""
    assert "choose_among" not in ex.load_experiment(_raw()).raw
    assert ex.load_experiment(_raw(choose_among=["classical"])).raw != ex.load_experiment(_raw()).raw


def test_a_control_is_refused_in_choose_among():
    """A control models nothing; it is shown, never chosen."""
    message = _refused(_raw(choose_among=["classical", "classical_permuted"]),
                       loads=_raw(choose_among=["classical"]))
    assert "classical_permuted" in message, message


def test_an_unknown_rung_is_refused_in_choose_among():
    message = _refused(_raw(choose_among=["classical", "nope"]), loads=_raw(choose_among=["classical"]))
    assert "nope" in message, message


def test_a_rungs_subset_keeps_the_choose_among_names_it_runs_and_is_refused_keeping_none():
    """A --rungs subset is chosen among the same rungs the spec chooses among: the names it keeps, recorded so;
    one keeping none of them would have nothing to compete, and is refused naming both. --set clears the field."""
    raw = _raw(choose_among=["classical", "dummy"])
    spec = ex.load_experiment(raw, only_rungs=["classical", "classical_permuted"])
    assert spec.choose_among == ("classical",) and spec.raw["choose_among"] == ["classical"]
    assert ex.load_experiment(raw, only_rungs=["dummy", "classical"]).raw["choose_among"] == ["classical", "dummy"]
    with pytest.raises(ex.ExperimentError) as error:
        ex.load_experiment(raw, only_rungs=["classical_permuted"])
    assert "choose_among" in str(error.value) and "classical_permuted" in str(error.value), error.value
    cleared = ex.load_experiment(raw, overrides=["choose_among=null"], only_rungs=["classical_permuted", "dummy"])
    assert cleared.choose_among is None and "choose_among" not in cleared.raw


# --- refit ------------------------------------------------------------------------------


def test_single_split_refits_by_default_and_records_it():
    spec = ex.load_experiment(_raw("single_split"))
    assert spec.raw["refit"] is True
    assert ex.load_experiment(_raw("single_split", refit=False)).raw["refit"] is False


def test_under_a_tuned_threshold_single_split_does_not_refit():
    """The cut-off is chosen on task_select with the model before the refit; refit true is refused."""
    spec = ex.load_experiment(_raw("single_split", metrics=TUNED))
    assert spec.raw["refit"] is False
    assert ex.load_experiment(_raw("single_split", metrics=TUNED, refit=False)).raw == spec.raw
    message = _refused(_raw("single_split", metrics=TUNED, refit=True), loads=_raw("single_split", metrics=TUNED))
    assert "refit" in message and "tuned" in message, message


@pytest.mark.parametrize("inner", ["holdout", "cv"])
def test_nested_cv_refits_and_records_it(inner):
    assert ex.load_experiment(_raw("nested_cv", inner=inner)).raw["refit"] is True


def test_nested_cv_with_inner_cv_always_refits():
    message = _refused(_raw("nested_cv", inner="cv", refit=False), loads=_raw("nested_cv", inner="cv"))
    assert "refit" in message, message


def test_a_tuned_threshold_is_allowed_under_inner_cv():
    """The remedy for the refusal under inner holdout: under inner cv both the rounds and the final model refit."""
    spec = ex.load_experiment(_raw("nested_cv", inner="cv", metrics=TUNED))
    assert spec.raw["refit"] is True


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout"), ("nested_cv", "cv")])
def test_a_redundant_refit_true_changes_nothing_recorded(protocol, inner):
    """Two specs differing only in a redundant refit: true record the same spec, so hash alike."""
    plain = ex.load_experiment(_raw(protocol, inner=inner))
    explicit = ex.load_experiment(_raw(protocol, inner=inner, refit=True))
    assert explicit.raw == plain.raw


def test_refit_is_a_boolean():
    assert "refit" in _refused(_raw("single_split", refit="yes"), loads=_raw("single_split"))


# --- the rounds ---------------------------------------------------------------------------


def test_a_round_is_a_frozen_spec_of_its_parts():
    names = {f.name for f in dataclasses.fields(fit.RoundSpec)}
    assert {"outer", "fit_parts", "select_part", "evaluate_part", "inner", "subsets"} <= names
    (only,) = ex.rounds_for("single_split", 5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        only.outer = 1


@pytest.mark.parametrize("n_parts", [1, 3, 5, 10])
def test_single_split_is_one_round_read_from_the_test_subsets(n_parts):
    rounds = ex.rounds_for("single_split", n_parts)
    assert len(rounds) == 1
    (only,) = rounds
    assert only.subsets == SUBSETS
    assert only.fit_parts == () and only.select_part is None and only.evaluate_part is None and only.inner is None
    assert rounds == ex.rounds_for("single_split", 5), "single_split reads no parts"


def test_the_test_subsets_names_are_the_outcome_contracts_and_spelled_nowhere_else_in_models():
    """``splits.TASK_SET_SHORT_NAMES`` is the one mapping of a role to its task set: the experiment's rounds and an
    explanation's people read it, and no module of ``riseup/models`` types the mapping again."""
    import ast
    import pathlib

    import riseup.models
    from riseup.models.explain import explanations
    from riseup.preprocessing.outcomes import splits

    assert ex.SINGLE_SPLIT_SUBSETS is splits.TASK_SET_SHORT_NAMES
    assert explanations._TASK_SET is splits.TASK_SET_SHORT_NAMES
    models = pathlib.Path(riseup.models.__file__).parent
    retyped = []
    for path in sorted(models.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Dict) and node.keys and all(isinstance(k, ast.Constant) for k in node.keys)
                    and all(isinstance(v, ast.Constant) for v in node.values)
                    and {k.value: v.value for k, v in zip(node.keys, node.values)} == splits.TASK_SET_SHORT_NAMES):
                retyped.append(f"{path.relative_to(models)}:{node.lineno}")
    assert not retyped, f"splits.TASK_SET_SHORT_NAMES typed again at {retyped}"


@pytest.mark.parametrize("k_parts", [3, 5, 10])
def test_nested_cv_inner_holdout_rotates_fit_select_and_evaluate(k_parts):
    """Round k: evaluate part k, select part (k + 1) mod K, fit the K - 2 others; then the final round on all K."""
    rounds = ex.rounds_for("nested_cv", k_parts, inner="holdout")
    assert len(rounds) == k_parts + 1
    *outer, final = rounds
    assert [r.outer for r in outer] == list(range(k_parts))
    for k, r in enumerate(outer):
        select = (k + 1) % k_parts
        assert r.evaluate_part == k and r.select_part == select
        assert r.fit_parts == tuple(p for p in range(k_parts) if p not in (k, select))
        assert r.inner is None and r.subsets is None
    # Every part evaluated once, and selected on once; a part never fits the round that scores or selects on it.
    assert sorted(r.evaluate_part for r in outer) == list(range(k_parts))
    assert sorted(r.select_part for r in outer) == list(range(k_parts))
    assert final.outer == "final"
    assert final.fit_parts == tuple(range(k_parts))
    assert final.select_part is None and final.evaluate_part is None
    assert final.inner is None and final.subsets is None


@pytest.mark.parametrize("k_parts", [3, 5, 10])
def test_nested_cv_inner_cv_chooses_on_each_other_part_in_turn(k_parts):
    """Round k: evaluate part k; inner rounds over the K - 1 others, each selecting on one and fitting on the
    rest; then the final round, whose inner scheme runs over all K parts."""
    rounds = ex.rounds_for("nested_cv", k_parts, inner="cv")
    assert len(rounds) == k_parts + 1
    *outer, final = rounds
    assert [r.outer for r in outer] == list(range(k_parts))
    for k, r in enumerate(outer):
        others = tuple(p for p in range(k_parts) if p != k)
        assert r.evaluate_part == k and r.select_part is None and r.subsets is None
        assert r.fit_parts == others
        assert r.inner == tuple((tuple(p for p in others if p != j), j) for j in others)
    assert sorted(r.evaluate_part for r in outer) == list(range(k_parts))
    assert final.outer == "final"
    assert final.fit_parts == tuple(range(k_parts))
    assert final.select_part is None and final.evaluate_part is None and final.subsets is None
    assert final.inner == tuple((tuple(p for p in range(k_parts) if p != j), j) for j in range(k_parts))


@pytest.mark.parametrize("inner", ["holdout", "cv"])
@pytest.mark.parametrize("k_parts", [0, 1, 2])
def test_nested_cv_needs_three_parts(inner, k_parts):
    with pytest.raises(ex.ExperimentError):
        ex.rounds_for("nested_cv", k_parts, inner=inner)


def test_the_rounds_of_nested_cv_need_an_inner():
    with pytest.raises(ex.ExperimentError):
        ex.rounds_for("nested_cv", 5)
    with pytest.raises(ex.ExperimentError):
        ex.rounds_for("nested_cv", 5, inner="loo")
