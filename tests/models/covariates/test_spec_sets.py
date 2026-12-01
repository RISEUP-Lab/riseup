"""``covariate_sets`` in the experiment spec: checked on its own, before any data.

The checks against a root's dictionary (the kinds' limits, the leakage rule) are
planning's, not tested here.
"""

from __future__ import annotations

import copy
import json

import pytest

from riseup.models import experiment as ex
from riseup.models.data import tabular
from riseup.models.tasks import spec as task_spec
from tests.models.tasks._frames import PRIMARY

HGB = {"max_iter": 20}
DECLARED = {
    **PRIMARY,
    "defined_by": ["family_b", "family_c"],
    "report_groups": {"group_b": {"states": ["control_b"], "defined_by": ["family_a", "family_c"]}},
}
SETS = {
    "clinical": {"inputs": {"weight": 500, "event_a": None}},
    "contacts": {"inputs": {"contact_day": 100}, "exempt": ["contact_day"], "reason": "contacts alone"},
}


def _raw(task=DECLARED, sets=SETS, **rungs):
    rungs = rungs or {
        "dummy": {"model": "dummy_random", "sources": []},
        "demographics": {"model": "hgb", "params": HGB, "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]"]},
        "clinical": {"model": "hgb", "params": HGB, "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]", "covariates:clinical"]},
        "contacts_only": {"model": "hgb", "params": HGB, "sources": ["covariates:contacts"]},
    }
    raw = {
        "task": copy.deepcopy(task),
        "protocol": "nested_cv",
        "inner": "holdout",
        "selection": {"metric": "auroc", "level": "person"},
        "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": rungs,
        "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0},
        "seed": 0,
    }
    if sets is not None:
        raw["covariate_sets"] = copy.deepcopy(sets)
    return raw


def test_a_covariates_source_parses_to_its_set():
    source = tabular.parse_source("covariates:clinical")
    assert (source.kind, source.name, source.families) == ("covariates", "clinical", ())
    assert "covariates" in tabular.SOURCE_KINDS
    with pytest.raises(ValueError, match="only a features source"):
        tabular.parse_source("covariates:clinical[cosinor]")


def test_the_sets_are_read_in_order_and_recorded_with_the_declarations():
    spec = ex.load_experiment(_raw())
    clinical = spec.covariate_sets["clinical"]
    assert clinical.names == ("weight", "event_a") and clinical.exempt == () and clinical.reason is None
    assert spec.covariate_sets["contacts"].exempt == ("contact_day",)
    # Recorded as ordered pairs, so the column order is part of the experiment's identity.
    assert spec.raw["covariate_sets"] == {
        "clinical": {"inputs": [["weight", 500], ["event_a", None]]},
        "contacts": {"inputs": [["contact_day", 100]], "exempt": ["contact_day"], "reason": "contacts alone"}}
    assert spec.raw["task_declarations"] == {"defined_by": ["family_b", "family_c"],
                                             "report_groups": {"group_b": ["family_a", "family_c"]}}
    assert clinical.record() == {"inputs": [["weight", 500], ["event_a", None]], "exempt": [], "reason": None}


def test_a_spec_without_sets_records_nothing_new():
    raw = _raw(sets=None, dummy={"model": "dummy_random", "sources": []},
               demographics={"model": "hgb", "params": HGB, "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]"]})
    spec = ex.load_experiment(raw)
    assert spec.covariate_sets == {}
    assert "covariate_sets" not in spec.raw and "task_declarations" not in spec.raw


def test_a_subset_drops_the_sets_its_rungs_do_not_read_and_matches_a_spec_without_them():
    subset = ex.load_experiment(_raw(), only_rungs=["dummy", "demographics"])
    assert subset.covariate_sets == {}
    plain = ex.load_experiment(_raw(sets=None, dummy={"model": "dummy_random", "sources": []},
                                    demographics={"model": "hgb", "params": HGB, "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]"]}))
    assert subset.raw == plain.raw
    one = ex.load_experiment(_raw(), only_rungs=["clinical"])
    assert list(one.covariate_sets) == ["clinical"] and list(one.raw["covariate_sets"]) == ["clinical"]


def test_an_unread_set_is_refused_on_the_whole_spec_before_the_subset():
    sets = {**SETS, "spare": {"inputs": {"weight": 30}}}
    with pytest.raises(ex.ExperimentError, match=r"\['spare'\] are read by no rung"):
        ex.load_experiment(_raw(sets=sets))
    with pytest.raises(ex.ExperimentError, match="read by no rung"):
        ex.load_experiment(_raw(sets=sets), only_rungs=["dummy"])


@pytest.mark.parametrize(("sets", "message"), [
    ({"clinical": {"inputs": {}}, "contacts": SETS["contacts"]}, "no default"),
    ({"clinical": {"inputs": {"weight": 500}, "drop": ["x"]}, "contacts": SETS["contacts"]}, "unknown field"),
    ({"clinical": SETS["clinical"], "contacts": {"inputs": {"contact_day": 100}, "exempt": ["contact_day"]}},
     "states no reason"),
    ({"clinical": {"inputs": {"weight": 500}, "reason": "why"}, "contacts": SETS["contacts"]}, "exempts nothing"),
    ({"clinical": SETS["clinical"], "contacts": {"inputs": {"contact_day": 100}, "exempt": "contact_day",
                                             "reason": "r"}}, "list of covariate names"),
    ({"clinical": SETS["clinical"], "contacts x": SETS["contacts"]}, "set's name"),
])
def test_a_malformed_set_is_refused_naming_it(sets, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(_raw(sets=sets))


def test_a_source_naming_no_declared_set_is_refused():
    with pytest.raises(ex.ExperimentError, match="does not declare"):
        ex.load_experiment(_raw(sets={"clinical": SETS["clinical"]}))


def test_a_covariates_rung_needs_the_tasks_and_every_groups_declaration():
    bare = {k: v for k, v in DECLARED.items() if k != "defined_by"}
    with pytest.raises(ex.ExperimentError, match='declares no "defined_by": add to the task spec'):
        ex.load_experiment(_raw(task=bare))
    plain_group = {**DECLARED, "report_groups": {"group_b": ["control_b"]}}
    with pytest.raises(ex.ExperimentError, match=r"report group\(s\) \['group_b'\] declare no"):
        ex.load_experiment(_raw(task=plain_group))
    # Without a covariates rung, nothing is required: every other rung runs as before.
    spec = ex.load_experiment(_raw(task=bare), only_rungs=["dummy", "demographics"])
    assert [r.name for r in spec.rungs] == ["dummy", "demographics"]


def test_declarations_do_not_move_an_experiment_without_covariates(tmp_path):
    plain = {k: v for k, v in DECLARED.items() if k != "defined_by"}
    plain["report_groups"] = {"group_b": ["control_b"]}
    one = ex.load_experiment(_raw(task=plain, sets=None, dummy={"model": "dummy_random", "sources": []}))
    path = tmp_path / "task.json"
    path.write_text(json.dumps(DECLARED), encoding="utf-8", newline="\n")
    two = ex.load_experiment(_raw(task=str(path), sets=None, dummy={"model": "dummy_random", "sources": []}))
    assert one.raw["task_spec"] == two.raw["task_spec"]
    assert task_spec.load(plain).spec_hash() == task_spec.load(DECLARED).spec_hash()


def test_a_rung_reading_two_sets_is_refused_so_an_exemption_cannot_ride_beside_another():
    raw = _raw()
    raw["rungs"]["clinical"]["sources"] = ["demographics[birth_year=year_of_birth,sex=sex_at_birth]", "covariates:clinical", "covariates:contacts"]
    with pytest.raises(ex.ExperimentError, match="reads 2 covariate sets.*merge them into one set"):
        ex.load_experiment(raw)
    # Checked on the whole spec, before a --rungs subset.
    with pytest.raises(ex.ExperimentError, match="reads 2 covariate sets"):
        ex.load_experiment(raw, only_rungs=["dummy"])
    # The --set route.
    with pytest.raises(ex.ExperimentError, match="reads 2 covariate sets"):
        ex.load_experiment(_raw(), overrides=[
            'rungs.clinical.sources=["demographics[birth_year=year_of_birth,sex=sex_at_birth]", "covariates:clinical", "covariates:contacts"]'])


def test_the_order_of_a_sets_inputs_moves_the_recorded_spec():
    one = ex.load_experiment(_raw())
    swapped = {**SETS, "clinical": {"inputs": {"event_a": None, "weight": 500}}}
    two = ex.load_experiment(_raw(sets=swapped))
    text = lambda spec: json.dumps(spec.raw["covariate_sets"], sort_keys=True)  # noqa: E731
    assert text(one) != text(two)


def test_a_permuted_set_is_a_null_reference_recorded_only_when_declared():
    sets = {**SETS, "clinical_null": {**SETS["clinical"], "permute": "persons"}}
    raw = _raw(sets=sets)
    raw["rungs"]["clinical_null"] = {"model": "hgb", "params": HGB, "seeds": [0, 1],
                                     "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]", "covariates:clinical_null"]}
    spec = ex.load_experiment(raw)
    assert spec.covariate_sets["clinical_null"].permute == "persons"
    assert spec.covariate_sets["clinical"].permute is None
    assert spec.raw["covariate_sets"]["clinical_null"]["permute"] == "persons"
    assert "permute" not in spec.raw["covariate_sets"]["clinical"]
    assert spec.covariate_sets["clinical_null"].record()["permute"] == "persons"
    assert "permute" not in spec.covariate_sets["clinical"].record()
    assert [r.name for r in spec.rungs if r.base == "clinical_null"] == ["clinical_null@seed0", "clinical_null@seed1"]


def test_an_unknown_permutation_is_refused_naming_the_set():
    sets = {**SETS, "clinical": {**SETS["clinical"], "permute": "units"}}
    with pytest.raises(ex.ExperimentError, match=r"covariate_sets\['clinical'\].permute must be one of"):
        ex.load_experiment(_raw(sets=sets))
