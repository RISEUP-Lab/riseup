"""A kept model's domain and its warnings; the array channel refusal.

Two kinds of difference between where a model was developed and where it is applied:
a **definition** difference (another variable under one name) is refused, as before; a
**domain** difference (another device model, deployment regime or cohort) is said, never
refused. What is pinned here:

- ``provenance.device_model`` is ``compose_source`` read back, for every case;
- ``domain.compare_domains`` gives each warning and notice;
- a kept model records its domain (``kept.json``'s ``provenance.domain``), and applied to a
  root of another device model and regime it records two warnings and the cohort notice in
  the application's manifest; applied to its own cohort, ``SAME_COHORT`` as before and no
  cohort notice; a record without a domain, the "no domain" notice;
- an array kept model is refused on a root whose epochs lack one of its channels, and an
  array rung naming an absent channel is refused at experiment planning.

The roots are invented (``tests/models/_kept_root.py``).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from riseup.models import apply as apply_mod
from riseup.models import experiment as ex
from riseup.models import kept as kept_mod
from riseup.models.data import domain
from riseup.preprocessing import provenance
from riseup.preprocessing.io import canonical
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")


@pytest.mark.parametrize("acronym, model, absent", [
    ("icl", "AX6", False), ("icl", "Axivity AX6", False), ("cohort_e4", "E4", False), ("aou", None, True),
    ("icl", None, False),
])
def test_device_model_reads_compose_source_back(acronym, model, absent):
    source = provenance.compose_source(acronym, model, model_absent=absent)
    expected = (provenance.MODEL_UNKNOWN if absent else provenance.MODEL_CONTESTED if model is None
                else "-".join(model.split()))
    assert provenance.device_model(source, acronym) == expected


def test_device_model_needs_both_halves_and_never_guesses():
    assert provenance.device_model(None, "icl") is None and provenance.device_model("icl_AX6", None) is None
    # A source another root's acronym composed is not split by this root's.
    assert provenance.device_model("other_AX6", "icl") == "other_AX6"
    # An acronym holding "_" splits at its own end, never at its first "_".
    assert provenance.device_model("cohort_e4_E4", "cohort") == "e4_E4"
    assert provenance.device_model("cohort_e4_E4", "cohort_e4") == "E4"


KEPT = {"cohort": "a", "deployment_regime": "episodic", "reads_wearables": True, "devices": ["AX6"],
        "contested_rows": 0, "unknown_rows": 0}


@pytest.mark.parametrize("target, warnings, notices", [
    ({**KEPT}, [], []),
    ({**KEPT, "devices": ["AX6", "GT3X"]}, [domain.DEVICES_WARNING.format(new=["GT3X"], seen=["AX6"])], []),
    ({**KEPT, "devices": []}, [], []),
    ({**KEPT, "devices": None}, [], [domain.DEVICES_NOT_COMPARED.format(roots="the dataset folder it is applied to")]),
    ({**KEPT, "deployment_regime": "continuous"},
     [domain.REGIME_WARNING.format(kept="episodic", target="continuous")], []),
    ({**KEPT, "deployment_regime": None}, [], []),
    ({**KEPT, "cohort": "b"}, [], [domain.OTHER_COHORT.format(kept="a", target="b")]),
])
def test_compare_domains_says_each_difference(target, warnings, notices):
    assert domain.compare_domains(KEPT, target) == {"warnings": warnings, "notices": notices}


def test_a_record_without_a_domain_compares_nothing():
    assert domain.compare_domains(None, KEPT) == {"warnings": [], "notices": [domain.NO_DOMAIN]}


def test_devices_not_compared_are_said_never_read_as_no_difference():
    """No devices for want of a daily table is a notice; a model reading no wearable input gets none."""
    unread = domain.compare_domains({**KEPT, "devices": None}, {**KEPT, "devices": ["GT3X"]})
    assert unread == {"warnings": [], "notices": [domain.DEVICES_NOT_COMPARED.format(
        roots="the dataset folder the model was developed on")]}
    both = domain.compare_domains({**KEPT, "devices": None}, {**KEPT, "devices": None})
    assert both["notices"] == [domain.DEVICES_NOT_COMPARED.format(
        roots="the dataset folder the model was developed on and the dataset folder it is applied to")]
    plain = {**KEPT, "reads_wearables": False, "devices": None}
    assert domain.compare_domains(plain, plain) == {"warnings": [], "notices": []}


def test_a_model_reading_no_wearable_input_records_no_devices(tmp_path):
    root = kr.write_root(tmp_path / "root", seed=0, device="band-1")
    assert domain.reads_wearables({"kind": "table", "sources": ["demographics[age=age,sex=sex]", "calendar"]}) is False
    assert domain.reads_wearables({"kind": "table", "sources": ["calendar", "nights:sleep"]}) is True
    assert domain.reads_wearables({"kind": "array", "channels": ["steps"]}) is True
    plain = domain.read_domain(root, kr.people(), reads_wearables=False)
    assert plain == {"cohort": kr.ACRONYM, "deployment_regime": "episodic", "reads_wearables": False, "devices": None,
                     "contested_rows": 0, "unknown_rows": 0}
    read = domain.read_domain(root, kr.people()[:3], reads_wearables=True)
    assert read["devices"] == ["band-1"] and domain.daily_source_bytes(root) > 0
    # No daily table: nothing to read, no devices, nothing priced.
    bare = kr.write_root(tmp_path / "bare", seed=0)
    assert domain.read_domain(bare, kr.people(), reads_wearables=True)["devices"] is None
    assert domain.daily_source_bytes(bare) is None


# --- kept and applied ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kept(tmp_path_factory):
    """A kept hgb on the steps store of a root whose daily rows name device ``band-1``, and its reference."""
    from riseup import experiments

    directory = tmp_path_factory.mktemp("domain")
    source = kr.write_root(directory / "source", seed=0, device="band-1")
    kr.build_features(source)
    run = experiments.run(source, kr.spec(directory / "specs", rungs={"hgb": {
        "model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]}}), progress=False)
    return source, f"{run.scored['analysis_id']}/hgb", directory


def _target(directory: pathlib.Path, name: str, **kwargs) -> pathlib.Path:
    root = kr.write_root(directory / name, seed=1, **kwargs)
    kr.build_features(root)
    return root


def test_a_kept_model_records_its_domain(kept):
    source, reference, _ = kept
    record = kept_mod.resolve(reference, kept_root=source, target_root=source).record
    assert record["provenance"]["domain"] == {"cohort": kr.ACRONYM, "deployment_regime": "episodic",
                                              "reads_wearables": True, "devices": ["band-1"], "contested_rows": 0,
                                              "unknown_rows": 0}


def test_applied_to_another_device_regime_and_cohort_it_warns_twice_and_notes_the_cohort(kept):
    source, reference, directory = kept
    target = _target(directory, "elsewhere", acronym="other_cohort", device="band-2",
                     description={"DeploymentRegime": "continuous"})
    application = apply_mod.apply(target, reference, kept_root=source, representative="all")
    manifest = json.loads((pathlib.Path(application.directory) / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest["domain"]
    assert recorded["warnings"] == [domain.DEVICES_WARNING.format(new=["band-2"], seen=["band-1"]),
                                    domain.REGIME_WARNING.format(kept="episodic", target="continuous")]
    assert recorded["notices"] == [domain.OTHER_COHORT.format(kept=kr.ACRONYM, target="other_cohort")]
    assert recorded["target"]["devices"] == ["band-2"] and manifest["same_cohort"] is None
    # Outside every id: nothing of the domain enters the application's spec.
    assert "domain" not in json.dumps(application.plan.spec.data)


def test_applied_to_its_own_cohort_it_says_same_cohort_as_before(kept):
    source, reference, directory = kept
    target = _target(directory, "same", device="band-1")
    planned = apply_mod.plan(target, reference, kept_root=source)
    assert planned.same_cohort == apply_mod.SAME_COHORT
    assert planned.domain["warnings"] == [] and planned.domain["notices"] == []


def test_an_older_record_without_a_domain_gets_the_no_domain_notice(kept):
    source, reference, directory = kept
    found = kept_mod.resolve(reference, kept_root=source, target_root=source)
    older = dataclasses.replace(found, record={**found.record, "provenance": {
        k: v for k, v in found.record["provenance"].items() if k != "domain"}})
    planned = apply_mod.plan(_target(directory, "older", device="band-1"), older)
    assert planned.domain["notices"] == [domain.NO_DOMAIN] and planned.domain["kept"] is None


# --- the array channel refusal ---------------------------------------------------------------------


def test_an_array_kept_model_is_refused_where_the_epochs_lack_a_channel(tmp_path):
    from riseup.models.tasks import spec as task_spec

    root = kr.write_root(tmp_path / "root", seed=0)
    assert "steps" in canonical.epoch_table_columns(root, 3600)
    assert canonical.epoch_table_columns(root, 60) is None
    at_minutes = {"inputs": {"kind": "array", "channels": ["steps"], "epoch_length_s": 60}}
    minute_task = task_spec.load({**kr.TASK, "unit": {**kr.TASK["unit"], "epoch_length_s": 60}})
    with pytest.raises(kept_mod.KeptRefused, match="holds no epoch table at that resolution"):
        apply_mod.check_inputs(root, at_minutes, minute_task, filesystem=None)
    task = task_spec.load(kr.TASK)
    record = {"inputs": {"kind": "array", "channels": ["steps", "spo2"], "epoch_length_s": 3600}}
    with pytest.raises(kept_mod.KeptRefused, match=r"reads channel\(s\) \['spo2'\], which the dataset folder's epoch"):
        apply_mod.check_inputs(root, record, task, filesystem=None)
    fine = {"inputs": {"kind": "array", "channels": ["steps", "hr_avg"], "epoch_length_s": 3600}}
    assert apply_mod.check_inputs(root, fine, task, filesystem=None)["channels"] == ["steps", "hr_avg"]


def test_an_array_rung_naming_an_absent_channel_is_refused_at_planning(tmp_path):
    pytest.importorskip("torch")
    root = kr.write_root(tmp_path / "root", seed=0)
    spec = ex.load_experiment(kr.spec(tmp_path / "specs", rungs={"mlp": {
        "model": "mlp", "params": kr.MLP, "channels": ["steps", "spo2"]}}))
    with pytest.raises(ex.ExperimentError, match=r"reads channel\(s\) \['spo2'\], which the root's epoch table"):
        ex.plan_experiment(root, spec)


def test_an_array_kept_model_is_refused_where_a_channel_holds_no_value_in_any_row(tmp_path):
    """A channel that is a column of every conformant epoch table (``enmo``) but null in every row is refused."""
    from riseup.models.tasks import spec as task_spec

    root = kr.write_root(tmp_path / "root", seed=0)
    assert canonical.epoch_columns_without_values(root, 3600, ["steps", "enmo", "hr_avg", "mad"]) == ["enmo", "mad"]
    assert canonical.epoch_columns_without_values(root, 3600, ["steps", "hr_avg"]) == []
    assert canonical.epoch_columns_without_values(root, 60, ["enmo"]) == []
    record = {"inputs": {"kind": "array", "channels": ["steps", "enmo"], "epoch_length_s": 3600}}
    with pytest.raises(kept_mod.KeptRefused, match=r"reads channel\(s\) \['enmo'\], which the dataset folder's epoch "
                                                    r"table at 3600 s holds no value of in any row"):
        apply_mod.check_inputs(root, record, task_spec.load(kr.TASK), filesystem=None)


def test_a_column_null_in_one_shard_only_is_not_without_values(tmp_path):
    from unittest import mock

    import pyarrow as pa
    import pyarrow.parquet as pq

    first, second = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(pa.table({"x": pa.array([None, None], pa.float64()), "y": [1.0, None]}), first)
    pq.write_table(pa.table({"x": [None, 2.0], "y": pa.array([None, None], pa.float64())}), second)
    with mock.patch.object(canonical, "table_files", return_value=[first, second]), \
            mock.patch.object(canonical, "resolve_format", return_value="parquet"):
        assert canonical.epoch_columns_without_values(tmp_path, 3600, ["x", "y"]) == []
        assert canonical.epoch_columns_without_values(tmp_path, 3600, ["x"]) == []
    with mock.patch.object(canonical, "table_files", return_value=[first]), \
            mock.patch.object(canonical, "resolve_format", return_value="parquet"):
        assert canonical.epoch_columns_without_values(tmp_path, 3600, ["x", "y"]) == ["x"]


def test_an_array_rung_naming_a_channel_without_values_is_refused_at_planning(tmp_path):
    pytest.importorskip("torch")
    root = kr.write_root(tmp_path / "root", seed=0)
    spec = ex.load_experiment(kr.spec(tmp_path / "specs", rungs={"mlp": {
        "model": "mlp", "params": kr.MLP, "channels": ["steps", "enmo"]}}))
    with pytest.raises(ex.ExperimentError, match=r"reads channel\(s\) \['enmo'\], which the root's epoch table at "
                                                 r"3600 s holds no value of in any row"):
        ex.plan_experiment(root, spec)
