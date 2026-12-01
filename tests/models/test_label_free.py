"""The label-free mechanics.

- **The perturbation test**: a test-only model that reads no labels gives the same predictions
  when every label changes, and its fit receives no target column (``tests/models/_perturbation.py``,
  the reusable pattern), whether the units it is fitted on carry their targets (a labelled task: the
  labels choose on ``task_select``) or the observation columns only (a task whose fit reads no
  labels).
- **No label version in a label-free fit's identity** (``fit.task_content``).
- **The presets** declare the built protocols, the declared one (``state``) stays refused,
  ``trait_supervised`` lists ``apply``, ``trait_unsupervised`` its descriptive mode, and a protocol
  outside a preset's list is refused at loading.
"""

from __future__ import annotations

import dataclasses

import pytest

from riseup.models import experiment as ex
from riseup.models import fit
from riseup.models.tasks import presets
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import units as task_units
from riseup.preprocessing.outcomes import splits
from tests.models import _perturbation, _units
from tests.models.test_fit import PARTS, RECORD, _round

pytest.importorskip("sklearn")


def _label_free_spec():
    return fit.plan_fit(
        model=_perturbation.LABEL_FREE_KEY, params={}, task_record=RECORD, weighting="none", level="unit",
        inputs=[{"source": "fake"}], selection=None, seed=0, split_id="s" * 16, cohort="aou", labelling_id="L",
        canonical_build_id=None)


@pytest.mark.parametrize("handed", ["with targets", "observation columns only"])
def test_a_label_free_model_passes_the_perturbation_test(tmp_path, handed):
    units = _units.units_table()
    inputs = _units.inputs_for(units)

    def fit_once(these):
        u_fit, u_tune, u_pred = _round(these)
        if handed != "with targets":
            u_fit, u_tune = (frame[[c for c in frame.columns if c not in task_units.target_columns_in(frame)]]
                             for frame in (u_fit, u_tune))
        outcome = fit.fit(tmp_path, spec=_label_free_spec(), outer=0, parts=PARTS, inputs=inputs, units_fit=u_fit,
                          units_tune=u_tune, units_predict=u_pred, class_names=("case", "control"),
                          positive_class="case", refit=True, overwrite=True)
        from riseup.models.io import runs

        return runs.read_predictions(tmp_path, outcome.run_id)

    with _perturbation.register_test_model():
        _perturbation.assert_label_free(fit_once, units)


def test_a_model_that_reads_labels_is_refused_units_without_targets(tmp_path):
    units = _units.units_table()
    u_fit, u_tune, u_pred = _round(units)
    bare = [c for c in u_fit.columns if c not in task_units.target_columns_in(u_fit)]
    spec = fit.plan_fit(model="hgb", params={}, task_record=RECORD, weighting="per_person", level="unit",
                        inputs=[{"source": "fake"}], selection=None, seed=0, split_id="s" * 16, cohort="aou",
                        labelling_id="L", canonical_build_id=None)
    with pytest.raises(ValueError, match="reads labels"):
        fit.fit(tmp_path, spec=spec, outer=0, parts=PARTS, inputs=_units.inputs_for(units), units_fit=u_fit[bare],
                units_tune=u_tune[bare], units_predict=u_pred, class_names=("case", "control"),
                positive_class="case", refit=True)


def test_a_label_free_fit_carries_no_label_version_in_its_identity():
    labelled = fit.task_content(RECORD)
    assert labelled["label_source_version"] == RECORD["label_source_version"]
    free = fit.task_content({**RECORD, "observation_hash": "f" * 16}, reads_labels=False)
    assert "label_source_version" not in free and "units_hash" not in free and free["observation_hash"] == "f" * 16
    spec = fit.plan_fit(model="hgb", params={}, task_record={**RECORD, "observation_hash": "f" * 16},
                        weighting="none", level="unit", inputs=[], selection=None, seed=0, split_id="s" * 16,
                        cohort="aou", labelling_id="L", canonical_build_id=None, reads_labels=False)
    assert spec.labelling_id is None and "label_source_version" not in spec.task
    # The observation hash moves with the units' observations, never with their labels.
    units = _units.units_table()
    assert task_units.observation_hash(units) == task_units.observation_hash(_perturbation.relabelled(units))
    assert task_units.units_hash(units, target_kind="classes") != task_units.units_hash(
        _perturbation.relabelled(units), target_kind="classes")


# --- the presets (check 6) ---------------------------------------------------------------------


def test_the_presets_declare_the_built_protocols_and_the_declared_ones_stay_refused():
    for name, preset in presets.PRESETS.items():
        assert set(preset.protocols) <= set(ex.PROTOCOLS), name
        # No task reads the pre-training sets: no requirement names them.
        assert not any(s in r for s in (splits.PRETRAIN_FIT, splits.PRETRAIN_SELECT) for r in preset.requirements), name
    assert "apply" in presets.get("trait_supervised").protocols
    # trait_unsupervised is built by the clustering build, with its descriptive mode.
    assert presets.get("trait_unsupervised").built
    assert "descriptive" in presets.get("trait_unsupervised").protocols
    assert "descriptive" not in presets.get("trait_supervised").protocols
    # The state task is built by novelty detection, single_split and apply only.
    assert presets.get("state").built and presets.get("state").protocols == ("single_split", "apply")
    with pytest.raises(task_spec.TaskSpecError, match="missing required"):
        task_spec.load({"task": "state", "labelling": "x", "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
                        "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0},
                        "split": "s"})
    assert not presets.get("trait_unsupervised").fit_reads_labels and not presets.get("state").fit_reads_labels
    assert presets.get("state").keep_untargeted and not presets.get("trait_supervised").keep_untargeted


def test_a_protocol_its_preset_does_not_declare_is_refused_at_loading(monkeypatch):
    spec = {"task": {"task": "trait_supervised", "labelling": "mood", "classes": {"case": ["c"], "control": ["k"]},
                     "positive_class": "case",
                     "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
                     "split": "mood_v1"},
            "protocol": "single_split", "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
            "rungs": {"dummy": {"model": "dummy_prior", "sources": []}},
            "selection": {"metric": "auroc", "level": "person"},
            "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 0, "seed": 0}, "seed": 0}
    assert ex.load_experiment(spec).protocol == "single_split"
    narrowed = dataclasses.replace(presets.get("trait_supervised"), protocols=("nested_cv",))
    monkeypatch.setitem(presets.PRESETS, "trait_supervised", narrowed)
    with pytest.raises(ex.ExperimentError, match="not one the task's preset 'trait_supervised' declares"):
        ex.load_experiment(spec)
