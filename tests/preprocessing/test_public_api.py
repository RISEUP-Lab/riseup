"""The functions ``riseup.preprocessing`` exports are the ones its users call, and the errors the ones they catch.

A user imports from the package itself, as scikit-learn's users do, and never needs to know which
module inside it defines a function. Each export is the same object as its definition, so the
long path keeps working and there is one definition to patch or document.
"""

from __future__ import annotations

import inspect
import types

import pytest

import riseup.preprocessing as preprocessing
from riseup.preprocessing import provenance, schema, sensors_extraction
from riseup.preprocessing.io import budget, canonical, features
from riseup.preprocessing.outcomes import labels, split_files
from riseup.preprocessing.sensors import accelerometer, bvp, eda
from riseup.preprocessing.sensors.accelerometer import (
    calibration,
    epoching,
    resampling,
    sleep_episodes,
    sleep_window,
)
from riseup.preprocessing.tables import covariates, daily, epochs, participants
from riseup.preprocessing.windowing.features.circadian import cosinor, nonparametric

EXPORTED = {
    "extract_canonical_tables": sensors_extraction.extract_canonical_tables,
    "extract_classical_features": sensors_extraction.extract_classical_features,
    "extract_epochs": sensors_extraction.extract_epochs,
    "read_canonical_tables": canonical.read_canonical_tables,
    "write_canonical_tables": canonical.write_canonical_tables,
    "assert_canonical_epochs": schema.assert_canonical_epochs,
    "assert_canonical_intervals": schema.assert_canonical_intervals,
    "assert_canonical_daily": schema.assert_canonical_daily,
    "assert_canonical_sessions": schema.assert_canonical_sessions,
    "wear_from_coverage": epochs.wear_from_coverage,
    "aggregate_epochs": epochs.aggregate_epochs,
    "build_daily_table": daily.build_daily_table,
    "read_participants": participants.read_participants,
    "validate_participants_file": participants.validate_participants_file,
    "list_labellings": labels.list_labellings,
    "read_labelling": labels.read_labelling,
    "write_label_file": labels.write_label_file,
    "read_covariates": covariates.read_covariates,
    "check_covariates": covariates.check_covariates,
    "list_splits": split_files.list_splits,
    "read_frozen_split": split_files.read_frozen_split,
    "freeze_split": split_files.freeze_split,
    "list_feature_sets": features.list_feature_sets,
    "read_feature_tables": features.read_feature_tables,
    "compute_is": nonparametric.compute_is,
    "compute_iv": nonparametric.compute_iv,
    "compute_ra": nonparametric.compute_ra,
    "compute_l5_m10": nonparametric.compute_l5_m10,
    "fit_cosinor_profile": cosinor.fit_cosinor_profile,
    "fit_cosinor_series": cosinor.fit_cosinor_series,
    "SchemaError": schema.SchemaError,
    "ParticipantRefused": provenance.ParticipantRefused,
    "OverBudget": budget.OverBudget,
}

#: A sensor's steps, each exported from its sensor's package (two sensors' whole-chain functions share the name
#: ``epoch_session``, so the steps keep the sensor in their path).
SENSOR_STEPS = {
    accelerometer: {
        "resample_to_uniform": resampling.resample_to_uniform,
        "calibrate": calibration.calibrate,
        "epoch_raw_signal": epoching.epoch_raw_signal,
        "detect_sleep": sleep_window.detect_sleep,
        "aggregate_sleep_episodes": sleep_episodes.aggregate_sleep_episodes,
    },
    eda: {
        "despike": eda.quality.despike,
        "kleckner_validity": eda.quality.kleckner_validity,
        "scr_events": eda.decompose.scr_events,
        "epoch_session": eda.epoch_session,
    },
    bvp: {
        "detect_beats": bvp.beats.detect_beats,
        "summarise_episode": bvp.prv.summarise_episode,
        "epoch_session": bvp.epoch_session,
    },
}


def test_all_lists_exactly_the_exported_names():
    assert sorted(preprocessing.__all__) == sorted(EXPORTED)


def test_each_export_is_its_definition():
    for name, definition in EXPORTED.items():
        assert getattr(preprocessing, name) is definition, name


def test_read_canonical_tables_imports_from_the_package():
    from riseup.preprocessing import read_canonical_tables

    assert read_canonical_tables is canonical.read_canonical_tables


@pytest.mark.parametrize("package", list(SENSOR_STEPS), ids=lambda p: p.__name__.rsplit(".", 1)[-1])
def test_each_sensor_step_is_exported_from_its_sensors_package_as_its_definition(package):
    for name, definition in SENSOR_STEPS[package].items():
        assert name in package.__all__, name
        assert getattr(package, name) is definition, name


@pytest.mark.parametrize("package", [eda, bvp], ids=["eda", "bvp"])
def test_a_sensors_package_offers_functions_and_no_module(package):
    """Its submodules stay importable by name (``eda.quality``); ``__all__`` is what a user is offered."""
    offered = [getattr(package, name) for name in package.__all__]
    assert all(callable(o) for o in offered) and not any(isinstance(o, types.ModuleType) for o in offered)


@pytest.mark.parametrize("function", [participants.read_participants, participants.validate_participants_file])
def test_the_dataset_folder_is_named_root_as_in_the_other_readers(function):
    assert next(iter(inspect.signature(function).parameters)) == "root"
