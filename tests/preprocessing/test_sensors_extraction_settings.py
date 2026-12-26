"""``extract_epochs`` checks every step's settings before it reads a file.

A setting a step would refuse whatever the recording used to be found only once
the participant's files were read, or after part of the pipeline had run, so a
build over a cohort paid for reading every participant before failing each one.
``sensors_extraction.check_epoch_settings`` calls each step's own
``check_settings`` with the settings ``extract_epochs`` will pass it, first; here
every refusal is pinned with reading made to fail the test.
"""

import inspect

import pytest

from riseup.preprocessing import rawsignal, sensors_extraction
from riseup.preprocessing.sensors import bvp, eda

ACC = rawsignal.MODALITY_ACCELEROMETER
WITH_EDA = (ACC, rawsignal.MODALITY_EDA)
WITH_BVP = (ACC, rawsignal.MODALITY_BVP)


def _never(*args, **kwargs):
    raise AssertionError("a recording was read")


def _extract(**settings):
    return sensors_extraction.extract_epochs(
        "nowhere", "sub-001", participant_id="sub-001", dataset="axivity", **settings
    )


#: (settings, error, words): each refused before a file is opened.
REFUSED = [
    ({"resample_hz": 0}, ValueError, "resample_hz must be above 0"),
    ({"resample_hz": -32.0}, ValueError, "resample_hz must be above 0"),
    ({"resample_hz": float("nan")}, ValueError, "resample_hz must be a finite number"),
    ({"resample_hz": "off"}, ValueError, "resample_hz must be 'nominal', None or a rate"),
    ({"resample_hz": True}, TypeError, "resample_hz must be a number"),
    ({"fs": 0}, ValueError, "fs must be above 0"),
    ({"calibration_kwargs": {"min_hours": -1}}, ValueError, "min_hours must be 0 or more"),
    ({"calibration_kwargs": {"fs": 32.0}}, TypeError, "calibration_kwargs must not hold"),
    ({"calibration_kwargs": {"min_hour": 24}}, TypeError, "does not take"),
    ({"wear_method": "van_hees"}, ValueError, "method must be one of"),
    ({"wear_kwargs": {"no_such_setting": 1}}, TypeError, "does not take"),
    ({"fill_values": {"steps": 0.0}}, ValueError, "fill_values holds"),
    ({"epoch_length_s": 7}, ValueError, "epoch_length_s must be one of"),
    ({"metrics": ("counts",)}, ValueError, "metrics must be"),
    ({"temperature_range_c": (40.0, 25.0)}, ValueError, "the lower below the upper"),
    ({"min_temperature_coverage": 1.5}, ValueError, "min_temperature_coverage must be a share from 0 to 1"),
    ({"day_window": (12, 12)}, ValueError, "24 hours"),
    ({"sleep_kwargs": {"day_window": (0, 24)}}, TypeError, "must not hold"),
    ({"accel_magnitude_max_g": 0.0}, ValueError, "accel_magnitude_max_g must be above 0"),
    ({"skin_temperature_range_c": (40.0, 30.0)}, ValueError, "skin_temperature_range_c must be two finite"),
    ({"sensors": ("eda",)}, ValueError, "omits 'accelerometer'"),
    ({"sensors": (ACC, ACC)}, ValueError, "repeats a modality"),
    ({"sensors": (ACC, "ecg")}, NotImplementedError, "implements"),
    ({"sensor": ACC, "sensors": (ACC,)}, ValueError, "not both"),
    ({"sensors": WITH_EDA, "eda_kwargs": {"min_eda_coverage": 1.5}}, ValueError, "must be a share from 0 to 1"),
    ({"sensors": WITH_EDA, "eda_kwargs": {"max_gap_s": 0.0}}, ValueError, "max_gap_s must be positive"),
    ({"sensors": WITH_EDA, "eda_kwargs": {"eda_range_us": (60.0, 0.05)}}, ValueError, "eda_range_us must be two"),
    ({"sensors": WITH_EDA, "eda_kwargs": {"label": "x"}}, TypeError, "eda_kwargs must not hold"),
    ({"sensors": WITH_EDA, "eda_kwargs": {"no_such_setting": 1}}, TypeError, "does not take"),
    ({"sensors": WITH_EDA, "eda_kwargs": [("max_gap_s", 1.0)]}, TypeError, "eda_kwargs must be a dict"),
    ({"sensors": WITH_BVP, "bvp_kwargs": {"hr_range_bpm": (0.0, 200.0)}}, ValueError, "the lower above 0"),
    ({"sensors": WITH_BVP, "bvp_kwargs": {"prv_kwargs": {"min_window_quality": -0.1}}}, ValueError,
     "min_window_quality"),
    ({"sensors": WITH_BVP, "bvp_kwargs": {"compute_prv": "yes"}}, TypeError, "compute_prv must be True or False"),
    ({"sensors": WITH_BVP, "bvp_kwargs": {"sleep_windows": None}}, TypeError, "bvp_kwargs must not hold"),
]


@pytest.mark.parametrize("settings, error, words", REFUSED, ids=lambda v: repr(v)[:40])
def test_a_bad_setting_is_refused_before_any_file_is_read(settings, error, words, monkeypatch):
    monkeypatch.setattr(sensors_extraction, "_read_subject", _never)
    with pytest.raises(error, match=words):
        _extract(**settings)


@pytest.mark.parametrize("settings, error, words", REFUSED, ids=lambda v: repr(v)[:40])
def test_check_epoch_settings_refuses_it_as_extract_epochs_does(settings, error, words):
    with pytest.raises(error, match=words):
        sensors_extraction.check_epoch_settings(**settings)


def test_a_folder_whose_recordings_cannot_be_read_gives_the_setting_s_refusal(tmp_path):
    # An empty folder: reading it would fail, so the refusal shows nothing was read.
    with pytest.raises(ValueError, match="resample_hz must be above 0"):
        sensors_extraction.extract_epochs(
            tmp_path, "sub-001", participant_id="sub-001", dataset="axivity", resample_hz=0
        )
    with pytest.raises(FileNotFoundError):
        sensors_extraction.extract_epochs(tmp_path, "sub-001", participant_id="sub-001", dataset="axivity")


def test_the_settings_of_a_sensor_not_asked_for_are_not_checked(monkeypatch):
    monkeypatch.setattr(sensors_extraction, "_read_subject", _never)
    with pytest.raises(AssertionError, match="a recording was read"):
        _extract(eda_kwargs={"min_eda_coverage": 1.5}, bvp_kwargs={"hr_range_bpm": (0.0, 200.0)})


def test_the_defaults_and_every_command_s_settings_pass():
    sensors_extraction.check_epoch_settings()
    sensors_extraction.check_epoch_settings(
        sensors=(ACC, rawsignal.MODALITY_EDA, rawsignal.MODALITY_BVP),
        resample_hz=None,
        calibration_kwargs={"min_hours": 24},
        skin_temperature_range_c=(30.0, 40.0),
        eda_kwargs={"max_gap_s": None, "min_eda_coverage": 0.5},
        bvp_kwargs={"compute_prv": False, "prv_kwargs": {"window_length_s": 300, "min_window_quality": None}},
    )


def test_check_epoch_settings_takes_extract_epochs_settings_and_no_other_name():
    parameters = inspect.signature(sensors_extraction.extract_epochs).parameters
    settings = [n for n in parameters if n not in sensors_extraction._NOT_EPOCH_SETTINGS]
    assert set(sensors_extraction._NOT_EPOCH_SETTINGS) <= set(parameters)
    # Every setting is accepted by name, at extract_epochs' own default.
    sensors_extraction.check_epoch_settings(**{n: parameters[n].default for n in settings})
    with pytest.raises(TypeError, match="not a setting of extract_epochs"):
        sensors_extraction.check_epoch_settings(data_root="nowhere")


@pytest.mark.parametrize("modality, module", [(rawsignal.MODALITY_EDA, eda), (rawsignal.MODALITY_BVP, bvp)])
def test_the_names_extract_epochs_sets_itself_are_its_modality_s_own(modality, module):
    parameters = inspect.signature(module.epoch_session).parameters
    assert set(sensors_extraction._MODALITY_SET_HERE[modality]) <= set(parameters)


def test_extract_canonical_tables_refuses_a_step_s_setting_before_any_file_is_read(monkeypatch):
    monkeypatch.setattr(sensors_extraction, "_read_subject", _never)
    with pytest.raises(ValueError, match="min_hours must be 0 or more"):
        sensors_extraction.extract_canonical_tables(
            "nowhere", "sub-001", participant_id="sub-001", dataset="axivity",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16, aggregate_to=None,
            calibration_kwargs={"min_hours": -1},
        )
