"""extract_epochs on a device that records no temperature (ActiGraph .gt3x).

Temperature is an *optional* channel, not a precondition. These tests drive
the full pipeline through the Axivity adapter's synthetic generator with
``with_temperature=False`` -- the shape a ``.gt3x`` recording arrives in --
and pin down that the canonical epoch table is unchanged by its absence.

Why this needed pinning down: ``extract_epochs`` used to refuse such a
subject outright, on the stated grounds that ``nonwear.process``'s
``fill_gaps`` needed temperature "whichever wear-detection backend is
chosen". Checked against skdh 0.17.15, that was not true -- see
``sensors/accelerometer/nonwear.process``'s own docstring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import sensors_extraction
from riseup.preprocessing.datasets.axivity import adapt, synthetic
from riseup.preprocessing.provenance import ParticipantRefused

# Three days at 25 Hz: enough for the day-windowing and sleep stages to run
# on something other than a degenerate fixture, small enough to stay quick.
_FS = 25.0
_N = int(_FS * 3600 * 24 * 3)


@pytest.fixture
def run_subject(monkeypatch):
    """Drive extract_epochs off a synthetic session, with no file on disk."""

    def _run(*, with_temperature, temperature_kind="device", **kwargs):
        session = synthetic.make_session(
            n_samples=_N, sample_rate_hz=_FS, with_temperature=with_temperature
        )

        def read(*a, **k):
            # The Axivity adapter declares "device"; another pathway's declaration (or none) is
            # stood in for here, on the same synthetic signal.
            signal, metadata = adapt.adapt_subject([session])
            if temperature_kind is None:
                metadata.pop("temperature_kind")
            else:
                metadata["temperature_kind"] = temperature_kind
            return signal, metadata

        monkeypatch.setattr(sensors_extraction, "_read_subject", read)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sensors_extraction.extract_epochs(
                "/nonexistent", "sub-001", participant_id=1, source="synthetic",
                dataset="axivity", **kwargs,
            )

    return _run


def test_pipeline_runs_without_a_temperature_channel(run_subject):
    result = run_subject(with_temperature=False)

    epochs = result["epochs"]
    assert len(epochs) > 0
    assert epochs["enmo"].notna().any()
    assert result["provenance"]["qc"]["has_temperature"] is False


def test_epoch_table_is_identical_with_and_without_temperature(run_subject):
    """Temperature changes nothing *except* the channel derived from it.

    Under the default ``"accel_threshold"`` backend no stage reads temperature,
    so every other canonical column must come out bit-for-bit the same. If this
    ever fails, some stage started consulting the channel silently.

    ``temp_avg`` is excluded and asserted separately: the channel is an
    *output* as well as an input, and comparing it here would assert that a
    feature does not exist. Excluding it narrows the claim to the one this test was written to
    protect -- no *silent* dependence -- and the explicit assertions below cover
    the one loud dependence.
    """
    with_temp = run_subject(with_temperature=True)["epochs"]
    without = run_subject(with_temperature=False)["epochs"]

    pd.testing.assert_frame_equal(
        with_temp.drop(columns=["temp_avg"]), without.drop(columns=["temp_avg"])
    )

    # And the loud dependence, stated rather than assumed: the channel is
    # populated exactly when the device recorded one, and null -- never 0.0,
    # never a placeholder -- when it did not.
    assert with_temp["temp_avg"].notna().any()
    assert without["temp_avg"].isna().all()


def test_detach_without_temperature_fails_at_the_boundary(run_subject):
    """At the boundary -- not a bare error several stages in. A refusal: every session is set aside, and the same
    recording gives the same answer next time. The message does not name the subject: the run prints it before."""
    with pytest.raises(ParticipantRefused, match="^--wear-method detach needs a temperature"):
        run_subject(with_temperature=False, wear_method="detach")


def test_provenance_records_the_wear_method(run_subject):
    # Which backend produced wear_flag is not recoverable from the epoch
    # table, and the two backends do not mean quite the same thing.
    result = run_subject(with_temperature=False)
    assert result["provenance"]["wear_method"] == "accel_threshold"


# --- calibration's temperature term follows the pathway's declaration --------------------------


@pytest.fixture
def calibration_spy(monkeypatch):
    seen = []
    real = sensors_extraction.calibration.calibrate

    def spy(time, accel, **kwargs):
        seen.append(kwargs.get("temperature"))
        return real(time, accel, **kwargs)

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", spy)
    return seen


def test_a_skin_temperature_pathway_is_calibrated_without_the_term(run_subject, calibration_spy):
    result = run_subject(with_temperature=True, temperature_kind="skin")
    assert calibration_spy == [None]
    qc = result["provenance"]["qc"]
    assert qc["calibration_temperature_term"] is False
    # the channel itself is kept: it is still bounded, averaged and reported
    assert qc["has_temperature"] is True
    assert result["epochs"]["temp_avg"].notna().any()


@pytest.mark.parametrize("kind", ["device", None])
def test_the_sensors_own_temperature_and_an_undeclared_one_keep_the_term(
    run_subject, calibration_spy, kind
):
    result = run_subject(with_temperature=True, temperature_kind=kind)
    assert calibration_spy[0] is not None
    assert result["provenance"]["qc"]["calibration_temperature_term"] is True


def test_no_temperature_channel_reports_no_term(run_subject):
    assert run_subject(with_temperature=False)["provenance"]["qc"][
        "calibration_temperature_term"] is False


def test_an_unknown_temperature_kind_is_refused(run_subject):
    with pytest.raises(ValueError, match="temperature_kind"):
        run_subject(with_temperature=True, temperature_kind="wrist")
