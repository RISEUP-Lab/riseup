"""The range ``temp_avg`` averages depends on what the device's temperature sensor measures.

Each adapter declares what its channel measures (``metadata["temperature_kind"]``, the declaration the calibration
keys on). A sensor that reads the device itself (``"device"``: the Axivity) keeps the package's case range,
``sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C`` (10 to 45 °C), as does an adapter that declares nothing; one that
reads the skin under the band (``"skin"``: the E4 and the EmbracePlus) takes
``sensors_extraction.SKIN_TEMPERATURE_RANGE_C`` (25 to 40 °C): off the wrist it reads the room, and ``temp_avg`` is
then missing rather than the room's temperature. A range the caller gives wins. Two other readers of the
temperature keep the case range: the raw-signal check for a faulty sensor, and the wear cross-check, whose evidence
is the epoch called worn that reads off the wrist.

The end-to-end tests run on a copy of the sessions demo with an hour of its E4 temperature at 22 °C.
"""

from __future__ import annotations

import importlib
import inspect
import json
import warnings

import pandas as pd
import pytest

from riseup.preprocessing import extract_canonical_tables, sensors_extraction
from riseup.preprocessing.datasets.axivity import adapt as axivity_adapt
from riseup.preprocessing.datasets.axivity import synthetic as axivity_synthetic
from riseup.preprocessing.io import canonical
from tests.preprocessing import _demo_sessions as demo

run_e4 = importlib.import_module("riseup.run.e4")

PID = "sub-demo-001"


def test_each_kind_of_sensor_has_its_range():
    assert sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C == (10.0, 45.0)
    assert sensors_extraction.SKIN_TEMPERATURE_RANGE_C == (25.0, 40.0)
    assert dict(sensors_extraction.TEMPERATURE_RANGE_C_BY_KIND) == {
        "device": sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
        "skin": sensors_extraction.SKIN_TEMPERATURE_RANGE_C,
    }
    assert sensors_extraction._temperature_range_for(None) == sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C
    with pytest.raises(ValueError, match="temperature_kind"):
        sensors_extraction._temperature_range_for("wrist")
    # No fixed default: the range is chosen once the adapter has said what its sensor reads.
    assert inspect.signature(sensors_extraction.extract_epochs).parameters["temperature_range_c"].default is None


def test_the_axivity_adapter_declares_the_device_s_own_temperature():
    session = axivity_synthetic.make_session(n_samples=1000, sample_rate_hz=25.0, with_temperature=True)
    _, metadata = axivity_adapt.adapt_subject([session])
    assert metadata["temperature_kind"] == "device"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A one-person sessions demo whose third hour reads 22 °C, built by the E4 command with the accelerometer
    alone."""
    root = demo.write_demo(tmp_path_factory.mktemp("cool-hour") / "riseup-demo-sessions")
    temp = demo.stream_file(root, PID, "temp")
    demo.set_stream(temp, 2 * 3600, 3 * 3600, "22.00")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = run_e4.run(run_e4.get_args(["--data-root", str(root), "--sensors", "accelerometer"]))
    assert code == 0
    return root, demo.recording_start(temp)


def _hour(minutes: pd.Series, start: pd.Timestamp, first: int) -> pd.Series:
    return minutes.loc[start + pd.Timedelta(hours=first):start + pd.Timedelta(hours=first, minutes=59)]


def test_an_e4_hour_at_22_c_reads_missing_in_temp_avg(built):
    """An hour at 22 °C, a band lying in a cool room, gives no ``temp_avg``; the skin's temperature on either side
    of it is kept."""
    root, start = built
    minutes = demo.epochs(root, PID)["temp_avg"]
    cool, before, after = (_hour(minutes, start, first) for first in (2, 1, 3))
    assert len(cool) == 60 and cool.isna().all()
    assert demo.finite_share(before) == 1.0 and demo.finite_share(after) == 1.0
    assert before.between(*sensors_extraction.SKIN_TEMPERATURE_RANGE_C).all()


def test_the_quality_record_states_both_ranges_and_keeps_its_evidence(built):
    """``temp_avg``'s range is recorded beside the sensor check's; 22 °C is no sensor fault; and the worn hour at
    22 °C is still counted as worn but cold, the evidence the wear cross-check exists for."""
    root, _ = built
    record = json.loads(canonical.qc_path(root, PID).read_text(encoding="utf-8"))["raw_signal_qc"]
    assert record["temp_avg_range_c"] == list(sensors_extraction.SKIN_TEMPERATURE_RANGE_C)
    assert record["temperature_range_c"] == list(sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C)
    assert record["frac_temperature_out_of_range"] == 0.0
    assert record["n_epochs_worn_cold"] >= 60
    assert record["n_epochs_temperature_checked"] == record["n_epochs_nonwear"] + record["n_epochs_worn"]


def _extract(root, **kwargs) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return extract_canonical_tables(
            root, PID, participant_id=PID, dataset="e4",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16, aggregate_to=None,
            fetch_kwargs={"min_session_hours": 6, "progress": False}, **kwargs,
        )


def test_the_entry_point_and_the_command_agree_without_being_told_the_range(built):
    root, _ = built
    mine = _extract(root)["epochs"].set_index("timestamp")["temp_avg"]
    pd.testing.assert_series_equal(mine, demo.epochs(root, PID)["temp_avg"], check_names=False)


def test_a_range_given_wins(built):
    root, start = built
    tables = _extract(root, temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C)
    cool = _hour(tables["epochs"].set_index("timestamp")["temp_avg"], start, 2)
    assert len(cool) == 60 and cool.between(21.9, 22.1).all()
    assert tables["provenance"]["qc"]["temp_avg_range_c"] == list(sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C)
