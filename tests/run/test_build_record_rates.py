"""The sampling rates a raw-sensor build records, whatever ``--resample-hz`` says, and when a rerun closes its record.

``riseup.run.e4`` runs from Python on the package's own demo recordings (``riseup.demo.sessions``, movement only),
whose accelerometer the device records at 32 Hz. ``sampling_rates_hz`` holds the rate each signal was processed at:
the grid's under the default ``nominal`` and under a number, the device's under ``off``, where there is no grid.
``device_sampling_rates_hz`` holds the device's whatever the grid, from each session's quality record. A build
killed at its last step and closed by a rerun records the same rates (``_entry.close_written_build``); a runner
that passes no rates, as ``riseup.run.aou`` does, writes the record as before. Skin conductance's and the pulse's are
their nominal rates in both keys, never one measured from the samples' times: on an EmbracePlus fixture
whose device reports 3.999 Hz for skin conductance, both hold 4 Hz, the device's setting.
"""

from __future__ import annotations

import json
import shutil

import pytest

from riseup.preprocessing.datasets.e4 import adapt as e4_adapt
from riseup.preprocessing.datasets.e4 import compliance as e4_compliance
from riseup.preprocessing.io import canonical
from riseup.preprocessing.sensors.accelerometer import calibration
from riseup.run import _entry
from riseup.run import demo
from riseup.run import e4

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

#: The rate the demo's E4 records its accelerometer at, in Hz.
DEVICE_HZ: float = 32.0


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-sessions"
    assert demo.main(["--data-root", str(root), "--kind", "sessions", "--participants", "4"]) == 0
    return root


def _build(demo_root, tmp_path, resample_hz: str):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    assert e4.build(root, sensors=["accelerometer"], resample_hz=resample_hz, aggregate_to="off")["exit_code"] == 0
    return root


@pytest.mark.parametrize("resample_hz, processed_hz", [("nominal", DEVICE_HZ), ("off", DEVICE_HZ), ("50", 50.0)])
def test_a_build_records_the_rate_it_processed_at_and_the_devices_beside_it(demo_root, tmp_path, resample_hz,
                                                                           processed_hz):
    root = _build(demo_root, tmp_path, resample_hz)
    record = canonical.read_build_record(root)
    assert record["sampling_rates_hz"] == {"accelerometer": [processed_hz]}
    assert record["device_sampling_rates_hz"] == {"accelerometer": [DEVICE_HZ]}
    # The quality record keeps each session's nominal rate beside the grid's, None under off.
    session = json.loads(canonical.qc_path(root, "sub-demo-001").read_text(encoding="utf-8"))["sessions"][0]
    assert session["device_fs"] == DEVICE_HZ
    assert session["fs"] == (None if resample_hz == "off" else processed_hz)
    # Results, not settings: the fingerprint is the settings' and the software's alone.
    assert "sampling_rates_hz" not in record["settings"] and "device_sampling_rates_hz" not in record["settings"]


def _stopped_at_its_last_step(root) -> dict:
    """The record as a build killed after it wrote every table and before it recorded itself as finished leaves it."""
    record = canonical.read_build_record(root)
    stopped = {key: value for key, value in record.items()
               if key not in ("sampling_rates_hz", "device_sampling_rates_hz")}
    stopped.update(complete=False, finished_utc=None)
    canonical.build_record_path(root).write_text(json.dumps(stopped, indent=2) + "\n", encoding="utf-8",
                                                 newline="\n")
    return record


def test_a_rerun_closing_a_build_stopped_at_its_last_step_records_its_rates(demo_root, tmp_path, capsys):
    root = _build(demo_root, tmp_path, "50")
    finished = _stopped_at_its_last_step(root)
    outcome = e4.build(root, sensors=["accelerometer"], resample_hz="50", aggregate_to="off")
    assert outcome["exit_code"] == _entry.EXIT_ALREADY_COMPLETE
    assert "It is now recorded as finished" in capsys.readouterr().out
    closed = canonical.read_build_record(root)
    assert closed["complete"] is True and closed["build_id"] == finished["build_id"]
    assert closed["sampling_rates_hz"] == {"accelerometer": [50.0]}
    assert closed["device_sampling_rates_hz"] == {"accelerometer": [DEVICE_HZ]}


def test_a_runner_passing_no_rates_closes_the_record_as_before(demo_root, tmp_path):
    """``riseup.run.aou``'s call: no ``rates``, so the closed record gains ``complete`` and ``finished_utc`` only."""
    root = _build(demo_root, tmp_path, "nominal")
    _stopped_at_its_last_step(root)
    before = canonical.read_build_record(root)
    args = e4.get_args(["--data-root", str(root), "--sensors", "accelerometer", "--resample-hz", "nominal",
                        "--aggregate-to", "off"])
    settings = _entry.build_settings("e4", args, constants={
        **calibration.BUILD_SETTINGS, **_entry.device_settings(e4_compliance.PATHWAY, e4_adapt.TEMPERATURE_KIND)})
    assert settings.fingerprint == before["fingerprint"]
    _entry.close_written_build(root, [60], command="x", settings=settings)
    closed = canonical.read_build_record(root)
    assert closed["complete"] is True and closed["finished_utc"]
    assert {key: value for key, value in closed.items() if key not in ("complete", "finished_utc")} == {
        key: value for key, value in before.items() if key not in ("complete", "finished_utc")}


def test_an_embraceplus_build_records_the_declared_skin_conductance_and_pulse_rates_not_the_measured(tmp_path):
    pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")
    from riseup.preprocessing.datasets.eplus import materialize
    from riseup.run import eplus
    from tests.preprocessing.datasets.eplus import _fixtures as fx

    root = fx.write_root(
        tmp_path / "EP",
        deployments=[{"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800,
                      "seed": 3, "eda_hz": 3.999}],
        participants=[{"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"}],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    assert eplus.main(["--data-root", str(root), "--min-block-s", "60", "--min-session-hours", "0",
                       "--no-bvp-quality", "--aggregate-to", "off"]) == 0
    session = json.loads(canonical.qc_path(root, "P1").read_text(encoding="utf-8"))["sessions"][0]
    assert session["modalities"]["eda"]["fs"] == pytest.approx(3.999, abs=1e-3)  # measured, kept in the record
    record = canonical.read_build_record(root)
    for key in ("sampling_rates_hz", "device_sampling_rates_hz"):
        assert {sensor: record[key][sensor] for sensor in ("eda", "bvp")} == {"eda": [4.0], "bvp": [64.0]}
