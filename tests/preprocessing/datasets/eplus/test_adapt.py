"""Unit tests for the EmbracePlus adapter's pure half.

Every test here runs with ``data/EP/`` unreachable and no Avro file written:
the inputs are in-memory dicts in exactly the shape ``fetch.fetch_deployment``
returns, derived from the same records the fixture writes to Avro. That is the
property the fetch/adapt split exists to buy, and these tests are what prove
it holds.
"""

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import rawsignal
from riseup.preprocessing.datasets.eplus import adapt
from riseup.preprocessing.provenance import ParticipantRefused

from . import _fixtures as fx


# --- the property the split exists for --------------------------------------


def test_adapt_runs_with_no_file_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frames, metadata = adapt.adapt_subject([fx.make_session_dict(block_s=2, min_block_s=1)])
    assert sorted(frames) == ["accelerometer", "bvp", "eda"]
    assert list(frames["accelerometer"].columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert metadata["source"] == "study_eplus_EMBRACEPLUS"


def test_the_bvp_stream_is_emitted_negated():
    """EmbracePlus stores its pulse wave upside down relative
    to the E4, and the BVP pipeline takes the wave's maxima as its systolic
    peaks, so the adapter emits the negated values -- every one of them, on
    the stream's own axis, and nothing else in the frame moves."""
    session = fx.make_session_dict(block_s=2, min_block_s=1, n_files=2, seed=7)
    frames, metadata = adapt.adapt_subject([session])
    stored = np.concatenate([np.asarray(f["streams"]["bvp"]["values"], dtype=float) for f in session["files"]])

    assert adapt.BVP_SIGN == -1.0
    np.testing.assert_array_equal(frames["bvp"]["bvp"].to_numpy(), -stored)
    assert all(s["BvpSign"] == adapt.BVP_SIGN for s in metadata["sessions"])
    # Only the pulse wave is turned over: EDA keeps its sign.
    eda = np.concatenate([np.asarray(f["streams"]["eda"]["values"], dtype=float) for f in session["files"]])
    np.testing.assert_array_equal(frames["eda"]["eda"].to_numpy(), eda)


def _module_imports(module) -> set[str]:
    """Top-level package name of every import, relative ones included.

    Copied from ``tests/preprocessing/datasets/e4/test_adapt.py``, including
    the ``else`` branch -- a package-relative ``from ... import fetch`` has no
    module part and would otherwise be invisible here.
    """
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
            else:
                imported |= {a.name.split(".")[0] for a in node.names}
    return imported


def test_adapt_module_imports_nothing_that_does_io():
    # `provenance` and `rawsignal` import nothing; `timebase` is numpy, pandas
    # and zoneinfo, and supplies the one shared hold. This set is not a place
    # to add names to make a failure go away.
    assert _module_imports(adapt) == {
        "warnings",
        "numpy",
        "pandas",
        "provenance",
        "rawsignal",
        "timebase",
    }, f"adapt.py must stay pure; it imports {sorted(_module_imports(adapt))}"


def test_adapt_does_not_import_its_own_fetch_or_materialize():
    tree = ast.parse(pathlib.Path(adapt.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").endswith(("fetch", "materialize"))
            assert not any(a.name in ("fetch", "materialize") for a in node.names)


# --- units -------------------------------------------------------------------


def test_counts_scale_by_each_files_imu_params():
    # 16 g over 32768 counts: 1/2048 g per count on every real file. Applied
    # per block from the file's own imuParams, never assumed.
    session = fx.make_session_dict(block_s=1, min_block_s=0.5, n_files=1, seed=3)
    counts = session["files"][0]["streams"]["accelerometer"]["values"]
    signal = adapt.adapt_session(session)["signal"]
    np.testing.assert_allclose(signal[["x", "y", "z"]].to_numpy(), counts / 2048.0, rtol=0, atol=0)
    magnitude = np.linalg.norm(signal[["x", "y", "z"]].to_numpy(), axis=1)
    assert magnitude.min() > 0.9 and magnitude.max() < 1.1  # a device lying still


def test_the_declared_range_is_the_files_physical_max():
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["accel_range_g"] == 16.0


def test_the_rails_are_the_files_declared_counts_at_its_scale():
    # imuParams: digitalMin -32768, digitalMax 32768, at 16 / 32768 g a count.
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["accel_rails_g"] == [-16.0, 16.0]
    assert metadata["accel_lsb_g"] == 1 / 2048


def test_a_count_at_either_declared_rail_converts_to_exactly_that_rail():
    from riseup.preprocessing import qc

    session = fx.make_session_dict(block_s=1, min_block_s=0.5, n_files=1, seed=3)
    values = session["files"][0]["streams"]["accelerometer"]["values"].copy()
    values[0] = [0, 0, 32768]
    values[1] = [-32768, 0, 2048]
    values[2] = [0, 32767, 2048]
    values[3] = [-32767, 0, 2048]
    session["files"][0]["streams"]["accelerometer"]["values"] = values
    signal, metadata = adapt.adapt_subject([session])
    if isinstance(signal, dict):
        signal = signal["accelerometer"]
    accel = signal[["x", "y", "z"]].to_numpy()[:4]
    at_rail = qc.flag_at_rails(accel, metadata["accel_rails_g"], metadata["accel_lsb_g"]).any(axis=1)
    assert at_rail.tolist() == [True, True, False, False]


@pytest.mark.parametrize(
    "count_ranges, scale",
    [
        ([], 1 / 2048),                              # no block survived
        ([[-32768, 32768], None], 1 / 2048),         # a file declares none
        ([[-32768, 32768], [-2048, 2047]], 1 / 2048),  # the files disagree
        ([[-32768, 32768]], None),                   # the scale is unknown
        ([[0, 0]], 1 / 2048),                        # counts that describe no accelerometer
    ],
)
def test_rails_the_files_do_not_establish_are_unknown_not_guessed(count_ranges, scale):
    assert adapt.accel_rails_of(count_ranges, scale) == {"accel_rails_g": None, "accel_lsb_g": None}


# --- the reconstructed, piecewise time axis ----------------------------------


def test_the_time_axis_is_declared_reconstructed():
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["time_axis"] == "reconstructed"


def test_a_block_axis_is_start_plus_rounded_integer_microseconds_over_all_samples():
    # Reduces over ALL samples, never the endpoints: a
    # reconstructed grid is exact at both ends by construction.
    start_us = 1_706_004_000_000_000
    axis = adapt.build_block_axis(start_us, 1000, 64.0, 3600)
    expected_us = start_us + 3600 * 1_000_000 + np.arange(1000) * 15625
    np.testing.assert_array_equal(axis.astype("int64") // 1000, expected_us)
    # A corrected rate: every step is round(i * 1e6 / rate), so steps are
    # 15625 or 15626 us and the accumulated drift over the block is bounded.
    axis = adapt.build_block_axis(start_us, 115_200, 63.99959, 0)
    steps = np.unique(np.diff(axis.astype("int64") // 1000))
    assert set(steps.tolist()) <= {15625, 15626}
    total_us = (axis[-1] - axis[0]).astype("int64") // 1000
    assert abs(total_us - round(115_199 * 1e6 / 63.99959)) <= 1


def test_a_zero_rate_block_cannot_build_an_axis():
    with pytest.raises(ValueError, match="positive"):
        adapt.build_block_axis(0, 32, 0.0, 0)


def test_each_file_is_localised_with_its_own_offset_so_a_spring_forward_is_a_gap():
    # Two back-to-back blocks; the second file reports the offset one hour
    # further east, as the device does across a CET -> CEST transition. The
    # local axis jumps by an hour between the files and nothing repeats.
    session = fx.make_session_dict(n_files=2, block_s=2, min_block_s=1, tz_offsets_s=[3600, 7200])
    out = adapt.adapt_session(session)
    assert out["sidecar"]["Refused"] is None
    assert out["sidecar"]["UtcOffsetsS"] == [3600, 7200]
    time = out["signal"]["time"].to_numpy().astype("int64")
    jumps = np.diff(time)
    assert (jumps < 0).sum() == 0
    assert jumps.max() == pytest.approx(3600 * 10**9 + 15_625_000, abs=2_000)


def test_the_duration_is_elapsed_time_whatever_the_offsets():
    # The same two back-to-back files, contiguous in UTC: once on one offset,
    # once with the second file an hour later on the wall clock. The hour the
    # wall clock skips is not recording time.
    steady = adapt.derive_metadata(fx.make_session_dict(n_files=2, tz_offsets_s=[3600, 3600]))
    spring = adapt.derive_metadata(fx.make_session_dict(n_files=2, tz_offsets_s=[3600, 7200]))
    assert steady["Refused"] is None and spring["Refused"] is None
    assert spring["UtcOffsetsS"] == [3600, 7200]
    assert steady["DurationHours"] == pytest.approx(120 / 3600, abs=1e-3)
    assert spring["DurationHours"] == steady["DurationHours"]


def test_a_decreasing_offset_refuses_the_deployment_and_names_the_file():
    # A fall-back (or a westward flight) repeats a stretch of wall clock, so
    # the (participant_id, timestamp) key would collide. Refused, not edited.
    session = fx.make_session_dict(n_files=3, block_s=2, min_block_s=1, tz_offsets_s=[7200, 7200, 3600])
    out = adapt.adapt_session(session)
    assert out["signal"] is None and out["extra"] == {}
    assert out["sidecar"]["Refused"] == adapt.REFUSED_OFFSET_DECREASE
    decrease = out["sidecar"]["UtcOffsetDecrease"]
    assert decrease["from_offset_s"] == 7200 and decrease["to_offset_s"] == 3600
    assert decrease["path"] == session["files"][2]["path"]


def test_a_refused_deployment_is_dropped_with_a_warning_and_the_rest_adapt():
    good = fx.make_session_dict(deployment_id="ZZZ_101-001-20240123T1000", block_s=2, min_block_s=1)
    bad = fx.make_session_dict(
        deployment_id="ZZZ_101-001-20240125T0900", start_utc="2024-01-25 09:00:00",
        block_s=2, min_block_s=1, tz_offsets_s=[7200, 3600],
    )
    with pytest.warns(UserWarning, match="refused and dropped"):
        frames, metadata = adapt.adapt_subject([bad, good])
    assert set(frames["accelerometer"]["session_id"]) == {"ZZZ_101-001-20240123T1000"}
    assert metadata["n_sessions_refused"] == 1
    # The refused deployment stays on the sidecar list with its reason, so the
    # QC record names it.
    refused = [s for s in metadata["sessions"] if s["Refused"]]
    assert [s["DeploymentId"] for s in refused] == ["ZZZ_101-001-20240125T0900"]


def test_every_deployment_refused_raises():
    bad = fx.make_session_dict(block_s=2, min_block_s=1, tz_offsets_s=[7200, 3600])
    with pytest.warns(UserWarning), pytest.raises(ParticipantRefused, match="every session of this participant was refused"):
        adapt.adapt_subject([bad])


# --- the block length floor --------------------------------------------------


def test_short_and_zero_rate_blocks_are_dropped_and_counted_per_stream():
    # The device's shutdown flush: a last file of a few seconds of samples at
    # 0 Hz, or at a rate far from its setting. A length floor removes every case
    # and the division by a zero rate with it.
    flush = {"acc_hz": 0.0, "eda_hz": 0.0, "temp_hz": 0.0, "bvp_hz": 500.0,
             "n_override": {"accelerometer": 30, "eda": 2, "temperature": 1, "bvp": 500}}
    session = fx.make_session_dict(n_files=3, block_s=60, min_block_s=60, file_kwargs=[{}, {}, flush])
    out = adapt.adapt_session(session)
    assert out["sidecar"]["NBlocksDropped"] == {"accelerometer": 1, "temperature": 1, "eda": 1, "bvp": 1}
    assert len(out["signal"]) == 2 * 3840
    assert len(out["extra"]["bvp"]) == 2 * 3840
    assert out["sidecar"]["StreamRatesHz"]["accelerometer"]["n_blocks"] == 2


def test_no_surviving_accelerometer_block_refuses_the_deployment():
    session = fx.make_session_dict(n_files=1, block_s=10, min_block_s=60)
    out = adapt.adapt_session(session)
    assert out["signal"] is None
    assert out["sidecar"]["Refused"] == adapt.REFUSED_NO_ACCELEROMETER
    assert out["sidecar"]["NBlocksDropped"]["accelerometer"] == 1


def test_the_floor_has_no_default_and_must_ride_on_the_dict():
    session = fx.make_session_dict(min_block_s=None)
    with pytest.raises(ValueError, match="min_block_s"):
        adapt.adapt_session(session)
    with pytest.raises(ValueError, match="min_block_s"):
        adapt.derive_metadata(session)


# --- overlaps are kept, never deduplicated -----------------------------------


def test_colliding_block_boundaries_keep_the_first_sample_and_count_the_rest():
    """Two files whose reconstructed axes land
    on the same three ticks: if both samples were kept, the resampler's
    ``reindex`` would refuse the non-unique axis and the whole participant
    would be lost. The earlier file's sample is kept, the later's dropped
    and counted; the per-sample IMU scale stays aligned."""
    # At exactly 64 Hz every tick is a multiple of 15625 us, so a file starting
    # three periods early lands on the earlier file's last three ticks. (At the
    # fixture's default 63.99998 Hz the same overlap falls between ticks -- the
    # case the next-but-one test covers -- which is why the golden fixture alone
    # would not reach the crash.)
    exact = [{"acc_hz": 64.0}, {"acc_hz": 64.0}]
    session = fx.make_session_dict(
        n_files=2, block_s=2, min_block_s=1, file_gap_s=-3 / 64, file_kwargs=exact
    )
    first, second = (f["streams"]["accelerometer"] for f in session["files"])
    n_per_file = first["n_samples"]
    out = adapt.adapt_session(session)
    signal = out["signal"]
    assert len(signal) == 2 * n_per_file - 3
    assert signal["time"].is_unique and signal["time"].is_monotonic_increasing
    collided = out["sidecar"]["NSamplesCollided"]
    assert collided["accelerometer"] == 3
    assert collided["bvp"] == 3          # also 64.0 Hz in the fixture
    assert collided["eda"] == 0 and collided["temperature"] == 0
    assert len(out["extra"]["bvp"]) == 2 * second["n_samples"] - 3
    # The three samples at the join are file 1's tail, scaled by file 1's own
    # imuParams, not file 2's head.
    tail = np.asarray(first["values"][-3:], dtype=float) * float(first["scale_per_count"])
    kept = signal[["x", "y", "z"]].to_numpy()[n_per_file - 3 : n_per_file]
    np.testing.assert_allclose(kept, tail)
    frames, _ = adapt.adapt_subject([session])
    assert frames["accelerometer"]["time"].is_unique
    assert len(frames["accelerometer"]) == 2 * n_per_file - 3


def test_colliding_boundaries_no_longer_crash_the_resampler():
    # The call that raises on a non-unique axis; the adapter's output must be
    # a valid input to it.
    from riseup.preprocessing.sensors.accelerometer import resampling

    exact = [{"acc_hz": 64.0}, {"acc_hz": 64.0}]
    session = fx.make_session_dict(
        n_files=2, block_s=2, min_block_s=1, file_gap_s=-3 / 64, file_kwargs=exact
    )
    frames, _ = adapt.adapt_subject([session])
    acc = frames["accelerometer"]
    out = resampling.resample_to_uniform(
        acc["time"].to_numpy(), acc[["x", "y", "z"]].to_numpy(), target_hz=64.0
    )
    assert out["time"].size > 0


def test_overlapping_block_boundaries_at_distinct_timestamps_keep_every_sample():
    # An overlap whose ticks do not coincide (the later file starts half a
    # period early): the samples are distinct in time as well as value, so
    # both are kept for the re-grid to resolve, and nothing is counted.
    session = fx.make_session_dict(
        n_files=2, block_s=2, min_block_s=1, file_gap_s=-3 / 64 + 0.5 / 64
    )
    out = adapt.adapt_session(session)
    n_per_file = session["files"][0]["streams"]["accelerometer"]["n_samples"]
    assert len(out["signal"]) == 2 * n_per_file
    assert out["signal"]["time"].is_unique and out["signal"]["time"].is_monotonic_increasing
    assert out["sidecar"]["NSamplesCollided"]["accelerometer"] == 0


# --- temperature onto the accelerometer and EDA axes --------------------------


def test_temperature_is_held_never_interpolated_and_reported():
    session = fx.make_session_dict(n_files=1, block_s=4, min_block_s=1)
    out = adapt.adapt_session(session)
    source = set(session["files"][0]["streams"]["temperature"]["values"].tolist())
    assert set(out["signal"]["temperature"].tolist()) <= source
    assert set(out["extra"]["eda"]["temperature"].tolist()) <= source
    hold = out["sidecar"]["TemperatureResampling"]
    assert hold["method"] == "nearest_hold" and hold["n_source"] == 4 and hold["n_target"] == 256
    assert out["sidecar"]["EdaTemperatureResampling"]["n_target"] == 16


def test_streams_end_at_their_own_times_and_the_offsets_are_reported():
    out = adapt.adapt_session(fx.make_session_dict(n_files=1, block_s=2, min_block_s=1))
    ends = out["sidecar"]["StreamEndOffsetsS"]
    assert ends["accelerometer"] == 0.0
    assert ends["bvp"] == pytest.approx(0.093, abs=0.02)  # its own timestampStart, 93 ms later
    assert ends["eda"] < 0 and ends["temperature"] < 0


# --- multi-deployment aggregation --------------------------------------------


def test_deployments_are_time_ordered_but_keep_their_own_marker():
    later = fx.make_session_dict(
        deployment_id="ZZZ_101-001-20240212T1000", start_utc="2024-02-12 10:00:00", block_s=2, min_block_s=1
    )
    earlier = fx.make_session_dict(deployment_id="ZZZ_101-001-20240123T1000", block_s=2, min_block_s=1)
    frames, _ = adapt.adapt_subject([later, earlier])
    acc = frames["accelerometer"]
    assert acc["time"].is_monotonic_increasing
    assert acc["session_id"].iloc[0] == "ZZZ_101-001-20240123T1000"
    assert acc["session_id"].iloc[-1] == "ZZZ_101-001-20240212T1000"
    assert acc["time"].diff().max() > pd.Timedelta(days=19)


def test_a_stream_one_deployment_lacks_is_kept_for_the_rest():
    first = fx.make_session_dict(deployment_id="D1", block_s=2, min_block_s=1)
    second = fx.make_session_dict(
        deployment_id="D2", start_utc="2024-01-25 09:00:00", block_s=2, min_block_s=1,
        file_kwargs=[{"empty_streams": ("eda",)}] * 2,
    )
    with pytest.warns(UserWarning, match="'D2': no skin conductance block survived.*eda_\\* columns are empty"):
        frames, metadata = adapt.adapt_subject([first, second])
    assert frames["eda"]["session_id"].unique().tolist() == ["D1"]
    assert metadata["sessions"][1]["EmptyStreams"] == ["eda"]
    assert frames["accelerometer"]["session_id"].nunique() == 2


@pytest.mark.parametrize("missing, words", [
    ({"file_kwargs": [{"empty_streams": ("temperature",)}] * 2}, "no temperature block survived"),
    ({"streams": ("accelerometer", "eda", "bvp")}, "no temperature stream was read"),
])
def test_a_deployment_without_temperature_warns_and_leaves_the_others_their_own(missing, words):
    first = fx.make_session_dict(deployment_id="D1", block_s=2, min_block_s=1)
    second = fx.make_session_dict(
        deployment_id="D2", start_utc="2024-01-25 09:00:00", block_s=2, min_block_s=1, **missing,
    )
    with pytest.warns(UserWarning, match=f"^{fx.DEFAULT_PARTICIPANT_ID}/D2: {words}, so the session has no "
                                         "temperature.$") as caught:
        frames, _ = adapt.adapt_subject([first, second])
    # One thing said: the warning does not also describe what another wear method would do.
    assert not any("detach" in str(w.message) for w in caught)
    temperature = frames["accelerometer"].set_index("session_id")["temperature"]
    assert temperature.loc["D1"].notna().all()
    assert temperature.loc["D2"].isna().all()


@pytest.mark.parametrize("stream, words", [("eda", "no skin conductance block survived"),
                                           ("bvp", "no pulse wave block survived")])
def test_a_lone_deployment_without_skin_conductance_or_pulse_is_warned_of(stream, words):
    """Warned of even when no deployment of the participant has the signal, so a column left empty is said."""
    lone = fx.make_session_dict(deployment_id="D1", block_s=2, min_block_s=1,
                                file_kwargs=[{"empty_streams": (stream,)}] * 2)
    with pytest.warns(UserWarning, match=f"'D1': {words}"):
        frames, _ = adapt.adapt_subject([lone])
    assert stream not in frames


@pytest.mark.parametrize("file_kwargs, reason, why", [
    ({"empty_streams": ("eda",)}, rawsignal.NO_SAMPLES, "no block of it held a sample at a usable rate"),
    # Samples at a rate of 0 Hz, as the device's shutdown flush writes them: none at a usable rate.
    ({"n_override": {"eda": 8}, "eda_hz": 0.0}, rawsignal.NO_SAMPLES, "no block of it held a sample at a usable rate"),
    # Half a second of samples, under min_block_s=1.
    ({"n_override": {"eda": 2}}, rawsignal.NO_LONG_BLOCK,
     "its blocks at a usable rate were all shorter than min_block_s"),
])
def test_a_deployment_without_a_signal_says_why_for_its_quality_record(file_kwargs, reason, why):
    """No block that held a sample, or blocks too short to keep: the warning and the metadata the pipeline writes
    into the deployment's quality record tell the two apart."""
    first = fx.make_session_dict(deployment_id="D1", block_s=2, min_block_s=1)
    second = fx.make_session_dict(deployment_id="D2", start_utc="2024-01-25 09:00:00", block_s=2, min_block_s=1,
                                  file_kwargs=[file_kwargs] * 2)
    with pytest.warns(UserWarning, match=rf"'D2': no skin conductance block survived \({why}\)"):
        _, metadata = adapt.adapt_subject([first, second])
    assert metadata[rawsignal.NO_SAMPLE_REASONS_KEY] == {"D2": {"eda": reason}}


def test_a_signal_the_run_did_not_ask_for_is_not_warned_of(recwarn):
    """--sensors accelerometer reads no skin conductance or pulse wave: nothing is missing, so nothing is said."""
    session = fx.make_session_dict(deployment_id="D1", block_s=2, min_block_s=1,
                                   streams=("accelerometer", "temperature"))
    adapt.adapt_subject([session])
    assert not [w for w in recwarn if "block survived" in str(w.message)]


def test_adapting_no_deployments_raises():
    with pytest.raises(ValueError, match="no sessions to adapt"):
        adapt.adapt_subject([])


# --- source and metadata -----------------------------------------------------


def test_source_is_composed_from_the_root_and_the_files_device_model():
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["source"] == "study_eplus_EMBRACEPLUS"
    assert metadata["device_model"] == "EMBRACEPLUS"


def test_a_root_with_no_acronym_yields_no_source():
    _, metadata = adapt.adapt_subject([fx.make_session_dict(dataset_acronym=None)])
    assert metadata["source"] is None


def test_there_is_no_zone_only_offsets():
    # The files carry a UTC offset each and never a zone name, so the DST check
    # downstream cannot run -- and says so, rather than being handed a guess.
    _, metadata = adapt.adapt_subject([fx.make_session_dict(tz_offsets_s=[3600, 7200], block_s=2, min_block_s=1)])
    assert metadata["timezone"] is None
    assert metadata["utc_offsets_s"] == [3600, 7200]
    assert metadata["sessions"][0]["RecordingTimezone"] is None


# --- the nominal rate is derived per deployment and snapped to a device setting


@pytest.mark.parametrize(
    "rates, admissible, expected",
    [
        ([], (32.0, 64.0), None),                              # no surviving block: nothing to derive
        ([63.99998], (32.0, 64.0), 64.0),                      # a single block is its own median
        ([63.5, 64.0, 64.2], (32.0, 64.0), 64.0),              # blocks a little off the setting
        ([31.9, 32.05, 31.99], (32.0, 64.0), 32.0),            # the other accelerometer setting
        ([48.0], (32.0, 64.0), None),                          # 25 % off both settings
        ([3.99, 4.01], (1.0, 2.0, 3.0, 4.0), 4.0),
        ([2.6], (1.0, 2.0, 3.0, 4.0), None),                   # 13 % off 3 and 30 % off 2
        ([64.0 * 1.019], (64.0,), 64.0),                       # inside the tolerance: in
        ([64.0 * 1.021], (64.0,), None),                       # just past it: out
        ([64.0, 0.0, 64.0], (32.0, 64.0), 64.0),               # the median (64), not the mean (42.7)
    ],
)
def test_nominal_rate_is_the_median_snapped_within_tolerance(rates, admissible, expected):
    assert adapt.nominal_rate(rates, admissible, adapt.RATE_SNAP_TOLERANCE) == expected


def test_the_admissible_settings_are_the_device_list():
    assert adapt.ADMISSIBLE_RATES_HZ == {
        "accelerometer": (32.0, 64.0), "bvp": (64.0,),
        "eda": (1.0, 2.0, 3.0, 4.0), "temperature": (1.0, 2.0, 3.0, 4.0),
    }
    assert set(adapt.ADMISSIBLE_RATES_HZ) == set(adapt.CONSUMED_STREAMS)


def test_the_derived_rates_are_what_the_pipeline_grids_onto():
    # The fixture's measured rates sit a hair off the settings, as the real
    # files do; the sidecar carries both the measured summary and the snap.
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    sidecar = metadata["sessions"][0]
    assert sidecar["StreamRatesHz"]["accelerometer"]["median"] == pytest.approx(63.99998)
    assert sidecar["StreamNominalRatesHz"] == {"accelerometer": 64.0, "temperature": 1.0, "eda": 4.0, "bvp": 64.0}
    assert sidecar["SamplingFrequency"] == 64.0
    assert sidecar["EdaSamplingFrequency"] == 4.0 and sidecar["BvpSamplingFrequency"] == 64.0
    assert metadata["sampling_frequency_by_session"] == {fx.DEFAULT_DEPLOYMENT_ID: 64.0}
    assert metadata["stream_sampling_frequency"] == {"accelerometer": 64.0, "eda": 4.0, "bvp": 64.0}


def test_a_deployment_at_the_other_settings_is_gridded_at_its_own_rate():
    # 32 Hz accelerometer, 2 Hz EDA: the device's other settings, read from
    # the blocks rather than assumed.
    other = {"acc_hz": 31.99, "eda_hz": 2.0002}
    _, metadata = adapt.adapt_subject(
        [fx.make_session_dict(n_files=2, block_s=2, min_block_s=1, file_kwargs=[other, other])]
    )
    sidecar = metadata["sessions"][0]
    assert sidecar["SamplingFrequency"] == 32.0 and sidecar["EdaSamplingFrequency"] == 2.0
    assert metadata["sampling_frequency_by_session"] == {fx.DEFAULT_DEPLOYMENT_ID: 32.0}
    assert metadata["stream_sampling_frequency"] == {"accelerometer": 32.0, "eda": 2.0, "bvp": 64.0}


def test_flush_blocks_never_enter_the_median():
    flush = {"acc_hz": 500.0, "eda_hz": 0.0, "temp_hz": 0.0, "bvp_hz": 500.0,
             "n_override": {"accelerometer": 500, "eda": 2, "temperature": 1, "bvp": 500}}
    session = fx.make_session_dict(n_files=3, block_s=60, min_block_s=60, file_kwargs=[{}, {}, flush])
    out = adapt.adapt_session(session)
    assert out["sidecar"]["Refused"] is None
    assert out["sidecar"]["StreamNominalRatesHz"] == {"accelerometer": 64.0, "temperature": 1.0, "eda": 4.0, "bvp": 64.0}


@pytest.mark.parametrize("off", [{"acc_hz": 48.0}, {"eda_hz": 2.6}, {"temp_hz": 0.5}, {"bvp_hz": 60.0}])
def test_a_stream_that_matches_no_setting_refuses_the_deployment(off):
    # Any consumed stream, not only the accelerometer: a
    # device whose rates are not ones we know is not trusted at all. The
    # measured median stays on the sidecar beside the None that failed to snap.
    session = fx.make_session_dict(n_files=2, block_s=2, min_block_s=1, file_kwargs=[off, off])
    out = adapt.adapt_session(session)
    assert out["signal"] is None and out["extra"] == {}
    assert out["sidecar"]["Refused"] == adapt.REFUSED_RATE_NOT_ADMISSIBLE
    (stream,) = [s for s, v in out["sidecar"]["StreamNominalRatesHz"].items() if v is None]
    assert stream == {"acc_hz": "accelerometer", "eda_hz": "eda", "temp_hz": "temperature", "bvp_hz": "bvp"}[next(iter(off))]
    assert out["sidecar"]["StreamRatesHz"][stream]["median"] == pytest.approx(next(iter(off.values())))


def test_a_rate_refusal_is_dropped_and_counted_like_any_other():
    good = fx.make_session_dict(deployment_id="ZZZ_101-001-20240123T1000", block_s=2, min_block_s=1)
    bad = fx.make_session_dict(
        deployment_id="ZZZ_101-001-20240125T0900", start_utc="2024-01-25 09:00:00",
        block_s=2, min_block_s=1, file_kwargs=[{"acc_hz": 48.0}] * 2,
    )
    with pytest.warns(UserWarning, match="sampling_rate_not_admissible"):
        _, metadata = adapt.adapt_subject([bad, good])
    assert metadata["n_sessions_refused"] == 1
    assert metadata["sampling_frequency_by_session"] == {"ZZZ_101-001-20240123T1000": 64.0}
    with pytest.warns(UserWarning), pytest.raises(ParticipantRefused, match="sampling_rate_not_admissible"):
        adapt.adapt_subject([bad])


def test_a_stream_with_no_surviving_block_has_no_rate_and_refuses_nothing():
    # EDA present in every file but under the floor throughout: nothing to
    # derive from, so None -- distinct from a rate that failed to snap.
    short_eda = {"n_override": {"eda": 2}}
    session = fx.make_session_dict(n_files=2, block_s=60, min_block_s=60, file_kwargs=[short_eda, short_eda])
    out = adapt.adapt_session(session)
    assert out["sidecar"]["Refused"] is None
    assert out["sidecar"]["EmptyStreams"] == ["eda"]
    assert out["sidecar"]["StreamNominalRatesHz"]["eda"] is None
    assert out["sidecar"]["EdaSamplingFrequency"] is None
    assert out["sidecar"]["StreamRatesHz"]["eda"] is None


def test_a_mixed_rate_participant_keeps_each_deployment_and_agrees_on_nothing():
    fast = fx.make_session_dict(deployment_id="ZZZ_101-001-20240123T1000", block_s=2, min_block_s=1)
    slow = fx.make_session_dict(
        deployment_id="ZZZ_101-001-20240125T0900", start_utc="2024-01-25 09:00:00",
        block_s=2, min_block_s=1, file_kwargs=[{"acc_hz": 32.0}] * 2,
    )
    _, metadata = adapt.adapt_subject([fast, slow])
    assert metadata["sampling_frequency_by_session"] == {
        "ZZZ_101-001-20240123T1000": 64.0, "ZZZ_101-001-20240125T0900": 32.0,
    }
    # Descriptive: None where the deployments disagree, never an invented value.
    assert metadata["stream_sampling_frequency"] == {"accelerometer": None, "eda": 4.0, "bvp": 64.0}


# --- golden fixture ----------------------------------------------------------


def test_golden_fixture_exact_output():
    """A pinned in-memory deployment -> the exact expected frames and sidecar.

    A characterisation test: the values come from the seeded generator, so it
    pins *behaviour*. Sanity checks on the fixture: ``z`` sits at 1 g (2048
    counts), the local clock is 11:00 for a 10:00 UTC start under a +01:00
    offset, and each stream starts on its own ``timestampStart``.
    """
    session = fx.make_session_dict(block_s=1, min_block_s=0.5, n_files=1, seed=42)
    frames, metadata = adapt.adapt_subject([session])
    acc, eda, bvp = frames["accelerometer"], frames["eda"], frames["bvp"]

    assert list(acc.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert len(acc) == 64 and len(eda) == 4 and len(bvp) == 64
    assert acc["session_id"].unique().tolist() == ["ZZZ_101-001-20240123T1000"]
    assert acc["time"].iloc[:3].tolist() == [
        pd.Timestamp("2024-01-23 11:00:00.000000"),
        pd.Timestamp("2024-01-23 11:00:00.015625"),
        pd.Timestamp("2024-01-23 11:00:00.031250"),
    ]
    assert acc["time"].iloc[-1] == pd.Timestamp("2024-01-23 11:00:00.984375")
    # Counts [-247, -54, 2052] / [164, -105, 2056] / [92, 243, 2051] over 2048.
    np.testing.assert_allclose(acc["x"].iloc[:3], [-247 / 2048, 164 / 2048, 92 / 2048], rtol=0, atol=1e-12)
    np.testing.assert_allclose(acc["y"].iloc[:3], [-54 / 2048, -105 / 2048, 243 / 2048], rtol=0, atol=1e-12)
    np.testing.assert_allclose(acc["z"].iloc[:3], [2052 / 2048, 2056 / 2048, 2051 / 2048], rtol=0, atol=1e-12)
    # One temperature sample, held across every tick.
    assert acc["temperature"].nunique() == 1
    # EDA starts 376 ms before the accelerometer (its own timestampStart), BVP
    # 93 ms after; a 3.99999 Hz step rounds to 250000 or 250001 us.
    assert eda["time"].iloc[:2].tolist() == [
        pd.Timestamp("2024-01-23 10:59:59.624000"),
        pd.Timestamp("2024-01-23 10:59:59.874001"),
    ]
    assert bvp["time"].iloc[:2].tolist() == [
        pd.Timestamp("2024-01-23 11:00:00.093000"),
        pd.Timestamp("2024-01-23 11:00:00.108625"),
    ]

    sidecar = metadata["sessions"][0]
    assert sidecar == {
        "StartTime": "2024-01-23T11:00:00",
        "SamplingFrequency": 64.0,
        "AchievedSamplingFrequency": None,
        "TimeAxis": "reconstructed",
        "DeviceID": "X00001",
        "ReadErrors": None,
        "ManufacturersModelName": "EMBRACEPLUS",
        "RecordingTimezone": None,
        "UtcOffsetsS": [3600],
        "UtcOffsetDecrease": None,
        "accelRange": 16.0,
        "ScalePerCount": 1 / 2048,
        # -32768..32768 counts at 1/2048 g, as the file's imuParams declare them.
        "accel_rails_g": [-16.0, 16.0],
        "accel_lsb_g": 1 / 2048,
        "DeploymentId": "ZZZ_101-001-20240123T1000",
        "Code": "ZZZ_101",
        "ParticipantId": "0000-ZZZ_001",
        "Reconciliation": "matched",
        "NFiles": 1,
        "DurationHours": 0.0003,
        "NBlocksDropped": {"accelerometer": 0, "temperature": 0, "eda": 0, "bvp": 0},
        "NSamplesCollided": {"accelerometer": 0, "temperature": 0, "eda": 0, "bvp": 0},
        "StreamRatesHz": {
            "accelerometer": {"min": 63.99998, "median": 63.99998, "max": 63.99998, "n_blocks": 1},
            "temperature": {"min": 0.99999, "median": 0.99999, "max": 0.99999, "n_blocks": 1},
            "eda": {"min": 3.99999, "median": 3.99999, "max": 3.99999, "n_blocks": 1},
            "bvp": {"min": 64.0, "median": 64.0, "max": 64.0, "n_blocks": 1},
        },
        "StreamNominalRatesHz": {"accelerometer": 64.0, "temperature": 1.0, "eda": 4.0, "bvp": 64.0},
        "StreamEndOffsetsS": {"accelerometer": 0.0, "temperature": -0.487, "eda": -0.61, "bvp": 0.093},
        "FirmwareVersion": "4.24.3",
        "TemperatureResampling": {
            "method": "nearest_hold", "n_source": 1, "n_target": 64, "native_hz": None,
            "target_hz": 64.0, "n_clamped_head": 32, "n_clamped_tail": 32, "max_hold_s": None,
        },
        "EdaSamplingFrequency": 4.0,
        "BvpSamplingFrequency": 64.0,
        # The bvp values are negated, and the sidecar says so.
        "BvpSign": -1.0,
        "EdaTemperatureResampling": {
            "method": "nearest_hold", "n_source": 1, "n_target": 4, "native_hz": None,
            "target_hz": pytest.approx(4.0, abs=1e-4), "n_clamped_head": 4, "n_clamped_tail": 0,
            "max_hold_s": None,
        },
        "EmptyStreams": [],
        "Refused": None,
    }
    assert {k: v for k, v in metadata.items() if k != "sessions"} == {
        "n_sessions_refused": 0,
        "dataset_acronym": "study_eplus",
        "device_model": "EMBRACEPLUS",
        "source": "study_eplus_EMBRACEPLUS",
        "participant_id": "0000-ZZZ_001",
        "sampling_frequency_by_session": {"ZZZ_101-001-20240123T1000": 64.0},
        "time_axis": "reconstructed",
        "temperature_kind": "skin",
        "accel_range_g": 16.0,
        "accel_rails_g": [-16.0, 16.0],
        "accel_lsb_g": 1 / 2048,
        "timezone": None,
        "utc_offsets_s": [3600],
        "read_errors": None,
        "stream_sampling_frequency": {"accelerometer": 64.0, "eda": 4.0, "bvp": 64.0},
        "no_sample_reasons": {},
    }
