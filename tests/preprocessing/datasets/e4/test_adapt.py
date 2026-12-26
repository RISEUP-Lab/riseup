"""Unit tests for the E4 adapter's pure half.

Every test here runs with ``data/E4/`` unreachable. That is the property the
fetch/adapt split exists to buy, and these tests are what prove it holds.
"""

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.datasets.e4 import adapt
from riseup.preprocessing.datasets.e4 import fetch
from riseup.preprocessing.provenance import ParticipantRefused

from . import _fixtures as fx


# --- the property the split exists for --------------------------------------


def test_adapt_runs_with_no_e4_file_present(tmp_path, monkeypatch):
    # The acceptance criterion for the fetch/adapt split: adapt() must be
    # callable with no filesystem, no credentials, no network. Run it from an
    # empty cwd so even a relative "data/E4" would not resolve.
    monkeypatch.chdir(tmp_path)
    signal, metadata = adapt.adapt_subject([fx.make_session_dict(n_acc=100)])
    assert len(signal) == 100
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert metadata["source"] == "study_e4_E4"


def _module_imports(module) -> set[str]:
    """Top-level package name of every import in a module's source.

    Copied verbatim from ``tests/preprocessing/datasets/axivity/test_adapt.py``,
    including the ``else`` branch below -- do not simplify it away.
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
                # `from ... import fetch` -- a package-relative import with no
                # module part, which used to be invisible here and so made this
                # guard silently skippable by writing the import that way.
                imported |= {a.name.split(".")[0] for a in node.names}
    return imported


def test_adapt_module_imports_nothing_that_does_io():
    # A structural guard on the same property, checked against adapt.py's real
    # import list rather than its source text -- the module legitimately
    # *mentions* fetch in prose, so a substring scan would fire on its docstring.
    #
    # `provenance` and `rawsignal` are allowed, and narrowly: both are sibling
    # modules of pure declarations, and the ICL suite already pins that each
    # imports nothing at all. `timebase` is allowed for one name, `align_to_grid`
    # -- the nearest-sample hold moved there when the EmbracePlus adapter came
    # to need the identical operation, and `timebase` itself touches nothing but
    # numpy, pandas and the standard library's zoneinfo. Anything else appearing
    # here is a real finding; this set is not a place to add names to make a
    # failure go away.
    assert _module_imports(adapt) == {
        "warnings",
        "numpy",
        "pandas",
        "provenance",
        "rawsignal",
        "timebase",
    }, f"adapt.py must stay pure; it imports {sorted(_module_imports(adapt))}"


def test_adapt_does_not_import_its_own_fetch():
    # The specific failure the guard above exists to catch, spelled out: fetch
    # reads parquet, CSVs and a dataset description, so importing it would make
    # every adapt test depend on a filesystem.
    source = pathlib.Path(adapt.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").endswith("fetch")


# --- units ------------------------------------------------------------------


def _with_eda(session: dict, n_samples: int) -> dict:
    session["streams"]["EDA"] = {
        "t0_unix": session["streams"]["ACC"]["t0_unix"],
        "fs": fx.EDA_HZ,
        "values": fx.make_eda(n_samples) if n_samples else np.zeros(0),
        "n_samples": n_samples,
    }
    return session


def test_a_stream_one_session_lacks_is_kept_for_the_sessions_that_carry_it():
    # A header-only EDA.csv in one deployment must not drop the stream for the
    # whole participant: extract_epochs would then raise, and every
    # deployment's accelerometer output would go with it. The stream stays for
    # the sessions that have it; the empty one is named on its own sidecar and
    # warned about, and its channels stay null downstream.
    first = _with_eda(fx.make_session_dict(session_id="1000001", n_acc=64, seed=1), 8)
    second = _with_eda(
        fx.make_session_dict(session_id="1000002", n_acc=64, seed=2, t0_unix=fx.DEFAULT_T0_UNIX + 86400),
        0,
    )
    with pytest.warns(UserWarning, match="carry no 'eda' samples"):
        frames, metadata = adapt.adapt_subject([first, second])

    assert set(frames) == {"accelerometer", "eda"}
    assert frames["eda"]["session_id"].unique().tolist() == ["1000001"]
    assert len(frames["eda"]) == 8
    assert metadata["sessions"][0]["EmptyStreams"] == []
    assert metadata["sessions"][1]["EmptyStreams"] == ["EDA"]
    # The accelerometer frame is untouched by the missing stream.
    assert frames["accelerometer"]["session_id"].nunique() == 2


def test_the_sidecar_carries_no_study_exclusion_flag():
    # Exclusion is the participants file's job: a session the study excluded
    # is not listed, so the adapter never sees one and records nothing about it.
    assert "Discard" not in adapt.derive_metadata(fx.make_session_dict())


def test_acc_integers_are_converted_from_sixty_fourths_of_a_g():
    # THE most consequential line in the adapter. metrics.enmo subtracts
    # exactly 1.0 g and van Hees calibration's sphere criterion is meaningless
    # off-scale, so an unconverted count would break both silently rather than
    # loudly.
    session = fx.make_session_dict(n_acc=4, seed=3)
    raw_counts = session["streams"]["ACC"]["values"]
    signal = adapt.adapt_session(session)["signal"]
    np.testing.assert_allclose(
        signal[["x", "y", "z"]].to_numpy(), raw_counts / 64.0, rtol=0, atol=0
    )
    # The fixture is a device lying still, so |a| is gravity.
    magnitude = np.linalg.norm(signal[["x", "y", "z"]].to_numpy(), axis=1)
    assert magnitude.min() > 0.9 and magnitude.max() < 1.1


def test_the_declared_range_is_the_devices_fixed_two_g():
    # Supplied by the adapter, not read: no E4 file records it, and without it
    # _raw_signal_qc reports its magnitude bound as "not run" rather than
    # computing sqrt(3) * accel_range_g.
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["accel_range_g"] == 2.0


def test_the_rails_are_the_8_bit_readings_extreme_counts_not_plus_minus_two_g():
    # -128..+127 counts at 64 per g: the positive rail is +1.984 g, one count
    # short of the nominal +2 g, and a saturation test at +/-2 g never sees it.
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["accel_rails_g"] == [-2.0, 127 / 64]
    assert metadata["accel_lsb_g"] == 1 / 64


def test_a_count_at_either_rail_converts_to_exactly_that_rail():
    # What the declaration is for: an axis stuck at +127 or -128 counts reads,
    # after the conversion, as a value qc.flag_at_rails flags.
    from riseup.preprocessing import qc

    session = fx.make_session_dict(n_acc=4)
    session["streams"]["ACC"]["values"] = np.array(
        [[0.0, 0.0, 127.0], [-128.0, 0.0, 64.0], [0.0, 126.0, 64.0], [-127.0, 0.0, 64.0]]
    )
    signal, metadata = adapt.adapt_subject([session])
    accel = signal[["x", "y", "z"]].to_numpy()
    at_rail = qc.flag_at_rails(accel, metadata["accel_rails_g"], metadata["accel_lsb_g"]).any(axis=1)
    assert at_rail.tolist() == [True, True, False, False]


# --- the reconstructed time axis --------------------------------------------


def test_the_time_axis_is_declared_reconstructed_not_recorded():
    # E4 CSVs carry no time column at all, so the axis is the only record of
    # time that exists. Declaring it on the metadata is what keeps that
    # distinction visible downstream instead of buried in a comment.
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["time_axis"] == "reconstructed"


@pytest.mark.parametrize("fs, step_ns", [(32.0, 31_250_000), (64.0, 15_625_000), (4.0, 250_000_000)])
def test_every_e4_rate_gives_an_exact_integer_nanosecond_step(fs, step_ns):
    # Reduces over ALL samples, never just the endpoints, because a reconstructed
    # grid is exact at both ends by construction, so an endpoint-only check cannot fail even when the axis is
    # wrong in the middle -- which is exactly how an earlier axis bug survived review.
    time = adapt.build_time_axis(fx.DEFAULT_T0_UNIX, 1000, fs, "Europe/Berlin")
    steps = np.diff(time.astype("int64"))
    assert set(np.unique(steps).tolist()) == {step_ns}


def test_a_rate_that_does_not_divide_a_second_is_refused():
    # An inexact step would accumulate over the ~5.3 M samples of a 46 h
    # session. Every real E4 rate divides 10^9, so this means the file's second
    # row is not a rate this adapter understands.
    with pytest.raises(ValueError, match="whole nanoseconds"):
        adapt.build_time_axis(fx.DEFAULT_T0_UNIX, 10, 3.0, "Europe/Berlin")


def test_the_axis_is_built_in_utc_so_a_dst_spring_forward_is_correct():
    # The bug this ordering prevents: doing the arithmetic in naive local time
    # leaves no gap here, and every sample after the transition is an hour
    # wrong. A recording in a zone with daylight saving can span this transition.
    t0 = pd.Timestamp("2022-03-27 01:59:00", tz="Europe/Berlin").timestamp()
    time = adapt.build_time_axis(t0, 4 * 120, 4.0, "Europe/Berlin")
    jumps = np.diff(time.astype("int64"))
    # Exactly one non-uniform step, of exactly one hour: the wall clock's own.
    assert (jumps == 250_000_000).sum() == len(jumps) - 1
    assert jumps.max() == 250_000_000 + 3_600 * 10**9
    assert str(time[0])[:19] == "2022-03-27T01:59:00"


def test_a_dst_fall_back_is_refused_rather_than_silently_duplicating_an_hour():
    # An autumn transition repeats the local hour, so the naive axis goes
    # backwards and an hour of samples carries duplicate timestamps. Left
    # alone, that surfaces as assert_canonical_epochs rejecting non-unique
    # keys, several stages from the cause. A fall-back inside a two-day session
    # is rare, which is precisely why this is pinned.
    t0 = pd.Timestamp("2022-10-30 00:00", tz="Europe/Berlin").timestamp()
    with pytest.raises(ParticipantRefused, match="goes backwards"):
        adapt.build_time_axis(t0, 4 * 3600 * 6, 4.0, "Europe/Berlin")


def test_a_session_with_no_timezone_is_refused_not_defaulted_to_utc():
    # Defaulting would shift every epoch by an hour or two without saying so.
    with pytest.raises(ValueError, match="cannot be expressed in naive local time") as caught:
        adapt.adapt_subject([fx.make_session_dict(timezone=None)])
    # The refusal names the column the pathway reads (fetch.REQUIRED_COLUMNS).
    assert "timezone" in fetch.REQUIRED_COLUMNS and "(column 'timezone')" in str(caught.value)


# --- temperature onto the accelerometer grid ---------------------------------


def test_temperature_is_held_never_interpolated():
    # A hold only ever repeats a reading the device took; interpolation would
    # manufacture ones it did not. Every output value must therefore be one of
    # the inputs.
    session = fx.make_session_dict(n_acc=64, n_temp=8)
    signal = adapt.adapt_session(session)["signal"]
    source = set(session["streams"]["TEMP"]["values"].tolist())
    assert set(signal["temperature"].tolist()) <= source


def test_the_temperature_alignment_reports_what_it_did():
    # The operation is recorded rather than inferred -- an upsample nobody can
    # see is the "absence looks like data" failure in another costume.
    session = fx.make_session_dict(n_acc=64, n_temp=8)
    resampling = adapt.adapt_session(session)["sidecar"]["TemperatureResampling"]
    assert resampling["method"] == "nearest_hold"
    assert resampling["n_source"] == 8
    assert resampling["n_target"] == 64
    assert resampling["native_hz"] == pytest.approx(4.0)
    assert resampling["target_hz"] == pytest.approx(32.0)


def test_targets_past_the_end_of_the_temperature_stream_are_clamped_and_counted():
    # Real E4 streams do not end together -- tens of seconds apart. A
    # null tail would be worse than a clamped one: qc.flag_out_of_range scores
    # NaN as *in* range, so a half-missing channel would read perfectly clean.
    session = fx.make_session_dict(n_acc=64, n_temp=4)  # TEMP ends early
    result = adapt.adapt_session(session)
    assert result["sidecar"]["TemperatureResampling"]["n_clamped_tail"] > 0
    assert result["signal"]["temperature"].notna().all()


def test_a_session_with_no_temperature_adapts_to_five_columns():
    # The channel is optional; its absence must be a missing column, never an
    # all-null one that reads downstream as present.
    signal = adapt.adapt_session(fx.make_session_dict(with_temperature=False))["signal"]
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z"]


def test_a_session_without_temperature_leaves_the_others_their_own():
    # A session's temperature is its own file's: the session that has none is
    # padded with NaN, which the pipeline reads as no temperature for that
    # session alone (sensors_extraction._session_signal).
    sessions = [
        fx.make_session_dict(session_id="1000001", n_acc=32, with_temperature=True),
        fx.make_session_dict(
            session_id="1000002", n_acc=32, with_temperature=False,
            t0_unix=fx.DEFAULT_T0_UNIX + 86400,
        ),
    ]
    signal, _ = adapt.adapt_subject(sessions)
    temperature = signal.set_index("session_id")["temperature"]
    assert temperature.loc["1000001"].notna().all()
    assert temperature.loc["1000002"].isna().all()


@pytest.mark.parametrize("stream, words, key", [
    (None, "no TEMP.csv", "MissingStreams"),
    ({"t0_unix": fx.DEFAULT_T0_UNIX, "fs": 4.0, "values": np.empty(0), "n_samples": 0},
     "TEMP.csv holds no samples", "EmptyStreams"),
    # An empty file (0 bytes), which states no start and no rate either (fetch.read_stream).
    ({"t0_unix": None, "fs": None, "values": np.empty(0), "n_samples": 0},
     "TEMP.csv holds no samples", "EmptyStreams"),
])
def test_a_missing_or_empty_temperature_file_is_named_and_warned_of(stream, words, key):
    session = fx.make_session_dict(with_temperature=False)
    session["streams"]["TEMP"] = stream
    label = f"{session['participant_id']}/{session['session_id']}"
    with pytest.warns(UserWarning, match=f"^{label}: {words}, so the session has no temperature.$"):
        adapted = adapt.adapt_session(session)
    assert "temperature" not in adapted["signal"].columns
    assert adapted["sidecar"][key] == ["TEMP"]
    assert adapted["sidecar"]["StreamEndOffsetsS"]["TEMP"] is None


# --- multi-session aggregation ----------------------------------------------


def test_sessions_are_time_ordered_but_keep_their_own_marker():
    # A participant may have several sessions, weeks apart and possibly
    # on different hardware. Ordering is presentational; the session marker is
    # what the pipeline groups on, because calibration fits one sphere per
    # deployment.
    later = fx.make_session_dict(
        session_id="1000002", n_acc=32, t0_unix=fx.DEFAULT_T0_UNIX + 20 * 86400
    )
    earlier = fx.make_session_dict(session_id="1000001", n_acc=32)
    # Input deliberately reversed: order must not matter.
    signal, _ = adapt.adapt_subject([later, earlier])
    assert signal["time"].is_monotonic_increasing
    assert signal["session_id"].iloc[0] == "1000001"
    assert signal["session_id"].iloc[-1] == "1000002"
    assert set(signal["session_id"]) == {"1000001", "1000002"}


def test_the_gap_between_sessions_stays_a_gap():
    # Never filled: absence must remain visible in
    # the time axis itself.
    sessions = [
        fx.make_session_dict(session_id="1000001", n_acc=32),
        fx.make_session_dict(
            session_id="1000002", n_acc=32, t0_unix=fx.DEFAULT_T0_UNIX + 20 * 86400
        ),
    ]
    signal, _ = adapt.adapt_subject(sessions)
    assert signal["time"].diff().max() > pd.Timedelta(days=19)


def test_sessions_in_different_timezones_keep_their_own_local_clocks():
    # Sessions of one participant may declare different zones: each session is
    # localised in its own zone, and the participant has none.
    sessions = [
        fx.make_session_dict(session_id="1000001", n_acc=8, timezone="Europe/London"),
        fx.make_session_dict(
            session_id="1000002", n_acc=8, timezone="Europe/Berlin",
            t0_unix=fx.DEFAULT_T0_UNIX + 86400,
        ),
    ]
    signal, metadata = adapt.adapt_subject(sessions)
    assert metadata["timezone"] is None
    first = pd.Timestamp(signal[signal["session_id"] == "1000001"]["time"].iloc[0])
    second = pd.Timestamp(signal[signal["session_id"] == "1000002"]["time"].iloc[0])
    utc = pd.Timestamp(fx.DEFAULT_T0_UNIX, unit="s")
    assert first == utc + pd.Timedelta(hours=1)
    assert second == utc + pd.Timedelta(days=1, hours=2)


def test_adapting_no_sessions_raises():
    with pytest.raises(ValueError, match="no sessions to adapt"):
        adapt.adapt_subject([])


def test_an_empty_acc_stream_is_reported_not_emitted_as_zero_rows():
    # Zero rows would read downstream as a participant who wore nothing, which
    # is a different claim from "this file has no samples".
    with pytest.raises(ValueError, match="ACC.csv holds no samples"):
        adapt.adapt_session(fx.make_session_dict(n_acc=0, with_temperature=False))


# --- source ------------------------------------------------------------------


def test_source_is_composed_by_the_dataset_not_the_caller():
    _, metadata = adapt.adapt_subject([fx.make_session_dict()])
    assert metadata["source"] == "study_e4_E4"
    assert metadata["dataset_acronym"] == "study_e4"
    assert metadata["device_model"] == "E4"


def test_a_root_with_no_acronym_yields_no_source():
    # extract_epochs raises on this rather than stamping a placeholder: a
    # provenance nobody can follow back must surface as an error.
    _, metadata = adapt.adapt_subject([fx.make_session_dict(dataset_acronym=None)])
    assert metadata["source"] is None


# --- golden fixture ----------------------------------------------------------


def test_golden_fixture_exact_output():
    """A pinned synthetic input -> the exact expected raw signal table.

    A characterisation test: the values come from the seeded generator, so this
    pins *behaviour*, not independently-derived truth. What it buys is that any
    change to unit conversion, channel selection, ordering, time-axis handling
    or metadata derivation moves these numbers and has to be acknowledged --
    which is what makes the adapter safe to modify for someone who has never
    seen the cohort. Regenerate deliberately when behaviour is meant to change;
    never by pasting whatever the code now produces.

    Sanity check on the fixture itself: ``z`` sits at 1 g +/- 0.03 (64 +/- 2
    counts), i.e. a device lying still with gravity on its z axis, and the
    timestamps are 2021-09-27 13:30 **local Berlin** for a UTC ``t0`` of
    11:30 -- the +02:00 summer offset, which is the whole reason the axis is
    built in UTC first.
    """
    session = fx.make_session_dict(n_acc=5, n_temp=2, seed=42)
    signal, metadata = adapt.adapt_subject([session])

    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert signal["session_id"].tolist() == ["1000003"] * 5
    assert signal["time"].tolist() == [
        pd.Timestamp("2021-09-27 13:30:00.000000"),
        pd.Timestamp("2021-09-27 13:30:00.031250"),
        pd.Timestamp("2021-09-27 13:30:00.062500"),
        pd.Timestamp("2021-09-27 13:30:00.093750"),
        pd.Timestamp("2021-09-27 13:30:00.125000"),
    ]
    # Values pinned from the seeded generator; regenerate deliberately, never
    # by pasting whatever the code now produces.
    # Derived from the definitions, not read off the adapter: the generator
    # emits the integer counts [-4, 2, 1, -1, -1] / [3, -4, 2, -3, -4] /
    # [64, 66, 65, 65, 65], and the conversion is exactly count / 64.
    np.testing.assert_allclose(
        signal["x"].to_numpy(),
        [-0.0625, 0.03125, 0.015625, -0.015625, -0.015625],
        rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        signal["y"].to_numpy(),
        [0.046875, -0.0625, 0.03125, -0.046875, -0.0625],
        rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        signal["z"].to_numpy(),
        [1.0, 1.03125, 1.015625, 1.015625, 1.015625],
        rtol=0, atol=1e-12,
    )
    # Two TEMP samples (32.0 at t=0.00 s, 32.01 at t=0.25 s) held across five
    # ACC ticks at 0.000/.031/.062/.094/.125 s. All five are nearer the first
    # sample -- .125 s is exactly halfway, and a tie goes to the EARLIER one,
    # which is the hold rather than a look-ahead. So the held value is 32.0
    # throughout, and 32.01 never appears: that is the hold working, not a
    # dropped sample.
    np.testing.assert_allclose(
        signal["temperature"].to_numpy(),
        [32.0, 32.0, 32.0, 32.0, 32.0],
        rtol=0, atol=1e-12,
    )

    assert metadata == {
        "sessions": [
            {
                "StartTime": "2021-09-27T13:30:00",
                "SamplingFrequency": 32.0,
                "AchievedSamplingFrequency": None,
                "TimeAxis": "reconstructed",
                "DeviceID": "X00000",
                "ReadErrors": None,
                "ManufacturersModelName": "E4",
                "RecordingTimezone": "Europe/Berlin",
                "accelRange": 2.0,
                "SessionCode": "1000003",
                "ParticipantId": "ZZZ_055",
                "DurationHours": 0.0,
                "StreamEndOffsetsS": {"ACC": 0.0, "TEMP": 0.344},
                "TemperatureResampling": {
                    "method": "nearest_hold",
                    "n_source": 2,
                    "n_target": 5,
                    "native_hz": 4.0,
                    "target_hz": 32.0,
                    "n_clamped_head": 0,
                    "n_clamped_tail": 0,
                    "max_hold_s": 0.25,
                },
                # None rather than absent: this in-memory fixture builds no EDA
                # or BVP stream, and "the stream was not read" is a different
                # statement from "the stream ran at 0 Hz".
                "EdaSamplingFrequency": None,
                "BvpSamplingFrequency": None,
                "EdaTemperatureResampling": None,
                # Streams read and found header-only; none here.
                "EmptyStreams": [],
                # Streams asked for whose file is missing; none here.
                "MissingStreams": [],
            }
        ],
        "dataset_acronym": "study_e4",
        "device_model": "E4",
        "source": "study_e4_E4",
        "participant_id": "ZZZ_055",
        "sampling_frequency_by_session": {"1000003": 32.0},
        "time_axis": "reconstructed",
        "temperature_kind": "skin",
        "accel_range_g": 2.0,
        "accel_rails_g": [-2.0, 1.984375],
        "accel_lsb_g": 0.015625,
        "timezone": "Europe/Berlin",
        "read_errors": None,
        # Only the accelerometer here, for the same reason: the per-modality
        # summary. What resample_hz="nominal" grids onto is the per-session ACC
        # rate above.
        "stream_sampling_frequency": {"accelerometer": 32.0},
        # No session lacks a file or a sample of a stream it was asked for.
        "no_sample_reasons": {},
    }
