"""Unit tests for the Axivity adapter -- fetch (I/O) and adapt (pure).

The adapt tests use only ``synthetic.py``, so they run with no ``.cwa`` file
present anywhere. That is the property the fetch/adapt split exists to buy, and
these tests are what prove it holds.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.datasets.axivity import adapt, fetch, synthetic
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.preprocessing.sensors.accelerometer import readers


# --- the property the split exists for --------------------------------------


def test_adapt_runs_with_no_device_file_present(tmp_path, monkeypatch):
    # The acceptance criterion for the fetch/adapt split: adapt() must be
    # callable with no filesystem, no credentials, no network. Run it from an
    # empty cwd with the real data root made unreachable.
    monkeypatch.chdir(tmp_path)
    signal, metadata = adapt.adapt_subject(synthetic.make_subject(n_samples=100))
    assert len(signal) == 100
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert metadata["sampling_frequency_by_session"] == {None: synthetic.DEFAULT_SAMPLE_RATE_HZ}


def _module_imports(module) -> set[str]:
    """Top-level package name of every import in a module's source."""
    import ast
    import pathlib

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
                # module part. This used to be invisible here, which made the
                # guard below silently skippable by writing the import in that
                # form. Found while wiring rawsignal.py in; the names are the
                # imported symbols themselves.
                imported |= {a.name.split(".")[0] for a in node.names}
    return imported


def test_adapt_module_imports_nothing_that_does_io():
    # A structural guard on the same property, checked against adapt.py's real
    # import list rather than its source text -- the module legitimately
    # *mentions* fetch and the reader registry in prose, so a substring scan
    # would fire on its own docstring.
    #
    # `provenance` and `rawsignal` are allowed, and the allowance is narrow on
    # purpose: both are sibling modules of pure declarations -- compose_source's
    # string logic, and the raw signal table's column names -- and the tests
    # below pin that each stays stdlib-only. Anything else appearing here is a
    # real finding; this list is not a place to add names to make a failure go
    # away.
    assert _module_imports(adapt) == {
        "warnings",
        "numpy",
        "pandas",
        "provenance",
        "rawsignal",
    }, (
        f"adapt.py must stay pure; it imports {sorted(_module_imports(adapt))}"
    )


def test_the_shared_rawsignal_module_imports_nothing():
    # The other half of the allowance above. rawsignal.py declares the raw
    # signal table's column contract -- the names adapt.py writes and
    # sensors_extraction.py reads. It is imported by every raw-sensor adapter,
    # so it has to be at least as pure as the purest of them, which means
    # importing nothing at all.
    from riseup.preprocessing import rawsignal

    assert _module_imports(rawsignal) == set(), (
        f"rawsignal.py must import nothing; it imports "
        f"{sorted(_module_imports(rawsignal))}"
    )


def test_the_shared_provenance_module_is_stdlib_only():
    # The half of the guard above that keeps the `provenance` allowance honest.
    # compose_source is reached from adapt.py, which must stay importable and
    # testable with no data access and no optional extras, so its new home has
    # to be at least as pure as the module that re-exports it.
    from riseup.preprocessing import provenance

    assert _module_imports(provenance) == set(), (
        f"provenance.py must import nothing; it imports "
        f"{sorted(_module_imports(provenance))}"
    )


# --- golden fixture ---------------------------------------------------------


def test_golden_fixture_exact_output():
    """A pinned synthetic input -> the exact expected raw signal table.

    A characterisation test: the values come from the seeded generator, so
    this pins *behaviour*, not independently-derived truth. What it buys is
    that any change to channel selection, ordering, time-axis handling or
    metadata derivation moves these numbers and has to be acknowledged --
    which is what makes the adapter safe to modify for someone who has never
    seen the cohort. Regenerate deliberately when behaviour is meant to
    change; never by pasting whatever the code now produces.

    Sanity check on the fixture itself: ``z`` sits at 1 g +/- 0.02, i.e. a
    device lying still with gravity on its z axis.
    """
    sessions = synthetic.make_subject(n_samples=5, sample_rate_hz=10.0, seed=42)
    signal, metadata = adapt.adapt_subject(sessions)

    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    # A single-session subject uses ICL's flat layout, which has no session
    # concept at all -- so the marker is <NA>, and extract_epochs reads that as
    # the one group it is. Not a placeholder: nothing was measured and lost.
    assert signal["session_id"].isna().all()
    assert signal["time"].tolist() == [
        pd.Timestamp("2026-01-01 00:00:00.0"),
        pd.Timestamp("2026-01-01 00:00:00.1"),
        pd.Timestamp("2026-01-01 00:00:00.2"),
        pd.Timestamp("2026-01-01 00:00:00.3"),
        pd.Timestamp("2026-01-01 00:00:00.4"),
    ]
    # Values pinned from the seeded generator; regenerate deliberately, never
    # by pasting whatever the code now produces.
    np.testing.assert_allclose(
        signal["z"].to_numpy(),
        [
            1.0043969898743141,
            1.0238889596771448,
            1.0003301534878062,
            0.9856362060348401,
            1.0023375467112603,
        ],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        signal["temperature"].to_numpy(),
        [30.0, 30.191341716182546, 30.353553390593273, 30.461939766255643, 30.5],
        rtol=0,
        atol=1e-12,
    )
    assert metadata == {
        "sessions": [
            {
                **synthetic.DEFAULT_SIDECAR,
                "StartTime": "2026-01-01T00:00:00",
                "SamplingFrequency": 10.0,
                "AchievedSamplingFrequency": 10.0,
                "TimeAxis": "recorded",
                "DeviceID": synthetic.DEFAULT_DEVICE_ID,
                "ReadErrors": 0,
                "TemperatureConversion": "raw * 75 / 256 - 50",
                # An AX6 at +/-8 g, as synthetic.DEFAULT_ACCEL_STORAGE reads.
                "accel_rails_g": [-8.0, 32767 / 4096],
                "accel_lsb_g": 1 / 4096,
            }
        ],
        "sampling_frequency_by_session": {None: 10.0},
        "time_axis": "recorded",
        "temperature_kind": "device",
        "accel_range_g": 8.0,
        "accel_rails_g": [-8.0, 32767 / 4096],
        "accel_lsb_g": 1 / 4096,
        "timezone": "Europe/London",
        "read_errors": 0,
        "temperature_conversion": "raw * 75 / 256 - 50",
        # Composed by the pure half from the root's Acronym and the session's
        # ManufacturersModelName, so `source` is a fact about the dataset
        # rather than a string the caller had to remember to pass.
        "dataset_acronym": "icl",
        "device_model": "AX6",
        "source": "icl_AX6",
    }


# --- the channel contract ---------------------------------------------------


def test_channels_outside_the_contract_are_dropped_with_a_warning():
    # An unexpected channel is dropped visibly rather than silently carried
    # along.
    session = synthetic.make_session(n_samples=10)
    session["data"]["gyro_x"] = 1.0
    with pytest.warns(UserWarning, match=r"dropping columns .*\['gyro_x'\]"):
        result = adapt.adapt_session(session)
    assert "gyro_x" not in result["signal"].columns


def test_the_expected_light_channel_is_dropped_silently():
    # Real Axivity files carry `light` on every read, so warning about it
    # named the same expected channel on every subject of every run.
    session = synthetic.make_session(n_samples=10)
    session["data"]["light"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = adapt.adapt_session(session)
    assert "light" not in result["signal"].columns


def test_a_device_without_temperature_adapts_cleanly():
    # ActiGraph .gt3x records no temperature. The adapter must produce a
    # 4-column table rather than inventing a null channel.
    session = synthetic.make_session(n_samples=10, with_temperature=False)
    signal = adapt.adapt_session(session)["signal"]
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z"]


def test_channel_order_follows_the_contract_not_the_reader():
    session = synthetic.make_session(n_samples=5)
    session["data"] = session["data"][["temperature", "z", "y", "x"]]
    signal = adapt.adapt_session(session)["signal"]
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]


# --- memory: the table is the same, made with less at once -------------------


def _as_read(n: int, session_id: str | None) -> dict:
    """A session shaped as ``cwa_reader.read_cwa`` returns it: one float32 block of four channels on a
    ``DatetimeIndex``, at 100 Hz."""
    values = np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32)
    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=n, freq="10ms"), name="time")
    data = pd.DataFrame(values, index=index, columns=["x", "y", "z", "temperature"], copy=False)
    return {"data": data, "info": {"SampleRate": 100.0}, "sidecar": {}, "session_id": session_id}


@pytest.mark.parametrize("session_id", ["ses-001", None])
def test_the_signal_table_is_the_one_the_former_construction_made(session_id):
    """The session column is filled in place and put in before the time column; the table is exactly the one the
    former lines made (a list of ``n`` references, the time column inserted first)."""
    session = _as_read(10_000, session_id)
    data = session["data"]
    former = data[list(adapt.KNOWN_CHANNELS)].reset_index(drop=True)
    former.insert(0, adapt.TIME_COLUMN, data.index.to_numpy(dtype="datetime64[ns]"))
    former.insert(1, adapt.SESSION_COLUMN, pd.array([session_id] * len(former), dtype="string"))
    pd.testing.assert_frame_equal(adapt.adapt_session(session)["signal"], former, check_exact=True)


def test_adapting_a_session_holds_no_more_than_the_read_and_the_table_at_once():
    """The dashboard's Raw signal reads a whole ``.cwa`` and adapts it, the reader's frame held until the adapter
    returns. The table it makes is 32 bytes a sample (time 8, the session's reference 8, four float32 channels 16);
    built from a list, the session column cost two more references a sample on the way, 48 above the read."""
    import gc
    import tracemalloc

    n = 1_000_000
    session = _as_read(n, "ses-001")
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        signal = adapt.adapt_session(session)["signal"]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(signal) == n
    assert (peak - before) / n <= 36, f"{(peak - before) / n:.1f} bytes a sample above the read"


# --- the time axis ----------------------------------------------------------


def test_time_axis_is_the_recorded_index_not_a_reconstruction():
    # A real Axivity's sampling interval wanders, so a uniform grid rebuilt
    # from a scalar rate is exact at both endpoints and wrong in between --
    # which is why any test of a time axis must reduce over ALL samples.
    session = synthetic.make_session(n_samples=500, jitter_s=0.004, seed=7)
    recorded = session["data"].index.to_numpy(dtype="datetime64[ns]")
    signal = adapt.adapt_session(session)["signal"]
    np.testing.assert_array_equal(signal["time"].to_numpy(), recorded)

    reconstructed = pd.date_range(
        recorded[0], periods=500, freq=pd.Timedelta(seconds=1 / 12.5)
    ).to_numpy()
    assert not np.array_equal(signal["time"].to_numpy(), reconstructed)


def test_time_axis_is_always_declared_recorded():
    meta = adapt.derive_metadata(**{
        k: synthetic.make_session(n_samples=10)[k] for k in ("data", "info")
    })
    assert meta["TimeAxis"] == "recorded"


def test_nominal_and_achieved_rates_are_reported_separately():
    # SamplingFrequency is the device's configured rate (what resampling.py
    # targets); the achieved rate is provenance only.
    session = synthetic.make_session(n_samples=200, sample_rate_hz=12.5, jitter_s=0.01, seed=3)
    meta = adapt.derive_metadata(session["data"], session["info"])
    assert meta["SamplingFrequency"] == 12.5
    assert meta["AchievedSamplingFrequency"] != 12.5


def test_derive_metadata_rejects_an_empty_frame():
    session = synthetic.make_session(n_samples=10)
    with pytest.raises(ValueError, match="empty signal frame"):
        adapt.derive_metadata(session["data"].iloc[0:0], session["info"])


# --- metadata reconciliation ------------------------------------------------


def test_device_value_wins_and_the_conflict_is_announced():
    with pytest.warns(UserWarning, match="metadata conflict for 'SamplingFrequency'"):
        merged = adapt.reconcile_metadata(
            {"SamplingFrequency": 12.5}, {"SamplingFrequency": 100.0, "WearSite": "wrist"}
        )
    assert merged["SamplingFrequency"] == 12.5
    assert merged["WearSite"] == "wrist"


def test_agreeing_values_do_not_warn(recwarn):
    adapt.reconcile_metadata({"SamplingFrequency": 12.5}, {"SamplingFrequency": 12.5})
    assert not [w for w in recwarn if "metadata conflict" in str(w.message)]


# --- multi-session aggregation ----------------------------------------------


def test_sessions_are_merged_in_time_order_but_keep_their_marker():
    # Ordered together, processed apart. The table reads as one time-ordered
    # series per person, and every row still says which deployment it came
    # from -- because extract_epochs groups on that column and runs
    # calibration, non-wear, epoching and sleep detection once per session.
    #
    # Pooling a subject's sessions into one continuous recording before the
    # pipeline saw them would silently fit a single van Hees calibration
    # sphere across deployments weeks apart, and on the E4 across different
    # device serials.
    sessions = synthetic.make_subject(n_sessions=3, n_samples=20, gap_hours=24)
    signal, metadata = adapt.adapt_subject(list(reversed(sessions)))  # order must not matter
    assert len(signal) == 60
    assert signal["time"].is_monotonic_increasing
    assert list(signal["session_id"].unique()) == ["ses-001", "ses-002", "ses-003"]
    assert len(metadata["sessions"]) == 3


def test_a_gap_between_sessions_shows_up_as_a_gap_in_time():
    signal, _ = adapt.adapt_subject(
        synthetic.make_subject(n_sessions=2, n_samples=10, gap_hours=48)
    )
    gaps = signal["time"].diff().dropna()
    assert gaps.max() > pd.Timedelta(hours=47)


def test_sessions_that_disagree_on_timezone_report_none():
    # "One value across every session, or nothing." Silently picking one would
    # be worse than reporting none -- disagreement is exactly the
    # mid-recording zone change timebase.py does not model.
    sessions = [
        synthetic.make_session(n_samples=10),
        synthetic.make_session(
            n_samples=10,
            start="2026-01-02",
            sidecar={**synthetic.DEFAULT_SIDECAR, "RecordingTimezone": "America/New_York"},
        ),
    ]
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["timezone"] is None


def test_each_session_keeps_its_own_sampling_rate():
    # The rate is NOT reduced to one subject-level value: a person may wear the
    # device at 100 Hz in one deployment and 12.5 Hz in the next, and the
    # pipeline re-grids each session at its own rate. A subject-level summary
    # would be None exactly for these subjects.
    sessions = [
        synthetic.make_session(n_samples=10, sample_rate_hz=100.0, session_id="ses-001"),
        synthetic.make_session(
            n_samples=10, sample_rate_hz=12.5, start="2026-01-02", session_id="ses-002"
        ),
    ]
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["sampling_frequency_by_session"] == {"ses-001": 100.0, "ses-002": 12.5}
    assert "sampling_frequency" not in metadata


def test_read_errors_sum_across_sessions():
    sessions = [
        synthetic.make_session(n_samples=10, read_errors=2),
        synthetic.make_session(n_samples=10, start="2026-01-02", read_errors=3),
    ]
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["read_errors"] == 5


def test_read_errors_is_none_when_any_session_lacks_it():
    # None means "unknown", never "zero": one missing field makes the
    # subject-level sum meaningless, not clean.
    sessions = [
        synthetic.make_session(n_samples=10, read_errors=2),
        synthetic.make_session(n_samples=10, start="2026-01-02"),
    ]
    sessions[1]["info"].pop("ReadErrors")
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["read_errors"] is None


def test_the_temperature_conversion_reaches_the_metadata():
    # How the reader turned the raw reading into degC rides to the QC record, so
    # two stores built under different conversions are told apart.
    sessions = [
        synthetic.make_session(n_samples=10),
        synthetic.make_session(n_samples=10, start="2026-01-02"),
    ]
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["temperature_conversion"] == readers.CWA_TEMPERATURE_CONVERSION


def test_the_temperature_conversion_is_none_when_the_reader_reports_none():
    sessions = [synthetic.make_session(n_samples=10)]
    sessions[0]["info"].pop("TemperatureConversion", None)
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["temperature_conversion"] is None


# --- the accelerometer's rails -----------------------------------------------


@pytest.mark.parametrize("span, scale_code", [(2.0, 6), (4.0, 5), (8.0, 4), (16.0, 3)])
def test_an_ax6s_rails_are_its_16_bit_counts_at_every_range(span, scale_code):
    # cwa.h's AX6 scales: 1/2**(8 + n) g, so +/-r spans exactly 2**16 counts.
    unit = 1.0 / (1 << (8 + scale_code))
    rails = adapt.accel_rails_of({"AccelRange": span, "AccelUnit": unit, "AccelPacking": "unpacked"})
    assert rails == {"accel_rails_g": [-32768 * unit, 32767 * unit], "accel_lsb_g": unit}
    assert rails["accel_rails_g"][0] == -span


@pytest.mark.parametrize("span, bits", [(2.0, 10), (4.0, 11), (8.0, 12), (16.0, 13)])
def test_an_unpacked_ax3s_rails_are_its_full_resolution_counts(span, bits):
    # Full resolution: 1/256 g at every range, 10 to 13 bits for +/-2 to +/-16 g.
    rails = adapt.accel_rails_of({"AccelRange": span, "AccelUnit": 1 / 256, "AccelPacking": "unpacked"})
    half = 1 << (bits - 1)
    assert rails == {"accel_rails_g": [-half / 256, (half - 1) / 256], "accel_lsb_g": 1 / 256}


@pytest.mark.parametrize("span", [2.0, 4.0, 8.0, 16.0])
def test_a_packed_ax3s_rails_are_its_10_bit_counts_whatever_the_range(span):
    # The sensor's 10-bit mode: 2r / 1024 g per count, -512..511 counts; at
    # +/-8 g the positive rail is +7.984 g, two hundredths short of +8 g.
    rails = adapt.accel_rails_of({"AccelRange": span, "AccelUnit": 1 / 256, "AccelPacking": "packed"})
    step = span / 512
    assert rails == {"accel_rails_g": [-512 * step, 511 * step], "accel_lsb_g": step}


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"AccelRange": None, "AccelUnit": 1 / 4096, "AccelPacking": "unpacked"},
        {"AccelRange": 8.0, "AccelUnit": None, "AccelPacking": "unpacked"},
        {"AccelRange": 8.0, "AccelUnit": 1 / 4096, "AccelPacking": None},
        {"AccelRange": 8.0, "AccelUnit": 1 / 4096, "AccelPacking": "other"},
        # +/-8 g at 1/8192 g would need 17 bits: these fields describe no file.
        {"AccelRange": 8.0, "AccelUnit": 1 / 8192, "AccelPacking": "unpacked"},
        {"AccelRange": 8.0, "AccelUnit": 3 / 4096, "AccelPacking": "unpacked"},
    ],
)
def test_rails_the_file_does_not_establish_are_unknown_not_guessed(info):
    assert adapt.accel_rails_of(info) == {"accel_rails_g": None, "accel_lsb_g": None}


def test_the_rails_reach_the_metadata_from_the_file_not_the_sidecar():
    # meta.json declares no accelRange; the file's own fields give the rails.
    sidecar = {k: v for k, v in synthetic.DEFAULT_SIDECAR.items() if k != "accelRange"}
    _, metadata = adapt.adapt_subject([synthetic.make_session(n_samples=10, sidecar=sidecar)])
    assert metadata["accel_rails_g"] == [-8.0, 32767 / 4096]
    assert metadata["accel_lsb_g"] == 1 / 4096
    assert metadata["accel_range_g"] is None


@pytest.mark.parametrize("declared", [16, 2, "8 g"])
def test_a_range_meta_json_declares_that_the_file_contradicts_refuses_the_participant(declared):
    session = synthetic.make_session(n_samples=10, sidecar={**synthetic.DEFAULT_SIDECAR, "accelRange": declared})
    session["info"]["Filename"] = "sourcedata/sub-001/ses-002/wearable/sub-001.cwa"
    with pytest.raises(ParticipantRefused) as refused:
        adapt.adapt_subject([session])
    words = str(refused.value)
    assert words.startswith("sourcedata/sub-001/ses-002/wearable/sub-001.cwa: ")
    assert f"accelRange {declared!r}" in words and "+/-8 g" in words and "--overwrite" in words


@pytest.mark.parametrize("declared, recorded", [(8, 8.0), (8.0, 8.0), ("8", 8.0), (None, 8.0), (16, None)])
def test_a_range_is_compared_only_where_both_say_one_and_the_same_number_passes(declared, recorded):
    sidecar = {**synthetic.DEFAULT_SIDECAR, "accelRange": declared}
    if declared is None:
        del sidecar["accelRange"]
    session = synthetic.make_session(n_samples=10, sidecar=sidecar)
    session["info"]["AccelRange"] = recorded
    adapt.adapt_subject([session])


def test_sessions_recorded_at_different_ranges_have_no_rails():
    first = synthetic.make_session(n_samples=10)
    second = synthetic.make_session(n_samples=10, start="2026-01-02",
                                    sidecar={**synthetic.DEFAULT_SIDECAR, "accelRange": 4})
    second["info"].update(AccelRange=4.0, AccelUnit=1 / 8192)
    _, metadata = adapt.adapt_subject([first, second])
    assert metadata["accel_rails_g"] is None and metadata["accel_lsb_g"] is None
    assert metadata["accel_range_g"] is None


def test_adapt_subject_rejects_no_sessions():
    with pytest.raises(ValueError, match="no sessions to adapt"):
        adapt.adapt_subject([])


# --- fetch ------------------------------------------------------------------


def _fake_sourcedata(root, subject_id, session_ids=(None,), sidecar=True):
    for session_id in session_ids:
        d = root / "sourcedata" / subject_id
        if session_id is not None:
            d = d / session_id
        d = d / fetch.MODALITY_DIR
        d.mkdir(parents=True, exist_ok=True)
        stem = subject_id if session_id is None else f"{subject_id}_{session_id}"
        (d / f"{stem}.cwa").write_bytes(b"")
        if sidecar:
            (d / "meta.json").write_text(json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")
    return root


def _patch_reader(monkeypatch):
    monkeypatch.setattr(
        readers,
        "read_raw_signal",
        lambda path, file_format=None: {
            k: synthetic.make_session(n_samples=10)[k] for k in ("data", "info")
        },
    )


def test_list_subjects(tmp_path):
    _fake_sourcedata(tmp_path, "sub-002")
    _fake_sourcedata(tmp_path, "sub-001")
    assert fetch.list_subjects(tmp_path) == ["sub-001", "sub-002"]


def test_list_subjects_without_sourcedata(tmp_path):
    with pytest.raises(FileNotFoundError, match="no sourcedata/"):
        fetch.list_subjects(tmp_path)


def test_find_sessions_flat_layout(tmp_path):
    _fake_sourcedata(tmp_path, "sub-001")
    sessions = fetch.find_sessions(tmp_path, "sub-001")
    assert len(sessions) == 1
    assert sessions[0]["session_id"] is None
    assert sessions[0]["raw_path"].name == "sub-001.cwa"


def test_find_sessions_nested_layout(tmp_path):
    _fake_sourcedata(tmp_path, "sub-001", session_ids=("ses-001", "ses-002"))
    sessions = fetch.find_sessions(tmp_path, "sub-001")
    assert [s["session_id"] for s in sessions] == ["ses-001", "ses-002"]


def test_find_sessions_rejects_an_ambiguous_session(tmp_path):
    # Ambiguity here would mean silently picking one recording over another.
    _fake_sourcedata(tmp_path, "sub-001")
    (tmp_path / "sourcedata" / "sub-001" / "wearable" / "extra.cwa").write_bytes(b"")
    with pytest.raises(ValueError, match="expected exactly one .cwa"):
        fetch.find_sessions(tmp_path, "sub-001")


def test_find_sessions_nested_session_without_a_wearable_dir(tmp_path):
    # A ses-* folder with no modality folder inside is a malformed dataset,
    # not an empty one -- skipping it would silently drop a recording.
    _fake_sourcedata(tmp_path, "sub-001", session_ids=("ses-001",))
    (tmp_path / "sourcedata" / "sub-001" / "ses-002").mkdir()
    with pytest.raises(FileNotFoundError, match="no wearable/ directory for sub-001/ses-002"):
        fetch.find_sessions(tmp_path, "sub-001")


def test_find_sessions_refuses_a_subject_holding_both_layouts(tmp_path):
    # Reading the ses-* folders alone would drop the flat recording beside them.
    _fake_sourcedata(tmp_path, "sub-001", session_ids=(None, "ses-002"))
    with pytest.raises(ValueError, match="sub-001 holds both layouts"):
        fetch.find_sessions(tmp_path, "sub-001")


def test_find_sessions_without_a_wearable_dir(tmp_path):
    (tmp_path / "sourcedata" / "sub-001").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no wearable/ directory"):
        fetch.find_sessions(tmp_path, "sub-001")


def test_fetch_subject_returns_the_shape_adapt_consumes(tmp_path, monkeypatch):
    _fake_sourcedata(tmp_path, "sub-001", session_ids=("ses-001", "ses-002"))
    _patch_reader(monkeypatch)
    sessions = fetch.fetch_subject(tmp_path, "sub-001", progress=False)
    # dataset_acronym is a root-level fact, attached per session because the
    # session dicts are the whole of adapt()'s input -- anything not on them is
    # something the pure half would have to go to disk for.
    assert [sorted(s) for s in sessions] == [
        ["data", "dataset_acronym", "info", "session_id", "sidecar"]
    ] * 2
    signal, _ = adapt.adapt_subject(sessions)  # the shapes must actually fit
    assert len(signal) == 20


def test_a_missing_sidecar_is_refused_before_the_raw_read(tmp_path, monkeypatch):
    """Without meta.json the recording loses its timezone silently; refuse instead."""
    _fake_sourcedata(tmp_path, "sub-001", sidecar=False)
    monkeypatch.setattr(readers, "read_raw_signal", lambda *a, **k: pytest.fail("read the raw file"))
    with pytest.raises(FileNotFoundError, match="meta.json"):
        fetch.fetch_subject(tmp_path, "sub-001", progress=False)


@pytest.mark.parametrize(
    "sidecar, message",
    [
        ({"accelRange": 8}, "RecordingTimezone"),
        ({"RecordingTimezone": ""}, "RecordingTimezone"),
        ({"RecordingTimezone": "Mars/Olympus"}, "not an IANA timezone"),
    ],
)
def test_a_sidecar_without_a_usable_timezone_is_refused(tmp_path, sidecar, message):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(sidecar), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=message):
        fetch.read_sidecar(path)


def test_a_sidecar_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text("{not json", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="not valid JSON"):
        fetch.read_sidecar(path)


# --- sessions that disagree on an optional channel ---------------------------


def test_sessions_disagreeing_on_temperature_drop_the_channel():
    """A half-present channel is worse than an absent one.

    pd.concat pads the sessions lacking it with NaN, and the subject then
    claims a channel it half-has: `"temperature" in raw.columns` reads True
    so the pipeline takes the temperature path, while qc.flag_out_of_range
    scores the 50%-missing channel as 0.0 out-of-range (NaN comparisons are
    False) -- a QC record that says "perfectly clean" about missing data.
    """
    with_temp = synthetic.make_session(
        n_samples=100, with_temperature=True, session_id="ses-001"
    )
    without = synthetic.make_session(
        n_samples=100, with_temperature=False, session_id="ses-002",
        start="2026-01-02 00:00:00",
    )

    with pytest.warns(UserWarning, match="sessions disagree on the 'temperature' channel"):
        signal, _ = adapt.adapt_subject([with_temp, without])

    assert "temperature" not in signal.columns
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z"]
    assert len(signal) == 200  # nothing dropped but the column itself


def test_sessions_agreeing_on_temperature_keep_it_intact():
    a = synthetic.make_session(n_samples=100, with_temperature=True, session_id="ses-001")
    b = synthetic.make_session(
        n_samples=100, with_temperature=True, session_id="ses-002",
        start="2026-01-02 00:00:00",
    )

    signal, _ = adapt.adapt_subject([a, b])

    assert "temperature" in signal.columns
    assert signal["temperature"].notna().all()


def test_sessions_all_lacking_temperature_need_no_warning():
    a = synthetic.make_session(n_samples=100, with_temperature=False, session_id="ses-001")
    b = synthetic.make_session(
        n_samples=100, with_temperature=False, session_id="ses-002",
        start="2026-01-02 00:00:00",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        signal, _ = adapt.adapt_subject([a, b])

    assert "temperature" not in signal.columns


# --- source: study acronym + device model -----------------------------------
#
# `source` is pure provenance -- nothing branches on its value -- but it is the
# field that makes a canonical row interpretable standalone, and the schema
# refuses a null one. These pin how it is built and, more importantly, what
# happens when it cannot be.


@pytest.mark.parametrize(
    "acronym,model,expected",
    [
        ("icl", "AX6", "icl_AX6"),
        # No device model: the study half alone is still truthful provenance.
        ("icl", None, "icl"),
        # Sessions recorded on two devices collapse the model to None upstream.
        ("other", None, "other"),
        # Whitespace would put a space inside a string that ends up in
        # filename-shaped positions downstream.
        ("icl", "Axivity AX6", "icl_Axivity-AX6"),
        # No acronym: unknowable, and must stay visibly so rather than becoming
        # a plausible-looking string nobody can trace back.
        (None, "AX6", None),
        ("", "AX6", None),
        ("  ", None, None),
    ],
)
def test_compose_source(acronym, model, expected):
    assert adapt.compose_source(acronym, model) == expected


def test_source_is_composed_from_the_dataset_not_the_caller():
    signal, metadata = adapt.adapt_subject(synthetic.make_subject())
    assert metadata["dataset_acronym"] == "icl"
    assert metadata["device_model"] == "AX6"
    assert metadata["source"] == "icl_AX6"


def test_sessions_on_different_devices_drop_the_model_half():
    # The same rule every other cross-session fact follows: disagreement means
    # no single value. A recording spanning two devices has no one model, and
    # naming either would be a claim the data does not support.
    sessions = synthetic.make_subject(n_sessions=2)
    sessions[1]["sidecar"] = {**synthetic.DEFAULT_SIDECAR, "ManufacturersModelName": "AX3"}
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["device_model"] is None
    assert metadata["source"] == "icl"


def test_a_root_declaring_no_acronym_yields_no_source():
    # Not an error here -- adapt() reports what it knows. The error belongs at
    # extract_epochs, where a subject can be named.
    sessions = synthetic.make_subject(dataset_acronym=None)
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["source"] is None


def test_fetch_reads_the_acronym_from_the_root(tmp_path, monkeypatch):
    _fake_sourcedata(tmp_path, "sub-001")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Acronym": "icl", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    _patch_reader(monkeypatch)
    sessions = fetch.fetch_subject(tmp_path, "sub-001", progress=False)
    assert [s["dataset_acronym"] for s in sessions] == ["icl"]
    _, metadata = adapt.adapt_subject(sessions)
    assert metadata["source"] == "icl_AX6"


def test_a_missing_dataset_description_yields_no_acronym(tmp_path):
    # Same convention as a missing meta.json: absent, not an error. What it
    # must not do is invent one.
    assert fetch.read_dataset_acronym(tmp_path) is None


def test_a_description_without_an_acronym_yields_none(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    assert fetch.read_dataset_acronym(tmp_path) is None
