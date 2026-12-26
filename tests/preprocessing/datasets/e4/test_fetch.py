"""Unit tests for the E4 adapter's I/O half.

These build a real E4-format root in ``tmp_path`` rather than touching
``data/E4/``, so they run in CI where that root is absent. The tests that
genuinely want the real cohort are kept apart from these.

A test taking ``layout`` runs once per layout the pathway reads (the vendor
export and the generic ``sub-XX/ses-YY/wearable/``), because what it pins is
meant to hold in both; its ids go through ``fx.ids``/``fx.label``, so the vendor
run is the test exactly as it was before the generic layout existed. The
generic layout's own rules are tested at the end.
"""

from zoneinfo import ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.datasets.e4 import adapt, fetch

from . import _fixtures as fx


@pytest.fixture(params=fx.LAYOUTS)
def layout(request) -> str:
    return request.param


# --- discovery ---------------------------------------------------------------


def test_list_session_dirs_ignores_the_sibling_zips_and_dotfiles(tmp_path):
    root = fx.write_root(tmp_path / "E4")
    (root / "sourcedata" / "1000001.zip").write_bytes(b"not a directory")
    (root / "sourcedata" / ".DS_Store").write_bytes(b"")
    assert fetch.list_session_dirs(root) == ["1000001", "1000002"]


def test_a_root_with_no_sourcedata_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="sourcedata"):
        fetch.list_session_dirs(tmp_path / "empty")


# --- the session index -------------------------------------------------------


def test_read_session_index_maps_sessions_to_participants(tmp_path, layout):
    # The whole reason this module reads the study file at all: a directory
    # name is an Empatica export code and carries no participant identity --
    # and in the generic layout the pair of folder names is the recording.
    root = fx.write_root(tmp_path / "E4", layout=layout)
    index = fetch.read_session_index(root)
    first = fx.label(layout, "ZZZ_001", "1000001")
    assert list(index.index) == [first, fx.label(layout, "ZZZ_002", "1000002")]
    assert index.loc[first, "participant_id"] == fx.pid(layout, "ZZZ_001")
    assert index.loc[first, "session_id"] == fx.sid(layout, "1000001")
    assert index.loc[first, "timezone"] == "Europe/Berlin"


def test_a_bad_timezone_raises_at_read_time_not_hours_later(tmp_path, layout):
    # Validated here, in the I/O half, so the error points at the recording
    # that declares it rather than at a window sweep that runs much later.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[{"session_id": "1000001", "participant_id": "P1",
                   "timezone": "Europe/Nowhere"}],
        layout=layout,
    )
    # `Europe/Nowhere` reads like a zone but is not an IANA name.
    with pytest.raises(ZoneInfoNotFoundError, match="not an IANA timezone"):
        fetch.read_session_index(root)


def test_a_missing_timezone_is_refused_at_read_time(tmp_path, layout):
    # The CSVs carry UTC with no zone, so a session without one has no local
    # clock at all. Refused when the file is read, naming the session.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P2", "timezone": None},
        ],
        layout=layout,
    )
    named = fx.label(layout, "P2", "1000002")
    with pytest.raises(ValueError, match=f"{named}.*no timezone|no timezone.*{named}"):
        fetch.read_session_index(root)


@pytest.mark.parametrize("column", fetch.REQUIRED_COLUMNS)
def test_each_required_column_is_named_when_absent(tmp_path, column, layout):
    root = fx.write_root(tmp_path / "E4", layout=layout)
    fx.write_participants(root, fx.participants_frame(root).drop(columns=[column]))
    with pytest.raises(ValueError, match=column):
        fetch.read_session_index(root)


def test_only_the_required_columns_are_needed(tmp_path, layout):
    # device_sn is optional provenance; everything else is the owner's.
    root = fx.write_root(tmp_path / "E4", layout=layout)
    fx.write_participants(root, fx.participants_frame(root)[list(fetch.REQUIRED_COLUMNS)])
    assert len(fetch.read_session_index(root)) == 2


def test_rows_agreeing_on_the_deployment_collapse(tmp_path, layout):
    # One session filed against two study-file rows, agreeing on every column
    # that describes the recording.
    root = fx.write_root(tmp_path / "E4", layout=layout)
    frame = fx.participants_frame(root)
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    doubled["visit"] = ["v1", "v1", "v2"]  # a column this adapter does not read
    fx.write_participants(root, doubled)
    index = fetch.read_session_index(root)
    assert len(index) == 2


def test_rows_disagreeing_on_the_deployment_raise(tmp_path, layout):
    # One recording described two ways is a data error, not something the
    # adapter may pick between.
    root = fx.write_root(tmp_path / "E4", layout=layout)
    frame = fx.participants_frame(root)
    clash = frame.iloc[[0]].copy()
    clash["device_sn"] = "A99999"
    fx.write_participants(root, pd.concat([frame, clash], ignore_index=True))
    with pytest.raises(ValueError, match="DISAGREEING"):
        fetch.read_session_index(root)


def test_one_export_code_filed_under_two_participants_is_refused(tmp_path):
    # The vendor layout's rule: an export code is the recording, so two people
    # owning one is two recordings under one name.
    root = fx.write_root(tmp_path / "E4")
    frame = fx.participants_frame(root)
    clash = frame.iloc[[0]].copy()
    clash["participant_id"] = "ZZZ_099"
    fx.write_participants(root, pd.concat([frame, clash], ignore_index=True))
    with pytest.raises(ValueError, match=r"DISAGREEING.*participant_id.*1000001"):
        fetch.read_session_index(root)


# --- duration, measured rather than taken from the study file ----------------


@pytest.mark.parametrize("names", [fx.NAMES_UPPER, fx.NAMES_LOWER])
def test_duration_is_measured_from_the_stream_itself(tmp_path, names):
    # Measured, because a duration the study recorded by hand may disagree with
    # the recording -- it records the intended deployment.
    session = fx.write_session(tmp_path / "1000001", hours=2.0, names=names)
    assert fetch.measure_duration_hours(session) == pytest.approx(2.0, abs=1e-6)


def test_a_header_only_stream_measures_zero_hours(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=0.05)
    (session / "ACC.csv").write_text("1632742200.000000,1632742200.000000,1632742200.000000\n32,32,32\n", encoding="utf-8", newline="\n")
    assert fetch.measure_duration_hours(session) == 0.0


def test_an_empty_stream_file_measures_zero_hours(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=0.05)
    (session / "ACC.csv").write_bytes(b"")
    assert fetch.measure_duration_hours(session) == 0.0


@pytest.mark.parametrize("stream, shape", [("ACC", (0, 3)), ("TEMP", (0,)), ("EDA", (0,)), ("BVP", (0,))])
@pytest.mark.parametrize("window", [None, (0.0, 60.0)])
def test_an_empty_stream_file_reads_as_a_stream_with_no_samples(tmp_path, stream, shape, window):
    """An empty file (0 bytes) is read as one holding a header alone is, with no start or rate to state, rather than
    stopping pandas with "No columns to parse from file"."""
    session = fx.write_session(tmp_path / "1000001", hours=0.05)
    (session / f"{stream}.csv").write_bytes(b"")
    start, duration = window if window else (None, None)
    read = fetch.read_stream(session, stream, start=start, duration=duration)
    assert read["n_samples"] == 0 and read["values"].shape == shape
    assert read["t0_unix"] is None and read["fs"] is None


def test_the_files_holding_no_samples_are_listed_with_which_kind_each_is(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=0.05, names=fx.NAMES_LOWER)
    assert fetch.files_without_samples(session) == {}
    (session / "temp.csv").write_bytes(b"")
    (session / "eda.csv").write_text("1632742200.000000\n4.000000\n", encoding="utf-8", newline="\n")
    (session / "bvp.csv").write_text("1632742200.000000\n", encoding="utf-8", newline="\n")  # its header cut short
    assert fetch.files_without_samples(session) == {
        "bvp.csv": fetch.HEADER_ONLY, "eda.csv": fetch.HEADER_ONLY, "temp.csv": fetch.NO_BYTES}


def test_a_stream_with_no_trailing_newline_still_counts_its_last_sample(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=0.05)
    (session / "ACC.csv").write_text(
        "1632742200.000000,1632742200.000000,1632742200.000000\n32,32,32\n0,0,64\n0,0,64", encoding="utf-8", newline="\n"
    )
    assert fetch.measure_duration_hours(session) == pytest.approx(2 / 32 / 3600)


# --- reconciliation, both directions -----------------------------------------


def test_the_report_names_both_directions_separately(tmp_path, layout):
    # Never netted into one "skipped" count: a folder the file does not list is
    # not processed, and a row with no folder is data that never arrived.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P2", "on_disk": False},
        ],
        layout=layout,
    )
    fx.write_recording(root, "P3", "1000003", layout=layout)  # on disk, not listed

    report = fetch.session_report(root, progress=False)
    assert report["layout"] == layout
    assert report["matched"] == [fx.label(layout, "P1", "1000001")]
    assert report["index_only"] == [fx.label(layout, "P2", "1000002")]
    assert report["sourcedata_only"] == [fx.label(layout, "P3", "1000003")]
    assert report["n_session_dirs"] == 2
    assert report["n_index_rows"] == 2
    assert "discarded" not in report  # exclusion is the participants file's job


def test_short_sessions_are_excluded_but_still_named(tmp_path, layout):
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000003", "participant_id": "P3", "hours": 0.2},
        ],
        layout=layout,
    )
    report = fetch.session_report(root, min_session_hours=1.0, progress=False)
    assert report["too_short"] == [fx.label(layout, "P3", "1000003")]
    assert report["usable"] == [fx.label(layout, "P1", "1000001")]
    assert report["n_participants_usable"] == 1


def test_an_unlisted_session_never_gets_a_synthetic_participant_id(tmp_path, layout):
    # Absence must not look like data. A session with no
    # participants row is not processed, and inventing an owner for it would
    # silently attribute a recording to nobody -- even where, in the generic
    # layout, its folder names a participant.
    root = fx.write_root(
        tmp_path / "E4", sessions=[{"session_id": "1000001", "participant_id": "P1"}],
        layout=layout,
    )
    fx.write_recording(root, "P9", "1000099", layout=layout)
    assert fetch.list_subjects(root, progress=False) == [fx.pid(layout, "P1")]


# --- the gates reach the fetch, not just the listing -------------------------


def test_fetch_subject_applies_the_same_gates_the_listing_did(tmp_path, layout):
    # The bug this pins: selecting participants under one set of gates and then
    # processing them under the adapter's defaults puts aborted sessions into
    # the store anyway -- two different cohorts in one run.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P1", "hours": 0.2},
        ],
        layout=layout,
    )
    p1 = fx.pid(layout, "P1")
    kept = fetch.fetch_subject(root, p1, min_session_hours=1.0, progress=False)
    assert [s["session_id"] for s in kept] == [fx.sid(layout, "1000001")]

    both = fetch.fetch_subject(root, p1, progress=False)
    assert [s["session_id"] for s in both] == [fx.sid(layout, "1000001"), fx.sid(layout, "1000002")]


def test_precomputed_sessions_skip_the_reconciliation_entirely(tmp_path, monkeypatch, layout):
    # Not a micro-optimisation: session_report measures every session's
    # duration, seconds over a cohort. Doing that once per participant is
    # minutes of pure overhead across the cohort, recomputing an answer the
    # caller already has. riseup.run.e4 passes both down.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P2"},
        ],
        layout=layout,
    )
    index = fetch.read_session_index(root)
    usable = fetch.usable_sessions(root, progress=False)

    def _boom(*args, **kwargs):
        raise AssertionError("session_report ran despite precomputed sessions")

    monkeypatch.setattr(fetch, "session_report", _boom)
    got = fetch.fetch_subject(
        root, fx.pid(layout, "P1"), sessions=usable, index=index, progress=False
    )
    assert [s["session_id"] for s in got] == [fx.sid(layout, "1000001")]


def test_precomputed_sessions_give_the_same_answer_as_deriving_them(tmp_path, layout):
    # The fast path must not be a different path.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P1", "hours": 0.2},
            {"session_id": "1000003", "participant_id": "P2"},
        ],
        layout=layout,
    )
    p1 = fx.pid(layout, "P1")
    for hours in (0.0, 1.0):
        derived = fetch.sessions_for(root, p1, min_session_hours=hours, progress=False)
        precomputed = fetch.sessions_for(
            root,
            p1,
            sessions=fetch.usable_sessions(root, min_session_hours=hours, progress=False),
        )
        assert derived == precomputed


def test_a_participant_with_no_usable_session_raises(tmp_path, layout):
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[{"session_id": "1000001", "participant_id": "P1", "hours": 0.2}],
        layout=layout,
    )
    with pytest.raises(ValueError, match="no usable session"):
        fetch.fetch_subject(root, fx.pid(layout, "P1"), min_session_hours=1.0, progress=False)


# --- stream reading ----------------------------------------------------------


@pytest.mark.parametrize("names", [fx.NAMES_UPPER, fx.NAMES_LOWER])
def test_each_stream_takes_t0_and_fs_from_its_own_header(tmp_path, names):
    # Load-bearing: HR.csv consistently starts at t0 + 10 s (a firmware
    # warm-up), so borrowing ACC's header would shift it by ten seconds.
    session = fx.write_session(tmp_path / "1000001", hours=0.01, names=names)
    acc = fetch.read_stream(session, "ACC")
    hr = fetch.read_stream(session, "HR")
    assert acc["fs"] == 32.0
    assert hr["fs"] == 1.0
    assert hr["t0_unix"] == acc["t0_unix"] + 10.0


@pytest.mark.parametrize("names", [fx.NAMES_UPPER, fx.NAMES_LOWER])
def test_acc_is_read_as_three_columns_and_temp_as_one(tmp_path, names):
    session = fx.write_session(tmp_path / "1000001", hours=0.01, names=names)
    assert fetch.read_stream(session, "ACC")["values"].ndim == 2
    assert fetch.read_stream(session, "ACC")["values"].shape[1] == 3
    assert fetch.read_stream(session, "TEMP")["values"].ndim == 1


@pytest.mark.parametrize("names", [fx.NAMES_UPPER, fx.NAMES_LOWER])
def test_ibi_is_refused_because_it_belongs_in_intervals(tmp_path, names):
    session = fx.write_session(tmp_path / "1000001", hours=0.01, names=names)
    with pytest.raises(ValueError, match="irregularly sampled"):
        fetch.read_stream(session, "IBI")


@pytest.mark.parametrize("names", [fx.NAMES_UPPER, fx.NAMES_LOWER])
def test_an_unknown_stream_is_refused(tmp_path, names):
    session = fx.write_session(tmp_path / "1000001", hours=0.01, names=names)
    with pytest.raises(ValueError, match="unknown E4 stream"):
        fetch.read_stream(session, "PPG")


# --- the shapes must actually fit --------------------------------------------


def test_fetch_subject_returns_the_shape_adapt_consumes(tmp_path, layout):
    # Asserting the key set is not enough -- the point is that the halves fit,
    # so this actually calls adapt on what fetch produced.
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P1"},
        ],
        hours=0.05,
        layout=layout,
    )
    sessions = fetch.fetch_subject(root, fx.pid(layout, "P1"), progress=False)
    assert [sorted(s) for s in sessions] == [
        ["dataset_acronym", "meta", "participant_id", "session_id", "streams"]
    ] * 2
    frames, metadata = adapt.adapt_subject(sessions)
    # A multi-stream cohort, so adapt returns the modality mapping rather than a
    # single frame -- rawsignal.py's contract. Each frame is on its OWN axis at
    # its OWN rate, which is why they have different lengths for one session.
    assert sorted(frames) == ["accelerometer", "bvp", "eda"]
    signal = frames["accelerometer"]
    assert list(signal.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert list(frames["eda"].columns) == ["time", "session_id", "eda", "temperature"]
    assert list(frames["bvp"].columns) == ["time", "session_id", "bvp"]
    assert metadata["source"] == "study_e4_E4"
    assert set(signal["session_id"]) == {fx.sid(layout, "1000001"), fx.sid(layout, "1000002")}
    # 32 / 4 / 64 Hz over the same span. Nothing downstream may assume these
    # match, which is exactly what the divergence measured on real sessions
    # would otherwise break.
    assert len(frames["eda"]) == len(signal) // 8
    assert len(frames["bvp"]) == len(signal) * 2
    assert metadata["stream_sampling_frequency"] == {
        "accelerometer": 32.0, "eda": 4.0, "bvp": 64.0
    }


def test_the_acronym_rides_on_every_session_dict(tmp_path, layout):
    # It is a property of the root, not of a session, but it rides on the dict
    # because that dict is the whole of adapt()'s input -- anything not on it
    # is something the pure half would have to go to disk for.
    root = fx.write_root(tmp_path / "E4", acronym="study_e4", layout=layout)
    sessions = fetch.fetch_subject(root, fx.pid(layout, "ZZZ_001"), progress=False)
    assert all(s["dataset_acronym"] == "study_e4" for s in sessions)


def test_a_root_with_no_description_yields_no_acronym(tmp_path, layout):
    root = fx.write_root(tmp_path / "E4", layout=layout)
    (root / "dataset_description.json").unlink()
    sessions = fetch.fetch_subject(root, fx.pid(layout, "ZZZ_001"), progress=False)
    assert sessions[0]["dataset_acronym"] is None


# --- unzip -------------------------------------------------------------------


def test_ensure_extracted_is_a_no_op_where_the_directory_exists(tmp_path):
    import zipfile

    root = fx.write_root(tmp_path / "E4")
    with zipfile.ZipFile(root / "sourcedata" / "1000001.zip", "w") as zf:
        zf.writestr("ACC.csv", "should not be extracted")
    result = fetch.ensure_extracted(root, progress=False)
    assert result == {"n_archives": 1, "n_extracted": 0, "extracted": []}
    assert "should not be extracted" not in (
        root / "sourcedata" / "1000001" / "ACC.csv"
    ).read_text(encoding="utf-8")


def test_ensure_extracted_unpacks_an_archive_with_no_sibling_directory(tmp_path):
    import zipfile

    root = fx.write_root(tmp_path / "E4")
    with zipfile.ZipFile(root / "sourcedata" / "1000009.zip", "w") as zf:
        zf.writestr("ACC.csv", "x")
    result = fetch.ensure_extracted(root, progress=False)
    assert result["extracted"] == ["1000009"]
    assert (root / "sourcedata" / "1000009" / "ACC.csv").exists()


# --- the windowed read (the Explore raw pane) ---------------------------------


def test_a_window_returns_exactly_the_rows_of_the_whole_read(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    whole = fetch.read_stream(session, "ACC")
    start = whole["t0_unix"] + 600.0
    window = fetch.read_stream(session, "ACC", start=start, duration=300.0)

    offset = int(600.0 * whole["fs"])
    assert window["n_samples"] == int(300.0 * whole["fs"])
    assert np.array_equal(window["values"], whole["values"][offset:offset + window["n_samples"]])
    # The window carries its own origin, not the session's: `adapt` rebuilds
    # the time axis from it.
    assert window["t0_unix"] == start
    assert window["fs"] == whole["fs"]
    assert window["values"].dtype == whole["values"].dtype


def test_a_window_of_a_scalar_stream_stays_one_dimensional(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    whole = fetch.read_stream(session, "EDA")
    window = fetch.read_stream(session, "EDA", start=whole["t0_unix"], duration=60.0)
    assert window["values"].ndim == 1
    assert np.array_equal(window["values"], whole["values"][:window["n_samples"]])


def test_a_window_before_the_session_starts_clamps_to_its_first_sample(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    whole = fetch.read_stream(session, "TEMP")
    window = fetch.read_stream(session, "TEMP", start=whole["t0_unix"] - 5, duration=15.0)
    assert window["t0_unix"] == whole["t0_unix"]
    # The window keeps the END it was asked for: 15 s from 5 s before the
    # first sample is the first 10 s, not the first 15 shifted later.
    assert window["n_samples"] == int(10.0 * whole["fs"])
    assert np.array_equal(window["values"], whole["values"][:window["n_samples"]])


def test_a_window_wholly_before_the_session_holds_no_samples(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    t0 = fetch.read_stream(session, "ACC")["t0_unix"]
    window = fetch.read_stream(session, "ACC", start=t0 - 3600, duration=600.0)
    assert window["n_samples"] == 0 and window["values"].shape == (0, 3)


def test_a_window_past_the_end_of_a_stream_holds_no_samples(tmp_path):
    # The streams of one session end at different times, so near a session's
    # end a window is past one stream while another still has samples.
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    for name, shape in (("ACC", (0, 3)), ("EDA", (0,))):
        whole = fetch.read_stream(session, name)
        end = whole["t0_unix"] + whole["n_samples"] / whole["fs"]
        window = fetch.read_stream(session, name, start=end + 10, duration=60.0)
        assert window["n_samples"] == 0 and window["values"].shape == shape
        tail = fetch.read_stream(session, name, start=end - 5, duration=60.0)
        assert tail["n_samples"] == int(5 * whole["fs"])


def test_an_empty_window_reads_no_rows_and_keeps_its_shape(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    t0 = fetch.read_stream(session, "ACC")["t0_unix"]
    window = fetch.read_stream(session, "ACC", start=t0, duration=0.0)
    assert window["n_samples"] == 0 and window["values"].shape == (0, 3)


def test_a_window_far_past_the_end_costs_bounded_memory(tmp_path):
    # pandas turns an integer `skiprows` into a set of every skipped row
    # number, ~100 bytes a row: a window a day past the end of a 32 Hz file
    # cost ~300 MiB that way, and a month past it over 10 GB. The rows are
    # skipped on the handle instead, so the cost does not grow with the offset.
    import tracemalloc

    session = fx.write_session(tmp_path / "1000001", hours=0.2)
    t0 = fetch.read_stream(session, "ACC")["t0_unix"]
    tracemalloc.start()
    try:
        for days in (1, 30):
            window = fetch.read_stream(session, "ACC", start=t0 + days * 86400, duration=3600.0)
            assert window["n_samples"] == 0 and window["values"].shape == (0, 3)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 * 2**20, f"peak {peak / 2**20:.0f} MiB"


def test_read_csv_never_receives_an_integer_skiprows(tmp_path, monkeypatch):
    session = fx.write_session(tmp_path / "1000001", hours=0.2)
    t0 = fetch.read_stream(session, "ACC")["t0_unix"]
    real = pd.read_csv

    def _spy(*args, **kwargs):
        assert not isinstance(kwargs.get("skiprows"), int), kwargs.get("skiprows")
        return real(*args, **kwargs)

    monkeypatch.setattr(fetch.pd, "read_csv", _spy)
    for start, duration in ((t0 + 60, 60.0), (t0 + 600, None), (t0 + 86400, 60.0)):
        fetch.read_stream(session, "ACC", start=start, duration=duration)


@pytest.mark.parametrize("chunk_bytes", [1, 7, 4096])
def test_a_window_is_the_same_whatever_chunk_the_rows_are_skipped_in(
    tmp_path, monkeypatch, chunk_bytes
):
    # The fixture files fit in one default chunk, so the newline that ends the
    # last skipped row falls mid-chunk, at a chunk's end, or in a later chunk
    # only when the chunk is made small.
    session = fx.write_session(tmp_path / "1000001", hours=0.05)
    (session / "EDA.csv").write_text((session / "EDA.csv").read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8", newline="\n")
    expected = {}
    for name in ("ACC", "EDA"):
        whole = fetch.read_stream(session, name)
        for seconds in (0.0, 0.25, 1.0, 13.5, 179.0):
            first = int(seconds * whole["fs"])
            expected[name, seconds] = whole["values"][first:first + int(20 * whole["fs"])]
    monkeypatch.setattr(fetch, "_COUNT_CHUNK_BYTES", chunk_bytes)
    for (name, seconds), values in expected.items():
        t0 = fetch.read_stream(session, name)["t0_unix"]
        window = fetch.read_stream(session, name, start=t0 + seconds, duration=20.0)
        assert np.array_equal(window["values"], values.astype("float64")), (name, seconds)


def test_a_session_read_over_a_window_cuts_every_stream_by_its_own_clock(tmp_path):
    session = fx.write_session(tmp_path / "1000001", hours=2.0)
    meta = {"participant_id": "ZZZ_001", "session_id": "1000001", "timezone": "Europe/Berlin"}
    t0 = fetch.read_stream(session, "ACC")["t0_unix"]
    fetched = fetch.fetch_session(session, meta, start=t0 + 60, duration=120.0)
    for name, stream in fetched["streams"].items():
        # HR starts 10 s late on a real E4, so its own clock is what cuts it.
        assert stream["n_samples"] == int(120.0 * stream["fs"]) or name == "HR"
        assert stream["t0_unix"] >= t0


# --- the generic layout: sourcedata/sub-XX/ses-YY/wearable/ --------------------


def test_the_layout_is_detected_from_the_subject_folders(tmp_path):
    vendor = fx.write_root(tmp_path / "vendor")
    generic = fx.write_root(tmp_path / "generic", layout=fetch.LAYOUT_GENERIC)
    assert fetch.detect_layout(vendor) == fetch.LAYOUT_VENDOR
    assert fetch.detect_layout(generic) == fetch.LAYOUT_GENERIC
    # One sub-* folder is enough, whatever else sits beside it.
    fx.write_session(vendor / "sourcedata" / "sub-001" / "ses-01" / "wearable", hours=0.05)
    assert fetch.detect_layout(vendor) == fetch.LAYOUT_GENERIC


def test_two_participants_may_share_a_session_id(tmp_path):
    # Session ids repeat across participants in a release (`ses-01`), so the
    # pair is the recording: two people's ses-01 are two recordings.
    root = fx.write_release_root(tmp_path / "E4", hours=0.1)
    report = fetch.session_report(root, progress=False)
    assert report["matched"] == ["sub-001/ses-01", "sub-001/ses-02", "sub-002/ses-01"]
    assert report["sourcedata_only"] == [] and report["index_only"] == []
    assert report["n_participants_usable"] == 2
    index = fetch.read_session_index(root)
    assert index.loc["sub-002/ses-01", "participant_id"] == "sub-002"
    assert index.loc["sub-002/ses-01", "session_id"] == "ses-01"


def test_the_unassigned_folder_is_not_a_participant(tmp_path):
    # Not a sub-* folder, so neither a recording on disk nor one not listed:
    # check_root warns about it, and nothing here counts it.
    root = fx.write_release_root(tmp_path / "E4", hours=0.1)
    scan = fetch.scan_sourcedata(root)
    assert scan.not_participants == (fx.NO_METADATA_DIR,)
    assert not scan.problems
    assert not any(label.startswith(fx.NO_METADATA_DIR) for label in scan.recordings)
    assert fetch.list_subjects(root, progress=False) == ["sub-001", "sub-002"]


def test_a_session_dict_carries_the_session_id_from_the_index(tmp_path):
    # The folder holding the files is `wearable` in the generic layout, so the
    # folder's name is never the session id.
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    sessions = fetch.fetch_subject(root, "sub-002", progress=False)
    assert [s["session_id"] for s in sessions] == ["ses-01"]
    assert sessions[0]["participant_id"] == "sub-002"
    assert sessions[0]["meta"]["session_id"] == "ses-01"
    # Each participant reads its own ses-01, not the other's.
    mine = fetch.fetch_subject(root, "sub-001", progress=False)
    assert [s["session_id"] for s in mine] == ["ses-01", "ses-02"]
    assert mine[0]["streams"]["ACC"]["t0_unix"] != sessions[0]["streams"]["ACC"]["t0_unix"]


def test_a_session_without_its_id_in_the_row_is_refused(tmp_path):
    session = fx.write_session(tmp_path / "wearable", hours=0.05)
    with pytest.raises(ValueError, match="names no session_id"):
        fetch.fetch_session(session, {"participant_id": "sub-001", "timezone": "Europe/Berlin"})


def test_a_recording_is_labelled_by_its_session_id_or_by_the_pair():
    assert fetch.recording_label("ZZZ_001", "1000001", layout_name=fetch.LAYOUT_VENDOR) == "1000001"
    assert fetch.recording_label("sub-001", "ses-01", layout_name=fetch.LAYOUT_GENERIC) == (
        "sub-001/ses-01"
    )
    with pytest.raises(ValueError, match="unknown E4 layout"):
        fetch.recording_label("a", "b", layout_name="bids")


def test_one_pair_filed_twice_with_disagreeing_details_is_refused(tmp_path):
    # The vendor layout's rule, applied to the generic layout's key.
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    frame = fx.participants_frame(root)
    clash = frame.iloc[[0]].copy()
    clash["timezone"] = "Europe/London"
    fx.write_participants(root, pd.concat([frame, clash], ignore_index=True))
    with pytest.raises(ValueError, match=r"DISAGREEING.*sub-001/ses-01"):
        fetch.read_session_index(root)


def test_a_session_id_shared_across_participants_is_no_conflict(tmp_path):
    # In the vendor layout the same rows would be one export code under two
    # people, and refused; in the generic layout they are two recordings.
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    frame = fx.participants_frame(root)
    frame.loc[frame["participant_id"] == "sub-002", "timezone"] = "Europe/London"
    fx.write_participants(root, frame)
    index = fetch.read_session_index(root)
    assert index.loc["sub-002/ses-01", "timezone"] == "Europe/London"
    assert index.loc["sub-001/ses-01", "timezone"] == fx.DEFAULT_TIMEZONE


@pytest.mark.parametrize("case", fx.MALFORMED_CASES[:4])
def test_a_malformed_folder_is_refused_naming_it(tmp_path, case):
    # A malformed dataset, not an empty one.
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    named = fx.write_malformed(root, case)
    assert fetch.scan_sourcedata(root).problems
    with pytest.raises(ValueError, match=named):
        fetch.list_recordings(root)
    with pytest.raises(ValueError, match=named):
        fetch.session_report(root, progress=False)


def test_stream_names_match_whatever_their_case(tmp_path):
    session = tmp_path / "wearable"
    fx.write_session(session, hours=0.05, names=fx.NAMES_LOWER)
    (session / "eda.csv").rename(session / "Eda.csv")
    files = fetch.stream_files(session)
    assert files["ACC"] == ("acc.csv",) and files["EDA"] == ("Eda.csv",)
    assert "tags" not in {k.lower() for k in files}  # not a stream
    assert fetch.find_stream_file(session, "EDA").name == "Eda.csv"
    assert fetch.read_stream(session, "EDA")["n_samples"] > 0


def test_two_files_differing_only_by_case_are_refused(tmp_path):
    session = tmp_path / "wearable"
    fx.write_session(session, hours=0.05, names=fx.NAMES_LOWER)
    if not fx.case_sensitive(session):
        pytest.skip("this file system does not tell ACC.csv from acc.csv")
    (session / "ACC.csv").write_bytes((session / "acc.csv").read_bytes())
    assert fetch.stream_files(session)["ACC"] == ("ACC.csv", "acc.csv")
    with pytest.raises(ValueError, match="differ only by case"):
        fetch.read_stream(session, "ACC")


def test_archives_are_extracted_in_the_vendor_layout_only(tmp_path):
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    with pytest.raises(ValueError, match="generic layout"):
        fetch.ensure_extracted(root, progress=False)
