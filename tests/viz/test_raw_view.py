"""``views.raw`` and ``render.ds``: the device's own files under the tables.

Built on the adapters' own fixture roots -- E4 CSVs and EmbracePlus Avro in
the devices' own formats, written to ``tmp_path`` -- so nothing here needs ``data/``. Axivity has no
synthetic ``.cwa`` (the format is a compiled binary one), so its path is
covered by its refusals, by the cost it states before reading, and, for what a
whole-session read holds at once, by the adapter's synthetic session in place of
the reader's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import rawsignal
from riseup.viz.render import ds
from riseup.viz.render import mpl
from riseup.viz.views import raw
from tests._requires import needs_aou

from ..preprocessing.datasets.e4 import _fixtures as e4fx
from ..preprocessing.datasets.eplus import _fixtures as epfx


# --- what can be read, and what it costs -------------------------------------------


@needs_aou
def test_a_dataset_with_no_raw_signal_says_so(tmp_path):
    with pytest.raises(raw.RawNotReadable, match="not raw sensor data"):
        raw.sessions(tmp_path, "aou", "9002454")


def test_a_format_with_no_reader_names_the_ones_there_are(tmp_path):
    with pytest.raises(raw.RawNotReadable, match="no reader for these files"):
        raw.sessions(tmp_path, "own", "sub-001")


def test_a_bucket_root_is_refused_because_the_files_are_local(tmp_path):
    with pytest.raises(raw.RawNotReadable, match="in cloud storage"):
        raw.sessions("gs://example-bucket", "e4", "ZZZ_001")


def test_only_the_formats_that_can_read_a_window_say_they_can():
    assert raw.supports_windowed_read("e4") and raw.supports_windowed_read("eplus")
    assert not raw.supports_windowed_read("axivity")


def test_the_windowed_pathways_are_raw_pathways_and_window_lengths_read_in_words():
    assert set(raw.WINDOWED_PATHWAYS) < set(raw.RAW_PATHWAYS)
    assert [raw.window_words(m) for m in raw.WINDOW_MINUTES] == [
        "15 min", "1 h", "3 h", "6 h", "1 day"]


def test_the_cost_of_a_whole_file_read_is_stated_before_it_happens():
    session = raw.RawSession("ses-001", None, None, 500 * 1024 ** 2)
    cost = raw.read_cost("axivity", session)
    assert not cost.windowed
    assert "500 MB" in cost.words and "whole recording is read" in cost.words
    assert raw.read_cost("e4", session).windowed


# --- E4: a window, by row arithmetic ------------------------------------------------


@pytest.fixture
def e4_root(tmp_path):
    return e4fx.write_root(tmp_path / "E4", hours=2.0)


def test_e4_sessions_are_listed_on_the_devices_own_clock(e4_root):
    sessions = raw.sessions(e4_root, "e4", "ZZZ_001")
    assert sessions and all(s.start is not None for s in sessions)
    # The CSV states a UTC start; the frames are local, so the listing is too.
    started = sessions[0].start
    assert started == pd.Timestamp(e4fx.DEFAULT_T0_UNIX, unit="s", tz="UTC").tz_convert(
        e4fx.DEFAULT_TIMEZONE
    ).tz_localize(None)
    assert sessions[0].n_bytes > 0


def test_an_e4_session_whose_acceleration_file_states_no_start_is_listed_with_no_dates(e4_root):
    from riseup.preprocessing.datasets.e4 import fetch

    directory = next(iter(fetch.list_recordings(e4_root).values()))
    fetch.find_stream_file(directory, "ACC").write_bytes(b"")
    sessions = raw.sessions(e4_root, "e4", "ZZZ_001")
    assert any(s.start is None and s.end is None for s in sessions)


def test_an_e4_session_whose_acceleration_file_holds_its_header_alone_is_listed_with_no_length(e4_root):
    from riseup.preprocessing.datasets.e4 import fetch

    directory = next(iter(fetch.list_recordings(e4_root).values()))
    fetch.find_stream_file(directory, "ACC").write_bytes(b"1700000000.0\n32.0\n")
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    # The header states a start, and the file no samples: the session starts there and ends at once.
    assert session.start is not None and session.end == session.start


def test_an_e4_window_holds_each_modality_on_its_own_axis(e4_root):
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    start = session.start + pd.Timedelta(minutes=30)
    frames = raw.read_window(e4_root, "e4", "ZZZ_001", session.session_id,
                             start=start, end=start + pd.Timedelta(minutes=10))
    assert set(frames.frames) == {rawsignal.MODALITY_ACCELEROMETER, rawsignal.MODALITY_EDA,
                                  rawsignal.MODALITY_BVP}
    assert frames.start >= start and frames.end <= start + pd.Timedelta(minutes=10)
    rates = frames.rates
    assert rates[rawsignal.MODALITY_ACCELEROMETER] == pytest.approx(e4fx.ACC_HZ)
    assert rates[rawsignal.MODALITY_BVP] == pytest.approx(e4fx.BVP_HZ)
    # Ten minutes at each stream's own rate, not the accelerometer's.
    acc = frames.frames[rawsignal.MODALITY_ACCELEROMETER]
    assert len(acc) == pytest.approx(600 * e4fx.ACC_HZ, rel=0.01)


def test_an_e4_window_starting_before_the_session_keeps_the_end_it_was_asked_for(e4_root):
    # The page's default hour is often before a session began. What comes back
    # must lie inside the window asked for, never the same length shifted later.
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    start = session.start - pd.Timedelta(minutes=20)
    end = start + pd.Timedelta(minutes=30)
    frames = raw.read_window(e4_root, "e4", "ZZZ_001", session.session_id, start=start, end=end)
    assert frames.start == session.start
    assert frames.end < end
    acc = frames.frames[rawsignal.MODALITY_ACCELEROMETER]
    assert len(acc) == pytest.approx(600 * e4fx.ACC_HZ, rel=0.01)


def test_an_e4_window_wholly_before_the_session_has_no_frames(e4_root):
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    start = session.start - pd.Timedelta(hours=3)
    frames = raw.read_window(e4_root, "e4", "ZZZ_001", session.session_id,
                             start=start, end=start + pd.Timedelta(hours=1))
    assert frames.frames == {} and frames.n_samples == 0


def test_an_e4_session_missing_its_accelerometer_file_does_not_hide_the_others(e4_root):
    before = raw.sessions(e4_root, "e4", "ZZZ_001")
    (e4_root / "sourcedata" / before[0].session_id / "ACC.csv").unlink()
    after = raw.sessions(e4_root, "e4", "ZZZ_001")
    assert {s.session_id for s in after} == {s.session_id for s in before}
    [broken] = [s for s in after if s.session_id == before[0].session_id]
    assert broken.start is None and broken.n_bytes is None
    with pytest.raises(raw.RawNotReadable, match="ACC.csv"):
        raw.read_window(e4_root, "e4", "ZZZ_001", broken.session_id,
                        start=pd.Timestamp("2021-09-27 12:00"),
                        end=pd.Timestamp("2021-09-27 13:00"))


def test_an_e4_session_missing_its_skin_conductance_file_draws_the_other_signals(e4_root):
    """A session without ``EDA.csv`` is a session without skin conductance, as a build reads it: its window holds the
    other signals, where it was once said not to be readable."""
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    (e4_root / "sourcedata" / session.session_id / "EDA.csv").unlink()
    start = session.start + pd.Timedelta(minutes=30)
    with pytest.warns(UserWarning, match="no EDA.csv, so the session is processed without skin conductance"):
        frames = raw.read_window(e4_root, "e4", "ZZZ_001", session.session_id,
                                 start=start, end=start + pd.Timedelta(minutes=10))
    assert set(frames.frames) == {rawsignal.MODALITY_ACCELEROMETER, rawsignal.MODALITY_BVP}


def test_an_e4_session_says_when_it_ended_so_the_page_offers_only_its_days(e4_root):
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    assert session.end - session.start == pd.Timedelta(hours=2)


def test_an_e4_window_past_the_end_of_the_session_has_no_frames(e4_root):
    session = raw.sessions(e4_root, "e4", "ZZZ_001")[0]
    start = session.end + pd.Timedelta(days=30)
    frames = raw.read_window(e4_root, "e4", "ZZZ_001", session.session_id,
                             start=start, end=start + pd.Timedelta(hours=1))
    assert frames.frames == {}


def test_asking_the_wrong_reader_says_which_way_in_to_use(e4_root):
    with pytest.raises(raw.RawNotReadable, match="read_window is the way in"):
        raw.read_session(e4_root, "e4", "ZZZ_001", "1000001")


def test_a_whole_axivity_session_lets_the_readers_frame_go_before_its_rate_and_breaks_are_found(tmp_path,
                                                                                                 monkeypatch):
    """Explore ▸ Raw signal reads a whole ``.cwa``: the reader's frame (24 bytes a sample) is let go once the adapter
    has made the table from it, not held beside it while the rate and the breaks are found. The reader is the
    adapter's synthetic session."""
    import gc
    import weakref

    from riseup.preprocessing.datasets.axivity import fetch, synthetic

    read = {"session": synthetic.make_session(n_samples=5_000, session_id="ses-001")}
    frame = weakref.ref(read["session"]["data"])
    monkeypatch.setattr(fetch, "find_sessions", lambda root, participant_id: [
        {"session_id": "ses-001", "raw_path": "x.cwa", "sidecar_path": "meta.json"}])
    monkeypatch.setattr(fetch, "fetch_session", lambda raw_path, sidecar_path, *, session_id=None: read.pop("session"))
    alive = []
    assemble = raw._assemble

    def _assemble(*args):
        gc.collect()
        alive.append(frame() is not None)
        return assemble(*args)

    monkeypatch.setattr(raw, "_assemble", _assemble)
    frames = raw.read_session(tmp_path, "axivity", "sub-001", "ses-001")
    assert alive == [False]
    assert len(frames.frames[rawsignal.MODALITY_ACCELEROMETER]) == 5_000


def test_a_session_that_is_not_there_is_said(e4_root):
    with pytest.raises(raw.RawNotReadable, match="no session"):
        raw.read_window(e4_root, "e4", "ZZZ_001", "nope",
                        start=pd.Timestamp("2021-01-01"), end=pd.Timestamp("2021-01-02"))


# --- EmbracePlus: a window, from the segment index ----------------------------------


@pytest.fixture
def ep_root(tmp_path):
    root = epfx.write_root(tmp_path / "EP")
    from riseup.preprocessing.datasets.eplus import materialize

    materialize.materialize(root, gap_hours=6.0, join_tolerance_days=7.0)
    return root


def test_an_embraceplus_window_is_local_like_its_frames(ep_root):
    participant = raw.sessions(ep_root, "eplus", "0000-ZZZ_001")
    assert participant
    session = participant[0]
    frames = raw.read_window(ep_root, "eplus", "0000-ZZZ_001", session.session_id,
                             start=session.start,
                             end=session.start + pd.Timedelta(seconds=30), min_block_s=60.0)
    assert frames.frames
    # The index is UTC and the frames local: a window typed in local time must
    # come back holding samples, which is what the offset conversion buys.
    assert frames.start >= session.start
    assert frames.end <= session.start + pd.Timedelta(seconds=30)


def test_a_deployment_that_changed_offset_is_read_on_each_files_own(tmp_path):
    # Three files at +1 h, then two at +2 h, back to back: one deployment with
    # two offsets, as one crossing a DST change is. The frames are placed by each
    # file's own offset, so the session's extent and a window in its tail must
    # be too -- one offset for the deployment puts the tail an hour out.
    from riseup.preprocessing.datasets.eplus import materialize

    block = epfx.DEFAULT_BLOCK_S
    first = pd.Timestamp("2024-01-23 10:00:00")
    later = first + pd.Timedelta(seconds=3 * block)
    root = epfx.write_root(tmp_path / "EP", deployments=[
        {"code": "ZZZ_101", "start_utc": str(first), "n_files": 3, "seed": 1, "tz_offset_s": 3600},
        {"code": "ZZZ_101", "start_utc": str(later), "n_files": 2, "seed": 5, "tz_offset_s": 7200},
    ], participants=[
        {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
    ])
    materialize.materialize(root, gap_hours=6.0, join_tolerance_days=7.0)
    [session] = raw.sessions(root, "eplus", "0000-ZZZ_001")
    # The streams of a file start a few hundred ms apart, hence the tolerance.
    assert abs(session.start - (first + pd.Timedelta(hours=1))) < pd.Timedelta(seconds=2)
    end = later + pd.Timedelta(seconds=2 * block) + pd.Timedelta(hours=2)
    assert abs(session.end - end) < pd.Timedelta(seconds=6)

    tail = later + pd.Timedelta(hours=2) + pd.Timedelta(seconds=block)
    frames = raw.read_window(root, "eplus", "0000-ZZZ_001", session.session_id,
                             start=tail, end=tail + pd.Timedelta(seconds=30), min_block_s=60.0)
    assert frames.frames and frames.start >= tail
    assert frames.end <= tail + pd.Timedelta(seconds=30)


def test_an_embraceplus_window_has_no_default_for_the_blocks_it_keeps(ep_root, tmp_path):
    session = raw.sessions(ep_root, "eplus", "0000-ZZZ_001")[0]
    with pytest.raises(ValueError, match="min_block_s is required"):
        raw.read_window(ep_root, "eplus", "0000-ZZZ_001", session.session_id,
                        start=session.start, end=session.start + pd.Timedelta(seconds=30))
    # The store's own value comes from the run record, and a root with no
    # record has none -- never a guess.
    from riseup.preprocessing.io import canonical
    from riseup.run.eplus import RECONCILIATION_NAME

    assert raw.recorded_min_block_s(ep_root) is None
    qc = canonical.qc_dir(ep_root)
    qc.mkdir(parents=True, exist_ok=True)
    (qc / RECONCILIATION_NAME).write_text('{"min_block_s": 45.0}', encoding="utf-8", newline="\n")
    assert raw.recorded_min_block_s(ep_root) == 45.0


def test_the_blocks_kept_are_never_guessed_between_an_unfinished_build_and_an_earlier_builds_file(tmp_path):
    """A finished build's record says the value its tables were made with. An unfinished build's record says it only
    where the reconciliation file the last run to reach its end wrote agrees, or says nothing: an ``--overwrite``
    build at another ``--min-block-s`` that stops may or may not have replaced the earlier build's tables, so the two
    disagreeing is ``None``, with words saying why. The file alone where no record states it."""
    import json

    from riseup.preprocessing.io import canonical
    from riseup.run.eplus import RECONCILIATION_NAME

    qc = canonical.qc_dir(tmp_path)
    qc.mkdir(parents=True)
    written = qc / RECONCILIATION_NAME
    written.write_text('{"min_block_s": 60.0}', encoding="utf-8", newline="\n")
    assert raw.recorded_min_block_s(tmp_path) == 60.0  # tables built before build records: their file

    def record(complete=False, **fields):
        canonical.build_record_path(tmp_path).write_text(
            json.dumps({"build_id": "b", "started_utc": "2026-12-13T10:00:00+00:00",
                        "finished_utc": "2026-12-13T11:00:00+00:00" if complete else None, "complete": complete,
                        "command": "python -m riseup.run.eplus", **fields}),
            encoding="utf-8", newline="\n")

    record(runner="eplus", settings={"min_block_s": 120.0})  # the stopped --overwrite at another value
    kept = raw.blocks_kept(tmp_path)
    assert kept.value is None and raw.recorded_min_block_s(tmp_path) is None
    assert kept.words == raw.blocks_disagree_words(120.0, 60.0) and "120 s" in kept.words and "60 s" in kept.words
    record(complete=True, runner="eplus", settings={"min_block_s": 120.0})  # finished: its tables are its own
    assert raw.blocks_kept(tmp_path) == raw.BlocksKept(120.0)
    record(runner="eplus", settings={"min_block_s": 60.0})  # unfinished, and the file agrees
    assert raw.recorded_min_block_s(tmp_path) == 60.0
    record()  # a record begun before records held their settings states none: the file
    assert raw.recorded_min_block_s(tmp_path) == 60.0
    record(runner="eplus", settings={"min_block_s": "a lot"})  # not a number: as none
    assert raw.recorded_min_block_s(tmp_path) == 60.0
    written.write_text('["not", "an", "object"]', encoding="utf-8", newline="\n")
    assert raw.blocks_kept(tmp_path) == raw.BlocksKept(None, raw.BLOCKS_UNBUILT_WORDS)
    written.unlink()
    record(runner="eplus", settings={"min_block_s": 120.0})  # no run reached its end: the tables are this build's
    assert raw.recorded_min_block_s(tmp_path) == 120.0
    record()
    assert raw.blocks_kept(tmp_path) == raw.BlocksKept(None, raw.BLOCKS_UNBUILT_WORDS)


def test_a_window_outside_the_recording_says_so(ep_root):
    session = raw.sessions(ep_root, "eplus", "0000-ZZZ_001")[0]
    far = pd.Timestamp("2000-01-01")
    with pytest.raises(raw.RawNotReadable, match="no files covering"):
        raw.read_window(ep_root, "eplus", "0000-ZZZ_001", session.session_id,
                        start=far, end=far + pd.Timedelta(hours=1), min_block_s=60.0)


# --- slicing, and what preprocessing stored -----------------------------------------


def _frames(n: int = 100) -> raw.RawFrames:
    time = pd.date_range("2026-03-02 12:00", periods=n, freq="1s")
    frame = pd.DataFrame({"time": time, "x": np.arange(n, dtype=float),
                          "y": np.zeros(n), "z": np.ones(n)})
    return raw.RawFrames("P1", "ses-01", "e4", {rawsignal.MODALITY_ACCELEROMETER: frame},
                         {rawsignal.MODALITY_ACCELEROMETER: 1.0},
                         {rawsignal.MODALITY_ACCELEROMETER: []}, "recorded", "E4")


def test_slicing_keeps_each_modality_and_drops_the_empty_ones():
    frames = _frames()
    cut = raw.slice_frames(frames, pd.Timestamp("2026-03-02 12:00:10"),
                           pd.Timestamp("2026-03-02 12:00:20"))
    assert len(cut.frames[rawsignal.MODALITY_ACCELEROMETER]) == 10
    empty = raw.slice_frames(frames, pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-02"))
    assert empty.frames == {} and empty.rates == {}


def test_slicing_finds_the_breaks_again_on_the_cut_frame():
    # A hole 60 s into the frame is position 59 there, and position 9 of a cut
    # that starts 50 s in. Carried over unchanged it would split the wrong
    # place and draw the hole joined.
    time = pd.date_range("2026-03-02 12:00", periods=60, freq="1s").append(
        pd.date_range("2026-03-02 12:05", periods=60, freq="1s"))
    frame = pd.DataFrame({"time": time, "x": np.arange(120, dtype=float)})
    whole = raw.RawFrames("P1", "ses-01", "axivity", {rawsignal.MODALITY_ACCELEROMETER: frame},
                          {rawsignal.MODALITY_ACCELEROMETER: 1.0},
                          {rawsignal.MODALITY_ACCELEROMETER: [59]}, "recorded", "AX3")
    cut = raw.slice_frames(whole, pd.Timestamp("2026-03-02 12:00:50"),
                           pd.Timestamp("2026-03-02 12:05:10"))
    assert cut.breaks == {rawsignal.MODALITY_ACCELEROMETER: [9]}
    # A cut with no hole in it has no break, whatever the whole frame had.
    before = raw.slice_frames(whole, pd.Timestamp("2026-03-02 12:00:00"),
                              pd.Timestamp("2026-03-02 12:00:30"))
    assert before.breaks == {rawsignal.MODALITY_ACCELEROMETER: []}


def test_slicing_leaves_the_recording_as_it_was_and_shares_no_memory_with_it():
    """The dashboard keeps one whole Axivity recording as a shared object (``cache.raw_session_frames``, a resource)
    and cuts every window from it here: the cut must not change it, and must not be a view into it, or a reader
    of a window could change the recording every later window is cut from."""
    import copy

    whole = _frames(100)
    before = copy.deepcopy(whole)
    frame = whole.frames[rawsignal.MODALITY_ACCELEROMETER]
    windows = [(pd.Timestamp("2026-03-02 12:00:10"), pd.Timestamp("2026-03-02 12:00:20")),
               (pd.Timestamp("2026-03-02 11:00"), pd.Timestamp("2026-03-02 13:00")),  # all of it
               (pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-02"))]  # none of it
    for start, end in windows:
        cut = raw.slice_frames(whole, start, end)
        for piece in cut.frames.values():
            for column in piece.columns:
                assert not np.shares_memory(piece[column].to_numpy(), frame[column].to_numpy()), column
            piece.loc[:, "x"] = -1.0  # what a careless reader of the window might do
    assert whole.frames[rawsignal.MODALITY_ACCELEROMETER] is frame
    pd.testing.assert_frame_equal(frame, before.frames[rawsignal.MODALITY_ACCELEROMETER])
    assert (whole.rates, whole.breaks) == (before.rates, before.breaks)
    assert list(whole.frames) == list(before.frames)


def test_the_note_says_how_many_samples_are_drawn():
    assert "100 points" in raw.window_note(_frames())


def test_the_canonical_panel_is_the_first_channel_this_person_has(tmp_path):
    from . import _fixtures as fx
    from riseup.viz.views import recording as recording_view

    root = fx.write_recording_root(tmp_path / "rec")
    rec = recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    window = raw.canonical_window(rec, rawsignal.MODALITY_BVP, rec.first_date,
                                  rec.first_date + pd.Timedelta(days=1))
    assert window is not None and window.channel == "hr_avg"
    # This cohort has no accelerometer at all, so nothing is stored for it.
    assert raw.canonical_window(rec, rawsignal.MODALITY_ACCELEROMETER, rec.first_date,
                                rec.first_date + pd.Timedelta(days=1)) is None


# --- rasterising ---------------------------------------------------------------------


def test_every_sample_reaches_the_raster():
    n = 50_000
    time = pd.Series(pd.date_range("2026-03-02", periods=n, freq="20ms"))
    values = pd.Series(np.sin(np.arange(n) / 500))
    raster = ds.rasterise(time, values, colour="#2a78d6")
    assert raster.n_points == n
    assert raster.image.shape == (ds.HEIGHT, ds.WIDTH, 4)
    assert raster.image[..., 3].max() > 0  # something was drawn
    assert raster.extent[2] < raster.extent[3]


def test_a_rising_signal_is_drawn_rising():
    """A value high in the data is high on the page: the raster is not upside down."""
    time = pd.Series(pd.date_range("2026-03-02", periods=1_000, freq="1s"))
    raster = ds.rasterise(time, pd.Series(np.linspace(0.0, 10.0, 1_000)), colour="#2a78d6",
                          width=100, height=50)
    ink = raster.image[..., 3]
    # Row 0 is the bottom of the value range (drawn with origin="lower"):
    # the start of the ramp is inked there, its end in the top row.
    assert ink[0, 0] > 0 and ink[-1, -1] > 0
    assert ink[-1, 0] == 0 and ink[0, -1] == 0
    fig = mpl.raw_figure(_frames(), start=pd.Timestamp("2026-03-02 12:00"),
                         end=pd.Timestamp("2026-03-02 12:01"))
    assert all(image.origin == "lower" for ax in fig.axes for image in ax.images)


def test_a_series_with_no_value_rasterises_to_nothing():
    time = pd.Series(pd.date_range("2026-03-02", periods=10, freq="1s"))
    assert ds.rasterise(time, pd.Series([np.nan] * 10), colour="#000000") is None


def test_a_break_is_not_drawn_joined():
    time = pd.Series(pd.date_range("2026-03-02", periods=100, freq="1s"))
    values = pd.Series(np.concatenate([np.zeros(50), np.ones(50)]))
    joined = ds.rasterise(time, values, colour="#000000")
    broken = ds.rasterise(time, values, colour="#000000", breaks=[49])
    # The step between the two halves is drawn when they are joined and not
    # when the recording says there is a hole between them.
    assert broken.image[..., 3].sum() < joined.image[..., 3].sum()


def test_the_raw_figure_puts_the_stored_epochs_under_the_samples():
    frames = _frames()
    start, end = pd.Timestamp("2026-03-02 12:00"), pd.Timestamp("2026-03-02 12:01")
    stored = raw.CanonicalWindow("enmo", "Movement (ENMO, g)",
                                 pd.Series(pd.date_range(start, periods=2, freq="30s")),
                                 pd.Series([0.1, 0.2]), 30)
    fig = mpl.raw_figure(frames, start=start, end=end,
                         canonical={rawsignal.MODALITY_ACCELEROMETER: stored})
    # Each panel is named above it, so the plots keep the figure's width.
    labels = [ax.get_title(loc="left") for ax in fig.axes]
    assert labels[0] == "Acceleration (g)"
    assert "Movement (ENMO, g)" in labels[-1] and "30 s epochs" in labels[-1]
    assert not any(ax.get_ylabel() for ax in fig.axes)
    assert fig.axes[0].images, "the raw panel is a raster"
    assert fig.axes[-1].lines, "the canonical panel is a step line"


# --- E4 in the generic layout: sourcedata/sub-XX/ses-YY/wearable/ ------------------


@pytest.fixture
def release_root(tmp_path):
    return e4fx.write_release_root(tmp_path / "release", hours=2.0)


def test_a_generic_layout_participant_lists_only_their_own_sessions(release_root):
    # Two participants hold a `ses-01` each; each lists their own.
    mine = raw.sessions(release_root, "e4", "sub-001")
    theirs = raw.sessions(release_root, "e4", "sub-002")
    assert [s.session_id for s in mine] == ["ses-01", "ses-02"]
    assert [s.session_id for s in theirs] == ["ses-01"]
    assert theirs[0].start - mine[0].start == pd.Timedelta(days=14)
    assert all(s.end - s.start == pd.Timedelta(hours=2) and s.n_bytes > 0 for s in mine)


def test_a_generic_layout_window_reads_the_participants_own_session(release_root):
    theirs = raw.sessions(release_root, "e4", "sub-002")[0]
    start = theirs.start + pd.Timedelta(minutes=30)
    frames = raw.read_window(release_root, "e4", "sub-002", "ses-01",
                             start=start, end=start + pd.Timedelta(minutes=10))
    assert frames.session_id == "ses-01" and frames.participant_id == "sub-002"
    assert frames.start >= start and frames.end <= start + pd.Timedelta(minutes=10)
    acc = frames.frames[rawsignal.MODALITY_ACCELEROMETER]
    assert len(acc) == pytest.approx(600 * e4fx.ACC_HZ, rel=0.01)
    # The same hours of sub-001's ses-01 lie two weeks before any of these.
    other = raw.read_window(release_root, "e4", "sub-001", "ses-01",
                            start=start, end=start + pd.Timedelta(minutes=10))
    assert other.frames == {}


def test_a_generic_layout_session_without_its_accelerometer_file_is_still_listed(release_root):
    wearable = release_root / "sourcedata" / "sub-001" / "ses-02" / "wearable"
    (wearable / "acc.csv").unlink()
    listed = {s.session_id: s for s in raw.sessions(release_root, "e4", "sub-001")}
    assert set(listed) == {"ses-01", "ses-02"} and listed["ses-02"].start is None
    with pytest.raises(raw.RawNotReadable, match="ACC.csv"):
        raw.read_window(release_root, "e4", "sub-001", "ses-02",
                        start=pd.Timestamp("2021-10-04 14:00"),
                        end=pd.Timestamp("2021-10-04 15:00"))


def test_a_session_another_participant_holds_is_not_this_ones(release_root):
    with pytest.raises(raw.RawNotReadable, match="no session"):
        raw.read_window(release_root, "e4", "sub-002", "ses-02",
                        start=pd.Timestamp("2021-10-04 14:00"),
                        end=pd.Timestamp("2021-10-04 15:00"))


# --- why no skin conductance is usable --------------------------------------------


def _eda_hour(level: float, temperature: float, *, usable: float = 0.0):
    """An hour of 4 Hz skin conductance at one level and temperature, its epochs' usable share."""
    import types

    time = pd.date_range("2026-03-02 13:00", periods=4 * 3600, freq="250ms")
    eda = pd.DataFrame({"time": time, "eda": np.full(len(time), level),
                        "temperature": np.full(len(time), temperature)})
    frames = raw.RawFrames("P1", "ses-01", "e4", {rawsignal.MODALITY_EDA: eda},
                           {rawsignal.MODALITY_EDA: 4.0}, {rawsignal.MODALITY_EDA: []},
                           "reconstructed", "E4")
    epochs = pd.DataFrame({"timestamp": pd.date_range("2026-03-02 13:00", periods=60, freq="1min"),
                           "eda_valid_fraction": np.full(60, usable)})
    return frames, types.SimpleNamespace(epochs=epochs)


_EDA_RECORD = {"modalities": {"eda": {"parameters": {"eda_range_us": [0.05, 60.0],
                                                     "temperature_range_c": [30.0, 40.0]}}}}
_HOUR = (pd.Timestamp("2026-03-02 13:00"), pd.Timestamp("2026-03-02 14:00"))


def test_a_level_below_the_plausible_floor_is_named_as_the_reason():
    frames, rec = _eda_hour(0.004, 33.0)
    note = raw.eda_unusable_note(frames, rec, *_HOUR, _EDA_RECORD)
    assert note.startswith("None of the skin conductance in these hours counts as usable.")
    assert "100 % of the samples were below the 0.05 µS the quality rules accept" in note
    assert "temperature" not in note  # in range: not a reason, not mentioned


def test_a_cold_skin_is_named_with_the_records_own_range():
    frames, rec = _eda_hour(2.0, 28.5)
    note = raw.eda_unusable_note(frames, rec, *_HOUR, _EDA_RECORD)
    assert "Skin temperature was mostly 28.5 °C" in note
    assert "below the 30 °C the skin-conductance rules need" in note
    assert "µS the quality rules accept" not in note


def test_nothing_is_said_when_neither_rule_is_the_reason_or_the_share_is_not_zero():
    # Level and temperature in range: the slew rule or the margin did it; no guess.
    assert raw.eda_unusable_note(*_eda_hour(2.0, 33.0), *_HOUR, _EDA_RECORD) is None
    # Some of the hour is usable: there is nothing to explain.
    assert raw.eda_unusable_note(*_eda_hour(0.004, 33.0, usable=0.4), *_HOUR, _EDA_RECORD) is None
    # No record, no thresholds: nothing to compare with.
    assert raw.eda_unusable_note(*_eda_hour(0.004, 33.0), *_HOUR, None) is None


def test_a_temperature_rule_that_did_not_run_is_never_the_reason():
    record = {"modalities": {"eda": {**_EDA_RECORD["modalities"]["eda"],
                                     "rule_3_skipped_reason": "no temperature"}}}
    assert raw.eda_unusable_note(*_eda_hour(2.0, 28.5), *_HOUR, record) is None


def test_a_share_is_drawn_from_none_to_all():
    frames, rec = _eda_hour(0.004, 33.0)
    rec.epochs = rec.epochs.assign(eda_scl_mean=np.nan)
    rec.devices, rec.epoch_length_s = ("E4",), 60
    window = raw.canonical_window(rec, rawsignal.MODALITY_EDA, *_HOUR)
    assert window.channel == "eda_valid_fraction" and window.limits == (0.0, 1.0)
