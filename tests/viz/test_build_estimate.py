"""``viz.views.build_estimate``: a build's time, said before it starts, from listings alone."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from riseup.viz.views import build_estimate as be
from riseup.viz.views import preprocess as pp

RATES = be.Rates(per_recording_s=10.0,
                 per_unit_s={be.COMPONENT_MOVEMENT: 1.0, be.COMPONENT_EDA: 2.0, be.COMPONENT_PULSE: 0.5,
                             be.COMPONENT_PULSE_QUALITY: 3.0},
                 measured="a test", checked="a test")


def _sizes() -> pd.DataFrame:
    return pd.DataFrame({
        "participant_id": ["sub-001", "sub-001", "sub-002"],
        "recording": ["sub-001/ses-01", "sub-001/ses-02", "sub-002/ses-01"],
        be.COMPONENT_MOVEMENT: [10.0, 10.0, 20.0], be.COMPONENT_EDA: [1.0, 1.0, 2.0],
        be.COMPONENT_PULSE: [4.0, 4.0, 8.0], be.COMPONENT_PULSE_QUALITY: [4.0, 4.0, 8.0],
    })


@pytest.fixture
def rates(monkeypatch):
    monkeypatch.setitem(be.BUILD_RATES, "e4", RATES)


def test_the_estimate_is_the_fixed_cost_plus_each_signal_processed(rates):
    every = be.estimate_build(_sizes(), "e4", {"sensors": ["accelerometer", "eda", "bvp"]})
    # 3 recordings x 10 s + 40 MB x 1 + 4 x 2 + 16 x 0.5 + 16 x 3
    assert every.seconds == 30 + 40 + 8 + 8 + 48
    assert every.movement_only_seconds == 70
    assert (every.n_recordings, every.n_participants) == (3, 2)
    no_quality = be.estimate_build(_sizes(), "e4", {"sensors": ["accelerometer", "bvp"], "no_bvp_quality": True})
    assert no_quality.seconds == 30 + 40 + 8


def test_only_the_people_named_are_counted(rates):
    one = be.estimate_build(_sizes(), "e4", {"sensors": ["accelerometer"], "participants": ["sub-002"]})
    assert (one.seconds, one.n_recordings, one.n_participants) == (10 + 20, 1, 1)
    assert "for 1 recording from 1 person," in be.estimate_words(one, "e4")


def test_a_pathway_never_measured_has_no_estimate_and_says_so():
    assert be.estimate_build(_sizes(), "aou", {}) is None
    assert "no time estimate" in be.estimate_words(None, "aou")


def test_the_words_round_as_far_as_an_estimate_deserves(rates):
    assert [be.duration_words(s) for s in (40, 400, 3000, 3600, 5400, 23400)] == [
        "under a minute", "about 7 minutes", "about 50 minutes", "about 1 hour", "about 1½ hours",
        "about 6½ hours"]
    words = be.estimate_words(be.estimate_build(_sizes(), "e4", {"sensors": ["accelerometer", "eda", "bvp"]}), "e4")
    assert "for 3 recordings from 2 people" in words and "Movement alone would take" in words
    assert f"as timed on {be.MEASURED_ON}. {be.ELSEWHERE_WORDS}" in words
    assert "several times longer" in words and "plug the computer in" in words
    assert words.endswith("Once the build has written 2 batches, the time left is worked out from its own pace.")


def test_the_sizes_of_an_e4_root_come_from_its_listing(tmp_path):
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_release_root(tmp_path / "release", hours=0.05)
    sizes = be.recording_sizes(root, "e4")
    assert len(sizes) and sizes["participant_id"].notna().all()
    assert (sizes[be.COMPONENT_MOVEMENT] > 0).all() and (sizes[be.COMPONENT_PULSE] > 0).all()


def test_a_bucket_or_an_unknown_pathway_has_no_sizes(tmp_path):
    with pytest.raises(ValueError, match="this computer"):
        be.recording_sizes("gs://bucket/study", "e4")
    with pytest.raises(ValueError, match="aou"):
        be.recording_sizes(tmp_path, "aou")


def test_every_measured_pathway_counts_in_units_it_declares():
    for pathway, rates in be.BUILD_RATES.items():
        assert set(rates.per_unit_s) <= set(be.UNITS[pathway]), pathway
        assert rates.measured and rates.checked


def test_until_two_batches_are_written_the_estimate_stands_in_for_the_pace():
    start = dt.datetime(2026, 10, 27, 10, 0, tzinfo=dt.timezone.utc)
    now = start + dt.timedelta(minutes=10)
    left = pp.time_left(started=start, now=now, done_at_start=0, done=1, total=4, estimate_s=3600)
    assert left == dt.timedelta(minutes=50)
    assert pp.time_left(started=start, now=start + dt.timedelta(hours=2), done_at_start=0, done=1, total=4,
                        estimate_s=3600) is None  # the estimate has run out: too early to say
    resumed = pp.time_left(started=start, now=now, done_at_start=2, done=2, total=4, estimate_s=3600)
    assert resumed == dt.timedelta(minutes=20)  # half the batches left: half the estimate


def test_the_live_line_says_a_build_has_outlasted_its_estimate_rather_than_the_estimate_alone():
    """A build of one batch is never counted until its tables are finished, so its pace is never measured: the line
    said "The whole build should take under a minute" for the 4.5 minutes it took. Past the estimate it says the
    build is taking longer, and why it can; with batches counted, the same where the estimate has run out."""
    start = dt.datetime(2026, 11, 19, 10, 0, tzinfo=dt.timezone.utc)
    within = pp.live_progress_words(progress=None, started=start, now=start + dt.timedelta(seconds=30),
                                    done_at_start=0, estimate_s=40)
    assert within == f"{pp.FIRST_BATCH_WORDS} The whole build should take under a minute."
    past = pp.live_progress_words(progress=None, started=start, now=start + dt.timedelta(minutes=4, seconds=30),
                                  done_at_start=0, estimate_s=40)
    assert past == (f"{pp.FIRST_BATCH_WORDS} It is taking longer than the estimate of under a minute, "
                    f"{pp.OVER_ESTIMATE_CAUSE}.")
    assert pp.live_progress_words(progress=None, started=start, now=start, done_at_start=0,
                                  estimate_s=None) == pp.FIRST_BATCH_WORDS

    one = pp.Progress(n_done=1, n_total=4)
    started = f"started {start.astimezone():%H:%M}"
    assert pp.live_progress_words(progress=one, started=start, now=start + dt.timedelta(minutes=10), done_at_start=0,
                                  estimate_s=3600) == f"1 of 4 batches · {started} · about 50 minutes left"
    over = pp.live_progress_words(progress=one, started=start, now=start + dt.timedelta(hours=2), done_at_start=0,
                                  estimate_s=3600)
    assert over == (f"1 of 4 batches · {started} · taking longer than the estimate of about 1 hour, "
                    f"{pp.OVER_ESTIMATE_CAUSE}")
    paced = pp.live_progress_words(progress=pp.Progress(n_done=2, n_total=4), started=start,
                                   now=start + dt.timedelta(hours=2), done_at_start=0, estimate_s=3600)
    assert paced.endswith("about 2 hours left")  # its own pace, whatever the estimate said
    finishing = pp.live_progress_words(progress=pp.Progress(n_done=4, n_total=4), started=start,
                                       now=start + dt.timedelta(hours=2), done_at_start=0, estimate_s=60)
    assert finishing == f"4 of 4 batches · {started}"  # the tables are being finished: no time is known
    assert pp.live_progress_words(progress=one, started=None, now=start, done_at_start=0,
                                  estimate_s=60) == "1 of 4 batches"  # a run started elsewhere


def test_recordings_shorter_than_the_session_gate_are_left_out_where_their_length_is_known(rates):
    sizes = _sizes().assign(duration_h=[2.0, 30.0, float("nan")])
    kept = be.within_gate(sizes, 6.0)
    assert list(kept["recording"]) == ["sub-001/ses-02", "sub-002/ses-01"]  # an unknown length is kept
    assert be.within_gate(sizes, 0) is sizes
    estimate = be.estimate_build(sizes, "e4", {"sensors": ["accelerometer"], "min_session_hours": 6.0})
    assert estimate.n_recordings == 2


# --- memory ------------------------------------------------------------------------------------------------------

MEMORY = {
    be.MEMORY_MOVEMENT: be.MemoryRates(base_bytes=100, per_unit_all=1.0, per_unit_largest_visit=10.0, measured="a test"),
    be.MEMORY_EVERY: be.MemoryRates(base_bytes=100, per_unit_all=2.0, per_unit_largest_visit=20.0, measured="a test"),
}


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setitem(be.MEMORY_RATES, "e4", MEMORY)


def test_a_participant_s_memory_follows_all_their_files_and_their_largest_visit(memory):
    movement = be.memory_by_participant(_sizes(), "e4", {"sensors": ["accelerometer"]})
    # sub-001: two visits of 10 MB; sub-002: one of 20 MB. Largest first.
    assert movement.to_dict() == {"sub-002": 100 + 20 + 200, "sub-001": 100 + 20 + 100}
    assert list(movement.index) == ["sub-002", "sub-001"]
    every = be.memory_by_participant(_sizes(), "e4", {"sensors": ["accelerometer", "eda", "bvp"]})
    # every signal's files, pulse quality not counted twice: sub-002 is 20 + 2 + 8 MB in one visit.
    assert every["sub-002"] == 100 + 2 * 30 + 20 * 30


def test_some_signals_are_estimated_with_every_signal_s_rates(memory):
    assert be.memory_configuration({"sensors": ["accelerometer", "eda"]}) == be.MEMORY_EVERY
    assert be.memory_configuration({"sensors": ["accelerometer"]}) == be.MEMORY_MOVEMENT
    assert be.memory_configuration({}) == be.MEMORY_MOVEMENT  # a movement-only pathway names no sensors


def test_only_the_people_chosen_are_sized_and_an_unmeasured_format_is_not(memory, monkeypatch):
    one = be.memory_by_participant(_sizes(), "e4", {"sensors": ["accelerometer"], "participants": ["sub-001"]})
    assert list(one.index) == ["sub-001"]
    monkeypatch.delitem(be.MEMORY_RATES, "axivity")  # every raw-sensor format is measured: unmeasure one
    assert be.memory_by_participant(_sizes(), "axivity", {}) is None


def test_recordings_without_a_person_each_count_as_one(memory):
    # As on an E4 vendor export whose participants file names none of its recordings.
    unnamed = _sizes().assign(participant_id=None)
    assert len(be.memory_by_participant(unnamed, "e4", {"sensors": ["accelerometer"]})) == 3


def test_embraceplus_memory_follows_its_whole_files():
    assert be.memory_components("eplus", be.MEMORY_EVERY) == (be.COMPONENT_MOVEMENT,)
    assert be.memory_components("e4", be.MEMORY_EVERY) == (be.COMPONENT_MOVEMENT, be.COMPONENT_EDA, be.COMPONENT_PULSE)
