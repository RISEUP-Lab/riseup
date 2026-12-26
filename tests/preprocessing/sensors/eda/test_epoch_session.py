"""Tests for the EDA session entry point, and for what it does with holes.

``epoch_session`` is where the pipeline meets the time axis: it is the only
place in ``sensors/eda/`` that sees ``time`` at all, and so the only place that
can tell the decomposition where the device stopped recording. Everything below
it works in sample positions.

The load-bearing test here is
:func:`test_a_session_with_no_hole_is_unchanged_by_the_break_machinery`. Every
E4 session is one uninterrupted block by construction of
``datasets/e4/adapt.build_time_axis``, so this pins that no E4 value moves
whatever ``max_gap_s`` is set to.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors import eda

FS = 4.0
SEED = 20260831


def _simulated(duration_s=600, scr_number=12):
    nk = pytest.importorskip("neurokit2")
    return nk.eda_simulate(
        duration=duration_s,
        sampling_rate=int(FS),
        scr_number=scr_number,
        drift=0.01,
        random_state=SEED,
    )


def _chunk(values, *, gap_at=None, gap_s=0.0):
    """One session's EDA frame, optionally with a hole after ``gap_at``."""
    offsets = np.arange(values.size) * 250
    if gap_at is not None:
        offsets[gap_at + 1 :] += int(gap_s * 1000)
    time = pd.Timestamp("2026-01-01") + pd.to_timedelta(offsets, unit="ms")
    return pd.DataFrame({"time": time, "session_id": "s1", "eda": values})


def test_a_session_with_no_hole_is_unchanged_by_the_break_machinery():
    """No E4 value depends on ``max_gap_s``: an E4 session has no hole."""
    chunk = _chunk(_simulated())
    baseline = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    assert baseline["qc"]["n_breaks"] == 0
    assert baseline["qc"]["break_seconds"] == 0.0

    # No hole exists, so no tolerance can find one -- including a very tight one.
    for max_gap_s in (0.3, 60.0, 3600.0):
        other = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=max_gap_s)
        pd.testing.assert_frame_equal(baseline["epochs"], other["epochs"])
        assert other["qc"]["n_segments"] == baseline["qc"]["n_segments"]


def test_a_hole_is_counted_and_measured_on_the_qc_record():
    chunk = _chunk(_simulated(), gap_at=1199, gap_s=1800.0)
    qc = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)["qc"]
    assert qc["n_breaks"] == 1
    assert qc["break_seconds"] == pytest.approx(1800.25)


def test_the_resolved_tolerance_is_recorded_not_the_callers_none():
    """A QC record saying "default" names no number, and this one moves counts."""
    chunk = _chunk(_simulated())
    default = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    assert default["qc"]["parameters"]["max_gap_s"] == pytest.approx(1.5 / FS)
    explicit = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=45.0)
    assert explicit["qc"]["parameters"]["max_gap_s"] == 45.0


def test_a_hole_splits_the_decomposition_and_a_wide_tolerance_welds_it_again():
    values = np.concatenate([_simulated(duration_s=300), _simulated(duration_s=300) + 5.0])
    chunk = _chunk(values, gap_at=1199, gap_s=1800.0)

    cut = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    welded = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=3600.0)

    assert cut["qc"]["n_segments"] == 2
    assert welded["qc"]["n_segments"] == 1
    # The weld fabricates responses out of the level change across the hole.
    assert welded["qc"]["n_scr"] > cut["qc"]["n_scr"]


def test_the_kleckner_verdict_is_not_told_about_holes():
    """The published rules stay applied to the samples they are given.

    Rule 2 reads the step across a hole as an impossibly fast slew and marks
    the junction invalid. That is conservative and is left exactly as it is:
    with the despiking filter off, the valid fraction cannot depend on the
    tolerance. With it on, the tolerance decides where the filter is cut (see
    the test below), and that is the only route by which it reaches the rules.
    """
    chunk = _chunk(_simulated(), gap_at=1199, gap_s=1800.0)
    tight = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=0.3, despike=False)
    wide = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=3600.0, despike=False)
    assert tight["qc"]["valid_fraction"] == wide["qc"]["valid_fraction"]
    assert tight["qc"]["rule_fractions"] == wide["qc"]["rule_fractions"]


# --- the despiking filter (Kleckner et al. 2018, section II-C) ---------------


def test_the_despiking_filter_is_cut_at_a_hole():
    """Filtered across the hole, a dead electrode would borrow a live level.

    Before the hole the electrode reads 0.5 microsiemens; after it, 0.0, which
    rule 1 rejects everywhere. Cut at the hole, every sample after it stays
    invalid. Welded by a wide tolerance, the filter pulls the first of them
    above 0.05 and they would read as valid skin contact.
    """
    values = np.concatenate([np.full(1200, 0.5), np.full(1200, 0.0)])
    chunk = _chunk(values, gap_at=1199, gap_s=1800.0)
    cut = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    welded = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=3600.0)
    after_hole = 1200 / values.size
    assert cut["qc"]["rule_fractions"]["out_of_range"] == pytest.approx(after_hole)
    assert welded["qc"]["rule_fractions"]["out_of_range"] < after_hole


def test_the_filtered_signal_feeds_the_rules_and_nothing_else():
    """SCR detection reads the signal as recorded.

    On a signal no rule rejects, filtered or not, the verdict is the same
    either way, so any difference in the epoch channels could only come from
    the decomposition reading the filtered signal. There is none.
    """
    chunk = _chunk(_simulated())
    on = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    off = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, despike=False)
    assert on["qc"]["valid_fraction"] == off["qc"]["valid_fraction"] == 1.0
    pd.testing.assert_frame_equal(on["epochs"], off["epochs"])
    assert on["qc"]["n_scr"] == off["qc"]["n_scr"] > 0


def test_the_conductance_level_is_the_mean_of_the_recorded_samples():
    """``eda_scl_mean`` averages what the device recorded, not the filtered signal.

    A spike on an epoch's last sample: the filter would spread half of it into
    the next epoch, so a mean of the filtered signal would carry about half of
    it. The recorded mean carries all of it.
    """
    values = np.full(int(600 * FS), 2.0)
    last_of_first_epoch = int(60 * FS) - 1
    values[last_of_first_epoch] = 2.4  # 1.6 uS/s: no rule flags it
    chunk = _chunk(values)
    out = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    assert out["qc"]["valid_fraction"] == 1.0
    first = out["epochs"]["eda_scl_mean"].iloc[0]
    assert first == pytest.approx(values[: int(60 * FS)].mean(), abs=1e-12)


def test_the_qc_record_carries_the_filter_design():
    chunk = _chunk(_simulated())
    qc = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)["qc"]
    despike = qc["parameters"]["despike"]
    assert despike["applied"] is True
    assert despike["numtaps"] == 257
    assert despike["cutoff_hz"] == 0.35
    assert despike["fs"] == FS
    assert despike["window"] == "hamming"
    assert "Kleckner" in despike["reference"]
    assert qc["n_samples_unfiltered"] == 0


def test_a_run_without_the_filter_says_so():
    chunk = _chunk(_simulated())
    qc = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, despike=False)["qc"]
    assert qc["parameters"]["despike"] == {"applied": False}
    assert qc["n_samples_unfiltered"] == qc["n_samples"]


# --- a temperature column with no value --------------------------------------


def _with_temperature(values, temperature):
    chunk = _chunk(values)
    chunk["temperature"] = temperature
    return chunk


def test_a_temperature_column_holding_no_value_is_no_column():
    """Rule 3 does not run, rather than invalidating every sample."""
    values = _simulated()
    absent = eda.epoch_session(_chunk(values), epoch_length_s=60, fs=FS)
    empty = eda.epoch_session(
        _with_temperature(values, np.nan), epoch_length_s=60, fs=FS
    )
    assert empty["qc"]["has_temperature"] is False
    assert empty["qc"]["rule_fractions"]["temperature"] is None
    assert empty["qc"]["valid_fraction"] == absent["qc"]["valid_fraction"] == 1.0
    pd.testing.assert_frame_equal(empty["epochs"], absent["epochs"])
    assert empty["qc"]["rule_3_skipped_reason"] == eda.RULE_3_SKIPPED_ALL_MISSING
    assert absent["qc"]["rule_3_skipped_reason"] == eda.RULE_3_SKIPPED_NO_COLUMN


def test_a_partly_missing_temperature_still_runs_rule_3():
    """Only a column with no value at all is absent; a gap in it is a gap."""
    values = _simulated()
    temperature = np.full(values.size, 33.0)
    temperature[:400] = np.nan
    qc = eda.epoch_session(
        _with_temperature(values, temperature), epoch_length_s=60, fs=FS
    )["qc"]
    assert qc["has_temperature"] is True
    assert qc["rule_3_skipped_reason"] is None
    assert qc["rule_fractions"]["temperature"] == pytest.approx(400 / values.size)


def test_a_participant_whose_sessions_disagree_on_temperature():
    """Three E4 sessions, the middle one without TEMP.

    ``datasets/e4/adapt.adapt_subject`` keeps the EDA stream for every session,
    so the concatenated EDA frame carries ``temperature`` as ``NaN`` for the
    session that had none. Each session is then scored on its own, as
    ``sensors_extraction`` hands it over: rule 3 runs where a temperature was
    recorded, and is skipped, with its reason, where none was.
    """
    from riseup.preprocessing.datasets.e4 import adapt
    from tests.preprocessing.datasets.e4 import _fixtures

    n_eda = int(600 * FS)
    sessions = []
    for k, session_id in enumerate(("1000001", "1000002", "1000003")):
        session = _fixtures.make_session_dict(
            session_id=session_id,
            t0_unix=_fixtures.DEFAULT_T0_UNIX + k * 86400,
            n_acc=int(600 * _fixtures.ACC_HZ),
            with_temperature=session_id != "1000002",
            seed=k,
        )
        session["streams"]["EDA"] = {
            "t0_unix": session["streams"]["ACC"]["t0_unix"],
            "fs": FS,
            "values": _simulated() + k,
            "n_samples": n_eda,
        }
        sessions.append(session)
    raw, _ = adapt.adapt_subject(sessions)
    frame = raw["eda"]
    assert frame["temperature"].isna().any() and frame["temperature"].notna().any()
    # The accelerometer frame keeps it the same way, so temp_avg is empty for that session alone.
    accelerometer = raw["accelerometer"].set_index("session_id")["temperature"]
    assert accelerometer.loc["1000002"].isna().all() and accelerometer.drop("1000002").notna().all()

    reports = {
        session_id: eda.epoch_session(chunk, epoch_length_s=60, fs=FS)["qc"]
        for session_id, chunk in frame.groupby("session_id", sort=True)
    }
    assert reports["1000002"]["has_temperature"] is False
    assert reports["1000002"]["rule_3_skipped_reason"] == eda.RULE_3_SKIPPED_ALL_MISSING
    assert reports["1000002"]["valid_fraction"] > 0.9
    for session_id in ("1000001", "1000003"):
        assert reports[session_id]["has_temperature"] is True
        assert reports[session_id]["rule_3_skipped_reason"] is None


def test_a_length_that_does_not_tile_a_day_is_refused_before_any_processing(monkeypatch):
    """An epoch length that does not tile a day is refused at the public
    boundary: nothing runs on a grid that cannot hold it."""
    from riseup.preprocessing.sensors.eda import quality

    def _unreachable(*args, **kwargs):  # pragma: no cover - the point is it is never called
        raise AssertionError("the filter ran before the epoch length was checked")

    monkeypatch.setattr(quality, "despike", _unreachable)
    with pytest.raises(ValueError, match="divide 86400"):
        eda.epoch_session(_chunk(np.full(400, 2.0)), epoch_length_s=7, fs=FS)


@pytest.mark.parametrize("fs", [FS, None], ids=["given", "inferred"])
def test_a_tolerance_below_one_sampling_interval_is_refused_before_the_filter(monkeypatch, fs):
    """At 4 Hz a tolerance of 0.2 s made each of a session's intervals a hole, so
    no stretch was filtered and every response count was empty. It is refused
    once the rate is known, given or read from the times, before the filter."""
    from riseup.preprocessing.sensors.eda import quality

    def _unreachable(*args, **kwargs):  # pragma: no cover - the point is it is never called
        raise AssertionError("the filter ran before the tolerance was checked")

    monkeypatch.setattr(quality, "despike", _unreachable)
    with pytest.raises(ValueError, match="less than one sampling interval"):
        eda.epoch_session(_chunk(np.full(400, 2.0)), epoch_length_s=60, fs=fs, max_gap_s=0.2)


def test_a_tolerance_of_one_sampling_interval_changes_nothing_on_a_session_without_a_hole():
    chunk = _chunk(_simulated())
    baseline = eda.epoch_session(chunk, epoch_length_s=60, fs=FS)
    tight = eda.epoch_session(chunk, epoch_length_s=60, fs=FS, max_gap_s=1 / FS)
    pd.testing.assert_frame_equal(baseline["epochs"], tight["epochs"])
    assert tight["qc"]["n_breaks"] == 0
