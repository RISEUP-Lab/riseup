"""Webster's rescoring rules (``rescoring.py``) and their substitution into skdh's ``Sleep``.

Each rule is pinned on a hand-built minute series, written as runs: ``_series("S10 W4 S8")`` is
ten minutes asleep, four awake, eight asleep (``1`` asleep, ``0`` awake, skdh's convention). The
substitution tests run skdh's real ``Sleep`` and check that its endpoints and per-minute output
come from Webster's rules, and that skdh's own rescoring never runs.
"""

import numpy as np
import pandas as pd
import pytest
# riseup.preprocessing before skdh, so that LightGBM's stand-in runs first where LightGBM cannot load.
import riseup.preprocessing  # noqa: F401
import skdh.sleep.sleep as skdh_sleep
from skdh.sleep.sleep_classification import compute_sleep_predictions

from riseup.preprocessing.sensors.accelerometer import rescoring, sleep_window


def _series(spec: str) -> np.ndarray:
    out = []
    for token in spec.split():
        out.extend([1 if token[0] == "S" else 0] * int(token[1:]))
    return np.array(out, dtype=np.int_)


def _rescored(spec: str) -> np.ndarray:
    return rescoring.webster_rescore(_series(spec))


def _fired(spec: str) -> dict[str, int]:
    return {k: int(v.sum()) for k, v in rescoring.webster_rule_masks(_series(spec)).items()}


# --- one hand-built series per rule ------------------------------------------------------------


def test_rule_a_rescores_one_minute_after_four_of_wake():
    assert (_rescored("S10 W4 S8") == _series("S10 W5 S7")).all()
    assert _fired("S10 W4 S8") == {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0}
    # three minutes of wake are not enough
    assert (_rescored("S10 W3 S8") == _series("S10 W3 S8")).all()


def test_rule_b_rescores_three_minutes_after_ten_of_wake():
    assert (_rescored("S10 W10 S8") == _series("S10 W13 S5")).all()
    assert _fired("S10 W10 S8")["b"] == 3
    assert _fired("S10 W9 S8")["b"] == 0


def test_rule_c_rescores_four_minutes_after_fifteen_of_wake():
    assert (_rescored("S10 W15 S8") == _series("S10 W19 S4")).all()
    assert _fired("S10 W15 S8")["c"] == 4
    assert _fired("S10 W14 S8")["c"] == 0


def test_rule_d_rescores_six_minutes_of_sleep_inside_ten_of_wake_each_side():
    assert (_rescored("S20 W10 S6 W10") == _series("S20 W26")).all()
    assert _fired("S20 W10 S6 W10") == {"a": 1, "b": 3, "c": 0, "d": 6, "e": 0}
    # seven minutes is too long for (d); (a) and (b) still take the first three
    assert (_rescored("S20 W10 S7 W10") == _series("S20 W13 S4 W10")).all()
    # nine minutes of wake after is too short: only (a) and (b) fire
    assert (_rescored("S20 W10 S6 W9") == _series("S20 W13 S3 W9")).all()


def test_rule_e_rescores_ten_minutes_of_sleep_inside_twenty_of_wake_each_side():
    assert (_rescored("S30 W20 S10 W20") == _series("S30 W50")).all()
    assert _fired("S30 W20 S10 W20") == {"a": 1, "b": 3, "c": 4, "d": 0, "e": 10}
    # eleven minutes is too long for (e): (c) takes the first four
    assert (_rescored("S30 W20 S11 W20") == _series("S30 W24 S7 W20")).all()


# --- what the paper leaves open, answered as pyActigraphy's rescore() does ---------------------


def test_every_rule_reads_the_original_scores_not_another_rules_output():
    # Original: S1 follows four minutes of wake, so (a) rescores it; the S10 follows five, so (a)
    # takes its first minute. Applied in sequence, the rescored S1 would make ten minutes of wake
    # before the S10 and (b) would take three; on the original scores it takes one.
    assert (_rescored("S20 W4 S1 W5 S10") == _series("S20 W11 S9")).all()


def test_a_short_run_after_long_wake_is_left_to_the_rules_whose_length_it_meets():
    # two minutes after ten of wake: (b) needs a run of three, so only (a) fires
    assert (_rescored("S20 W10 S2 W3 S20") == _series("S20 W11 S1 W3 S20")).all()


def test_d_rescores_the_whole_stretch_between_two_long_wake_runs():
    # Two two-minute runs split by one minute of wake: the stretch between the ten-minute wake
    # runs is five minutes, at most six, so (d) rescores it whole (rescore_if_surrounded).
    assert _fired("S20 W10 S2 W1 S2 W10")["d"] == 4
    assert (_rescored("S20 W10 S2 W1 S2 W10") == _series("S20 W25")).all()


def test_no_wake_is_assumed_beyond_the_scored_series():
    # A run at the start has no wake before it: nothing rescores the S3. The S40 after thirty
    # minutes of wake loses four to (a)-(c).
    assert (_rescored("S3 W30 S40") == _series("S3 W34 S36")).all()
    # A run at the end has no wake after it: (d) and (e) never fire.
    assert _fired("S40 W30 S3")["d"] == 0 and _fired("S40 W30 S3")["e"] == 0
    # The wake before a run counts from the series' first minute.
    assert (_rescored("W4 S8") == _series("W5 S7")).all()


def test_wake_is_never_rescored_to_sleep_and_the_dtype_is_kept():
    spec = _series("W5 S3 W12 S1 W30 S2 W2")
    out = rescoring.webster_rescore(spec)
    assert out.dtype == spec.dtype
    assert not (out > spec).any()
    assert rescoring.webster_rescore(np.array([], dtype=np.int_)).size == 0


# pyActigraphy's rescore(), transcribed from pyActigraphy/sleep/scoring/utils.py at commit
# 0d7bf5b4 (master, 2024-03-27), numba decorators dropped; the package does not install on this
# Python. The oracle the module is held to.
def _pya_consecutive_values(x, target=1, min_length=10):
    targets = np.concatenate(([0], np.equal(x, target).view(np.int8), [0]))
    absdiff = np.abs(np.diff(targets))
    ranges = np.where(absdiff == 1)[0].reshape(-1, 2)
    return ranges[np.where(ranges[:, 1] - ranges[:, 0] >= min_length)]


def _pya_rescore_if_preceded(scoring, n_periods, n_previous, sleep_score=1):
    indices = _pya_consecutive_values(scoring, target=sleep_score, min_length=n_periods)
    mask = np.ones_like(scoring)
    for index in indices:
        if (index[0] < n_previous) or (index[1] > len(scoring)):
            continue
        if np.all(scoring[index[0] - n_previous:index[0]] == 0):
            mask[index[0]:index[0] + n_periods] = 0
    return mask


def _pya_rescore_if_surrounded(scoring, n_periods, n_surround, sleep_score=1):
    indices = _pya_consecutive_values(scoring, target=np.abs(sleep_score - 1), min_length=n_surround)
    mask = np.ones_like(scoring)
    for idx in range(indices.shape[0] - 1):
        sleep_duration = indices[idx + 1][0] - indices[idx][1]
        if sleep_duration <= n_periods:
            mask[indices[idx][1]:indices[idx + 1][0]] = 0
    return mask


def _pya_rescore(scoring):
    masks = np.empty((5, len(scoring)))
    masks[0] = _pya_rescore_if_preceded(scoring, n_periods=1, n_previous=4)
    masks[1] = _pya_rescore_if_preceded(scoring, n_periods=3, n_previous=10)
    masks[2] = _pya_rescore_if_preceded(scoring, n_periods=4, n_previous=15)
    masks[3] = _pya_rescore_if_surrounded(scoring, n_periods=6, n_surround=10)
    masks[4] = _pya_rescore_if_surrounded(scoring, n_periods=10, n_surround=20)
    return np.prod(masks, axis=0)


@pytest.mark.parametrize("seed", range(20))
def test_the_rescoring_equals_pyactigraphys_on_random_series(seed):
    rng = np.random.default_rng(seed)
    # runs of 1-30 minutes, alternating, so every rule and edge is exercised
    lengths = rng.integers(1, 31, size=60)
    first = int(rng.integers(0, 2))
    scores = np.concatenate([np.full(n, (first + i) % 2, dtype=np.int_)
                             for i, n in enumerate(lengths)])
    expected = (scores * _pya_rescore(scores)).astype(np.int_)
    assert (rescoring.webster_rescore(scores) == expected).all()


# --- skdh's own rescoring is bypassed ----------------------------------------------------------


def test_websters_rules_keep_the_first_bout_skdh_erases():
    """A minimal case: skdh erases the 48-min first bout; Webster's rules do not."""
    ai = np.zeros(120)
    ai[50] = ai[56] = 50.0
    raw = compute_sleep_predictions(ai, rescore=False)
    assert (raw == _series("S48 W13 S59")).all()
    assert compute_sleep_predictions(ai).sum() == 56  # skdh as installed: the defect
    ours = sleep_window._webster_predictions(ai)
    # (a) and (b) take the first three minutes of the 59-min bout after 13 min of wake; skdh's
    # day window starts asleep, so nothing rescores the first bout
    assert (ours == _series("S48 W16 S56")).all()
    assert (sleep_window._webster_predictions(ai, rescore=False) == raw).all()


def _synthetic_two_nights(seed: int = 0):
    """Two days at 20 Hz: still nights (23:00-07:00) with a few restless minutes, active days."""
    rng = np.random.default_rng(seed)
    fs = 20.0
    n = int(2 * 24 * 3600 * fs)
    time = pd.date_range("2026-01-01 08:00:00", periods=n, freq="50ms")
    unix = np.asarray(time, dtype="datetime64[ns]").astype("int64") / 1e9
    hours = (unix / 3600) % 24
    night = (hours >= 23) | (hours < 7)
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel[~night] += rng.normal(0, 0.3, size=(int(np.sum(~night)), 3))
    accel[night] += rng.normal(0, 0.005, size=(int(np.sum(night)), 3))
    # restless minutes inside each night, so Cole-Kripke scores some wake there
    minute = ((unix // 60) % (24 * 60)).astype(int)
    restless = night & np.isin(minute, [60, 61, 62, 63, 64, 120, 200, 201, 202])
    accel[restless] += rng.normal(0, 0.2, size=(int(np.sum(restless)), 3))
    return time, accel, np.ones(n, dtype=bool)


class _RecordingSleep(skdh_sleep.Sleep):
    """skdh's own ``Sleep``, keeping a handle on the instance ``detect_sleep`` made."""

    made: list = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        _RecordingSleep.made.append(self)


def test_skdh_endpoints_and_rest_predictions_come_from_the_webster_rescoring(monkeypatch):
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    real = sleep_window.webster_rescore

    def spy(predictions):
        out = real(predictions)
        seen.append((np.array(predictions), out))
        return out

    monkeypatch.setattr(sleep_window, "webster_rescore", spy)
    monkeypatch.setattr(sleep_window, "Sleep", _RecordingSleep)
    time, accel, wear = _synthetic_two_nights()
    result = sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_day_hours": 1})

    proc = _RecordingSleep.made[-1]
    aux = proc.sleep_aux
    assert len(aux["day n"]) >= 1
    assert len(seen) == len(aux["day n"])
    nightly = result["nightly"].set_index("day_n")
    for (raw, rescored), predictions, day_n, (start, stop) in zip(
            seen, aux["rest predictions"], aux["day n"], aux["tso indices"]):
        assert predictions is rescored
        assert (rescored == rescoring.webster_rescore(raw)).all()
        assert nightly.loc[day_n + 1, "total_sleep_time"] == rescored[start:stop].sum()


def test_skdh_is_left_as_it_was_after_detect_sleep(monkeypatch):
    time, accel, wear = _synthetic_two_nights()
    sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_day_hours": 1})
    assert skdh_sleep.compute_sleep_predictions is compute_sleep_predictions


def test_the_substitution_is_refused_when_skdh_no_longer_calls_that_name(monkeypatch):
    monkeypatch.setattr(skdh_sleep, "compute_sleep_predictions", lambda *a, **k: None)
    time, accel, wear = _synthetic_two_nights()
    with pytest.raises(RuntimeError, match="no longer calls"):
        sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_day_hours": 1})


def test_a_night_scored_without_the_substitution_raises(monkeypatch):
    class _ScoresElsewhere(skdh_sleep.Sleep):
        def predict(self, **kwargs):
            self.sleep_aux = {"start time": [pd.Timestamp("2026-01-01 12:00")], "day n": [0],
                              "rest predictions": [np.ones(1440, dtype=np.int_)],
                              "tso indices": [[600, 1000]]}
            return {"Day N": [1], "Date": ["2026-01-01"], "TSO Start Timestamp": [np.nan],
                    "TSO Start": [np.nan], "TSO Duration": [np.nan]}

    monkeypatch.setattr(sleep_window, "Sleep", _ScoresElsewhere)
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    with pytest.raises(RuntimeError, match="rescoring was called 0 time"):
        sleep_window.detect_sleep(time, np.tile([0.0, 0.0, 1.0], (10, 1)), np.ones(10, bool))
