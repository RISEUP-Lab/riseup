"""Two edges of the demo generators that the default roots never reach.

1. **A person's random stream is keyed by their index label**, as ``cohort.draw_people`` documents
   (``cohort.person_rng``'s ``i`` is the row's label) and ``minutes.render`` reads it, in the sessions
   root's severity and off-wrist draws too. Position and label agree on ``draw_people``'s own frame,
   so a frame of the same people in another order is what tells them apart.
2. **A night with no worn, asleep minute has no pulse-rate variability** on the episodic root: its
   PRV columns are missing and ``prv_n_windows_valid`` is 0, the rule the sensor pipeline keeps
   (``sensors.bvp.prv``), rather than a mean of nothing claiming every window.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from riseup.demo import episodic
from riseup.demo import sessions

SEED = 3
#: A whole session, so that it reaches the afternoon its off-wrist period is drawn on.
HOURS = sessions.SESSION_HOURS


def test_the_severity_draws_follow_the_person_not_the_row():
    plan = sessions.plan_sessions(SEED, n_participants=8, session_hours=HOURS)
    n_days = plan.severity.shape[1]
    assert plan.severity[:, 0].any(), "the cases draw a severity above 0"
    reordered = plan.people.iloc[::-1]
    np.testing.assert_array_equal(sessions._severity(reordered, SEED, n_days), plan.severity[::-1])


def test_the_off_wrist_draws_follow_the_person_not_the_row():
    plan = sessions.plan_sessions(SEED, n_participants=8, session_hours=HOURS)
    assert len(plan.events), "the plan draws off-wrist periods"
    reordered = sessions._events(plan.people.iloc[::-1], plan.plan.nights, SEED, starts=plan.starts,
                                 session_hours=HOURS)
    key = ["participant_id", "start"]
    pd.testing.assert_frame_equal(reordered.sort_values(key).reset_index(drop=True),
                                  plan.events.sort_values(key).reset_index(drop=True))


def _awake_night() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A deployment's minutes, worn throughout with a heart rate, over a night spent wholly awake."""
    timestamps = pd.date_range("2024-03-04 20:00", "2024-03-05 10:00", freq="min", inclusive="left")
    n = len(timestamps)
    mins = pd.DataFrame({"timestamp": timestamps, "worn": np.ones(n, dtype=bool),
                         "asleep": np.zeros(n, dtype=bool), "hr_bpm": np.full(n, 64.0)})
    nights = pd.DataFrame({"night_date": [pd.Timestamp("2024-03-04")],
                           "sleep_onset": [pd.Timestamp("2024-03-04 23:00")],
                           "wake_time": [pd.Timestamp("2024-03-05 07:00")]})
    return mins, nights


def test_a_night_with_no_asleep_minute_has_no_pulse_rate_variability():
    mins, nights = _awake_night()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no mean of an empty slice
        [row] = episodic.nightly(mins, nights, session="ses-01").to_dict("records")
    assert row["total_sleep_time"] == 0.0
    for column in ("prv_rmssd_mean", "prv_rmssd_sd", "prv_sdnn_mean", "prv_sdnn_sd"):
        assert np.isnan(row[column]), column
    assert row["prv_n_windows_valid"] == 0
    assert row["prv_n_windows_total"] == (8 * 3600) // episodic.PRV_WINDOW_LENGTH_S
