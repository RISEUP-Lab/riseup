"""extract_epochs runs the accelerometer chain once per session, not once per subject.

A session is a *deployment*: the device went on a wrist, stayed there, and came
off. Every stage in the chain carries a per-deployment assumption, and pooling a
subject's sessions violates each of them without saying so:

- van Hees autocalibration fits **one** offset/scale sphere. Pooling fits a
  single correction to several deployments -- possibly to physically
  different devices, where ``device_sn`` varies within a person -- and reports
  success either way.
- non-wear detection plus its gap-fill would read the weeks between two sessions
  as one enormous non-wear bout and then *fill it with synthetic samples*:
  absence rendered as data.
- HDCZA's day windows and Cole-Kripke's rolling context would both span that
  fabricated stretch.

Sessions are *ordered together*
by ``adapt_subject`` and *processed apart* by ``extract_epochs``, which groups on
``rawsignal.SESSION_COLUMN``.

The session marker does not stop at the pipeline:
it is carried onto every canonical row as ``session_id``, so a block of rows can
be traced back to the ``participants`` row describing that deployment. It stays
out of the uniqueness key -- see ``schema.SESSION_COLUMN`` -- because the
``(participant_id, timestamp)`` collision is precisely what catches two
deployments that overlap in time, which is the safety net this concatenation
relies on.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import rawsignal, sensors_extraction
from riseup.preprocessing.datasets.axivity import adapt, synthetic

# Two days at 25 Hz per session: enough for the day-windowing and sleep stages
# to run on something other than a degenerate fixture, small enough to stay
# quick. The gap is deliberately large -- weeks, not hours -- because deployments
# can sit weeks apart, and that is the case pooling gets wrong.
_FS = 25.0
_N = int(_FS * 3600 * 24 * 2)
_GAP_HOURS = 24 * 30


def _run(monkeypatch, sessions, **kwargs):
    monkeypatch.setattr(
        sensors_extraction, "_read_subject", lambda *a, **k: adapt.adapt_subject(sessions)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sensors_extraction.extract_epochs(
            "/nonexistent",
            "sub-001",
            participant_id="sub-001",
            source="synthetic",
            dataset="axivity",
            **kwargs,
        )


@pytest.fixture
def two_sessions():
    return synthetic.make_subject(
        n_sessions=2, n_samples=_N, sample_rate_hz=_FS, gap_hours=_GAP_HOURS
    )


def test_each_session_is_calibrated_on_its_own(monkeypatch, two_sessions):
    # The load-bearing one. Calibration must be invoked once per session with
    # only that session's samples -- not once with both concatenated, which is
    # what fitting one sphere to two deployments would look like.
    seen = []
    real = sensors_extraction.calibration.calibrate

    def spy(time, accel, **kwargs):
        seen.append(len(time))
        return real(time, accel, **kwargs)

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", spy)
    _run(monkeypatch, two_sessions)

    assert len(seen) == 2, "calibration ran once for the subject, not once per session"
    # Each call saw one session's worth of samples, so neither saw the other's.
    assert all(n == _N for n in seen)


def test_the_gap_between_sessions_is_not_filled_with_synthetic_samples(
    monkeypatch, two_sessions
):
    # nonwear.process gap-fills so that index-based skdh stages see a
    # continuous series. Pooled, it would manufacture a month of samples to
    # bridge two deployments -- 30 days at 25 Hz is 64.8 million rows of
    # invented signal, which at 60 s epochs is 43,200 fabricated epoch rows.
    result = _run(monkeypatch, two_sessions, epoch_length_s=60)
    epochs = result["epochs"]

    # make_subject spaces session *starts* by gap_hours, so with 2-day sessions
    # 30 days apart the gap between the end of one and the start of the next is
    # 28 days (plus the trailing epoch).
    gaps = epochs["timestamp"].diff().dropna()
    assert gaps.max() > pd.Timedelta(days=27), "the inter-session gap was filled in"
    # Two days at 60 s is 2,880 epochs, so two sessions is 5,760 and nothing
    # else. Filling the gap would add 28 days of invented signal -- 40,320
    # fabricated epoch rows.
    assert len(epochs) == 2 * (2 * 24 * 60)


def test_provenance_reports_each_session_separately(monkeypatch, two_sessions):
    # `calibrated` is the field that most obviously does not roll up: a subject
    # with one failing session is neither calibrated nor uncalibrated. The
    # per-session list is the honest record; n_sessions_calibrated is the
    # honest scalar.
    provenance = _run(monkeypatch, two_sessions)["provenance"]

    assert provenance["n_sessions"] == 2
    assert [s["session_id"] for s in provenance["sessions"]] == ["ses-001", "ses-002"]
    assert all(s["n_samples"] == _N for s in provenance["sessions"])
    assert provenance["n_sessions_calibrated"] == sum(
        1 for s in provenance["sessions"] if s["qc"]["calibrated"]
    )
    # What each session's fit read rides per session; the band it was given is a constant of the
    # recording, and the counts of clipped, stuck and flat windows add up across the sessions.
    from riseup.preprocessing.sensors.accelerometer import axis_checks, calibration

    for session in provenance["sessions"]:
        assert tuple(session["calibration_fit_report"]) == calibration.FIT_REPORT_KEYS
        assert session["qc"]["calibration_gravity_band_g"] == list(calibration.GRAVITY_BAND_G)
        assert session["qc"]["calibration_max_gain_difference"] == calibration.MAX_GAIN_DIFFERENCE
        assert session["qc"]["calibration_apply_fit_above_target"] is calibration.APPLY_FIT_ABOVE_TARGET
        # Beside `calibrated`: whether its fit met the target, None where none was applied.
        keys = list(session["qc"])
        assert keys.index("calibration_target_met") == keys.index("calibrated") + 1
        assert (session["qc"]["calibration_target_met"] is None) is (not session["qc"]["calibrated"])
        assert set(axis_checks.AXIS_REPORT_KEYS) <= set(session["qc"])
        assert 0 < session["qc"]["n_still_windows"] <= _N // int(10 * _FS)
    assert provenance["qc"]["calibration_gravity_band_g"] == [0.5, 1.5]
    assert provenance["qc"]["calibration_max_gain_difference"] == 0.2
    assert provenance["qc"]["calibration_apply_fit_above_target"] is True
    for count in ("n_still_windows", "n_still_windows_below_gravity_band", "n_still_windows_above_gravity_band"):
        assert provenance["qc"][count] == sum(s["qc"][count] for s in provenance["sessions"])
    assert provenance["qc"]["frac_windows_clipping"] == 0.0


def test_a_rejected_calibration_is_not_counted_and_each_fit_is_kept_per_session(
    monkeypatch, two_sessions
):
    # `calibrated` means a fit was applied. Session 1's fit is applied, session 2's
    # is rejected (the signal left as recorded): the subject is not calibrated, one
    # session is, a rejection is reported, and only session 2 carries rejected coefficients.
    # Only session 1 carries applied coefficients, so a degenerate accepted fit (this
    # one shrinks every axis) can be seen.
    real = sensors_extraction.calibration.calibrate
    calls = []

    def outcomes(time, accel, **kwargs):
        calls.append(1)
        result = real(time, accel, **kwargs)
        applied = {"offset": [0.0, 0.0, 0.0], "scale": [0.04, 0.13, 0.001],
                   "temperature_scale": [0.0, 0.0, 0.0]}
        rejected = {"offset": [0.1, 0.0, 0.0], "scale": [1.3, 1.0, 1.0],
                    "temperature_scale": [0.0, 0.0, 0.0]}
        if len(calls) == 1:
            return {**result, "calibrated": True, "target_met": True, "applied_fit": applied, "rejected_fit": None,
                    "rejected_reason": None}
        return {**result, "calibrated": False, "target_met": None, "accel": accel, "applied_fit": None,
                "rejected_fit": rejected, "rejected_reason": "gain"}

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", outcomes)
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    sessions = provenance["sessions"]

    assert [s["qc"]["calibrated"] for s in sessions] == [True, False]
    assert [s["qc"]["calibration_rejected"] for s in sessions] == [False, True]
    assert sessions[0]["calibration_rejected_fit"] is None
    assert sessions[1]["calibration_rejected_fit"]["scale"] == [1.3, 1.0, 1.0]
    assert [s["calibration_rejected_reason"] for s in sessions] == [None, "gain"]
    assert sessions[0]["calibration_applied_fit"]["scale"] == [0.04, 0.13, 0.001]
    assert sessions[1]["calibration_applied_fit"] is None
    assert provenance["n_sessions_calibrated"] == 1
    assert provenance["qc"]["calibrated"] is False
    assert provenance["qc"]["calibration_rejected"] is True
    # Whether a fit met the target is said of an applied fit only, so the subject, one of whose sessions had none
    # applied, has no single answer.
    assert [s["qc"]["calibration_target_met"] for s in sessions] == [True, None]
    assert provenance["qc"]["calibration_target_met"] is None
    assert provenance["n_sessions_calibrated_above_target"] == 0


@pytest.mark.parametrize("met, subject, n_short", [
    ((True, True), True, 0), ((True, False), False, 1), ((False, False), False, 2)])
def test_a_subject_meets_the_calibration_target_only_where_every_session_s_applied_fit_does(
    monkeypatch, two_sessions, met, subject, n_short
):
    # A fit applied above the target (the last fit, which lowered the error short of 0.01 g) is calibrated, and
    # says so: the subject is calibrated, and met the target only if both sessions' fits did.
    real = sensors_extraction.calibration.calibrate
    calls = []

    def outcomes(time, accel, **kwargs):
        calls.append(1)
        result = real(time, accel, **kwargs)
        applied = {"offset": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "temperature_scale": [0.0, 0.0, 0.0]}
        return {**result, "calibrated": True, "target_met": met[len(calls) - 1], "applied_fit": applied,
                "rejected_fit": None, "rejected_reason": None}

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", outcomes)
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    assert [s["qc"]["calibration_target_met"] for s in provenance["sessions"]] == list(met)
    assert provenance["qc"]["calibrated"] is True and provenance["n_sessions_calibrated"] == 2
    assert provenance["qc"]["calibration_target_met"] is subject
    assert provenance["n_sessions_calibrated_above_target"] == n_short


@pytest.mark.parametrize("met", [(False, None), (True, None)])
def test_a_session_applied_short_of_the_target_is_counted_though_another_had_no_fit(monkeypatch, two_sessions, met):
    # The subject's calibration_target_met is None as soon as one session had no fit applied, so [False, None] and
    # [True, None] roll up alike; the count tells them apart.
    real = sensors_extraction.calibration.calibrate
    calls = []

    def outcomes(time, accel, **kwargs):
        calls.append(1)
        result = real(time, accel, **kwargs)
        if met[len(calls) - 1] is None:
            rejected = {"offset": [0.05, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "temperature_scale": [0.0, 0.0, 0.0]}
            return {**result, "calibrated": False, "target_met": None, "accel": accel, "applied_fit": None,
                    "rejected_fit": rejected, "rejected_reason": "error"}
        applied = {"offset": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "temperature_scale": [0.0, 0.0, 0.0]}
        return {**result, "calibrated": True, "target_met": met[len(calls) - 1], "applied_fit": applied,
                "rejected_fit": None, "rejected_reason": None}

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", outcomes)
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    assert [s["qc"]["calibration_target_met"] for s in provenance["sessions"]] == list(met)
    assert provenance["qc"]["calibration_target_met"] is None and provenance["qc"]["calibrated"] is False
    assert provenance["n_sessions_calibrated"] == 1
    assert provenance["n_sessions_calibrated_above_target"] == (1 if met[0] is False else 0)


def test_a_fit_reported_and_not_applied_says_nothing_of_the_target(monkeypatch, two_sessions):
    # apply=False: a fit is reported, not applied (calibrate's outcome below), so the record says nothing about an
    # applied fit's target.
    real = sensors_extraction.calibration.calibrate

    def reported_only(time, accel, **kwargs):
        assert kwargs["apply"] is False
        result = real(time, accel, **kwargs)
        return {**result, "calibrated": False, "target_met": True, "accel": accel, "offset": np.zeros(3),
                "scale": np.ones(3), "temperature_scale": np.zeros((1, 3)), "applied_fit": None,
                "rejected_fit": None, "rejected_reason": None}

    monkeypatch.setattr(sensors_extraction.calibration, "calibrate", reported_only)
    provenance = _run(monkeypatch, two_sessions, calibration_kwargs={"apply": False})["provenance"]
    assert all(s["qc"]["calibrated"] is False for s in provenance["sessions"])
    assert all(s["qc"]["calibration_target_met"] is None for s in provenance["sessions"])


def test_subject_level_qc_rolls_up_by_the_right_reduction(monkeypatch, two_sessions):
    # Counts sum, fractions are sample-weighted, per-recording constants are
    # required to agree. Equal-length sessions here, so a correct weighted mean
    # is the plain mean of the two -- the point is that it is neither the first
    # session's value nor their sum.
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    sessions = provenance["sessions"]

    assert provenance["qc"]["n_timestamp_violations"] == sum(
        s["qc"]["n_timestamp_violations"] for s in sessions
    )
    np.testing.assert_allclose(
        provenance["qc"]["wear_fraction"],
        np.mean([s["qc"]["wear_fraction"] for s in sessions]),
        rtol=0,
        atol=1e-12,
    )
    # A per-recording constant both sessions agree on survives; it is not
    # summed and not averaged.
    assert provenance["qc"]["accel_range_g"] == sessions[0]["qc"]["accel_range_g"]


def test_no_field_is_dropped_when_rolling_up(monkeypatch, two_sessions):
    # The roll-up is driven by the keys actually present, not by a fixed list,
    # so a field added upstream is carried rather than silently lost. An early
    # draft enumerated the fields it knew and quietly dropped `backend`,
    # `match_tolerance`, `n_grid_ticks` and `drop_unmatched` from the resampling
    # report -- caught only by diffing a real QC file against a snapshot.
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    sessions = provenance["sessions"]

    # Beside every session field, the subject's qc counts the sessions without
    # temperature and names those DETACH set aside, which no session reports.
    assert set(provenance["qc"]) == set(sessions[0]["qc"]) | {
        "n_sessions_without_temperature", "sessions_set_aside"}
    if provenance["resampling"] is not None:
        assert set(provenance["resampling"]) == set(sessions[0]["resampling"])


def test_a_session_with_no_detected_night_keeps_its_epochs(monkeypatch, two_sessions):
    # HDCZA yields no nightly row for a deployment too short to hold a day
    # window. The session's epochs are kept with sleep_stage <NA>, the count
    # reaches provenance, and the participant's other deployments are
    # untouched -- a raise in stage_sleep would lose every session.
    real = sensors_extraction.sleep_window.detect_sleep
    calls = []

    def no_night_on_the_second(*args, **kwargs):
        calls.append(1)
        out = real(*args, **kwargs)
        if len(calls) == 2:
            out = {"nightly": out["nightly"].iloc[0:0], "minute_sleep": out["minute_sleep"].iloc[0:0]}
        return out

    monkeypatch.setattr(sensors_extraction.sleep_window, "detect_sleep", no_night_on_the_second)
    result = _run(monkeypatch, two_sessions)
    provenance, epochs = result["provenance"], result["epochs"]

    assert provenance["n_sessions"] == 2
    assert provenance["n_sessions_without_night"] == 1
    assert [s["qc"]["n_nightly_rows"] == 0 for s in provenance["sessions"]] == [False, True]
    second = epochs["session_id"] == provenance["sessions"][1]["session_id"]
    assert second.any()
    assert epochs.loc[second, "sleep_stage"].isna().all()
    assert len(calls) == 2  # both deployments were examined; neither was dropped


def test_a_session_whose_stream_is_empty_is_skipped_not_fatal(monkeypatch, two_sessions):
    # The adapter keeps a modality for the sessions that carry it and
    # hands the pipeline an empty chunk for one that does not. That session's
    # channels stay null and its QC says so; the modality pipeline is never
    # asked to infer a rate from zero samples.
    signal, metadata = adapt.adapt_subject(two_sessions)
    first_session = signal[rawsignal.SESSION_COLUMN].iloc[0]
    eda = pd.DataFrame(
        {
            rawsignal.TIME_COLUMN: signal[rawsignal.TIME_COLUMN].iloc[:8].to_numpy(),
            rawsignal.SESSION_COLUMN: pd.array([first_session] * 8, dtype="string"),
            rawsignal.EDA_COLUMN: np.full(8, 2.0),
        }
    )
    monkeypatch.setattr(
        sensors_extraction, "_read_subject",
        lambda *a, **k: ({rawsignal.MODALITY_ACCELEROMETER: signal, rawsignal.MODALITY_EDA: eda}, metadata),
    )
    joined = []

    def fake_join(epochs, chunk, *, modality, label, epoch_length_s, kwargs):
        joined.append((modality, len(chunk)))
        return epochs, {"epochs_unmatched": 0, "n_samples": len(chunk)}, {}

    monkeypatch.setattr(sensors_extraction, "_join_modality", fake_join)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sensors_extraction.extract_epochs(
            "/nonexistent", "sub-001", participant_id="sub-001", source="synthetic",
            dataset="axivity", sensors=("accelerometer", "eda"),
        )

    assert joined == [("eda", 8)]  # the empty second session never reached the pipeline
    reports = [s["modalities"]["eda"] for s in result["provenance"]["sessions"]]
    assert "skipped" not in reports[0]
    assert reports[1]["skipped"] == "no samples in this session"
    assert reports[1]["n_samples"] == 0


def test_a_session_less_subject_is_one_group_not_zero(monkeypatch):
    # ICL's flat layout writes <NA> in every row of session_id. That is one
    # group. It is also the case pandas' own groupby(dropna=False) raises on
    # for an all-<NA> nullable-string column, which is why the grouping uses
    # factorize instead.
    session = synthetic.make_session(n_samples=_N, sample_rate_hz=_FS)
    raw, _ = adapt.adapt_subject([session])
    assert raw[rawsignal.SESSION_COLUMN].isna().all()

    provenance = _run(monkeypatch, [session])["provenance"]
    assert provenance["n_sessions"] == 1
    assert provenance["sessions"][0]["session_id"] is None


# --- the session reaches the canonical rows ----------------------------------


def test_each_epoch_carries_the_session_it_came_from(monkeypatch, two_sessions):
    result = _run(monkeypatch, two_sessions)
    epochs = result["epochs"]
    assert set(epochs["session_id"].dropna()) == {"ses-001", "ses-002"}
    assert str(epochs["session_id"].dtype) == "string"


def test_the_session_marker_agrees_with_the_timestamps_it_labels(
    monkeypatch, two_sessions
):
    # Not just "both values appear": every ses-001 row must precede every
    # ses-002 row, because the sessions are a month apart. A stamp applied
    # after the concatenation rather than inside the per-session loop would
    # pass the previous test and fail this one.
    epochs = _run(monkeypatch, two_sessions)["epochs"]
    first = epochs.loc[epochs["session_id"] == "ses-001", "timestamp"]
    second = epochs.loc[epochs["session_id"] == "ses-002", "timestamp"]
    assert first.max() < second.min()


def test_a_session_less_subject_writes_na_not_a_placeholder(monkeypatch):
    # ICL's flat layout has no session concept. <NA> is the honest value;
    # inventing "ses-001" would be a computed-nothing reading as a
    # computed-something.
    sessions = synthetic.make_subject(n_sessions=1, n_samples=_N, sample_rate_hz=_FS)
    for session in sessions:
        session["session_id"] = None
    epochs = _run(monkeypatch, sessions)["epochs"]
    assert "session_id" in epochs.columns
    assert epochs["session_id"].isna().all()


def test_two_deployments_overlapping_in_time_still_collide(monkeypatch, two_sessions):
    # The property that decides session_id must stay OUT of the uniqueness key.
    # If it were in the key, this frame would pass the gate and the store would
    # hold two rows claiming the same instant for one person.
    from riseup.preprocessing import schema

    epochs = _run(monkeypatch, two_sessions)["epochs"]
    overlapping = epochs.copy()
    overlapping.loc[overlapping.index[-1], "timestamp"] = overlapping["timestamp"].iloc[0]
    overlapping = overlapping.sort_values("timestamp").reset_index(drop=True)
    with pytest.raises(schema.SchemaError, match="must be unique"):
        schema.assert_canonical_epochs(overlapping)


# --- a partly-session-less modality frame slices, rather than raising --------


def _mixed_modality_frame():
    # What a non-accelerometer modality frame looks like when its adapter knows
    # the session for some rows and not others: a nullable-string column with a
    # real <NA> in it, not a placeholder.
    return pd.DataFrame(
        {
            rawsignal.SESSION_COLUMN: pd.array(
                ["ses-001", pd.NA, "ses-002"], dtype="string"
            ),
            "value": [1.0, 2.0, 3.0],
        }
    )


def test_a_named_session_slices_past_an_na_row():
    # `ids == "ses-001"` is <NA> -- not False -- wherever ids is <NA>, so the
    # cast to a plain numpy bool array raises unless na_value= is supplied.
    # E4 always writes a session id and ICL emits no extra modality frames, so
    # this is unreachable today; it becomes live the moment an adapter emits a
    # partly-session-less modality frame, several stages into a cohort run and
    # with a message about numpy dtypes rather than about a session.
    sliced = sensors_extraction._session_slice(_mixed_modality_frame(), "ses-001")
    assert sliced["value"].tolist() == [1.0]


def test_the_no_session_label_takes_exactly_the_na_row():
    # The complement of the test above: between them the two branches must
    # partition the frame, so an <NA> row is claimed by the no-session label
    # and by nothing else.
    frame = _mixed_modality_frame()
    sliced = sensors_extraction._session_slice(frame, pd.NA)
    assert sliced["value"].tolist() == [2.0]

    covered = sorted(
        value
        for label in ("ses-001", "ses-002", pd.NA)
        for value in sensors_extraction._session_slice(frame, label)["value"]
    )
    assert covered == [1.0, 2.0, 3.0]


# --- the roll-up's constant rule on unhashable values -----------------------


def test_a_dict_valued_constant_rolls_up_by_content_not_by_hash():
    # The set-based form raised `TypeError: unhashable type: 'dict'` -- the
    # same defect the Axivity adapter's copy of `agreed_value` had.
    weights = np.ones(2)
    assert sensors_extraction._reduce([{"a": 1}, {"a": 1}], weights, "const") == {"a": 1}
    assert sensors_extraction._reduce([{"a": 1}, {"a": 2}], weights, "const") is None
    assert sensors_extraction._reduce([[1, 2], [1, 2]], weights, "const") == [1, 2]
    assert sensors_extraction._reduce([None, {"a": 1}], weights, "const") is None


# --- the modality join refuses a fan-out ------------------------------------


def test_a_modality_frame_with_a_duplicated_timestamp_is_refused_at_the_join(monkeypatch):
    import sys
    import types

    stamps = pd.date_range("2026-01-01", periods=3, freq="60s")
    epochs = pd.DataFrame({"timestamp": stamps, "eda_scl_mean": np.nan})
    fake = types.ModuleType("fake_modality")
    fake.epoch_session = lambda chunk, **kwargs: {
        "epochs": pd.DataFrame(
            {"timestamp": stamps[[0, 0, 1]], "eda_scl_mean": [1.0, 2.0, 3.0]}
        ),
        "qc": {},
    }
    monkeypatch.setitem(sys.modules, "fake_modality", fake)
    monkeypatch.setattr(sensors_extraction, "_MODALITY_MODULES", {"eda": "fake_modality"})

    with pytest.raises(pd.errors.MergeError):
        sensors_extraction._join_modality(
            epochs, pd.DataFrame(), modality="eda", label="x", epoch_length_s=60, kwargs={}
        )


def test_provenance_carries_both_wear_denominators(monkeypatch, two_sessions):
    # The gap-filled and the recorded-samples wear fractions
    # both reach the QC, per session and rolled up, and the recorded one can
    # never be lower -- a synthetic sample only ever counts as unworn.
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    for report in [provenance["qc"], *(s["qc"] for s in provenance["sessions"])]:
        assert 0.0 <= report["wear_fraction"] <= report["wear_fraction_recorded"] <= 1.0


# --- each session at its own nominal rate ------------------------------------
#
# One person may wear the device at one rate in one deployment and another in
# the next. "nominal" re-grids each session at its own nominal rate, as its
# adapter gives it; nothing about the rate is decided per subject.


@pytest.fixture
def two_rates():
    fast, slow = 25.0, 12.5
    return [
        synthetic.make_session(
            n_samples=int(fast * 3600 * 24 * 2), sample_rate_hz=fast, session_id="ses-001"
        ),
        synthetic.make_session(
            n_samples=int(slow * 3600 * 24 * 2),
            sample_rate_hz=slow,
            session_id="ses-002",
            start="2026-02-01 00:00:00",
        ),
    ]


def test_each_session_is_resampled_at_its_own_nominal_rate(monkeypatch, two_rates):
    provenance = _run(monkeypatch, two_rates)["provenance"]
    sessions = provenance["sessions"]

    assert [s["resampling"]["target_hz"] for s in sessions] == [25.0, 12.5]
    assert [s["fs"] for s in sessions] == [25.0, 12.5]


def test_a_mixed_rate_subject_reports_no_single_rate(monkeypatch, two_rates):
    # The subject-level summaries name a rate only when every session ran at it.
    # The first session's rate, or a sample-weighted blend of 25 and 12.5 Hz,
    # would each describe a grid no session was re-gridded onto.
    provenance = _run(monkeypatch, two_rates)["provenance"]

    assert provenance["fs"] is None
    assert provenance["resampling"]["target_hz"] is None
    assert provenance["resampling"]["achieved_hz_in"] is None


def test_a_single_rate_subject_still_reports_its_rate(monkeypatch, two_sessions):
    provenance = _run(monkeypatch, two_sessions)["provenance"]

    assert provenance["fs"] == _FS
    assert provenance["resampling"]["target_hz"] == _FS
    assert provenance["resampling"]["achieved_hz_in"] is not None


def test_sessions_declaring_two_zones_report_no_zone_and_no_single_zone(monkeypatch, two_sessions):
    # One zone per recording holds; one per participant does not, and no zone is chosen for them.
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    assert provenance["timezone"] == "Europe/London" and provenance["single_timezone_assumed"] is True

    two_sessions[1]["sidecar"] = {**two_sessions[1]["sidecar"], "RecordingTimezone": "Europe/Berlin"}
    provenance = _run(monkeypatch, two_sessions)["provenance"]
    assert provenance["timezone"] is None and provenance["single_timezone_assumed"] is False


def test_an_explicit_resample_hz_applies_to_every_session(monkeypatch, two_rates):
    provenance = _run(monkeypatch, two_rates, resample_hz=12.5)["provenance"]

    assert [s["resampling"]["target_hz"] for s in provenance["sessions"]] == [12.5, 12.5]
    assert provenance["fs"] == 12.5


def test_a_session_with_no_declared_rate_is_refused_by_name(monkeypatch, two_rates):
    signal, metadata = adapt.adapt_subject(two_rates)
    metadata["sampling_frequency_by_session"]["ses-002"] = None
    monkeypatch.setattr(
        sensors_extraction, "_read_subject", lambda *a, **k: (signal, metadata)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"sub-001/ses-002: resample_hz='nominal'"):
            sensors_extraction.extract_epochs(
                "/nonexistent",
                "sub-001",
                participant_id="sub-001",
                source="synthetic",
                dataset="axivity",
            )


def test_a_hole_inside_a_session_is_filled_with_rows_that_have_no_movement(monkeypatch):
    # The other side of the rule above: inside one deployment the recording's holes ARE
    # filled, because the index-based sleep stage needs a continuous signal, so the hole's
    # epochs have rows. They are not worn, and they hold no movement value: nothing was
    # measured, so ENMO and MAD are missing rather than the zero of a device at rest.
    session = synthetic.make_session(n_samples=_N, sample_rate_hz=_FS, session_id="ses-001")
    data = session["data"]
    hole = (data.index >= pd.Timestamp("2026-01-01 10:00:30")) & (data.index < pd.Timestamp("2026-01-01 10:30:00"))
    session["data"] = data[~hole]

    epochs = _run(monkeypatch, [session], epoch_length_s=60)["epochs"].set_index("timestamp")

    in_hole = epochs.loc["2026-01-01 10:01:00":"2026-01-01 10:29:00"]
    assert len(in_hole) == 29, "the hole's epochs have rows"
    assert (in_hole["wear_flag"] == False).all()  # noqa: E712 -- a nullable boolean, compared by value
    assert in_hole["sleep_stage"].isna().all()
    # The fill places the recording after the hole to the nearest sample, so the hole's last
    # minute may hold a recorded sample and keep a value; every minute before it was filled
    # throughout.
    filled = in_hole.loc[:"2026-01-01 10:28:00"]
    assert filled["enmo"].isna().all() and filled["mad"].isna().all()
    # The epoch the hole starts in keeps the movement of its recorded half minute, and every
    # epoch outside the hole has a value.
    assert epochs.loc[pd.Timestamp("2026-01-01 10:00:00"), "enmo"] >= 0.0
    assert epochs.drop(in_hole.index)[["enmo", "mad"]].notna().all().all()


# --- a session shorter than the wear method's window ----------------------------------------------------------------


def _times(n: int, fs: float = 12.5):
    return (pd.Timestamp("2026-03-02") + pd.to_timedelta(np.arange(n) / fs, unit="s")).to_numpy()


@pytest.mark.parametrize("fs", [12.5, None])
def test_a_session_is_short_exactly_where_the_wear_method_refuses_it(fs):
    """The library refuses a session holding fewer samples than its window, and only such a session is set aside."""
    import types

    from riseup.preprocessing.sensors.accelerometer import nonwear

    settings = types.SimpleNamespace(wear_method="accel_threshold", wear_kwargs=None)
    accel = np.random.default_rng(0).normal(0, 0.03, (45_000, 3)) + [0, 0, 1]
    for n in (44_999, 45_000):  # one sample short of 60 minutes at 12.5 Hz, and the whole window
        short = sensors_extraction._shorter_than_wear_window(_times(n), fs, settings)
        try:
            nonwear.detect_wear(_times(n), accel[:n], fs=fs)
            refused = False
        except ValueError as error:
            refused = "window length larger than the computation axis" in str(error)
        assert (short is not None) == refused, (n, fs, short)
    assert sensors_extraction._shorter_than_wear_window(_times(44_999), 12.5, settings) == (
        "44,999 samples at 12.5 Hz where a window of 60 minutes is 45,000")


def test_the_window_is_the_libraries():
    import types

    thirty = types.SimpleNamespace(wear_method="accel_threshold", wear_kwargs={"window_length": 30})
    assert sensors_extraction._shorter_than_wear_window(_times(30_000), 12.5, thirty) is None
    assert sensors_extraction._shorter_than_wear_window(_times(22_499), 12.5, thirty) is not None
    # DETACH's five minutes are the library's own, whatever its settings say: its window_size is a window of seconds.
    for wear_kwargs in (None, {"window_size": 15}):
        detach = types.SimpleNamespace(wear_method="detach", wear_kwargs=wear_kwargs)
        assert sensors_extraction._shorter_than_wear_window(_times(3_750), 12.5, detach) is None
        assert sensors_extraction._shorter_than_wear_window(_times(3_749), 12.5, detach) is not None


# Rates of the three raw-sensor adapters: an Axivity at 25 Hz, an E4 at 32 Hz, an EmbracePlus at 64 Hz.
@pytest.mark.parametrize("rate", [25.0, 32.0, 64.0])
@pytest.mark.parametrize("given", [True, False], ids=["fs-given", "fs-estimated"])
@pytest.mark.parametrize("wear_kwargs", [None, {"window_size": "original"}, {"window_size": 15}])
def test_under_detach_a_session_is_short_exactly_where_detach_refuses_it(rate, given, wear_kwargs):
    """DETACH judges wear over five minutes, counted in samples at the rate it is given or estimates from the times;
    a session is set aside exactly where the library refuses it, at every rate for ``window_size`` a whole number of
    seconds or ``"original"`` (``"scaled"`` agrees from 10 to 300 Hz only: ``DETACH_WINDOW_MIN``'s comment)."""
    import types

    from riseup.preprocessing.sensors.accelerometer import nonwear

    fs = rate if given else None
    settings = types.SimpleNamespace(wear_method="detach", wear_kwargs=wear_kwargs)
    window = int(rate * 60 * 5)
    rng = np.random.default_rng(0)
    accel = rng.normal(0, 0.03, (window + 1, 3)) + [0, 0, 1]
    temperature = np.full(window + 1, 31.0)
    verdicts = []
    for n in range(window - 2, window + 2):  # either side of the window, at the rate given or the one estimated
        short = sensors_extraction._shorter_than_wear_window(_times(n, rate), fs, settings)
        try:
            nonwear.detect_wear(_times(n, rate), accel[:n], temperature[:n], fs=fs, method="detach",
                                wear_kwargs=wear_kwargs)
            refused = False
        except ValueError as error:
            refused = "larger than the computation axis" in str(error)
        assert (short is not None) == refused, (n, fs, short)
        verdicts.append(refused)
    assert verdicts[0] and not verdicts[-1], "the samples tried do not straddle the library's boundary"
    if given:  # at the rate given, the window is five minutes' samples: one short is refused, the whole kept
        assert verdicts == [True, True, False, False]


def test_under_detach_a_short_session_is_described_by_its_samples_and_the_window():
    import types

    detach = types.SimpleNamespace(wear_method="detach", wear_kwargs=None)
    assert sensors_extraction._shorter_than_wear_window(_times(7_499, _FS), _FS, detach) == (
        "7,499 samples at 25 Hz where a window of 5 minutes is 7,500")


# --- a session too short to fill one epoch --------------------------------------------------------------------------
#
# On every wear method, a session whose samples cover less than one epoch is set aside before any step runs: the
# re-grid needs two samples, and each wear method judges wear over a window longer than any epoch, so no row could be
# made from it, and the step that refuses it would fail the participant.

#: Two hours at 25 Hz: longer than either wear method's window, shorter than calibration's 12 hours.
_HOURS_2 = int(_FS * 3600 * 2)


def _extract(monkeypatch, sessions, *, no_temperature=(), **kwargs):
    """``extract_epochs`` on ``sessions``, warnings left to the caller; the sessions named in ``no_temperature`` hold
    no temperature value, as a multi-session adapter pads a session whose temperature file is missing."""

    def read(*a, **k):
        raw, metadata = adapt.adapt_subject(sessions)
        raw.loc[raw[rawsignal.SESSION_COLUMN].isin(no_temperature), rawsignal.TEMPERATURE_COLUMN] = np.nan
        return raw, metadata

    monkeypatch.setattr(sensors_extraction, "_read_subject", read)
    return sensors_extraction.extract_epochs(
        "/nonexistent", "sub-001", participant_id="sub-001", source="synthetic", dataset="axivity", **kwargs)


def _run_warned(monkeypatch, sessions, *, no_temperature=(), **kwargs):
    """``_run``, keeping the warnings' words (see :func:`_extract`)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _extract(monkeypatch, sessions, no_temperature=no_temperature, **kwargs)
    return result, [str(w.message) for w in caught]


def _refusal_and_warnings(monkeypatch, sessions, *, no_temperature=(), **kwargs):
    """The refusal of a participant and the words of every warning said before it (see :func:`_extract`)."""
    from riseup.preprocessing.provenance import ParticipantRefused

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ParticipantRefused) as refused:
            _extract(monkeypatch, sessions, no_temperature=no_temperature, **kwargs)
    return str(refused.value), [str(w.message) for w in caught]


def _session(n_samples, session_id, *, start="2026-01-01 00:00:00", **kwargs):
    return synthetic.make_session(start=start, n_samples=n_samples, sample_rate_hz=_FS, session_id=session_id,
                                  **kwargs)


def test_a_session_is_short_of_one_epoch_by_what_its_own_samples_cover():
    epoch = 60
    assert sensors_extraction._shorter_than_one_epoch(_times(1500, _FS), epoch) is None  # one epoch's samples exactly
    assert sensors_extraction._shorter_than_one_epoch(_times(1499, _FS), epoch) == (
        "1,499 samples covering 59.96 s, where an epoch is 60 s")
    assert sensors_extraction._shorter_than_one_epoch(_times(750, _FS), 30) is None
    assert sensors_extraction._shorter_than_one_epoch(_times(5, _FS), epoch) == (
        "5 samples covering 0.2 s, where an epoch is 60 s")
    assert sensors_extraction._shorter_than_one_epoch(_times(1, _FS), epoch) == "1 sample, where an epoch is 60 s"
    same_time = np.repeat(_times(1, _FS), 3)  # no time covered, whatever the count
    assert sensors_extraction._shorter_than_one_epoch(same_time, epoch) is not None
    # The rate is the samples' own: two samples a minute apart cover two minutes.
    assert sensors_extraction._shorter_than_one_epoch(_times(2, 1 / 60), epoch) is None


@pytest.mark.parametrize("wear_method", ["accel_threshold", "detach"])
def test_a_session_of_a_few_samples_is_set_aside_before_any_step_on_every_wear_method(monkeypatch, wear_method):
    calibrated, regridded = [], []
    real_calibrate = sensors_extraction.calibration.calibrate
    real_resample = sensors_extraction.resampling.resample_to_uniform
    monkeypatch.setattr(sensors_extraction.calibration, "calibrate",
                        lambda time, accel, **k: calibrated.append(len(time)) or real_calibrate(time, accel, **k))
    monkeypatch.setattr(sensors_extraction.resampling, "resample_to_uniform",
                        lambda time, *a, **k: regridded.append(len(time)) or real_resample(time, *a, **k))
    sessions = [_session(_HOURS_2, "ses-001"), _session(5, "ses-002", start="2026-01-08 09:00:00")]

    result, said = _run_warned(monkeypatch, sessions, wear_method=wear_method)

    assert calibrated == [_HOURS_2] and regridded == [_HOURS_2], "the short session reached no step"
    assert set(result["epochs"]["session_id"]) == {"ses-001"}
    assert result["provenance"]["qc"]["sessions_set_aside"] == [
        {"session_id": "ses-002", "reason": sensors_extraction.SHORTER_THAN_ONE_EPOCH}]
    assert [s["session_id"] for s in result["provenance"]["sessions"]] == ["ses-001"]
    assert ("sub-001/ses-002: set aside: " + sensors_extraction.SHORTER_THAN_ONE_EPOCH
            + " (5 samples covering 0.2 s, where an epoch is 60 s). The participant's other sessions are processed."
            ) in said


@pytest.mark.parametrize("n_samples", [1, 5])
@pytest.mark.parametrize("wear_method", ["accel_threshold", "detach"])
def test_a_participant_whose_every_session_is_short_of_one_epoch_is_refused(monkeypatch, wear_method, n_samples):
    from riseup.preprocessing.provenance import ParticipantRefused

    sessions = [_session(n_samples, "ses-001"), _session(n_samples, "ses-002", start="2026-01-08 09:00:00")]
    with pytest.raises(ParticipantRefused) as refused:
        _run_warned(monkeypatch, sessions, wear_method=wear_method, epoch_length_s=30)
    assert str(refused.value) == (
        "every session is set aside, each too short to fill one epoch of 30 s (ses-001, ses-002), so none is left "
        "to process.")


def test_a_participant_set_aside_for_more_than_one_cause_is_refused_with_each_and_no_warning_first(monkeypatch):
    # Under the default wear method: one session too short for an epoch, the other for the wear window (30 minutes).
    sessions = [_session(5, "ses-001"), _session(int(_FS * 1800), "ses-002", start="2026-01-08 09:00:00")]
    refusal, said = _refusal_and_warnings(monkeypatch, sessions)
    assert refusal == (
        "every session is set aside, so none is left to process: ses-001 ("
        + sensors_extraction.SHORTER_THAN_ONE_EPOCH + "); ses-002 (" + sensors_extraction.SHORTER_THAN_WEAR_WINDOW
        + ").")
    assert not any("set aside" in message for message in said), said

    # Under detach, before any session is processed: one session without temperature, the other too short.
    sessions = [_session(_HOURS_2, "ses-001"), _session(5, "ses-002", start="2026-01-08 09:00:00")]
    refusal, said = _refusal_and_warnings(monkeypatch, sessions, wear_method="detach", no_temperature=["ses-001"])
    assert refusal == (
        "every session is set aside, so none is left to process: ses-001 (" + sensors_extraction.DETACH_NO_TEMPERATURE
        + "); ses-002 (" + sensors_extraction.SHORTER_THAN_ONE_EPOCH + ").")
    assert not any("set aside" in message for message in said), said


def test_a_session_short_of_one_epoch_is_named_for_that_under_detach_whatever_its_temperature(monkeypatch):
    sessions = [_session(_HOURS_2, "ses-001"), _session(5, "ses-002", start="2026-01-08 09:00:00")]
    result, _ = _run_warned(monkeypatch, sessions, wear_method="detach", no_temperature=["ses-002"])
    assert result["provenance"]["qc"]["sessions_set_aside"] == [
        {"session_id": "ses-002", "reason": sensors_extraction.SHORTER_THAN_ONE_EPOCH}]


@pytest.mark.parametrize("wear_method", ["accel_threshold", "detach"])
def test_a_session_at_least_one_epoch_long_is_treated_as_before(monkeypatch, wear_method):
    """A session that fills one epoch is untouched by the floor: switched off, the same epochs, record and words."""
    sessions = [_session(_HOURS_2, "ses-001"), _session(int(_FS * 1800), "ses-002", start="2026-01-08 09:00:00")]
    with_floor, said = _run_warned(monkeypatch, sessions, wear_method=wear_method)
    monkeypatch.setattr(sensors_extraction, "_shorter_than_one_epoch", lambda *a: None)
    without, said_without = _run_warned(monkeypatch, sessions, wear_method=wear_method)
    pd.testing.assert_frame_equal(with_floor["epochs"], without["epochs"])
    assert with_floor["provenance"] == without["provenance"]
    assert said == said_without
    # Under the default the 30-minute session is set aside for the wear window, as before; under detach, processed.
    expected = ([{"session_id": "ses-002", "reason": sensors_extraction.SHORTER_THAN_WEAR_WINDOW}]
                if wear_method == "accel_threshold" else [])
    assert with_floor["provenance"]["qc"]["sessions_set_aside"] == expected


# --- under detach, a session shorter than its five-minute window ----------------------------------------------------
#
# DETACH judges wear over five minutes and refuses a shorter session, which failed the whole participant. Such a
# session is set aside, exactly where the library refuses it, as a session shorter than the default method's window is.

#: Five minutes at 25 Hz, DETACH's window in samples.
_FIVE_MINUTES = int(_FS * 300)


@pytest.mark.parametrize("n_short", [_FIVE_MINUTES - 1, _FIVE_MINUTES], ids=["one-sample-short", "the-window"])
def test_under_detach_a_session_one_sample_short_of_five_minutes_is_set_aside_and_the_window_kept(
        monkeypatch, n_short):
    sessions = [_session(_HOURS_2, "ses-001"), _session(n_short, "ses-002", start="2026-01-08 09:00:00")]

    result, said = _run_warned(monkeypatch, sessions, wear_method="detach")

    rows = result["epochs"].groupby("session_id").size().to_dict()
    set_aside = result["provenance"]["qc"]["sessions_set_aside"]
    if n_short < _FIVE_MINUTES:
        assert rows == {"ses-001": 120}, "the long session is built, the short one left out"
        assert set_aside == [{"session_id": "ses-002", "reason": sensors_extraction.DETACH_SHORTER_THAN_WEAR_WINDOW}]
        assert [s["session_id"] for s in result["provenance"]["sessions"]] == ["ses-001"]
        assert ("sub-001/ses-002: set aside: " + sensors_extraction.DETACH_SHORTER_THAN_WEAR_WINDOW
                + " (7,499 samples at 25 Hz where a window of 5 minutes is 7,500). The participant's other sessions "
                "are processed.") in said
    else:
        assert rows == {"ses-001": 120, "ses-002": 5}, "a session of exactly five minutes is processed"
        assert set_aside == []
        assert not any("set aside" in message for message in said)


def test_under_detach_a_participant_whose_every_session_is_under_five_minutes_is_refused(monkeypatch):
    four_minutes = int(_FS * 240)
    sessions = [_session(four_minutes, "ses-001"), _session(four_minutes, "ses-002", start="2026-01-08 09:00:00")]
    refusal, said = _refusal_and_warnings(monkeypatch, sessions, wear_method="detach")
    assert refusal == ("every session is set aside, each shorter than the window of 5 minutes --wear-method detach "
                       "judges wear over (ses-001, ses-002), so none is left to process.")
    assert not any("set aside" in message for message in said), "no session is warned of before the refusal"


def test_under_detach_a_participant_set_aside_for_its_temperature_and_its_length_is_refused_with_each(monkeypatch):
    sessions = [_session(_HOURS_2, "ses-001"), _session(int(_FS * 240), "ses-002", start="2026-01-08 09:00:00")]
    refusal, said = _refusal_and_warnings(monkeypatch, sessions, wear_method="detach", no_temperature=["ses-001"])
    assert refusal == (
        "every session is set aside, so none is left to process: ses-001 (" + sensors_extraction.DETACH_NO_TEMPERATURE
        + "); ses-002 (" + sensors_extraction.DETACH_SHORTER_THAN_WEAR_WINDOW + ").")
    # The session without temperature is not first warned of as if the other were processed.
    assert not any("set aside" in message for message in said), said


def test_under_detach_a_session_of_five_minutes_or_more_is_treated_as_before(monkeypatch):
    """No participant DETACH could build moves: with the rule switched off under detach, as it was, the same epochs,
    record and words."""
    sessions = [_session(_HOURS_2, "ses-001"), _session(_FIVE_MINUTES, "ses-002", start="2026-01-08 09:00:00")]
    with_rule, said = _run_warned(monkeypatch, sessions, wear_method="detach")
    real = sensors_extraction._shorter_than_wear_window
    monkeypatch.setattr(sensors_extraction, "_shorter_than_wear_window",
                        lambda time, fs, settings: None if settings.wear_method == "detach" else real(time, fs, settings))
    without, said_without = _run_warned(monkeypatch, sessions, wear_method="detach")
    pd.testing.assert_frame_equal(with_rule["epochs"], without["epochs"])
    assert with_rule["provenance"] == without["provenance"]
    assert said == said_without


# --- under detach, a session in which no wear is found ---------------------------------------------------------------


def _still_session(session_id, *, start, temperature_c, still_h=1.0, moving_h=1.0):
    """A session that lies still, then moves, at one temperature throughout."""
    n = int(_FS * 3600 * (still_h + moving_h))
    session = _session(n, session_id, start=start)
    rng = np.random.default_rng(1)
    sd = np.where(np.arange(n) < int(_FS * 3600 * still_h), 0.001, 0.1)
    signal = session["data"]
    signal[["x", "y", "z"]] = rng.normal(0, 1, (n, 3)) * sd[:, None] + [0, 0, 1]
    signal["temperature"] = temperature_c
    return session


def test_a_session_detach_finds_never_worn_is_kept_as_not_worn_and_named(monkeypatch):
    sessions = [_session(_HOURS_2, "ses-001"),
                _still_session("ses-002", start="2026-01-08 09:00:00", temperature_c=24.0)]

    result, said = _run_warned(monkeypatch, sessions, wear_method="detach")

    epochs = result["epochs"]
    assert epochs.groupby("session_id").size().to_dict() == {"ses-001": 120, "ses-002": 120}
    unworn = epochs[epochs["session_id"] == "ses-002"]
    assert (unworn["wear_flag"] == False).all() and unworn["wear_flag"].notna().all()  # noqa: E712
    assert unworn["enmo"].notna().all(), "the movement is kept"
    assert result["provenance"]["qc"]["sessions_set_aside"] == []
    named = [message for message in said if sensors_extraction.DETACH_FOUND_NO_WEAR in message]
    assert named == [f"sub-001/ses-002: {sensors_extraction.DETACH_FOUND_NO_WEAR}."]


def test_the_default_method_records_a_session_never_worn_without_that_warning(monkeypatch):
    sessions = [_still_session("ses-001", start="2026-01-08 09:00:00", temperature_c=20.0, still_h=2.0, moving_h=0.0)]
    result, said = _run_warned(monkeypatch, sessions)
    assert not result["epochs"]["wear_flag"].any()
    assert not any("no time worn" in message for message in said)
