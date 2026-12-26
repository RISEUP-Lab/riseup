"""The episodic demo root (``riseup.demo.episodic``): its tables, its people and visits, its planted effects.

A small build (8 people, seed 0) carries the structural checks, held to the contract of the tables the E4 pathway
writes from a sessions root: the same tables, columns, dtypes and pattern of missing values, and values of the same
order. The planted effects are measured on the **full** default build, written to disk and read back
(``tests/demo/_effects.py``): seeds 0 (the shared default root, ``conftest.py``) and 1 in every run, seeds 2-4
marked ``slow``. The models are the acceptance's (``test_acceptance_episodic.py``).
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.demo import cohort, episodic, longitudinal, sessions, write
from riseup.preprocessing import schema, sensors_extraction
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.tables import participants as participants_table
from tests.demo import _effects

MINUTES_A_DEPLOYMENT: int = episodic.SESSION_HOURS * 60


@pytest.fixture(scope="module")
def small():
    # The package's own calls name no deprecated parameter: a FutureWarning about one fails the build here.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*signal_column is deprecated", category=FutureWarning)
        return episodic.build(0, n_participants=8, progress=False)


@pytest.fixture(scope="module")
def small_root(small, tmp_path_factory):
    root = tmp_path_factory.mktemp("episodic-small") / "riseup-demo-episodic"
    write.write_root(root, small, command="test")
    return root


def _epochs(demo) -> pd.DataFrame:
    return demo.canonical["epochs"]


# --- the tables --------------------------------------------------------------------------------------------------


def test_every_table_passes_its_gate(small):
    schema.assert_canonical_epochs(small.canonical["epochs"])
    schema.assert_canonical_epochs(small.epochs_aggregated)
    schema.assert_canonical_intervals(small.canonical["intervals"])
    schema.assert_canonical_daily(small.canonical["daily"])
    assert small.sourcedata is None and set(small.canonical) == {"epochs", "intervals", "daily"}


@pytest.mark.parametrize("column", ["steps", "hr_avg", "source"])
def test_daily_is_the_same_whichever_signal_column_is_named(small, column):
    """The deprecated parameter changes no value: a numeric column, one of text, against the stored daily."""
    epochs, stored = small.canonical["epochs"], small.canonical["daily"]
    for pid in epochs["participant_id"].drop_duplicates().iloc[:2]:
        with pytest.warns(FutureWarning, match="build_daily_table: signal_column is deprecated"):
            given = daily_table.build_daily_table(epochs[epochs["participant_id"] == pid], signal_column=column)
        expected = stored[stored["participant_id"] == pid].reset_index(drop=True)
        assert len(expected) > 0
        pd.testing.assert_frame_equal(given.astype(schema.DAILY_DTYPES), expected)


def test_check_tables_passes_with_both_resolutions(small_root):
    result = _effects.runner("check_tables", "--data-root", str(small_root))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "epochs at 60 s" in result.stdout and "epochs at 3600 s" in result.stdout
    assert not re.search(r"\[(fail|warn)", result.stdout, flags=re.IGNORECASE), result.stdout


def test_the_minute_epochs_keep_the_e4_pathways_null_pattern(small):
    epochs = _epochs(small)
    assert list(epochs.columns) == schema.EPOCH_COLUMNS
    assert (epochs["epoch_length_s"] == episodic.EPOCH_LENGTH_S).all()
    worn = epochs["wear_flag"]
    assert worn.notna().all() and worn.any() and (~worn).any()
    worn = worn.astype(bool)
    assert epochs["steps"].isna().all() and epochs["n_valid_minutes"].isna().all()
    for column in ("enmo", "mad", "eda_valid_fraction"):
        assert epochs[column].notna().all(), column
    # temp_avg keeps the skin's range: off the wrist the band reads the room, and the minute is missing.
    temp = epochs["temp_avg"]
    assert episodic.TEMP_AVG_RANGE_C == sensors_extraction.SKIN_TEMPERATURE_RANGE_C
    assert temp.dropna().between(*episodic.TEMP_AVG_RANGE_C).all()
    assert temp[worn].notna().mean() >= 0.99 and temp[~worn].isna().any()
    for column in ("hr_avg", "bvp_quality_mean", "sleep_stage"):
        assert (epochs[column].notna() == worn).all(), column
    eda_valid = epochs["eda_valid_fraction"] == 1.0
    assert set(epochs["eda_valid_fraction"].unique()) <= {0.0, 1.0}
    for column in ("eda_scl_mean", "eda_scr_count", "eda_scr_amplitude_sum"):
        assert (epochs[column].notna() == eda_valid).all(), column
    assert not (eda_valid & ~worn).any()
    assert set(epochs["sleep_stage"].dropna().unique()) == {"asleep", "awake_in_spt", "wake"}
    for table in (epochs, small.epochs_aggregated, small.canonical["intervals"], small.canonical["daily"]):
        assert (table["source"] == episodic.SOURCE).all() and episodic.SOURCE == "demo_episodic_E4"


def test_the_values_are_of_the_e4_pathways_order(small):
    """Bounds from the processed sessions root the rules were measured on."""
    epochs = _epochs(small)
    worn = epochs[epochs["wear_flag"].astype(bool)]
    off = epochs[~epochs["wear_flag"].astype(bool)]
    assert 0.004 <= worn["enmo"].median() <= 0.016 and off["enmo"].max() <= 2e-4
    assert 0.003 <= worn["mad"].median() <= 0.012
    assert worn["bvp_quality_mean"].between(episodic.BVP_QUALITY_FLOOR, episodic.BVP_QUALITY_TOP).all()
    assert (worn["eda_valid_fraction"] == 1.0).mean() >= 0.99
    assert (worn["temp_avg"].between(*episodic.EDA_TEMPERATURE_RANGE_C) == (worn["eda_valid_fraction"] == 1.0)).all()
    nights = small.canonical["intervals"]
    assert nights["prv_rmssd_mean"].between(15, 60).all()
    assert (nights["sleep_latency"] == 0).all() and (nights["coverage_fraction"] == 1.0).all()
    assert (nights["prv_n_windows_valid"] == nights["prv_n_windows_total"]).all()
    assert (nights["prv_window_length_s"] == episodic.PRV_WINDOW_LENGTH_S).all()


def test_prv_follows_the_nights_asleep_pulse_rate(small):
    """``prv_rmssd_mean`` is ``PRV_PER_IBI["rmssd"]`` of the night's beat interval, to its rounding."""
    epochs, nights = _epochs(small), small.canonical["intervals"]
    for night in nights.head(6).itertuples(index=False):
        mine = epochs[(epochs["participant_id"] == night.participant_id)
                      & (epochs["timestamp"] >= night.sleep_onset) & (epochs["timestamp"] < night.wake_time)
                      & (epochs["sleep_stage"] == "asleep")]
        ibi = 60_000.0 / mine["hr_avg"].mean()
        assert night.prv_rmssd_mean == pytest.approx(episodic.PRV_PER_IBI["rmssd"] * ibi, abs=1e-3)


# --- people, visits, deployments ---------------------------------------------------------------------------------


def test_four_deployments_a_month_apart_three_for_a_missed_visit(small):
    epochs = _epochs(small)
    per = epochs.groupby(["participant_id", "session_id"])["timestamp"].agg(["size", "min"]).reset_index()
    assert (per["size"] == MINUTES_A_DEPLOYMENT).all()
    missed = set(small.summary["quality_cases"]["missed_visit"])
    people = small.participants.drop_duplicates("participant_id").set_index("participant_id")
    assert sorted(people.loc[sorted(missed), "group"]) == ["case", "control"]
    for pid, mine in per.groupby("participant_id"):
        n = 3 if pid in missed else 4
        assert list(mine["session_id"]) == [episodic.session_id(k) for k in range(n)]
        starts = pd.DatetimeIndex(mine["min"])
        assert (starts.hour == episodic.SESSION_START_HOUR).all() and (starts.minute == 0).all()
        assert set(starts.dayofweek) <= set(sessions.START_WEEKDAYS)
        assert (np.diff(starts.asi8) == pd.Timedelta(days=episodic.VISIT_EVERY_DAYS).value).all()


def test_one_off_wrist_period_a_deployment_on_its_complete_day(small):
    epochs = _epochs(small)
    off = epochs[~epochs["wear_flag"].astype(bool)]
    for (pid, session), mine in off.groupby(["participant_id", "session_id"]):
        minutes = int(len(mine))
        assert sessions.OFF_WRIST_MINUTES[0] <= minutes <= sessions.OFF_WRIST_MINUTES[1], (pid, session)
        first = mine["timestamp"].min()
        assert first.hour >= 13 and (mine["timestamp"].diff().dropna() == pd.Timedelta(minutes=1)).all()
    assert off.groupby(["participant_id", "session_id"]).ngroups == len(small.participants)


def test_a_night_row_for_every_planned_night_inside_a_deployment_each_passing_its_check(small):
    """Two complete nights a deployment, except where a planned night runs past the recording's end (13:00): that
    night has no row (its minutes still show sleep). Counted from the plan on every root the tests build."""
    nights = small.canonical["intervals"]
    assert len(nights) == _effects.episodic_planned_nights(seed=0, n_participants=8)
    assert (nights.groupby(["participant_id", "session_id"]).size() <= 2).all()
    assert nights["night_qc_pass"].all() and (nights["night_qc_flags"] == "").all()


def test_daily_has_one_valid_day_a_deployment_and_padding_between(small):
    daily = small.canonical["daily"]
    missed = set(small.summary["quality_cases"]["missed_visit"])
    for pid, mine in daily.groupby("participant_id"):
        visits = 3 if pid in missed else 4
        assert len(mine) == (53 if visits == 3 else 79)
        valid = mine[mine["is_valid_day"]]
        assert len(valid) == visits and valid["session_id"].notna().all()
        padding = mine[~mine["is_valid_day"]]
        assert (padding["wear_minutes"] == 0).all() and padding["session_id"].isna().all()
    assert daily["steps_total"].isna().all() and daily["resting_hr"].isna().all()


def test_the_hourly_table_is_written_beside_the_minute_one(small, small_root):
    hourly = small.epochs_aggregated
    assert (hourly["epoch_length_s"] == episodic.AGGREGATE_TO_S).all()
    assert (hourly.groupby(["participant_id", "session_id"]).size() == episodic.SESSION_HOURS).all()
    assert hourly["mad"].isna().all() and hourly["sleep_stage"].isna().all()
    assert hourly["n_valid_minutes"].between(0, 60).all()
    for path in ("wearables/epochs/epoch_60s.parquet", "wearables/epochs/epoch_3600s.parquet",
                 "wearables/coverage/coverage_60s.parquet", "wearables/coverage/coverage_3600s.parquet"):
        assert (small_root / path).is_file(), path
    assert canonical.available_epoch_lengths(small_root) == [60, 3600]


def test_every_case_has_one_episode_and_no_control(small):
    people = cohort.draw_people(8, seed=0, id_format=episodic.ID_FORMAT)
    severity, onsets = episodic.episodes(people, seed=0)
    case = cohort.is_case(people).astype(bool)
    assert set(onsets) == set(people.loc[case, "participant_id"].astype(str))
    assert (severity[~case] == 0).all()
    assert all(episodic.ONSET_DAYS[0] <= day <= episodic.ONSET_DAYS[1] for day in onsets.values())
    in_episode = set(small.participants.loc[small.participants["mood_state"] == "episode", "participant_id"])
    assert set(small.summary["onsets"]) == in_episode <= set(onsets)


def test_the_participants_file_and_its_labels_follow_the_severity(small, small_root):
    frame = participants_table.read_participants(small_root)
    assert participants_table.check_participants(frame) == []
    assert participants_table.check_dictionary(frame, participants_table.read_dictionary(small_root)) == []
    people = cohort.draw_people(8, seed=0, id_format=episodic.ID_FORMAT)
    severity, _ = episodic.episodes(people, seed=0)
    window = longitudinal.SCORE_WINDOW_DAYS
    visit_days = np.arange(episodic.N_VISITS) * episodic.VISIT_EVERY_DAYS
    means = np.stack([severity[:, episodic.severity_column(d) - window + 1:episodic.severity_column(d) + 1].mean(1)
                      for d in visit_days], axis=1)
    scores = cohort.symptom_score(people, np.round(means, 9), seed=0)
    row_of = {pid: k for k, pid in enumerate(people["participant_id"].astype(str))}
    for visit in small.participants.itertuples(index=False):
        row, k = row_of[visit.participant_id], visit.visit - 1
        assert visit.symptom_score == scores[row, k]
        in_episode = severity[row, episodic.severity_column(visit_days[k])] >= longitudinal.EPISODE_SEVERITY
        assert visit.mood_state == ("episode" if in_episode else "well")
    assert (small.participants.groupby("participant_id")["timestamp"].min().dt.dayofweek.isin(
        sessions.START_WEEKDAYS)).all()


def test_the_description_declares_an_episodic_root(small):
    description = small.description
    assert description["DeploymentRegime"] == "episodic" and description["Acronym"] == episodic.ACRONYM
    assert description["RISEUPDemo"] == {"kind": "episodic", "seed": 0, "participants": 8}
    assert list(description["UnusableColumns"]["intervals"]) == ["sleep_latency"]


def test_the_same_seed_gives_the_same_root_and_another_seed_another(small):
    again = episodic.build(0, n_participants=8, progress=False)
    for name in ("epochs", "intervals", "daily"):
        pd.testing.assert_frame_equal(small.canonical[name], again.canonical[name])
    pd.testing.assert_frame_equal(small.epochs_aggregated, again.epochs_aggregated)
    pd.testing.assert_frame_equal(small.participants, again.participants)
    other = episodic.build(1, n_participants=8, progress=False)
    assert not other.participants.equals(small.participants)


@pytest.mark.parametrize("n", [4, 8, 12])
def test_the_estimate_counts_the_sessions_the_root_holds(n):
    demo = episodic.build(0, n_participants=n, progress=False)
    assert episodic.estimate(n)["sessions"] == len(demo.participants) == demo.summary["sessions"] == 4 * n - 2
    assert len(demo.canonical["intervals"]) == _effects.episodic_planned_nights(seed=0, n_participants=n)


def test_the_estimate_counts_the_files_written(small, small_root):
    assert small.summary["files"] == episodic.estimate(8)["files"]


def test_a_size_that_is_not_a_multiple_of_4_is_refused():
    with pytest.raises(ValueError, match="multiple of 4"):
        episodic.build(0, n_participants=6, progress=False)


def test_the_e4_runners_two_resolutions_are_restated_exactly():
    """The compartment may not import a runner, so the E4 runner's two epoch defaults are restated: held here."""
    from riseup.run import e4

    defaults = {action.dest: action.default for action in e4.build_parser()._actions}
    assert episodic.EPOCH_LENGTH_S == int(defaults["epoch_length_s"])
    assert episodic.AGGREGATE_TO_S == int(defaults["aggregate_to"])


def test_the_feature_settings_name_the_three_signals_and_one_day_windows():
    args = dict(zip(episodic.FEATURE_ARGS[::2], episodic.FEATURE_ARGS[1::2]))
    assert args["--signal-column"].split(",") == list(episodic.FEATURE_SIGNALS)
    assert args["--window-length"] == "1" and args["--max-gap-days"] == "0"
    assert args["--epoch-length-s"] == str(episodic.EPOCH_LENGTH_S)


# --- the planted effects, on the full default build -------------------------------------------------------------


def _effects_hold(found: dict[str, float]) -> None:
    for name, (low, high) in _effects.EPISODIC_ACCEPT.items():
        assert low <= found[name] <= high, (name, found[name])
    assert found["W_n"] >= 20


#: Night rows on the default root (seed 0, 80 people): two for each of its 318 deployments but one, whose second
#: planned night runs past the recording's end.
DEFAULT_ROOT_NIGHTS: int = 635


def _nights(root) -> pd.DataFrame:
    return canonical.read_canonical_tables(root, tables=["intervals"], epoch_length_s=episodic.EPOCH_LENGTH_S,
                                           progress=False)["intervals"]


def test_the_planted_effects_hold_on_the_default_root(episodic_root):
    _effects_hold(_effects.episodic_effects(episodic_root, seed=0))
    count = len(_nights(episodic_root))
    assert count == _effects.episodic_planned_nights(seed=0, n_participants=episodic.N_PARTICIPANTS)
    assert count == DEFAULT_ROOT_NIGHTS


@pytest.mark.parametrize("seed", [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow),
                                  pytest.param(4, marks=pytest.mark.slow)])
def test_the_planted_effects_hold_on_other_seeds(seed, tmp_path):
    demo = episodic.build(seed, progress=False)
    write.write_root(tmp_path / "root", demo, command="test")
    _effects_hold(_effects.episodic_effects(tmp_path / "root", seed=seed))
    assert len(_nights(tmp_path / "root")) == _effects.episodic_planned_nights(seed=seed,
                                                                                n_participants=episodic.N_PARTICIPANTS)
