"""The demo's cohort model (``riseup.demo.cohort``): people, their stratified traits, their planned days and nights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.demo import cohort

N_DAYS = 28


def _people(n: int = 16, seed: int = 0) -> pd.DataFrame:
    return cohort.draw_people(n, seed=seed, id_format="demo-{:03d}")


def _start(people: pd.DataFrame, offset_days: int = 0) -> pd.Series:
    first = pd.Timestamp("2025-01-06") + pd.Timedelta(days=offset_days)
    return pd.Series(first, index=people["participant_id"].astype(str).to_numpy())


def _severity(people: pd.DataFrame, n_days: int = N_DAYS, level: float = 0.8) -> np.ndarray:
    severity = np.zeros((len(people), n_days))
    severity[cohort.is_case(people).astype(bool), n_days // 3:] = level
    return severity


def _plan(people: pd.DataFrame | None = None, seed: int = 0) -> cohort.Plan:
    people = _people() if people is None else people
    return cohort.plan(people, start=_start(people), n_days=N_DAYS, severity=_severity(people), seed=seed)


# --- draw_people ---------------------------------------------------------------------------------------------------


def test_people_have_the_columns_dtypes_and_ids():
    people = _people(16)
    assert tuple(people.columns) == cohort.PEOPLE_COLUMNS
    assert people[cohort.SUBTYPE_COLUMN].dtype == "string" and people["age"].dtype == "int64"
    assert all(people[name].dtype == "float64" for name in cohort.TRAITS)
    assert people["participant_id"].tolist() == [f"demo-{k:03d}" for k in range(1, 17)]
    assert isinstance(people.index, pd.RangeIndex)
    sessions = cohort.draw_people(8, seed=0, id_format="sub-demo-{:03d}")
    assert sessions["participant_id"].tolist() == [f"sub-demo-{k:03d}" for k in range(1, 9)]


def test_every_cell_holds_a_quarter():
    people = _people(40)
    counts = people.groupby(["group", cohort.SUBTYPE_COLUMN]).size()
    assert len(counts) == 4 and (counts == 10).all()
    assert set(people["group"]) == set(cohort.GROUPS) and set(people[cohort.SUBTYPE_COLUMN]) == set(cohort.SUBTYPES)


def _before_the_age_slope(cell: pd.DataFrame) -> np.ndarray:
    """A cell's ``steps_base`` with the age slope undone, sorted."""
    slope = 1.0 - cohort.STEPS_AGE_SLOPE * np.maximum(0.0, (cell["age"].to_numpy() - 40) / 10.0)
    return np.sort(cell["steps_base"].to_numpy() / slope)


def test_traits_take_the_same_values_in_every_cell():
    """Stratified: a realised group difference in a latent baseline is exactly zero, and in ``steps_base`` before
    its age slope."""
    people = _people(40)
    cells = dict(tuple(people.groupby(["group", cohort.SUBTYPE_COLUMN])))
    reference = next(iter(cells.values()))
    for name in cohort.TRAITS:
        if name == "steps_base":
            continue
        for cell in cells.values():
            assert np.array_equal(np.sort(cell[name].to_numpy()), np.sort(reference[name].to_numpy())), name
    for subtype in cohort.SUBTYPES:  # steps_base: the same within a subtype, whatever the group, before the slope
        control = _before_the_age_slope(cells[("control", subtype)])
        case = _before_the_age_slope(cells[("case", subtype)])
        np.testing.assert_allclose(control, case, rtol=1e-5)
    for group in cohort.GROUPS:  # the subtype is a fixed ratio between the two levels
        low = _before_the_age_slope(cells[(group, cohort.SUBTYPES[0])])
        high = _before_the_age_slope(cells[(group, cohort.SUBTYPES[1])])
        shifts = [cohort.SUBTYPE_SHIFTS[level]["steps_base"] for level in cohort.SUBTYPES]
        shift = shifts[1] - shifts[0]
        np.testing.assert_allclose(high / low, np.exp(shift), rtol=1e-5)


@pytest.mark.parametrize("n", [4, 8, 20, 52])
def test_every_person_has_an_age_of_their_own_while_the_cohort_allows(n):
    people = _people(n)
    assert people["age"].is_unique
    assert sorted(people["age"]) == sorted(cohort.ages(n))


@pytest.mark.parametrize("n", [56, 80, 120])
def test_a_larger_cohort_takes_every_whole_age(n):
    ages = _people(n)["age"]
    assert set(ages) == set(range(cohort.AGE_MIN, cohort.AGE_MIN + cohort.AGE_SPAN + 1))


@pytest.mark.parametrize("n", [4, 8, 12, 20, 60, 80, 120])
def test_ages_are_dealt_one_to_each_cell_from_each_block_of_four(n):
    """Each block of four consecutive ages gives one to each cell, the controls its outer two and the cases its inner
    two, so the groups' mean ages are exactly equal."""
    people = _people(n)
    blocks = cohort.ages(n).reshape(n // 4, 4)
    cells = [(group, subtype) for group in cohort.GROUPS for subtype in cohort.SUBTYPES]
    for c, (group, subtype) in enumerate(cells):
        mine = people.loc[(people["group"] == group) & (people[cohort.SUBTYPE_COLUMN] == subtype), "age"]
        dealt = [blocks[k, cohort.AGE_DEAL[k % 2][c]] for k in range(n // 4)]
        assert sorted(mine) == sorted(dealt), (group, subtype)
    for deal in cohort.AGE_DEAL:
        assert sorted(deal[:2]) == [0, 3] and sorted(deal[2:]) == [1, 2]  # controls outer, cases inner
    mean_age = people.groupby("group")["age"].mean()
    assert mean_age["control"] == mean_age["case"]


@pytest.mark.parametrize("n, bound", [(4, 0.078), (8, 0.024), (20, 0.0035), (60, 0.0015), (80, 0.0005),
                                      (120, 0.0005)])
def test_the_groups_steps_base_differs_only_by_the_age_slope(n, bound):
    """Within a subtype, the groups' mean ``steps_base`` differs through the age slope alone, by no more than the
    module docstring says (seed 0)."""
    people = _people(n)
    for subtype in cohort.SUBTYPES:
        mine = people[people[cohort.SUBTYPE_COLUMN] == subtype].groupby("group")["steps_base"].mean()
        assert abs(mine["case"] / mine["control"] - 1) <= bound, subtype


def test_the_subtype_shifts_steps_alone():
    assert set(cohort.SUBTYPE_SHIFTS) == set(cohort.SUBTYPES)
    assert all(set(shifts) == {"steps_base"} for shifts in cohort.SUBTYPE_SHIFTS.values())


def test_sex_and_age_are_drawn_per_cell():
    people = _people(40)
    for _, cell in people.groupby(["group", cohort.SUBTYPE_COLUMN]):
        assert (cell["sex"] == "female").sum() == round(cohort.FEMALE_SHARE * 10)
    assert people["age"].between(18, 70).all()
    assert set(people["sex"]) == set(cohort.SEXES)


def test_traits_respect_their_clips():
    people = _people(80)
    for name, trait in cohort.TRAITS.items():
        assert people[name].between(trait.low, trait.high).all(), name


@pytest.mark.parametrize("n", [0, -4, 6, 10, 4.0, True])
def test_a_cohort_not_a_positive_multiple_of_4_is_refused(n):
    with pytest.raises(ValueError, match="multiple of 4"):
        cohort.draw_people(n, seed=0, id_format="demo-{:03d}")


def test_people_are_deterministic():
    pd.testing.assert_frame_equal(_people(16, seed=3), _people(16, seed=3))
    assert not _people(16, seed=3).equals(_people(16, seed=4))


def test_person_rng_is_the_spawned_child():
    spawned = np.random.SeedSequence([7, cohort.PLAN_STREAM]).spawn(5)[3]
    expected = np.random.default_rng(spawned).random(4)
    np.testing.assert_array_equal(cohort.person_rng(7, cohort.PLAN_STREAM, 3).random(4), expected)
    np.testing.assert_array_equal(cohort.stream_rng(7, 1).random(2),
                                  np.random.default_rng(np.random.SeedSequence([7, 1])).random(2))


# --- plan ----------------------------------------------------------------------------------------------------------


def test_plan_frames_and_dtypes():
    people = _people()
    the_plan = _plan(people)
    assert dict(the_plan.days.dtypes.astype(str)) == {k: ("string" if v == "string" else v)
                                                      for k, v in cohort.DAY_COLUMNS.items()}
    assert list(the_plan.nights.columns) == list(cohort.NIGHT_COLUMNS)
    assert len(the_plan.days) == len(people) * N_DAYS
    assert (the_plan.nights.groupby("participant_id").size() == N_DAYS + 1).all()
    assert the_plan.days.equals(the_plan.days.sort_values(["participant_id", "day"]))
    assert the_plan.nights.equals(the_plan.nights.sort_values(["participant_id", "night_date"]))
    first = the_plan.nights.groupby("participant_id")["night_date"].min()
    last = the_plan.nights.groupby("participant_id")["night_date"].max()
    assert (first == pd.Timestamp("2025-01-05")).all()
    assert (last == pd.Timestamp("2025-01-06") + pd.Timedelta(days=N_DAYS - 1)).all()
    weekend = the_plan.days["date"].dt.dayofweek >= 5
    assert (the_plan.days["weekend"] == weekend).all()


def test_nights_never_overlap_and_leave_an_hour_awake():
    the_plan = _plan(_people(40))
    for _, nights in the_plan.nights.groupby("participant_id"):
        gap = nights["sleep_onset"].iloc[1:].to_numpy() - nights["wake_time"].iloc[:-1].to_numpy()
        assert (gap >= np.timedelta64(cohort.MIN_AWAKE_BETWEEN_NIGHTS_MIN, "m")).all()
    nights = the_plan.nights
    window = (nights["wake_time"] - nights["sleep_onset"]) / pd.Timedelta(minutes=1)
    assert window.between(cohort.WINDOW_MIN_MINUTES, cohort.WINDOW_MAX_MINUTES).all()
    assert (nights["sleep_onset"].dt.second == 0).all() and (nights["wake_time"].dt.second == 0).all()
    assert (nights["waso_min"] >= 1).all() and (nights["waso_min"] <= window - cohort.MIN_ASLEEP_MINUTES).all()
    assert (nights["n_awakenings"] >= 1).all() and (nights["n_awakenings"] <= nights["waso_min"]).all()
    assert (nights["night_date"] == (nights["wake_time"].dt.normalize() - pd.Timedelta(days=1))).mean() > 0.99


def test_the_plan_carries_the_planted_effects():
    people = _people(40)
    severity = _severity(people, level=1.0)
    the_plan = cohort.plan(people, start=_start(people), n_days=N_DAYS, severity=severity, seed=0)
    days = the_plan.days.merge(people[["participant_id", "group"]], on="participant_id")
    ill = days["severity"] == 1.0
    well_case = (days["group"] == "case") & ~ill
    control = days["group"] == "control"
    assert days.loc[ill, "steps_target"].mean() < days.loc[well_case, "steps_target"].mean()
    assert days.loc[well_case, "steps_target"].mean() < days.loc[control, "steps_target"].mean()
    assert days.loc[ill, "rhr"].mean() > days.loc[well_case, "rhr"].mean() > days.loc[control, "rhr"].mean()
    assert days.loc[ill, "flatness"].max() <= cohort.EFFECTS.flatness_max
    assert (days.loc[control, "flatness"] == 0).all()
    assert (days["steps_target"] == days["steps_target"].round()).all()


def test_plan_refuses_bad_inputs():
    people = _people()
    start = _start(people)
    severity = _severity(people)
    with pytest.raises(ValueError, match="shape"):
        cohort.plan(people, start=start, n_days=N_DAYS - 1, severity=severity, seed=0)
    bad = severity.copy()
    bad[~cohort.is_case(people).astype(bool)] = 0.1
    with pytest.raises(ValueError, match="control"):
        cohort.plan(people, start=start, n_days=N_DAYS, severity=bad, seed=0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cohort.plan(people, start=start, n_days=N_DAYS, severity=severity * 2, seed=0)
    with pytest.raises(ValueError, match="midnight"):
        cohort.plan(people, start=start + pd.Timedelta(hours=1), n_days=N_DAYS, severity=severity, seed=0)
    with pytest.raises(ValueError, match="no date"):
        cohort.plan(people, start=start.iloc[1:], n_days=N_DAYS, severity=severity, seed=0)


def test_plan_is_deterministic_and_per_person():
    people = _people()
    pd.testing.assert_frame_equal(_plan(people).days, _plan(people).days)
    pd.testing.assert_frame_equal(_plan(people).nights, _plan(people).nights)
    assert not _plan(people, seed=1).nights.equals(_plan(people).nights)
    # one person planned alone draws what they draw in the whole cohort (their stream is their row)
    one = people.iloc[[5]]
    alone = cohort.plan(one, start=_start(one), n_days=N_DAYS, severity=_severity(people)[[5]], seed=0)
    pid = one["participant_id"].iloc[0]
    together = _plan(people)
    pd.testing.assert_frame_equal(alone.days.reset_index(drop=True),
                                  together.days[together.days["participant_id"] == pid].reset_index(drop=True))


# --- symptom_score -------------------------------------------------------------------------------------------------


def test_symptom_scores_are_in_range_and_follow_severity():
    people = _people(80)
    severity = np.tile(np.linspace(0, 1, 6), (len(people), 1)) * cohort.is_case(people)[:, None]
    scores = cohort.symptom_score(people, severity, seed=0)
    assert scores.dtype == np.int64 and scores.shape == severity.shape
    assert scores.min() >= 0 and scores.max() <= cohort.EFFECTS.score_max
    case = cohort.is_case(people).astype(bool)
    assert scores[case, -1].mean() > scores[case, 0].mean() + 10
    assert scores[case, 0].mean() > scores[~case, 0].mean()
    np.testing.assert_array_equal(scores, cohort.symptom_score(people, severity, seed=0))
    with pytest.raises(ValueError, match="shape"):
        cohort.symptom_score(people, severity[:3], seed=0)
