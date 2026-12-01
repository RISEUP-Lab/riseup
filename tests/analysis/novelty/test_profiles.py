"""``analysis.novelty.profiles``: the peri-anchor profiles of the raw day features, on
hand counts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import profiles

NAN = np.nan


def _starts(rows, hot_pre=3, hot_post=1):
    """Starts from (person, anchor, subset): the hot span [anchor − hot_pre, anchor + hot_post]."""
    anchor = pd.to_datetime([r[1] for r in rows])
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "start": anchor - pd.Timedelta(hot_pre, "D"), "end": anchor + pd.Timedelta(hot_post, "D"),
                         "anchor": anchor, "label_state": pd.array(["hot_onset"] * len(rows), dtype="string"),
                         "task_set": pd.array([r[2] for r in rows], dtype="string")})


def _set_rows(rows, labelling="dep", hot_pre=3, hot_post=1):
    """Matched-set rows from (set_id, role, rank, person, window anchor)."""
    anchor = pd.to_datetime([r[4] for r in rows])
    return pd.DataFrame({"set_id": [r[0] for r in rows], "task": "state", "labelling": labelling,
                         "case_state": "hot_onset", "role": [r[1] for r in rows],
                         "participant_id": pd.array([r[3] for r in rows], dtype="string"), "rank": [r[2] for r in rows],
                         "window_start": anchor - pd.Timedelta(hot_pre, "D"),
                         "window_end": anchor + pd.Timedelta(hot_post, "D")})


SUBSETS = pd.Series({"p1": "task_fit", "p2": "task_select", "p3": "task_fit", "p4": "task_fit", "p5": "task_fit",
                     "p6": "task_evaluate", "p7": "task_evaluate", "p8": "task_evaluate", "p9": "task_fit"},
                    dtype="string")
SELECTION = ("task_fit", "task_select")


def _episodes():
    starts = _starts([("p1", "2022-06-10", "task_fit"), ("p2", "2022-06-10", "task_select"),
                      ("p5", "2022-03-01", "task_fit"), ("p9", "2022-06-12", "task_fit")])
    sets = pd.concat([
        _set_rows([(0, "case", 0, "p1", "2022-06-10"), (0, "control", 1, "p3", "2022-06-14"),
                   (0, "control", 2, "p4", "2022-06-10")]),
        # p2's control is in task_evaluate: the set is refused, though the matching file says nothing of subsets.
        _set_rows([(1, "case", 0, "p2", "2022-06-10"), (1, "control", 1, "p6", "2022-06-11")]),
        # A task_evaluate case: refused, nothing of it read.
        _set_rows([(2, "case", 0, "p7", "2022-01-05"), (2, "control", 1, "p8", "2022-01-05")]),
        # p1's case window matches no start of p1's.
        _set_rows([(3, "case", 0, "p1", "2022-09-01"), (3, "control", 1, "p4", "2022-09-01")]),
        # p3 drawn again at the same pseudo-anchor: one episode in two sets.
        _set_rows([(5, "case", 0, "p9", "2022-06-12"), (5, "control", 1, "p3", "2022-06-14")]),
        # Another labelling's sets are not read.
        _set_rows([(6, "case", 0, "p1", "2022-06-10"), (6, "control", 1, "p6", "2022-06-10")], labelling="other"),
    ], ignore_index=True)
    return profiles.match_episodes(starts, sets, labelling="dep", subsets=SUBSETS, selection=SELECTION, hot_pre=3,
                                   hot_post=1)


def test_the_episodes_are_the_starts_and_each_distinct_control_pseudo_anchor():
    got = _episodes()
    ep = got.episodes
    assert list(ep.columns) == profiles.EPISODE_COLUMNS
    assert ep["role"].tolist() == ["start"] * 4 + ["pseudo"] * 2
    assert ep["participant_id"].tolist() == ["p1", "p2", "p5", "p9", "p3", "p4"]
    # The pseudo-anchor is window_start + hot_pre: p3's window starts 2022-06-11, so its anchor is 06-14.
    assert ep.set_index("participant_id").loc["p3", "anchor"] == pd.Timestamp("2022-06-14")
    members = got.members
    assert members.values.tolist() == [[0, 0, 0], [0, 1, 4], [0, 2, 5], [5, 0, 3], [5, 1, 4]]


def test_a_set_with_a_member_outside_the_selection_data_is_refused_and_counted():
    refused = _episodes().refused.set_index("reason")
    assert refused.loc["control_outside_selection"].tolist() == [1, 2]     # set 1: p2 and p6
    assert refused.loc["case_outside_selection"].tolist() == [1, 2]        # set 2: p7 and p8
    assert refused.loc["case_not_a_start"].tolist() == [1, 2]              # set 3: p1 and p4
    assert not (set(_episodes().episodes["participant_id"]) & {"p6", "p7", "p8"})


def test_the_pseudo_episodes_become_a_start_set_of_the_controls():
    """``pseudo_starts``: one start per distinct control and pseudo-anchor (p3 is drawn twice at 2022-06-14: one
    start), in the columns a state task's starts are read in, with the control's subset and representative flag."""
    representative = pd.Series({"p3": True, "p4": False}, dtype="boolean")
    got = profiles.pseudo_starts(_episodes(), hot_pre=3, hot_post=1, representative=representative)
    assert list(got.columns) == ["participant_id", "start_key", "anchor", "hot_pre", "hot_post", "task_set",
                                 "representative"]
    assert got["participant_id"].tolist() == ["p3", "p4"]
    assert got["start_key"].tolist() == ["2022-06-14", "2022-06-10"]
    assert got["anchor"].tolist() == [pd.Timestamp("2022-06-14"), pd.Timestamp("2022-06-10")]
    assert got["hot_pre"].tolist() == [3, 3] and got["hot_post"].tolist() == [1, 1]
    assert got["task_set"].tolist() == ["task_fit", "task_fit"]
    assert got["representative"].tolist() == [True, False]
    # A control with no representative flag is not representative.
    assert profiles.pseudo_starts(_episodes(), hot_pre=3, hot_post=1,
                                  representative=pd.Series({"p3": True}))["representative"].tolist() == [True, False]


def test_a_member_whose_person_is_in_no_subset_is_outside_the_selection_data():
    starts = _starts([("p1", "2022-06-10", "task_fit")])
    sets = _set_rows([(0, "case", 0, "p1", "2022-06-10"), (0, "control", 1, "px", "2022-06-10")])
    got = profiles.match_episodes(starts, sets, labelling="dep", subsets=SUBSETS, selection=SELECTION, hot_pre=3,
                                  hot_post=1)
    assert got.members.empty and got.refused.set_index("reason").loc["control_outside_selection", "n_sets"] == 1


def test_a_start_outside_the_selection_data_and_a_window_of_another_length_are_refused():
    with pytest.raises(ValueError, match="selection data"):
        profiles.match_episodes(_starts([("p7", "2022-01-05", "task_evaluate")]), _set_rows([]), labelling="dep",
                                subsets=SUBSETS, selection=SELECTION, hot_pre=3, hot_post=1)
    starts = _starts([("p1", "2022-06-10", "task_fit")], hot_post=1)
    sets = _set_rows([(0, "case", 0, "p1", "2022-06-10"), (0, "control", 1, "p3", "2022-06-10")])
    sets.loc[1, "window_end"] += pd.Timedelta(2, "D")
    with pytest.raises(ValueError, match="days long"):
        profiles.match_episodes(starts, sets, labelling="dep", subsets=SUBSETS, selection=SELECTION, hot_pre=3,
                                hot_post=1)


def test_align_lays_scored_windows_on_the_offsets_and_leaves_the_rest_empty():
    dates = pd.date_range("2022-01-01", "2022-01-10", freq="D")
    values = np.column_stack([np.arange(10, dtype=float), 10 * np.arange(10, dtype=float)])
    scored = np.ones(10, dtype=bool)
    scored[5] = False                                   # 2022-01-06 is not scored
    got = profiles.align(dates, values, scored, [pd.Timestamp("2022-01-05"), pd.Timestamp("2022-01-02")],
                         offsets=(-2, 2))
    assert got.shape == (2, 5, 2)
    np.testing.assert_array_equal(got[0, :, 0], [2, 3, 4, NAN, 6])
    np.testing.assert_array_equal(got[0, :, 1], [20, 30, 40, NAN, 60])
    np.testing.assert_array_equal(got[1, :, 0], [NAN, 0, 1, 2, 3])          # before the record: no window


def _values(*episodes):
    """(E, O, 1) from each episode's offsets."""
    return np.array([[[v] for v in e] for e in episodes], dtype=float)


def test_standardise_reads_each_episode_against_its_own_baseline():
    # Offsets -6..2, baseline -6..-3, at least 3 baseline windows.
    values = _values([1, 2, 3, NAN, 0, 0, 5, 0, 0],    # baseline 1, 2, 3: mean 2, SD 1
                     [1, NAN, NAN, 2, 0, 0, 5, 0, 0],  # 2 baseline windows: too few (a person with too few days)
                     [4, 4, 4, 4, 0, 0, 6, 0, 0])      # no spread: SD 0; its relative scale is still read
    got = profiles.standardise(values, features=["steps_total"], offsets=(-6, 2), baseline=(-6, -3),
                               min_baseline_days=3, circular={})
    assert got.values["z"][0, 6, 0] == pytest.approx(3.0)
    assert got.values["z"][0, 0, 0] == pytest.approx(-1.0)
    assert np.isnan(got.values["z"][1]).all() and np.isnan(got.values["z"][2]).all()
    assert got.values["relative"][0, 6, 0] == pytest.approx(5 / 2 - 1)
    assert got.values["relative"][2, 6, 0] == pytest.approx(6 / 4 - 1)
    assert np.isnan(got.values["relative"][1]).all()
    assert got.status["z"][:, 0].tolist() == ["standardised", "too_few_baseline_days", "no_spread"]
    assert got.status["relative"][:, 0].tolist() == ["standardised", "too_few_baseline_days", "standardised"]


def test_a_circular_feature_is_read_on_its_wrapped_difference_and_has_no_relative_scale():
    values = _values([23, 1, 23, 1, 0, 0, 2, 0, 0])     # the circular mean is midnight; wrapped: -1, 1, -1, 1
    got = profiles.standardise(values, features=["peak_activity_hour"], offsets=(-6, 2), baseline=(-6, -3),
                               min_baseline_days=3, circular={"peak_activity_hour": 24.0})
    sd = math.sqrt(4 / 3)
    assert got.values["z"][0, 6, 0] == pytest.approx(2 / sd)
    assert got.values["z"][0, 0, 0] == pytest.approx(-1 / sd)
    assert got.scales("peak_activity_hour") == ["z"] and got.status["relative"][0, 0] is None
    # A clock time (linear) has no relative scale either.
    assert got.scales("hr_waking_mean") == ["z", "relative", "raw"]
    assert np.isnan(got.values["raw"]).all()                                # nor a raw one: a wrapped clock hour
    linear = profiles.standardise(values, features=["sleep_onset"], offsets=(-6, 2), baseline=(-6, -3),
                                  min_baseline_days=3, circular={})
    assert linear.scales("sleep_onset") == ["z", "raw"] and np.isnan(linear.values["relative"]).all()
    np.testing.assert_array_equal(linear.values["raw"], values)             # raw is the value, no baseline needed


def _data(values, roles, people, members=None):
    n = len(values)
    episodes = pd.DataFrame({"episode": np.arange(n), "participant_id": pd.array(people, dtype="string"),
                             "role": pd.array(roles, dtype="string"), "anchor": pd.Timestamp("2022-06-01"),
                             "state": pd.array(["hot_onset"] * n, dtype="string"),
                             "task_set": pd.array(["task_fit"] * n, dtype="string")})
    members = pd.DataFrame(members or [], columns=profiles.MEMBER_COLUMNS).astype("int64")
    refused = pd.DataFrame({"reason": list(profiles.REFUSALS), "n_sets": 0, "n_people": 0})
    v = np.asarray(values, dtype=float)[:, :, None]
    data = profiles.Standardised(values={"z": v, "relative": v.copy(), "raw": v.copy()},
                                 status={"z": np.full((n, 1), "standardised", dtype=object),
                                         "relative": np.full((n, 1), "standardised", dtype=object),
                                         "raw": np.full((n, 1), None, dtype=object)},
                                 features=("steps_total",))
    return profiles.Episodes(episodes=episodes, members=members, refused=refused), data


def test_the_profile_is_each_offsets_mean_median_and_quartiles_with_its_people():
    ep, data = _data([[1, 0], [2, 0], [4, NAN], [NAN, 0], [10, 0]],
                     roles=["start", "start", "start", "start", "pseudo"], people=["a", "a", "b", "c", "d"])
    got = profiles.profile_table(ep, data, offsets=(-1, 0))
    row = got.loc[(got["role"] == "start") & (got["scale"] == "z") & (got["offset_days"] == -1)].iloc[0]
    assert (row["n_episodes"], row["n_people"]) == (3, 2)                   # a's two episodes are one person
    assert row["mean"] == pytest.approx(7 / 3) and row["median"] == 2
    assert row["q25"] == pytest.approx(1.5) and row["q75"] == pytest.approx(3.0)
    zero = got.loc[(got["role"] == "start") & (got["scale"] == "z") & (got["offset_days"] == 0)].iloc[0]
    assert (zero["n_episodes"], zero["n_people"]) == (3, 2)
    assert len(got) == 2 * 3 * 2                                            # two roles, three scales, two offsets


def test_the_within_set_difference_is_the_case_less_its_controls_mean_with_a_set_resampling_interval():
    # Offsets -2..0, hit stretch -2..-1. Set 0: case a, controls b and c; set 1: case d, control e.
    values = [[1.0, 3.0, 1.0],     # a
              [0.0, 1.0, NAN],     # b
              [0.5, NAN, NAN],     # c
              [-1.0, NAN, 0.0],    # d
              [1.0, 2.0, NAN]]     # e
    members = [[0, 0, 0], [0, 1, 1], [0, 2, 2], [1, 0, 3], [1, 1, 4]]
    ep, data = _data(values, roles=["start", "pseudo", "pseudo", "start", "pseudo"],
                     people=["a", "b", "c", "d", "e"], members=members)
    got = profiles.set_differences(ep, data, offsets=(-2, 0), hit_stretch=(-2, -1), n_draws=200, seed=0, alpha=0.05)
    z = got.loc[got["scale"] == "z"].set_index("offset_days", drop=False)
    first = z.loc[z["offset_days"] == -2].iloc[0]
    # Set 0: 1 − (0 + 0.5)/2 = 0.75; set 1: −1 − 1 = −2; the mean −0.625.
    assert first["mean"] == pytest.approx(-0.625) and (first["n_sets"], first["n_people"]) == (2, 5)
    assert (first["n_case_people"], first["n_control_people"]) == (2, 3)
    assert -2.0 <= first["ci_low"] <= first["mean"] <= first["ci_high"] <= 0.75
    second = z.loc[z["offset_days"] == -1].iloc[0]
    assert second["mean"] == pytest.approx(3.0 - 1.0) and (second["n_sets"], second["n_people"]) == (1, 2)
    assert (second["n_case_people"], second["n_control_people"]) == (1, 1)
    assert (z["offset_days"] == 0).sum() == 0                              # no control has a value: no row
    hit = z.loc[z["offset_days"].isna()].iloc[0]
    # Hit-stretch means: a 2, b 0.5, c 0.5, d −1, e 1.5: set 0 2 − 0.5 = 1.5, set 1 −2.5; the mean −0.5.
    assert hit["mean"] == pytest.approx(-0.5) and hit["n_sets"] == 2
    again = profiles.set_differences(ep, data, offsets=(-2, 0), hit_stretch=(-2, -1), n_draws=200, seed=0,
                                     alpha=0.05)
    pd.testing.assert_frame_equal(got, again)                               # seeded


def test_the_hit_change_is_the_distribution_over_people_of_their_mean_change():
    # Offsets -2..-1, the hit stretch both; person a's two starts average 1 and 3 into 2.
    values = [[1, 1], [3, 3], [-1, NAN], [-0.6, -0.6], [0.2, NAN]]
    ep, data = _data(values, roles=["start", "start", "start", "start", "pseudo"], people=["a", "a", "b", "c", "d"])
    got = profiles.hit_change(ep, data, offsets=(-2, -1), hit_stretch=(-2, -1), deciles=(0.5,),
                              thresholds={"z": (0.5, 1.0), "relative": (0.1,)})
    z = got.loc[(got["scale"] == "z") & (got["role"] == "start")].set_index("statistic")
    assert z.loc["mean", "value"] == pytest.approx((2 - 1 - 0.6) / 3)
    assert z.loc["p50", "value"] == pytest.approx(-0.6)
    assert z.loc["share_below_-0.5", "value"] == pytest.approx(2 / 3)
    assert z.loc["share_below_-1", "value"] == 0.0                          # −1 is not below −1
    assert z.loc["share_above_1", "value"] == pytest.approx(1 / 3)
    assert set(z["n_people"]) == {3} and set(z["n_episodes"]) == {4}
    rel = got.loc[(got["scale"] == "relative") & (got["role"] == "start"), "statistic"].tolist()
    assert rel == ["mean", "p50", "share_below_-0.1", "share_above_0.1"]
    assert "raw" not in set(got["scale"])                                   # a level, not a change


def test_the_baseline_counts_and_the_summary_count_episodes_and_people():
    values = _values([1, 2, 3, NAN, 0, 0, 5, 0, 0], [1, NAN, NAN, 2, 0, 0, 5, 0, 0], [4, 4, 4, 4, 0, 0, 6, 0, 0])
    data = profiles.standardise(values, features=["steps_total"], offsets=(-6, 2), baseline=(-6, -3),
                                min_baseline_days=3, circular={})
    ep, _ = _data(values[:, :, 0], roles=["start", "start", "pseudo"], people=["a", "b", "b"])
    counts = profiles.baseline_counts(ep, data).set_index(["role", "scale", "status"])
    assert counts.loc[("start", "z", "too_few_baseline_days"), "n_episodes"] == 1
    assert counts.loc[("start", "z", "standardised"), ["n_episodes", "n_people"]].tolist() == [1, 1]
    assert counts.loc[("pseudo", "z", "no_spread"), "n_episodes"] == 1
    summary = _episodes()
    got = profiles.summary(summary).set_index("statistic")
    assert got.loc["starts"].tolist() == [4, 4]
    assert got.loc["starts_in_a_set"].tolist() == [2, 2]
    assert got.loc["sets"].tolist() == [2, 4]                               # p1, p9, p3, p4
    assert got.loc["pseudo_episodes"].tolist() == [2, 2]
    assert got.loc["refused_control_outside_selection"].tolist() == [1, 2]
