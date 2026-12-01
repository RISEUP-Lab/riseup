"""The participant split: disjoint, reproducible, and -- for ``hash`` -- stable under growth."""

from __future__ import annotations

import pytest

from riseup.preprocessing.outcomes import splits

PEOPLE = [f"sub-{i:04d}" for i in range(2000)]


@pytest.mark.parametrize("strategy", sorted(splits.STRATEGIES))
def test_the_splits_partition_participants_and_never_share_one(strategy):
    parts = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1, seed=3, strategy=strategy)

    assert sorted(parts["pretrain_fit"] + parts["pretrain_select"] + parts["pretrain_held_out"]) == sorted(PEOPLE)
    assert not set(parts["pretrain_fit"]) & set(parts["pretrain_select"])
    assert not set(parts["pretrain_fit"]) & set(parts["pretrain_held_out"])
    assert not set(parts["pretrain_select"]) & set(parts["pretrain_held_out"])


@pytest.mark.parametrize("strategy", sorted(splits.STRATEGIES))
def test_the_split_is_a_pure_function_of_the_seed_and_not_of_input_order(strategy):
    one = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.2, seed=11, strategy=strategy)
    two = splits.assign(
        list(reversed(PEOPLE)) + PEOPLE[:5], pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.2, seed=11,
        strategy=strategy,
    )
    assert one == two


@pytest.mark.parametrize("strategy", sorted(splits.STRATEGIES))
def test_a_different_seed_draws_a_different_split(strategy):
    one = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.2, seed=1, strategy=strategy)
    two = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.2, seed=2, strategy=strategy)
    assert one != two


def test_the_permutation_strategy_cuts_exact_fractions():
    parts = splits.assign(
        PEOPLE[:100], pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1, seed=3, strategy="permutation"
    )
    assert (len(parts["pretrain_select"]), len(parts["pretrain_held_out"])) == (20, 10)


def test_the_hash_strategy_lands_near_its_fractions():
    parts = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1, seed=3, strategy="hash")
    # Binomial: sd of a 0.2 fraction at n=2000 is ~0.9 %, so 4 % is > 4 sd.
    assert abs(len(parts["pretrain_select"]) / len(PEOPLE) - 0.2) < 0.04
    assert abs(len(parts["pretrain_held_out"]) / len(PEOPLE) - 0.1) < 0.04


def test_the_hash_strategy_moves_nobody_when_the_cohort_grows():
    """The property it was adopted for: a new data release leaves every old assignment alone."""
    before = splits.assign(PEOPLE[:1500], pretrain_select_fraction=0.15, pretrain_held_out_fraction=0.15, seed=9)
    after = splits.assign(PEOPLE, pretrain_select_fraction=0.15, pretrain_held_out_fraction=0.15, seed=9)
    for name in splits.PRETRAIN_SETS:
        assert set(before[name]) <= set(after[name])


def test_the_permutation_strategy_does_not_have_that_property():
    """Recorded so the difference between the two stays a tested fact, not a belief."""
    before = splits.assign(
        PEOPLE[:1500], pretrain_select_fraction=0.15, pretrain_held_out_fraction=0.15, seed=9, strategy="permutation"
    )
    after = splits.assign(PEOPLE, pretrain_select_fraction=0.15, pretrain_held_out_fraction=0.15, seed=9, strategy="permutation")
    assert not set(before["pretrain_select"]) <= set(after["pretrain_select"])


def test_the_default_strategy_is_hash():
    assert splits.DEFAULT_STRATEGY == "hash"
    assert splits.assign(PEOPLE, pretrain_select_fraction=0.1, pretrain_held_out_fraction=0.1, seed=1) == splits.assign(
        PEOPLE, pretrain_select_fraction=0.1, pretrain_held_out_fraction=0.1, seed=1, strategy="hash"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pretrain_select_fraction": 0.6, "pretrain_held_out_fraction": 0.5},
        {"pretrain_select_fraction": -0.1, "pretrain_held_out_fraction": 0.1},
        {"pretrain_select_fraction": 1.0, "pretrain_held_out_fraction": 0.0},
        {"pretrain_select_fraction": 0.1, "pretrain_held_out_fraction": 0.1, "strategy": "nonsense"},
    ],
)
def test_an_incoherent_split_is_refused(kwargs):
    with pytest.raises(ValueError):
        splits.assign(PEOPLE, seed=1, **kwargs)


def test_the_description_carries_counts_and_a_hash_and_never_an_id():
    parts = splits.assign(PEOPLE, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1, seed=3)
    described = splits.describe(parts, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1, seed=3, strategy="hash")

    assert described["n"] == {name: len(parts[name]) for name in splits.PRETRAIN_SETS}
    assert described["assignment_hash"] == splits.assignment_hash(parts)
    # The rule's id is the run spec's, not the description's: the description
    # is what the normalisation record compares, and a new key there would
    # refuse every record fitted before it existed.
    assert "split_id" not in described
    assert "sub-" not in repr(described)

    moved = {**parts, "pretrain_fit": parts["pretrain_fit"][1:], "pretrain_select": parts["pretrain_select"] + parts["pretrain_fit"][:1]}
    assert splits.assignment_hash(moved) != described["assignment_hash"]


def test_the_split_id_hashes_the_rule_so_a_grown_cohort_keeps_it():
    """The rule decides every participant's split for all time under
    ``hash``, so the id a run spec carries must survive a new data release; the
    membership hash, which does not, goes in the manifest."""
    rule = dict(strategy="hash", seed=3, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1)
    assert splits.split_id(**rule) == splits.split_id(**rule)
    assert len(splits.split_id(**rule)) == 16
    before = splits.assignment_hash(splits.assign(PEOPLE[:1500], **rule))
    after = splits.assignment_hash(splits.assign(PEOPLE, **rule))
    assert before != after  # the membership moved; the rule, and so the id, did not


@pytest.mark.parametrize(
    "change", [{"strategy": "permutation"}, {"seed": 4}, {"pretrain_select_fraction": 0.25}, {"pretrain_held_out_fraction": 0.15}]
)
def test_anything_in_the_rule_changes_the_split_id(change):
    rule = dict(strategy="hash", seed=3, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.1)
    assert splits.split_id(**rule) != splits.split_id(**{**rule, **change})


def test_an_unknown_strategy_has_no_split_id():
    with pytest.raises(ValueError, match="unknown split strategy"):
        splits.split_id(strategy="nonsense", seed=1, pretrain_select_fraction=0.1, pretrain_held_out_fraction=0.1)


# --- drawing a split to freeze ------------------------------------------------------------------------------

import pandas as pd  # noqa: E402


def test_unstratified_folds_are_each_persons_own_hash():
    ids = [f"x{i:03d}" for i in range(60)]
    folds = splits.outer_folds(ids, n_folds=4, seed=3, rule="hash")
    assert str(folds.dtype) == "Int64" and folds.index.name == "participant_id"
    for pid, fold in folds.items():
        assert fold == min(int(4 * splits.hash_unit_interval(pid, seed=3)), 3)
    grown = splits.outer_folds(ids + ["y999"], n_folds=4, seed=3, rule="hash")
    assert grown.drop("y999").equals(folds)  # stable when the cohort grows


def test_stratified_folds_deal_each_stratum_across_the_folds():
    ids = [f"x{i:03d}" for i in range(23)]
    strata = {pid: ("case" if i < 7 else "control") for i, pid in enumerate(ids)}
    folds = splits.outer_folds(ids, n_folds=3, seed=5, rule="dealt", strata=strata)
    sizes = folds.value_counts()
    assert sizes.max() - sizes.min() <= 1
    per = pd.crosstab(folds, pd.Series(strata).reindex(folds.index.astype(str)).to_numpy())
    assert (per.max() - per.min() <= 1).all()
    # The case stratum (sorted first) is dealt in hash order from fold 0.
    cases = sorted((pid for pid in ids if strata[pid] == "case"), key=lambda p: splits.hash_unit_interval(p, seed=5))
    assert [int(folds[p]) for p in cases] == [i % 3 for i in range(7)]
    with pytest.raises(ValueError, match="no stratum"):
        splits.outer_folds(ids, n_folds=3, seed=5, rule="dealt", strata={ids[0]: "case"})


def test_draw_folds_is_the_hash_rule_then_folds_with_the_next_seed():
    ids = [f"x{i:03d}" for i in range(80)]
    frame = splits.draw_folds(ids, pretrain_held_out_fraction=0.4, pretrain_select_fraction=0.2, n_folds=3, seed=9, fold_rule="hash")
    assert list(frame.columns) == ["participant_id", "pretrain_set", "task_fold"]
    assert [str(frame[c].dtype) for c in frame.columns] == ["string", "string", "Int64"]
    assert splits.parts_from_frame(frame) == splits.assign(ids, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.4, seed=9)
    held_out = frame.loc[(frame["pretrain_set"] == "pretrain_held_out").to_numpy(dtype=bool)]
    expected = splits.outer_folds(held_out["participant_id"], n_folds=3, seed=10, rule="hash")
    assert held_out.set_index("participant_id")["task_fold"].rename(splits.TASK_FOLD_COLUMN).equals(expected)
    assert frame.loc[(frame["pretrain_set"] != "pretrain_held_out").to_numpy(dtype=bool), "task_fold"].isna().all()


def test_everyone_may_be_in_test():
    frame = splits.draw_folds([f"x{i:03d}" for i in range(12)], pretrain_held_out_fraction=1, pretrain_select_fraction=0, n_folds=2, seed=1,
                             fold_rule="hash")
    assert set(frame["pretrain_set"]) == {"pretrain_held_out"} and frame["task_fold"].notna().all()


@pytest.mark.parametrize("kwargs, match", [
    ({"pretrain_held_out_fraction": 0}, r"pretrain_held_out_fraction must be in \(0, 1\]"),
    ({"pretrain_held_out_fraction": 1.2}, r"pretrain_held_out_fraction must be in \(0, 1\]"),
    ({"pretrain_select_fraction": 1}, r"pretrain_select_fraction must be in \[0, 1\)"),
    ({"pretrain_held_out_fraction": 0.7, "pretrain_select_fraction": 0.4}, "at most 1"),
    ({"n_folds": 1}, "at least 2"),
])
def test_draw_folds_refuses_settings_out_of_range(kwargs, match):
    settings = {"pretrain_held_out_fraction": 0.5, "pretrain_select_fraction": 0.1, "n_folds": 3, "seed": 1, "fold_rule": "hash", **kwargs}
    with pytest.raises(ValueError, match=match):
        splits.draw_folds([f"x{i:03d}" for i in range(30)], **settings)


def test_an_empty_fold_is_refused_suggesting_stratification_or_fewer_folds():
    ids = ["a", "b", "c", "d", "e", "f"]  # at seed 3, the hash rule leaves a fold of three empty
    with pytest.raises(ValueError, match="empty.*Deal the folds.*fewer folds"):
        splits.draw_folds(ids, pretrain_held_out_fraction=1, pretrain_select_fraction=0, n_folds=3, seed=3, fold_rule="hash")
    strata = dict.fromkeys(ids, "one stratum")
    frame = splits.draw_folds(ids, pretrain_held_out_fraction=1, pretrain_select_fraction=0, n_folds=3, seed=3, fold_rule="dealt",
                              strata=strata)
    assert sorted(frame["task_fold"].tolist()) == [0, 0, 1, 1, 2, 2]


# --- task sets from folds -------------------------------------------------------------------------------


def test_the_default_mapping_evaluates_fold_0_selects_fold_1_and_fits_the_rest():
    assert splits.default_subset_mapping(5) == {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}
    assert splits.default_subset_mapping(3) == {"task_fit": [2], "task_select": [1], "task_evaluate": [0]}
    with pytest.raises(ValueError, match="at least 3 outer folds"):
        splits.default_subset_mapping(2)


@pytest.mark.parametrize("text, n_folds, expected", [
    ("fit=2-4,select=1,evaluate=0", 5, {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}),
    ("evaluate=0, task_select=1, fit=2+3-4", 5, {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}),
    ("fit=0+3-4,select=1,evaluate=2", 5, {"task_fit": [0, 3, 4], "task_select": [1], "task_evaluate": [2]}),
])
def test_a_written_mapping_reads_back_and_round_trips(text, n_folds, expected):
    mapping = splits.parse_subset_mapping(text, n_folds)
    assert mapping == expected
    assert splits.parse_subset_mapping(splits.format_subset_mapping(mapping), n_folds) == mapping


@pytest.mark.parametrize("text, match", [
    ("fit=2-4,select=1", r"gives \['task_evaluate'\] no fold"),
    ("fit=1-4,select=1,evaluate=0", "more than once"),
    ("fit=2-3,select=1,evaluate=0", r"leaves fold\(s\) \[4\] out"),
    ("fit=2-5,select=1,evaluate=0", "folds are 0..4"),
    ("fit=4-2,select=1,evaluate=0", "runs backwards"),
    ("fit=a,select=1,evaluate=0", "not a fold"),
    ("fit=2-4,fit=1,evaluate=0", "twice"),
    ("tune=2-4,select=1,evaluate=0", "cannot read"),
])
def test_a_mapping_that_does_not_name_every_fold_once_is_refused(text, match):
    with pytest.raises(ValueError, match=match):
        splits.parse_subset_mapping(text, 5)


def test_subsets_come_from_whole_folds():
    import pandas as pd

    folds = pd.Series([0, 1, 2, 3, 4, 2], index=pd.Index(list("abcdef"), dtype="string"), dtype="Int64")
    subsets = splits.subsets_from_folds(folds, splits.default_subset_mapping(5))
    assert subsets.to_dict() == {"a": "task_evaluate", "b": "task_select", "c": "task_fit", "d": "task_fit",
                                 "e": "task_fit", "f": "task_fit"}
    assert str(subsets.dtype) == "string" and subsets.name == splits.TASK_SET_COLUMN


# --- the fold rules and the column strata ----------------------------------------------------------


def test_dealt_folds_unbalanced_are_within_one_person_and_hash_folds_balance_nothing():
    ids = [f"x{i:03d}" for i in range(17)]
    folds = splits.outer_folds(ids, n_folds=5, seed=2, rule="dealt")
    sizes = folds.value_counts()
    assert sizes.max() - sizes.min() <= 1 and set(sizes.index) == set(range(5))
    ordered = sorted(ids, key=lambda p: (splits.hash_unit_interval(p, seed=2), p))
    assert [int(folds[p]) for p in ordered] == [i % 5 for i in range(17)]
    with pytest.raises(ValueError, match="balances nothing"):
        splits.outer_folds(ids, n_folds=5, seed=2, rule="hash", strata=dict.fromkeys(ids, "a"))
    with pytest.raises(ValueError, match="unknown fold rule"):
        splits.outer_folds(ids, n_folds=5, seed=2, rule="random")


def test_an_excluded_person_is_in_no_set():
    ids = [f"x{i:03d}" for i in range(10)]
    frame = splits.draw_folds(ids, pretrain_held_out_fraction=1, pretrain_select_fraction=0, n_folds=2, seed=0, fold_rule="dealt",
                              excluded=["x003"])
    row = frame.set_index("participant_id").loc["x003"]
    assert row["pretrain_set"] is pd.NA and row["task_fold"] is pd.NA and len(frame) == 10


def test_column_strata_by_kind_bins_and_missing_policy():
    values = pd.Series([1950.0, 1980.0, None, 1995.0], index=["a", "b", "c", "d"])
    strata, record = splits.column_strata(values, column="yob", kind="numeric", bins="1960,1990", missing="stratum")
    assert strata.tolist() == ["<1960", "1960 to <1990", "missing", ">=1990"]
    assert record["bins"] == {"rule": "edges", "edges": [1960.0, 1990.0]} and record["n_missing"] == 1
    strata, record = splits.column_strata(values, column="yob", kind="numeric", bins="q2", missing="exclude")
    assert strata.isna().tolist() == [False, False, True, False] and record["n_excluded"] == 1
    assert record["bins"]["rule"] == "q2" and len(record["bins"]["edges"]) == 1
    with pytest.raises(ValueError, match="give it bins"):
        splits.column_strata(values, column="yob", kind="numeric", bins=None, missing="stratum")
    with pytest.raises(ValueError, match="bins are for a numeric column"):
        splits.column_strata(values.astype("string"), column="yob", kind="text", bins="q2", missing="stratum")
    with pytest.raises(ValueError, match=r"no value for 1 participant\(s\)"):
        splits.column_strata(values, column="yob", kind="numeric", bins="q2", missing="refuse")
    with pytest.raises(ValueError, match="increasing"):
        splits.column_strata(values, column="yob", kind="numeric", bins="1990,1960", missing="stratum")
    a = splits.column_strata(values, column="yob", kind="numeric", bins="q2", missing="stratum")[1]
    b = splits.column_strata(values.iloc[::-1], column="yob", kind="numeric", bins="q2", missing="stratum")[1]
    assert a["fingerprint"] == b["fingerprint"]


def test_combined_strata_join_the_sources_and_an_exclusion_wins():
    one = pd.Series(["x", "y", "z"], index=["a", "b", "c"], dtype="string")
    two = pd.Series(["m", None, "f"], index=["a", "b", "c"], dtype="string")
    assert splits.combine_strata([one, two]).tolist() == ["x | m", pd.NA, "z | f"]
    assert splits.parse_balance_column("year_of_birth:q3") == ("year_of_birth", "q3")
    assert splits.parse_balance_column("sex") == ("sex", None)


# --- parts with no default K, and task sets drawn from fractions -------------------------------------------


def test_a_stratum_smaller_than_k_is_dealt_and_one_of_k_reaches_every_part():
    """A stratum is a balancing device: one of two people reaches two parts; refusing a class is draw_split's."""
    ids = [f"x{i:03d}" for i in range(12)]
    strata = {pid: ("rare" if i < 2 else "common") for i, pid in enumerate(ids)}
    folds = splits.outer_folds(ids, n_folds=3, seed=1, rule="dealt", strata=strata)
    assert len({int(folds[p]) for p in ids[:2]}) == 2
    strata = {pid: ("rare" if i < 3 else "common") for i, pid in enumerate(ids)}
    folds = splits.outer_folds(ids, n_folds=3, seed=1, rule="dealt", strata=strata)
    assert sorted(int(folds[p]) for p in ids[:3]) == [0, 1, 2]
    with pytest.raises(ValueError, match="need at least 13 people held out from pre-training"):
        splits.outer_folds(ids, n_folds=13, seed=1, rule="dealt")


def test_a_class_with_enough_holders_that_misses_a_place_is_refused_and_a_rarer_one_reported():
    """After the deal, a state with at least K holders (three, for subsets) missing a place is refused;
    one with fewer is only reported by missed_classes, for the runner to warn about."""
    ids = [f"x{i:03d}" for i in range(12)]
    sets = [["alpha"]] * 4 + [["alpha", "zeta"]] * 2 + [["beta"]] * 3 + [[]] + [["zeta"]] * 2
    states = {pid: held for pid, held in zip(ids, sets) if held}
    strata = {pid: " + ".join(held) if held else "unlabelled" for pid, held in zip(ids, sets)}
    common = {"pretrain_held_out_fraction": 1, "pretrain_select_fraction": 0, "seed": 0, "strata": strata, "excluded": ()}
    with pytest.raises(ValueError, match=r"'zeta' \(held by 4 held-out participant\(s\)\) misses part"):
        splits.draw_split(ids, n_folds=3, fold_rule="dealt", fractions=None, subset_mapping=None, classes=states,
                          **common)
    frame = splits.draw_split(ids, n_folds=5, fold_rule="dealt", fractions=None, subset_mapping=None,
                              classes=states, **common)  # every state has fewer than 5 holders: reported only
    missed = splits.missed_classes(frame, states, n_folds=5, with_subsets=False)
    assert missed and not any(m["refused"] for m in missed)
    assert {m["state"] for m in missed} <= {"alpha", "beta", "zeta"}
    rare = {"pretrain_held_out_fraction": 1, "pretrain_select_fraction": 0, "seed": 0, "strata": None, "excluded": ()}
    tiny = {"fit": 0.9, "select": 0.05, "evaluate": 0.05}
    many = [f"y{i:03d}" for i in range(40)]
    with pytest.raises(ValueError, match=r"'rare' .* misses task_evaluate\. For the task sets, give the smallest task set a larger fraction"):
        splits.draw_split(many, n_folds=None, fold_rule=None, fractions=tiny, subset_mapping=None,
                          classes={pid: ["rare"] for pid in many[:3]},
                          **{**rare, "strata": {p: "rare" if p in many[:3] else "common" for p in many}})
    frame = splits.draw_split(many, n_folds=None, fold_rule=None, fractions=tiny, subset_mapping=None,
                              classes={pid: ["rare"] for pid in many[:2]},
                              **{**rare, "strata": {p: "rare" if p in many[:2] else "common" for p in many}})
    (miss,) = splits.missed_classes(frame, {pid: ["rare"] for pid in many[:2]}, n_folds=None, with_subsets=True)
    assert miss["holders"] == 2 and miss["missed"] == ["task_evaluate"] and not miss["refused"]


def test_classes_unreached_counts_holders_and_lists_the_places_missed():
    placed = pd.Series([0, 1, 2, 0], index=["a", "b", "c", "d"])
    classes = {"a": ["x"], "b": ["x", "y"], "d": ["y"]}  # c holds no state
    assert splits.classes_unreached(placed, classes, range(3)) == {"x": (2, [2]), "y": (2, [2])}
    assert splits.classes_unreached(placed, {"a": ["x"], "b": ["x"], "c": ["x"]}, range(3)) == {}


@pytest.mark.parametrize("text, expected", [
    ("fit=0.6,select=0.2,evaluate=0.2", {"task_fit": "3/5", "task_select": "1/5", "task_evaluate": "1/5"}),
    ("evaluate=0.1, task_select=0.2, fit=0.7", {"task_fit": "7/10", "task_select": "1/5", "task_evaluate": "1/10"}),
    ("fit=1/3,select=1/3,evaluate=1/3", {"task_fit": "1/3", "task_select": "1/3", "task_evaluate": "1/3"}),
])
def test_fractions_read_exactly_and_round_trip(text, expected):
    from fractions import Fraction

    fractions = splits.parse_fractions(text)
    assert list(fractions) == list(splits.TASK_SETS)
    assert fractions == {name: Fraction(value) for name, value in expected.items()}
    assert splits.parse_fractions(splits.format_fractions(fractions)) == fractions
    assert splits.check_fractions({"fit": 0.7, "select": 0.2, "evaluate": 0.1})["task_fit"] == Fraction(7, 10)


@pytest.mark.parametrize("text, match", [
    ("fit=0.5,select=0.2,evaluate=0.2", "sum to 0.9"),
    ("fit=0.6,select=0.2", r"\['task_evaluate'\] no fraction"),
    ("fit=0.6,select=0.2,evaluate=0.1,fit=0.1", "twice"),
    ("tune=0.6,select=0.2,evaluate=0.2", "the task sets are"),
    ("fit=1,select=0,evaluate=0", "not above 0"),
    ("fit=0.6,select=x,evaluate=0.2", "not a number"),
    ("fit0.6,select=0.2,evaluate=0.2", "cannot read"),
])
def test_fractions_that_do_not_cut_test_into_three_subsets_are_refused(text, match):
    with pytest.raises(ValueError, match=match):
        splits.parse_fractions(text)


def test_subsets_from_fractions_take_each_stratums_share_rounded_and_balance_test():
    """23 and 17 people at 0.6/0.2/0.2: within rounding in each stratum, and 24/8/8 over the 40."""
    ids = [f"x{i:03d}" for i in range(40)]
    strata = {pid: ("a" if i < 23 else "b") for i, pid in enumerate(ids)}
    fractions = {"fit": 0.6, "select": 0.2, "evaluate": 0.2}
    subsets = splits.draw_subsets(ids, fractions=fractions, seed=4, strata=strata)
    assert str(subsets.dtype) == "string" and subsets.name == splits.TASK_SET_COLUMN
    held = pd.crosstab(subsets.index.astype(str).map(strata), subsets.to_numpy())
    assert held.loc["a"].to_dict() == {"task_evaluate": 4, "task_fit": 14, "task_select": 5}
    assert held.loc["b"].to_dict() == {"task_evaluate": 4, "task_fit": 10, "task_select": 3}
    assert subsets.value_counts().to_dict() == {"task_fit": 24, "task_select": 8, "task_evaluate": 8}
    # Seeded: within a stratum, people in hash order fill fit, select, evaluate in turn.
    order = sorted((p for p in ids if strata[p] == "b"), key=lambda p: (splits.hash_unit_interval(p, seed=4), p))
    assert subsets[order].tolist() == ["task_fit"] * 10 + ["task_select"] * 3 + ["task_evaluate"] * 4
    assert not splits.draw_subsets(ids, fractions=fractions, seed=5, strata=strata).equals(subsets)


def test_a_small_stratum_reaches_every_subset_when_rounding_allows():
    ids = [f"x{i:03d}" for i in range(23)]
    fractions = {"fit": 0.6, "select": 0.2, "evaluate": 0.2}
    three = {pid: ("rare" if i < 3 else "common") for i, pid in enumerate(ids)}
    subsets = splits.draw_subsets(ids, fractions=fractions, seed=0, strata=three)
    assert sorted(subsets[ids[:3]].tolist()) == sorted(splits.TASK_SETS)  # 1/1/1: 1.8, 0.6, 0.6 rounded
    two = {pid: ("rare" if i < 2 else "common") for i, pid in enumerate(ids)}
    subsets = splits.draw_subsets(ids, fractions=fractions, seed=0, strata=two)  # a stratum: not refused
    assert sorted(subsets[ids[:2]].tolist()) == ["task_fit", "task_select"]  # 1.2, 0.4, 0.4: the first empty
    with pytest.raises(ValueError, match=r"2 participant\(s\) are held out from pre-training.* leave task_evaluate with nobody"):
        splits.draw_subsets(ids[:2], fractions=fractions, seed=0)


def test_draw_split_is_the_one_interface_parts_fractions_or_both():
    ids = [f"x{i:03d}" for i in range(30)]
    common = {"pretrain_held_out_fraction": 1, "pretrain_select_fraction": 0, "seed": 2, "strata": None, "excluded": ()}
    with pytest.raises(ValueError, match="--n-folds.*--fractions"):
        splits.draw_split(ids, n_folds=None, fold_rule=None, fractions=None, subset_mapping=None, **common)
    with pytest.raises(ValueError, match="fold rule"):
        splits.draw_split(ids, n_folds=None, fold_rule="dealt", fractions={"fit": 0.6, "select": 0.2,
                                                                            "evaluate": 0.2},
                          subset_mapping=None, **common)
    parts = splits.draw_split(ids, n_folds=3, fold_rule="dealt", fractions=None,
                              subset_mapping=splits.default_subset_mapping(3), **common)
    folds_only = splits.draw_folds(ids, pretrain_held_out_fraction=1, pretrain_select_fraction=0, n_folds=3, seed=2, fold_rule="dealt")
    pd.testing.assert_frame_equal(parts.drop(columns=splits.TASK_SET_COLUMN), folds_only)
    assert (parts[splits.TASK_SET_COLUMN] == parts[splits.TASK_FOLD_COLUMN].map(
        {0: "task_evaluate", 1: "task_select", 2: "task_fit"})).all()
    alone = splits.draw_split(ids, n_folds=None, fold_rule=None, fractions={"fit": 0.5, "select": 0.25,
                                                                             "evaluate": 0.25},
                              subset_mapping=None, **common)
    assert list(alone.columns) == ["participant_id", "pretrain_set", splits.TASK_SET_COLUMN]
    both = splits.draw_split(ids, n_folds=3, fold_rule="dealt", fractions={"fit": 0.5, "select": 0.25,
                                                                           "evaluate": 0.25},
                             subset_mapping=None, **common)
    pd.testing.assert_series_equal(both[splits.TASK_SET_COLUMN], alone[splits.TASK_SET_COLUMN])  # seed + 2 either way
    pd.testing.assert_series_equal(both[splits.TASK_FOLD_COLUMN], folds_only[splits.TASK_FOLD_COLUMN])


def test_missed_strata_reads_strata_as_one_state_classes_and_never_refuses():
    ids = [f"x{i:03d}" for i in range(12)]
    strata = {pid: ("rare" if i < 2 else "common") for i, pid in enumerate(ids)}
    frame = splits.draw_split(ids, pretrain_held_out_fraction=1, pretrain_select_fraction=0, seed=0, n_folds=3, fold_rule="dealt",
                              fractions=None, subset_mapping=None, strata=strata)
    (miss,) = splits.missed_strata(frame, strata, n_folds=3, with_subsets=False)
    assert miss["stratum"] == "rare" and miss["size"] == 2 and miss["places"] == "parts" and len(miss["missed"]) == 1


def test_a_text_column_is_refused_as_a_balancing_column_asking_for_its_levels():
    """A column with no Levels and no Units would give one stratum per distinct text, printed verbatim."""
    values = pd.Series(["lives alone", "with family", None, "with family"], index=["a", "b", "c", "d"],
                       dtype="string")
    with pytest.raises(ValueError, match="Levels") as refused:
        splits.column_strata(values, column="notes", kind="text", bins=None, missing="stratum")
    assert "with family" not in str(refused.value) and "participants.json" in str(refused.value)
    # a categorical one is a stratum per value, as before
    strata, _ = splits.column_strata(values, column="notes", kind="categorical", bins=None, missing="stratum")
    assert strata.tolist() == ["lives alone", "with family", "missing", "with family"]


# --- what the record says about a balancing column ---------------------------------------------------------


def test_the_column_fingerprint_follows_the_values():
    values = pd.Series(["f", "m", "f", "m"], index=["a", "b", "c", "d"], dtype="string")
    one = splits.column_strata(values, column="sex", kind="categorical", bins=None, missing="refuse")[1]
    swapped = values.copy()
    swapped["a"], swapped["b"] = "m", "f"
    two = splits.column_strata(swapped, column="sex", kind="categorical", bins=None, missing="refuse")[1]
    assert one["fingerprint"] != two["fingerprint"]  # who holds which value, not only which values occur


def test_quantile_edges_that_coincide_are_one_edge():
    values = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 2.0], index=list("abcdef"))
    strata, record = splits.column_strata(values, column="x", kind="numeric", bins="q3", missing="refuse")
    assert record["bins"]["edges"] == [1.0] and set(strata) == {">=1"}


def test_the_missing_policy_is_recorded_as_given():
    values = pd.Series(["f", None, "m"], index=["a", "b", "c"], dtype="string")
    for policy in ("stratum", "exclude"):
        record = splits.column_strata(values, column="sex", kind="categorical", bins=None, missing=policy)[1]
        assert record["missing"] == policy and record["n_missing"] == 1


def test_close_cut_points_keep_their_bins_apart():
    """``:g`` wrote 1234501 and 1234502 both as 1.2345e+06, merging two bins into one stratum."""
    values = pd.Series([1234500.0, 1234501.5, 1234502.5, 1234503.5], index=list("abcd"))
    strata, _ = splits.column_strata(values, column="x", kind="numeric", bins="1234501,1234502,1234503",
                                     missing="refuse")
    assert strata.nunique() == 4
    assert strata.tolist() == ["<1234501", "1234501 to <1234502", "1234502 to <1234503", ">=1234503"]
    assert splits.format_edges([1960.0, 1975.5]) == ["1960", "1975.5"]  # as :g writes them, where :g suffices
