"""``python -m riseup.run.split``: parts with no default *K*, and task sets drawn from fractions.

What it pins:

- a draw takes ``--n-folds K`` or ``--fractions``, at least one, both allowed; *K* has
  **no default**, is at least 2, any value the
  cohort supports, its parts dealt equal to within one person, and a class that could
  reach every part and does not is **refused**: a candidate class is a state of the
  ``--stratify-labelling`` labelling, refused when it has at
  least *K* holders and misses a part after the deal, and warned when it has fewer, since
  the split cannot know whether a task takes it as a class; a stratum (a column's
  value, a combination of sources) smaller than *K* stays a printed warning;
- ``--fractions fit=a,select=b,evaluate=c`` (summing to 1) draws ``task_set`` at
  the person level, stratified as the parts are, seeded, its sizes the fractions to
  within rounding in every stratum, and recorded in the freeze record's provenance;
  a split drawn from fractions alone has **no parts** (no ``task_fold``); a state of
  the balancing labelling with at least three holders absent from a subset is refused,
  one with fewer, and a stratum, only warned;
- without ``--fractions`` the subsets come from whole parts, by the default mapping, and
  ``--from-file`` and ``--add-subsets`` take neither flag and need neither;
- every split is frozen by ``split_files.freeze_split``, and ``--dry-run`` writes nothing.

The refusal of a parts-less split by ``nested_cv`` is the experiment loader's,
not tested here. A refusal is asserted by its substance (a non-zero exit, nothing
written, the reason naming the flag or the class), never by its wording.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from riseup.models.data import labels  # the old path stays a re-export
from riseup.preprocessing.outcomes import split_files, splits
from riseup.run import split as runner
from tests.models.data.test_reader import _store

SMALL = [f"sub-{i:03d}" for i in range(1, 13)]
LARGE = [f"sub-{i:03d}" for i in range(1, 41)]

#: Fractions with whole sizes on 40 people (24, 8, 8), and without ties in either stratum of 23 and 17.
FRACTIONS = {"fit": 0.6, "select": 0.2, "evaluate": 0.2}
FRACTIONS_ARG = "fit=0.6,select=0.2,evaluate=0.2"


@pytest.fixture
def small(tmp_path):
    (tmp_path / "small").mkdir()
    return _store(tmp_path / "small", n_participants=12, persons_per_shard=4, n_days=2)


@pytest.fixture
def large(tmp_path):
    (tmp_path / "large").mkdir()
    return _store(tmp_path / "large", n_participants=40, persons_per_shard=10, n_days=2)


def _main(argv):
    """The runner's exit code, whether it returns one or argparse exits."""
    try:
        return runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def _refused(argv, capsys) -> str:
    """Assert the run is refused (a non-zero exit); return what it printed to stderr."""
    capsys.readouterr()
    code = _main(argv)
    captured = capsys.readouterr()
    assert code not in (0, None), captured.out
    return captured.err


def _nothing_written(root) -> bool:
    return not (root / "splits").exists() or not any((root / "splits").iterdir())


def _people(root, ids, **columns):
    """A participants file, one row per person, with ``columns``, and a dictionary listing each text column's
    values under ``Levels``, which makes it a category a split may balance on."""
    from tests.run.test_split_runner import _levels

    frame = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"), **columns})
    frame.to_parquet(root / "participants.parquet", index=False)
    _levels(root, frame)


def _labelling(root, states: dict[str, str | list[str]], name: str = "mood") -> None:
    """A session-mode label file giving each person their state, or one session per state of a list."""
    held = [(pid, state) for pid in sorted(states)
            for state in (states[pid] if isinstance(states[pid], list) else [states[pid]])]
    rows = pd.DataFrame({"participant_id": pd.array([pid for pid, _ in held], dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(len(held))], dtype="string"),
                         "label_state": pd.array([state for _, state in held], dtype="string")})
    labels.write_label_file(root, name, rows, mode="session")


def _two_groups(ids, n_first: int, first: str, second: str) -> dict[str, str]:
    return {pid: (first if k < n_first else second) for k, pid in enumerate(ids)}


def _fractions_recorded(obj, expected: dict[str, float]) -> bool:
    """Whether some mapping inside ``obj`` gives each subset (short or ``test_`` name) its fraction."""
    if isinstance(obj, dict):
        named = {str(k).removeprefix("task_"): v for k, v in obj.items()}
        if (set(named) == set(expected)
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in named.values())
                and all(abs(float(named[k]) - f) < 1e-9 for k, f in expected.items())):
            return True
        return any(_fractions_recorded(v, expected) for v in obj.values())
    if isinstance(obj, list):
        return any(_fractions_recorded(v, expected) for v in obj)
    return False


def _assert_within_rounding(subsets: pd.Series, strata: dict[str, str], fractions: dict[str, float]) -> None:
    """In every stratum of ``n`` held-out people, each task set holds ``floor(n f)`` or ``ceil(n f)`` of them."""
    held = pd.crosstab(subsets.index.astype(str).map(strata), subsets.astype(str).to_numpy())
    for stratum, row in held.iterrows():
        n = int(row.sum())
        for short, fraction in fractions.items():
            got = int(row.get(f"task_{short}", 0))
            assert math.floor(n * fraction) <= got <= math.ceil(n * fraction), (
                f"stratum {stratum!r} of {n}: task_{short} holds {got}, the fraction {fraction} gives {n * fraction}")


def _assert_parts_dealt(folds: pd.Series, k: int) -> None:
    sizes = folds.astype(int).value_counts().reindex(range(k), fill_value=0)
    assert sorted(set(folds.astype(int))) == list(range(k))
    assert sizes.max() - sizes.min() <= 1, sizes.to_dict()


# --- K: required whenever parts are drawn, no default, any value the cohort supports ----------------


@pytest.mark.parametrize("extra", [[], ["--dry-run"], ["--seed", "3", "--pretrain-held-out-fraction", "1", "--pretrain-select-fraction", "0"]])
def test_a_draw_without_n_folds_or_fractions_is_refused_naming_both(small, capsys, extra):
    """*K* has no default; a draw names its parts, its fractions, or both."""
    err = _refused(["--data-root", small, "--name", "nok", *extra], capsys)
    assert "--n-folds" in err and "--fractions" in err
    assert _nothing_written(small)


def test_a_stratified_draw_without_n_folds_is_refused_too(small, capsys):
    _people(small, SMALL, sex=pd.array(["f", "m"] * 6, dtype="string"))
    err = _refused(["--data-root", small, "--name", "nok", "--stratify-column", "sex"], capsys)
    assert "--n-folds" in err
    assert _nothing_written(small)


def test_n_folds_given_is_recorded_as_given_never_as_a_default(small, capsys):
    """The freeze record never says "(default)" for a *K* given; the other defaults stay recorded as defaults."""
    assert _main(["--data-root", small, "--name", "five", "--n-folds", "5"]) == 0
    out = capsys.readouterr().out
    assert "5 (default)" not in out
    frozen = split_files.read_frozen_split(small, "five")
    provenance = frozen.record["provenance"]
    assert provenance["n_folds"] == 5
    assert provenance["defaults"] == ["fold_rule", "pretrain_held_out_fraction", "pretrain_select_fraction", "seed", "subsets"]
    # Without --fractions the subsets come from whole parts, by the default mapping.
    assert provenance["subsets"] == {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["from"] == split_files.SUBSETS_FROM_FOLDS
    _assert_parts_dealt(frozen.task_folds, 5)


@pytest.mark.parametrize("k", [2, 3, 7, 12])
def test_any_k_the_cohort_supports_deals_parts_equal_to_within_one_person(small, k):
    assert _main(["--data-root", small, "--name", f"k{k}", "--n-folds", k]) == 0
    frozen = split_files.read_frozen_split(small, f"k{k}")
    assert frozen.folds_frozen
    _assert_parts_dealt(frozen.task_folds, k)
    provenance = frozen.record["provenance"]
    assert provenance["n_folds"] == k and "n_folds" not in provenance["defaults"]
    if k >= 3:  # subsets from whole parts, the default mapping, from three parts up
        assert provenance["subsets"] == splits.default_subset_mapping(k)
        part_of = {f: name for name, folds in splits.default_subset_mapping(k).items() for f in folds}
        assert (frozen.task_sets.astype(str) == frozen.task_folds.astype(int).map(part_of)).all()
    else:
        assert splits.TASK_SET_COLUMN not in frozen.frame.columns or frozen.frame[splits.TASK_SET_COLUMN].isna().all()


@pytest.mark.parametrize("k", [1, 0, -2])
def test_k_below_two_is_refused(small, capsys, k):
    err = _refused(["--data-root", small, "--name", "bad", "--n-folds", k], capsys)
    assert err
    assert _nothing_written(small)


def test_more_parts_than_test_people_is_refused(small, capsys):
    _refused(["--data-root", small, "--name", "bad", "--n-folds", 13], capsys)
    assert _nothing_written(small)


@pytest.mark.parametrize("k", [3, 4])
def test_stratified_parts_hold_each_stratum_within_one_person(small, k):
    groups = _two_groups(SMALL, 6, "alpha", "omega")
    _people(small, SMALL, group=pd.array([groups[i] for i in SMALL], dtype="string"))
    assert _main(["--data-root", small, "--name", "strat", "--n-folds", k, "--stratify-column", "group"]) == 0
    folds = split_files.read_frozen_split(small, "strat").task_folds
    _assert_parts_dealt(folds, k)
    per_part = pd.crosstab(folds.astype(int).to_numpy(), folds.index.astype(str).map(groups))
    assert (per_part.max() - per_part.min() <= 1).all()


# --- a class that could reach every part and does not: refused; the rest warned ---------------------


def _small_class(root, source: str, n_rare: int) -> list[str]:
    """Twelve people, ``n_rare`` of them in the class ``omega``; the flags that balance on it."""
    groups = _two_groups(SMALL, 12 - n_rare, "alpha", "omega")
    if source == "column":
        _people(root, SMALL, group=pd.array([groups[i] for i in SMALL], dtype="string"))
        return ["--stratify-column", "group"]
    _labelling(root, groups)
    return ["--stratify-labelling", "mood"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_state_held_by_fewer_than_k_is_warned_naming_its_holders(small, capsys, dry_run):
    """Two holders cannot reach three parts by construction, and the split cannot know whether a task takes
    the state as a class: warned (a task that does is refused when its experiment is planned)."""
    flags = _small_class(small, "labelling", n_rare=2)
    capsys.readouterr()
    assert _main(["--data-root", small, "--name", "rare", "--n-folds", 3, *flags,
                  *(["--dry-run"] if dry_run else [])]) == 0
    out = capsys.readouterr().out
    warned = [line for line in out.splitlines() if "warning" in line and "'omega'" in line]
    assert warned and any(" 2 " in line for line in warned)  # the state, and its two holders
    assert (small / "splits" / "rare.frozen.json").exists() is (not dry_run)


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_column_stratum_smaller_than_k_is_warned_not_refused(small, capsys, dry_run):
    """A column's value is a balancing device, not a class: warned, and the split is drawn."""
    flags = _small_class(small, "column", n_rare=2)
    capsys.readouterr()
    assert _main(["--data-root", small, "--name", "rare", "--n-folds", 3, *flags,
                  *(["--dry-run"] if dry_run else [])]) == 0
    out = capsys.readouterr().out
    assert "warning" in out and "'omega'" in out
    assert (small / "splits" / "rare.frozen.json").exists() is (not dry_run)


def test_a_state_of_k_holders_that_misses_a_part_after_the_deal_is_refused(small, capsys):
    """Refused after the deal: 'zeta' is held by four people in two strata, both dealt to parts 1 and 2."""
    sets = [["alpha"]] * 4 + [["alpha", "zeta"]] * 2 + [["beta"]] * 3 + [None] + [["zeta"]] * 2
    _labelling(small, {pid: held for pid, held in zip(SMALL, sets) if held is not None})
    err = _refused(["--data-root", small, "--name", "zeta", "--n-folds", 3, "--stratify-labelling", "mood",
                    "--dry-run"], capsys)
    assert "'zeta'" in err and "4" in err
    assert "'alpha'" not in err and "'beta'" not in err  # every other state reaches every part


@pytest.mark.parametrize("source", ["column", "labelling"])
def test_a_class_of_exactly_k_people_reaches_every_part_once(small, source):
    flags = _small_class(small, source, n_rare=3)
    assert _main(["--data-root", small, "--name", "rare", "--n-folds", 3, *flags]) == 0
    folds = split_files.read_frozen_split(small, "rare").task_folds
    groups = _two_groups(SMALL, 9, "alpha", "omega")
    rare = folds[folds.index.astype(str).map(groups) == "omega"]
    assert sorted(rare.astype(int)) == [0, 1, 2]


# --- --fractions: task sets drawn at the person level ------------------------------------------------


def test_fractions_alone_draw_subsets_and_no_parts(large, capsys):
    assert _main(["--data-root", large, "--name", "frac", "--fractions", FRACTIONS_ARG]) == 0
    frozen = split_files.read_frozen_split(large, "frac")
    frame = frozen.frame
    # No parts: no task_fold values, nothing fingerprinted for them (so nested_cv will refuse it).
    assert splits.TASK_FOLD_COLUMN not in frame.columns or frame[splits.TASK_FOLD_COLUMN].isna().all()
    assert frozen.fold_assignment_hash is None and not frozen.folds_frozen
    assert frozen.record.get(split_files.FOLD_RECORD_KEY) is None
    # Person level: one row per person, every held-out person in exactly one task set, nobody else in one.
    assert frame["participant_id"].is_unique and set(frame["pretrain_set"]) == {"pretrain_held_out"}
    assert frozen.subsets_frozen
    subsets = frozen.task_sets
    assert subsets.notna().all() and set(subsets.astype(str)) == set(splits.TASK_SETS)
    assert subsets.astype(str).value_counts().to_dict() == {"task_fit": 24, "task_select": 8, "task_evaluate": 8}
    # Recorded: the fractions in the provenance, the subsets said to come from neither parts nor a file.
    assert _fractions_recorded(frozen.record["provenance"], FRACTIONS)
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["from"] not in (
        split_files.SUBSETS_FROM_FOLDS, split_files.SUBSETS_SUPPLIED)
    # Neither *K* nor the subsets is a default here; frozen by the one writer.
    defaults = frozen.record["provenance"]["defaults"]
    assert "n_folds" not in defaults and "subsets" not in defaults
    assert frozen.record[split_files.FROZEN_BY_KEY] == split_files.FROZEN_BY


def test_fractions_with_parts_draw_both(large):
    """Both flags: *K* parts dealt for nested_cv, and subsets from the fractions (not whole parts)."""
    argv = ["--data-root", large, "--name", "both", "--n-folds", 5, "--fractions", "fit=0.5,select=0.25,evaluate=0.25"]
    assert _main(argv) == 0
    frozen = split_files.read_frozen_split(large, "both")
    assert frozen.folds_frozen and frozen.subsets_frozen
    _assert_parts_dealt(frozen.task_folds, 5)  # 8 each: no union of whole parts holds 20 or 10
    assert frozen.task_sets.astype(str).value_counts().to_dict() == {
        "task_fit": 20, "task_select": 10, "task_evaluate": 10}
    provenance = frozen.record["provenance"]
    assert provenance["n_folds"] == 5 and "n_folds" not in provenance["defaults"]
    assert _fractions_recorded(provenance, {"fit": 0.5, "select": 0.25, "evaluate": 0.25})
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["from"] != split_files.SUBSETS_FROM_FOLDS


def test_fractions_cut_test_only_when_some_people_are_in_train_or_val(large):
    argv = ["--data-root", large, "--name", "part", "--seed", 11, "--pretrain-held-out-fraction", 0.5, "--pretrain-select-fraction", 0.25,
            "--fractions", "fit=0.5,select=0.25,evaluate=0.25"]
    assert _main(argv) == 0
    frozen = split_files.read_frozen_split(large, "part")
    frame = frozen.frame
    in_test = (frame["pretrain_set"] == "pretrain_held_out").fillna(False).to_numpy(dtype=bool)
    assert 0 < in_test.sum() < len(frame)
    assert frame.loc[~in_test, splits.TASK_SET_COLUMN].isna().all()
    assert frame.loc[in_test, splits.TASK_SET_COLUMN].notna().all()
    _assert_within_rounding(frozen.task_sets, dict.fromkeys(LARGE, "everyone"),
                            {"fit": 0.5, "select": 0.25, "evaluate": 0.25})


def test_fractions_that_do_not_add_to_one_exactly_in_floating_point_are_still_one(large):
    """0.7 + 0.2 + 0.1 is 0.9999999999999999 in binary floating point; it sums to 1."""
    assert _main(["--data-root", large, "--name", "f721", "--fractions", "fit=0.7,select=0.2,evaluate=0.1"]) == 0
    subsets = split_files.read_frozen_split(large, "f721").task_sets
    assert subsets.astype(str).value_counts().to_dict() == {"task_fit": 28, "task_select": 8, "task_evaluate": 4}


@pytest.mark.parametrize("source", ["column", "labelling"])
def test_fraction_subsets_are_stratified_as_the_draw_is(large, source):
    """Each stratum is cut by the fractions, to within rounding (23 and 17 people: 13.8/4.6/4.6, 10.2/3.4/3.4)."""
    groups = _two_groups(LARGE, 23, "alpha", "omega")
    if source == "column":
        _people(large, LARGE, group=pd.array([groups[i] for i in LARGE], dtype="string"))
        flags = ["--stratify-column", "group"]
    else:
        _labelling(large, groups)
        flags = ["--stratify-labelling", "mood"]
    assert _main(["--data-root", large, "--name", "strat", "--fractions", FRACTIONS_ARG, *flags]) == 0
    frozen = split_files.read_frozen_split(large, "strat")
    _assert_within_rounding(frozen.task_sets, groups, FRACTIONS)
    assert frozen.record["provenance"]["balanced_on"]  # the balancing source recorded, as for parts


def test_a_state_of_three_holders_absent_from_a_subset_is_refused(large, capsys):
    """The same for --fractions: three holders at 0.9/0.05/0.05 round to 2/1/0, so a state of them misses
    task_evaluate though it could reach every subset: refused; as a column's value, warned."""
    groups = _two_groups(LARGE, 37, "alpha", "omega")
    _labelling(large, groups)
    tiny = "fit=0.9,select=0.05,evaluate=0.05"
    err = _refused(["--data-root", large, "--name", "frac", "--fractions", tiny, "--stratify-labelling", "mood"],
                   capsys)
    assert "'omega'" in err and "'alpha'" not in err
    assert _nothing_written(large)
    _people(large, LARGE, group=pd.array([groups[i] for i in LARGE], dtype="string"))
    capsys.readouterr()
    assert _main(["--data-root", large, "--name", "frac", "--fractions", tiny, "--stratify-column", "group"]) == 0
    out = capsys.readouterr().out
    assert "warning" in out and "'omega'" in out
    assert split_files.read_frozen_split(large, "frac").subsets_frozen


def test_a_state_of_two_holders_absent_from_a_subset_is_warned(large, capsys):
    """Two holders cannot reach three subsets by construction: warned, and the split is drawn."""
    _labelling(large, _two_groups(LARGE, 38, "alpha", "omega"))
    capsys.readouterr()
    assert _main(["--data-root", large, "--name", "frac", "--fractions", FRACTIONS_ARG,
                  "--stratify-labelling", "mood"]) == 0
    out = capsys.readouterr().out
    assert any("warning" in line and "'omega'" in line and "task_" in line for line in out.splitlines())
    assert split_files.read_frozen_split(large, "frac").subsets_frozen


def test_with_parts_and_fractions_both_class_checks_run(large, capsys):
    """--n-folds with --fractions checks a state against the parts and against the subsets."""
    _labelling(large, _two_groups(LARGE, 37, "alpha", "omega"))
    tiny = "fit=0.9,select=0.05,evaluate=0.05"
    # Three holders reach the three parts, and the deal leaves them out of a subset: refused for the subsets.
    err = _refused(["--data-root", large, "--name", "both", "--n-folds", 3, "--fractions", tiny,
                    "--stratify-labelling", "mood", "--dry-run"], capsys)
    assert "'omega'" in err and "task_" in err and "larger fraction" in err and "part(s)" not in err
    # Two holders reach neither three parts nor three subsets: warned for each.
    _labelling(large, _two_groups(LARGE, 38, "alpha", "omega"), name="mood2")
    capsys.readouterr()
    assert _main(["--data-root", large, "--name", "both", "--n-folds", 3, "--fractions", tiny,
                  "--stratify-labelling", "mood2", "--dry-run"]) == 0
    warned = [line for line in capsys.readouterr().out.splitlines() if "warning: state 'omega'" in line]
    assert any("3 parts" in line for line in warned) and any("3 task sets" in line for line in warned)


def test_under_the_default_mapping_a_state_below_k_is_warned_with_the_subsets_its_folds_make(small, capsys):
    capsys.readouterr()
    assert _main(["--data-root", small, "--name", "rare", "--n-folds", 3, *_small_class(small, "labelling", 2)]) == 0
    assert any("warning: state 'omega'" in line and "(the task sets made from parts)" in line
               for line in capsys.readouterr().out.splitlines())


def test_fraction_subsets_are_seeded(large):
    """The same seed draws the same subsets; another seed, others."""
    def drawn(name, seed):
        assert _main(["--data-root", large, "--name", name, "--seed", seed, "--fractions", FRACTIONS_ARG]) == 0
        return split_files.read_frozen_split(large, name)

    one, again, other = drawn("s3", 3), drawn("s3b", 3), drawn("s4", 4)
    assert one.subset_assignment_hash == again.subset_assignment_hash
    pd.testing.assert_series_equal(one.task_sets, again.task_sets)
    assert one.subset_assignment_hash != other.subset_assignment_hash
    assert other.record["provenance"]["seed"] == 4


def test_the_same_fractions_draw_again_writes_nothing(large, capsys):
    argv = ["--data-root", large, "--name", "frac", "--seed", 5, "--fractions", FRACTIONS_ARG]
    assert _main(argv) == 0
    record = (large / "splits" / "frac.frozen.json").read_bytes()
    assert _main(argv) == 0
    assert (large / "splits" / "frac.frozen.json").read_bytes() == record
    assert not list((large / "splits").glob("frac.frozen.*.json"))


@pytest.mark.parametrize("fractions", [
    "fit=0.5,select=0.2,evaluate=0.2",      # sums to 0.9
    "fit=0.6,select=0.3,evaluate=0.2",      # sums to 1.1
    "train=0.6,select=0.2,evaluate=0.2",    # an unknown name
    "fit=0.6,select=0.2,holdout=0.2",       # an unknown name
    "fit=1.2,select=-0.2,evaluate=0",       # a negative fraction, though the sum is 1
    "fit=0.5,evaluate=0.5",                 # select gets nobody
    "fit=0.6,select=x,evaluate=0.2",        # not a number
])
def test_bad_fractions_are_refused_and_nothing_is_written(large, capsys, fractions):
    # The flag exists (good fractions are drawn), so the refusal is about the value.
    assert _main(["--data-root", large, "--name", "good", "--fractions", FRACTIONS_ARG, "--dry-run"]) == 0
    _refused(["--data-root", large, "--name", "bad", "--fractions", fractions], capsys)
    assert _nothing_written(large)


def test_a_fractions_dry_run_prints_counts_and_writes_nothing(large, capsys):
    capsys.readouterr()
    assert _main(["--data-root", large, "--name", "frac", "--fractions", FRACTIONS_ARG, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--dry-run" in out and "24" in out and "fit" in out  # the fit subset's exact count
    assert "sub-0" not in out  # counts only, never an identifier
    assert not (large / "splits").exists()


def test_add_subsets_refuses_a_split_drawn_from_fractions_alone(large, capsys):
    """It has no parts to make subsets from; and its subsets, once frozen, are not replaced."""
    assert _main(["--data-root", large, "--name", "frac", "--fractions", FRACTIONS_ARG]) == 0
    before = {p.name: p.read_bytes() for p in (large / "splits").iterdir()}
    _refused(["--data-root", large, "--name", "frac", "--add-subsets"], capsys)
    assert {p.name: p.read_bytes() for p in (large / "splits").iterdir()} == before


def test_a_supplied_copy_of_a_fractions_split_freezes_to_the_same_fingerprints(large, tmp_path):
    assert _main(["--data-root", large, "--name", "frac", "--fractions", FRACTIONS_ARG]) == 0
    drawn = split_files.read_frozen_split(large, "frac")
    copy = tmp_path / "theirs.tsv"
    drawn.frame.to_csv(copy, sep="\t", index=False, lineterminator="\n")
    assert _main(["--data-root", large, "--name", "theirs", "--from-file", copy]) == 0
    supplied = split_files.read_frozen_split(large, "theirs")
    assert supplied.assignment_hash == drawn.assignment_hash
    assert supplied.subset_assignment_hash == drawn.subset_assignment_hash
    assert supplied.fold_assignment_hash is None


# --- --from-file and --add-subsets: unchanged, taking neither flag and needing neither ---------------


@pytest.mark.parametrize("way", [["--from-file", "f.tsv"], ["--add-subsets"],
                                 ["--add-subsets", "fit=0,select=1,evaluate=2"]])
@pytest.mark.parametrize("flag", [["--n-folds", "3"], ["--fractions", FRACTIONS_ARG]])
def test_the_other_ways_in_take_neither_parts_nor_fractions(way, flag):
    runner.get_args(["--data-root", "x", "--name", "x", *flag])  # a draw takes it
    with pytest.raises(SystemExit):
        runner.get_args(["--data-root", "x", "--name", "x", *way, *flag])


@pytest.mark.parametrize("way", [["--from-file", "f.tsv"], ["--add-subsets"],
                                 ["--add-subsets", "fit=0,select=1,evaluate=2"]])
def test_the_other_ways_in_need_neither_parts_nor_fractions(way):
    args = runner.get_args(["--data-root", "x", "--name", "x", *way])
    assert args.n_folds is None


def test_a_supplied_split_with_subsets_and_no_parts_freezes_as_before(small, tmp_path):
    """A study's own holdout subsets, no parts: frozen as given, its subsets recorded as supplied."""
    names = ["task_fit"] * 6 + ["task_select"] * 3 + ["task_evaluate"] * 3
    frame = pd.DataFrame({"participant_id": SMALL, "pretrain_set": ["pretrain_held_out"] * 12, "task_set": names})
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    assert _main(["--data-root", small, "--name", "theirs", "--from-file", path]) == 0
    frozen = split_files.read_frozen_split(small, "theirs")
    assert frozen.subsets_frozen and frozen.fold_assignment_hash is None
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["from"] == split_files.SUBSETS_SUPPLIED
    assert frozen.record["provenance"]["strategy"] == "supplied"
    assert (frozen.task_sets.astype(str).sort_index().to_numpy()
            == pd.Series(names, index=SMALL).sort_index().to_numpy()).all()


def test_add_subsets_on_parts_drawn_with_k_is_unchanged(small):
    """Parts drawn with --n-folds and --no-subsets, then --add-subsets: whole parts, the mapping recorded."""
    assert _main(["--data-root", small, "--name", "four", "--n-folds", 4, "--no-subsets"]) == 0
    drawn = split_files.read_frozen_split(small, "four")
    assert not drawn.subsets_frozen
    assert _main(["--data-root", small, "--name", "four", "--add-subsets", "fit=0+3,select=1,evaluate=2"]) == 0
    frozen = split_files.read_frozen_split(small, "four")
    assert frozen.assignment_hash == drawn.assignment_hash
    assert frozen.fold_assignment_hash == drawn.fold_assignment_hash
    part_of = {0: "task_fit", 3: "task_fit", 1: "task_select", 2: "task_evaluate"}
    assert (frozen.task_sets.astype(str) == frozen.task_folds.astype(int).map(part_of)).all()
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["mapping"] == {
        "task_fit": [0, 3], "task_select": [1], "task_evaluate": [2]}
