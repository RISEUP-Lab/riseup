"""The permutation control.

A rung with ``"permute_targets": "persons"`` is fitted and scored on each person
given the targets of another person of the same outer fold (or task set), their
donor: a person whose class is one keeps one class across their units, each fold
keeps its class counts, and the real labels carry no information, so its expected
AUROC is 0.5. A person in several classes or values is kept: the
people are permuted whatever their number of keys, and a donor whose targets vary
gives them in an order drawn at random, used again where the recipient has more
keys. The field enters the run spec only when set, so no existing run id moves and
the twin never shares a fit run with its original.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models.io import runs
from tests.models import _episodic, _units

pytest.importorskip("sklearn")

HGB = {"max_iter": 20, "early_stopping": False}


def test_each_persons_class_is_permuted_within_their_fold():
    units = _units.units_table(n_people=40, n_folds=5)
    permuted = ex.permute_targets(units, seed=3, within="outer_fold")
    by_person = permuted.groupby("participant_id")["target"].nunique()
    assert by_person.max() == 1  # a person keeps one class
    before = units.groupby(["outer_fold", "target"]).participant_id.nunique()
    after = permuted.groupby(["outer_fold", "target"]).participant_id.nunique()
    pd.testing.assert_series_equal(before, after)  # each fold keeps its class counts
    assert not permuted["target"].equals(units["target"])  # something moved
    # The state goes with the class, so a state still names one class.
    assert permuted.groupby("label_state")["target"].nunique().max() == 1
    again = ex.permute_targets(units, seed=3, within="outer_fold")
    pd.testing.assert_frame_equal(permuted, again)
    other = ex.permute_targets(units, seed=4, within="outer_fold")
    assert not other["target"].equals(permuted["target"])
    # Everything but the targets is the units table as it was.
    keep = [c for c in units.columns if c not in ("target", "label_state")]
    pd.testing.assert_frame_equal(permuted[keep], units[keep])


def _people_permutation(units: pd.DataFrame, *, seed: int, within: str) -> dict[str, str]:
    """Who takes whose targets: the people of each part, sorted, permuted with one generator seeded with ``seed``
    (the earlier draw, kept to pin the current one)."""
    import numpy as np

    people = units["participant_id"].astype(str)
    part = units.groupby(people.to_numpy(), observed=True)[within].first()
    rng = np.random.default_rng(int(seed))
    takes = {}
    for _, members in sorted(part.groupby(part.astype(str), sort=True), key=lambda kv: kv[0]):
        ids = np.array(sorted(members.index.astype(str)), dtype=object)
        order = rng.permutation(len(ids))
        takes.update(dict(zip(ids, ids[order])))
    return takes


def _todays_draw(units: pd.DataFrame, *, seed: int, within: str) -> pd.DataFrame:
    """The earlier class draw (every person holding one class), kept to pin the current one."""
    people = units["participant_id"].astype(str)
    target = units.groupby(people.to_numpy(), observed=True)["target"].first()
    state = (units.assign(_pid=people.to_numpy()).groupby(["_pid", "label_state"], observed=True).size()
             .rename("n").reset_index().sort_values(["_pid", "n", "label_state"], ascending=[True, False, True])
             .drop_duplicates("_pid").set_index("_pid")["label_state"])
    out = units.copy()
    donor = people.map(_people_permutation(units, seed=seed, within=within))
    out["target"] = donor.map(target).to_numpy()
    out["label_state"] = donor.map(state).to_numpy()
    return out.astype({"target": units["target"].dtype, "label_state": units["label_state"].dtype})


def test_where_nobody_varies_the_draw_is_exactly_todays():
    """A task where every person holds one class gets the draw it got before people in several states were kept,
    so no existing control's targets move (its run ids do not either: no permute_scheme on a class task)."""
    units = _units.units_table(n_people=40, n_folds=5)
    for seed in range(5):
        for level in (None, "participant", "session"):
            pd.testing.assert_frame_equal(ex.permute_targets(units, seed=seed, within="outer_fold", level=level),
                                          _todays_draw(units, seed=seed, within="outer_fold"))


def _sessions(patterns: dict[str, tuple[int, tuple[str, ...]]]) -> pd.DataFrame:
    """Units, one per session, of people given as ``{pid: (part, classes per session)}``."""
    from riseup.models.tasks import units as task_units

    rows = []
    for pid, (part, classes) in patterns.items():
        for k, target in enumerate(classes):
            ws = pd.Timestamp("2026-01-05") + pd.Timedelta(14 * k, "D")
            rows.append({"participant_id": pid, "session_id": f"ses-{k + 1}", "window_start": ws,
                         "window_end": ws + pd.Timedelta(7, "D"), "outer_fold": part, "representative": True,
                         "set_id": pd.NA, "role": pd.NA, "label_state": f"{target}_state", "target": target})
    return pd.DataFrame(rows, columns=task_units.UNITS_COLUMNS).astype(task_units.UNITS_DTYPES)


PATTERNS = {
    # part 0: three constant people, three varying people with two sessions, one varying with three (alone)
    "a1": (0, ("case",)), "a2": (0, ("control", "control")), "a3": (0, ("case", "case", "case")),
    "v1": (0, ("case", "control")), "v2": (0, ("control", "case")), "v3": (0, ("control", "control", "case")),
    "v4": (0, ("case", "case")),  # constant, despite the name
    "v5": (0, ("control", "case")),
    # part 1: constant people and two varying people with three sessions
    "b1": (1, ("case",)), "b2": (1, ("control",)), "w1": (1, ("case", "control", "case")),
    "w2": (1, ("control", "case", "control")),
}


def _sequence(units: pd.DataFrame, pid: str) -> tuple[str, ...]:
    mine = units.loc[units["participant_id"] == pid].sort_values("session_id")
    return tuple(mine["target"].astype(str))


def _check_given(drawn_seq: tuple, donor_seq: tuple) -> None:
    """``drawn_seq`` is what a donor holding ``donor_seq`` gives: each of the donor's keys used
    ``n // m`` times, and ``n % m`` of them once more (``n`` the recipient's keys, ``m`` the donor's)."""
    from collections import Counter

    n, m = len(drawn_seq), len(donor_seq)
    base = Counter(donor_seq * (n // m))
    got = Counter(drawn_seq)
    assert not base - got, (drawn_seq, donor_seq)
    extra = got - base
    assert sum(extra.values()) == n % m and not extra - Counter(donor_seq), (drawn_seq, donor_seq)


def test_each_person_takes_all_their_targets_from_one_donor_of_their_part():
    from riseup.models.tasks import units as task_units

    units = _sessions(PATTERNS)
    varying = set(task_units.people_in_several_states(units, level="session", target_kind="classes")
                  ["participant_id"])
    assert varying == {"v1", "v2", "v3", "v5", "w1", "w2"}
    across_counts = False
    for seed in range(12):
        drawn = ex.permute_targets(units, seed=seed, within="outer_fold", level="session")
        # The people are permuted as before, whoever varies: the donors are those of the earlier draw.
        takes = _people_permutation(units, seed=seed, within="outer_fold")
        for pid, donor in takes.items():
            assert PATTERNS[pid][0] == PATTERNS[donor][0]  # within their part
            mine, theirs = _sequence(drawn, pid), _sequence(units, donor)
            if donor in varying:
                _check_given(mine, theirs)
            else:
                assert set(mine) == {theirs[0]}, (seed, pid, donor)  # a constant donor's one class, everywhere
            across_counts |= len(PATTERNS[pid][1]) != len(PATTERNS[donor][1]) and donor in varying
        # The state goes with the class, key by key.
        assert drawn.groupby("label_state")["target"].nunique().max() == 1
        # Everything but the targets is the units table as it was.
        keep = [c for c in units.columns if c not in ("target", "label_state")]
        pd.testing.assert_frame_equal(drawn[keep], units[keep])
        pd.testing.assert_frame_equal(drawn, ex.permute_targets(units, seed=seed, within="outer_fold", level="session"))
    assert across_counts, "a donor is drawn whatever their number of sessions"


def test_a_varying_donors_order_is_drawn():
    """Which visit came first carries nothing: a donor's targets reach the recipient's keys in a drawn order."""
    units = _sessions({"p": (0, ("case", "control", "control", "control"))})
    orders = {_sequence(ex.permute_targets(units, seed=seed, within="outer_fold", level="session"), "p")
              for seed in range(20)}
    assert len(orders) > 1 and all(sorted(o) == ["case", "control", "control", "control"] for o in orders)


def test_a_varying_person_needs_the_level():
    units = _sessions(PATTERNS)
    with pytest.raises(ValueError, match="pass the task's level"):
        ex.permute_targets(units, seed=0, within="outer_fold")


def test_a_value_tasks_people_take_a_donors_values_too():
    from riseup.models.tasks import units as task_units

    units = _sessions(PATTERNS)
    values = {"case": 20.0, "control": 5.0}
    units = units.drop(columns=["label_state", "target"]).assign(
        target_value=[values[c] + i % 3 for i, c in enumerate(_sessions(PATTERNS)["target"].astype(str))])
    units = units[task_units.units_columns("value")].astype(task_units.units_dtypes("value"))
    varying = set(task_units.people_in_several_states(units, level="session", target_kind="value")["participant_id"])
    per_person = lambda frame, pid: tuple(frame.loc[frame["participant_id"] == pid].sort_values("session_id")
                                          ["target_value"])
    for seed in range(6):
        drawn = ex.permute_targets(units, seed=seed, within="outer_fold", target_kind="value", level="session")
        for pid, donor in _people_permutation(units, seed=seed, within="outer_fold").items():
            mine, theirs = per_person(drawn, pid), per_person(units, donor)
            if donor in varying:
                _check_given(mine, theirs)
            else:
                assert set(mine) == {theirs[0]}
    assert list(drawn.columns) == list(units.columns)
    with pytest.raises(ValueError, match="level"):
        ex.permute_targets(units, seed=0, within="outer_fold", target_kind="value")


def test_the_field_is_read_from_a_rung_and_only_persons_is_built(tmp_path):
    rungs = {"classical": {"model": "hgb", "params": HGB, "sources": ["calendar"]},
             "classical_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"],
                                    "permute_targets": "persons", "seeds": [0, 1]}}
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs,
                                                        task={**_episodic.TASK, "level": "participant"}))
    by_name = {r.name: r for r in spec.rungs}
    assert by_name["classical"].permute_targets is None
    assert by_name["classical_permuted@seed1"].permute_targets == "persons"
    bad = {**rungs, "classical_permuted": {**rungs["classical_permuted"], "permute_targets": "units"}}
    with pytest.raises(ex.ExperimentError, match="permute_targets must be"):
        ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=bad, name="bad.json"))


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("permute") / "root", n_people=48)


def test_planning_keeps_a_twin_when_a_person_holds_two_classes(root, tmp_path):
    """Planning refuses nothing here: at session level the people in two
    classes are kept and listed, and the control gives each person a donor's classes."""
    rungs = {"calendar_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"],
                                   "permute_targets": "persons"}}
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs))  # session level: people mix
    plan = ex.plan_experiment(root, spec)
    several = plan.task_units.several_states
    assert several is not None and len(several) == 24 and set(several["n_keys"]) == {2}
    assert {tuple(h) for h in several["held"]} == {("unwell", "well")}
    # Someone varies, so the control is a learner of the donor draw (a class task where nobody varies keeps None).
    assert {s.permute_scheme for s in plan.run_specs.values()} == {ex.PERSON_DONORS}


def test_the_twin_has_run_ids_of_its_own_and_the_original_keeps_its(root, tmp_path):
    task = dict(_episodic.TASK)
    original = {"calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"]}}
    twin = {**original, "calendar_permuted": {**original["calendar"], "permute_targets": "persons"}}
    alone = ex.plan_experiment(root, ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=original,
                                                                                  task=task)))
    both = ex.plan_experiment(root, ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=twin, task=task,
                                                                                 name="twin.json")))
    ids = both.jobs.groupby("rung")["run_id"].apply(list).to_dict()
    assert ids["calendar"] == alone.jobs["run_id"].tolist()
    # The final round's job names no round at planning (None: chosen once the outer rounds are fitted); every
    # other round differs by learner.
    assert not (set(ids["calendar"]) - {None}) & (set(ids["calendar_permuted"]) - {None})
    spec = both.run_specs[("calendar_permuted", 0)]
    assert spec.permute_targets == "persons" and "permute_targets" in spec.payload()
    assert spec.permute_within == "outer_fold"  # the twin's draw is within the outer part under nested_cv
    assert "permute_targets" not in both.run_specs[("calendar", 0)].payload()
    assert runs.level_hashes(spec)["learner"] != runs.level_hashes(both.run_specs[("calendar", 0)])["learner"]
    assert runs.level_hashes(spec)["task"] == runs.level_hashes(both.run_specs[("calendar", 0)])["task"]


def test_under_the_holdout_a_class_is_permuted_within_the_test_subset():
    from riseup.models.tasks import units as task_units

    units = _units.units_table(n_people=30, n_folds=3)
    subset = units["outer_fold"].map({0: "task_evaluate", 1: "task_select", 2: "task_fit"}).astype("string")
    units.insert(units.columns.get_loc("outer_fold") + 1, task_units.TASK_SET_COLUMN, subset)
    permuted = ex.permute_targets(units, seed=1, within=task_units.TASK_SET_COLUMN)
    before = units.groupby([task_units.TASK_SET_COLUMN, "target"]).participant_id.nunique()
    after = permuted.groupby([task_units.TASK_SET_COLUMN, "target"]).participant_id.nunique()
    pd.testing.assert_series_equal(before, after)


def test_a_control_must_report_its_auroc_and_needs_no_bootstrap(tmp_path):
    """A control is read on its draws' AUROCs, so the AUROC must be reported; the
    reading uses no interval, so a spec without a bootstrap is accepted."""
    from riseup.experiments import pipeline

    rungs = {"calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"]},
             "calendar_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"],
                                   "permute_targets": "persons"}}
    pipeline.check_scoring(ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs)))
    no_auroc = _episodic.experiment_spec(tmp_path, rungs=rungs, metrics=("brier",), name="no_auroc.json")
    with pytest.raises(ValueError, match="permutation controls, read on the 'auroc' of their draws"):
        pipeline.check_scoring(ex.load_experiment(no_auroc))
    no_bootstrap = _episodic.experiment_spec(tmp_path, rungs=rungs, bootstrap={"n": 0, "seed": 0},
                                             name="no_bootstrap.json")
    pipeline.check_scoring(ex.load_experiment(no_bootstrap))


def test_a_controls_originals_are_the_rungs_it_copies(tmp_path):
    """The original of a twin (its permutation p-value's rung) is the rung it copies, every replicate of it:
    the same model, resolved parameters, sources, channels and search; none when the spec holds no copy."""
    rungs = {"calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"], "seeds": [0, 1]},
             "calendar_defaults": {"model": "hgb", "params": {**HGB, "learning_rate": 0.1}, "sources": ["calendar"]},
             "other": {"model": "hgb", "params": {**HGB, "max_iter": 30}, "sources": ["calendar"]},
             "calendar_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"],
                                   "permute_targets": "persons", "seeds": [0, 1, 2]},
             "lonely_permuted": {"model": "hgb", "params": {**HGB, "max_iter": 7}, "sources": ["calendar"],
                                 "permute_targets": "persons"}}
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs))
    # learning_rate 0.1 is hgb's default, so calendar_defaults resolves to calendar's parameters.
    assert ex.control_originals(spec.rungs) == {
        "calendar_permuted": ["calendar@seed0", "calendar@seed1", "calendar_defaults"], "lonely_permuted": []}
    assert ex.control_originals([r for r in spec.rungs if r.permute_targets is None]) == {}


def test_a_matched_task_of_controls_only_is_refused(tmp_path):
    from riseup.experiments import pipeline

    rungs = {"calendar_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"],
                                   "permute_targets": "persons"}}
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs,
                                                        task={**_episodic.TASK, "level": "participant"}))
    pipeline.check_scoring(spec)  # unmatched: a control alone is read on its own
    matched = ex.load_experiment(_episodic.experiment_spec(
        tmp_path, rungs=rungs, task={**_episodic.TASK, "level": "participant", "matched": True}, name="matched.json"))
    with pytest.raises(ValueError, match="every rung is a permutation control"):
        pipeline.check_scoring(matched)


def test_a_control_with_no_auroc_to_read_is_refused():
    """Every draw must have its AUROC in leaderboard (b); its interval is not read, so none is needed."""
    from riseup.experiments import pipeline

    results = pd.DataFrame({"analysis_id": "x", "rung": ["c@seed0", "c@seed1", "real"], "fold": "all",
                            "task_set": pd.array([pd.NA] * 3, dtype="string"), "stratum": "all",
                            "analysis": "unmatched", "metric": "auroc", "value": [0.5, 0.6, 0.9],
                            "ci_low": [float("nan"), float("nan"), 0.8], "ci_high": [float("nan"), float("nan"), 0.95]})
    readings, _ = pipeline.read_controls(results, {"c": {"rungs": ["c@seed0", "c@seed1"], "originals": ["real"]}})
    assert readings[0]["n_draws"] == 2
    with pytest.raises(ValueError, match=r"\['c@seed2'\] have no 'auroc'"):
        pipeline.read_controls(results, {"c": {"rungs": ["c@seed0", "c@seed2"], "originals": []}})
    unscored = results.assign(value=[0.5, float("nan"), 0.9])
    with pytest.raises(ValueError, match=r"\['c@seed1'\] have no 'auroc'"):
        pipeline.read_controls(unscored, {"c": {"rungs": ["c@seed0", "c@seed1"], "originals": []}})


def test_the_plan_prints_the_warning_with_ten_ids_and_the_record_lists_everyone(root, tmp_path, capsys):
    """The console says so at planning, with a capped sample of ids; the experiment record
    lists every person kept in more than one class (``several_states``), outside the record's identity."""
    from riseup.run import experiment as runner

    rungs = {"calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"]}}
    path = _episodic.experiment_spec(tmp_path, rungs=rungs, name="warned.json")
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "warning          : 24 of the 48 people in this analysis have recording sessions" in out, out
    assert "listed in the experiment's record (record.json, several_states)" in " ".join(out.split()), out
    assert "  first 10       : " in out and out.split("  first 10       : ")[1].splitlines()[0].count("(") == 10
    plan = ex.plan_experiment(root, ex.load_experiment(path))
    record = ex.several_states_record(plan.task_units)
    assert record["n_in_several_states"] == 24 and record["n_people"] == 48 and len(record["people"]) == 24
    assert record["people"][0]["held"] == ["unwell", "well"] and record["people"][0]["n_keys"] == 2
    assert record["warning"].endswith("listed below.")
