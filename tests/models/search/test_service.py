"""The search service, ``models.search.run_search``, driven directly with toy objectives.

What it pins:

- **the names**: ``search.Target(name, greater_is_better, source)``, a frozen dataclass;
  ``search.TrialFailed(reason)``, an ``Exception`` carrying ``.reason``;
  ``search.run_search(search, objective, *, target, seed, record) -> SearchResult``, the
  objective called as ``objective(setting, context)`` and returning every scalar it
  measured, the target among them; ``search.SearchRecord(path)``; ``SearchResult`` with
  ``chosen`` (the setting), ``chosen_trial``, ``score``, ``tied``, ``trials``,
  ``stopped_by`` and ``n_failed``;
- **the record**: written after every trial, before the next begins, holding
  ``search`` (the normalised block), ``target`` (its name and direction), ``outer_round``,
  one visit per finished trial (``trial``, ``setting`` as a 16-hex hash, ``status``,
  ``reason``, ``score``, ``inner_scores``, ``scalars`` -- every scalar the objective
  returned --, ``seconds``), ``stopped_by``, ``chosen`` (``setting``, ``trial``, ``score``,
  ``tied``) and ``n_failed``;
- **failures**: an objective raising ``TrialFailed``, or returning a non-finite
  target, is a failed trial, recorded with its reason, and the search continues (under
  ``bayes`` Optuna is told it failed, which the replay test below holds to); any other
  exception stops the search and propagates, the trial it hit unrecorded; a search with no
  successful trial fails, with the reason;
- **out of memory**: a ``MemoryError`` in a trial is never a failed
  trial: the search pauses (``stopped_by: "paused"``), the trial unrecorded, raising
  ``SearchOutOfMemory`` (a ``MemoryError``), and a rerun continues it to the choice of a
  search that never ran out, under ``grid``, ``random`` and ``bayes``;
- **stopping**: the first rule met ends the search -- ``stop.target`` once the
  target reaches the value (at or above it for a target that rises, at or below for one
  that falls), ``stop.patience`` after that many trials in a row without an improvement of
  the best by more than ``stop.min_delta`` --, else ``grid`` runs whole and ``random`` and
  ``bayes`` run ``n_trials``; ``stopped_by`` says which (``grid``, ``n_trials``,
  ``target``, ``patience``). ``min_delta`` decides when to stop, never what is chosen;
- **ties**: trials tied at the best score are drawn among with the seed passed to
  ``run_search``, recorded in ``tied``, the same draw on a rerun; a failed trial is never
  among them;
- **resume**: trials run one at a time, in order; a rerun on the
  same record skips the finished trials and calls the objective for the rest only, and a
  search killed mid-way (here, an objective raising a non-``TrialFailed`` exception at
  trial *k* on the first run only) and rerun equals the uninterrupted search **trial for
  trial**, under ``grid``, ``random`` and ``bayes`` -- ``bayes`` past its random start-up
  trials, a failed trial among those it replays.

Conventions these tests assume: a visit's ``score`` is the target's value
(``None`` for a failed trial) and its ``reason`` ``None`` for a successful one; ``tied``
(on the result and in the record) lists the tied trials, the chosen one among them, and
may be empty or hold the chosen trial alone when there is no tie; a search killed by an
error leaves ``stopped_by`` and ``chosen`` null, as a record in progress has them; a
record holding **another** search or target at the path given is refused rather than
resumed (a rerun of one search can only skip trials of that search); the
context handed to the objective has a callable ``report`` (``TrialContext``) and is
not otherwise read here; ``outer_round`` is the experiment's (its tests are in
``test_search_in_experiments.py``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re

import pytest

from riseup.models import search

pytest.importorskip("sklearn")

H16 = re.compile(r"^[0-9a-f]{16}$")


def _target(name: str) -> "search.Target":
    """``auroc`` (rises, a metric) or ``loss`` (falls, a loss): built when a test runs, so a missing name fails
    that test rather than the module's collection."""
    rises = name == "auroc"
    return search.Target(name=name, greater_is_better=rises, source="metric" if rises else "loss")


AUROC, LOSS = "auroc", "loss"

#: Eight candidates in a fixed order.
GRID = {"method": "grid", "seed": 0,
        "parameters": {"x": {"values": [0.1, 0.2, 0.3, 0.4]}, "y": {"values": ["a", "b"]}}}
RANDOM = {"method": "random", "seed": 3, "n_trials": 6,
          "parameters": {"x": {"distribution": "uniform", "min": 0.0, "max": 1.0}, "y": {"values": ["a", "b", "c"]}}}
#: Past Optuna's ten random start-up trials, so the last ones depend on the values told.
BAYES = {"method": "bayes", "seed": 5, "n_trials": 14,
         "parameters": {"x": {"distribution": "uniform", "min": 0.0, "max": 1.0},
                        "k": {"distribution": "int_uniform", "min": 1, "max": 9}}}
METHODS = {"grid": GRID, "random": RANDOM, "bayes": BAYES}
N_TRIALS = {"grid": 8, "random": 6, "bayes": 14}


def _needs(method: str) -> None:
    if method == "bayes":
        pytest.importorskip("optuna")


def _value(setting: dict) -> float:
    """A deterministic score of a setting: peaks at x = 0.3, y = "a", small k."""
    shift = {"a": 0.0, "b": 0.05, "c": 0.1}.get(setting.get("y"), 0.0)
    return 0.9 - (float(setting.get("x", 0.0)) - 0.3) ** 2 - shift - 0.001 * float(setting.get("k", 0))


def _scalars(setting: dict) -> dict:
    value = _value(setting)
    return {"auroc": value, "brier": round(1.0 - value, 12), "loss": 1.0 - value}


class Objective:
    """A toy objective: every call kept; a scalar per name; optional failures, errors and fixed sequences."""

    def __init__(self, *, fail=None, error_at=None, sequence=None, scalars=_scalars):
        self.calls: list[dict] = []
        self.contexts: list = []
        self.fail = fail
        self.error_at = error_at
        self.sequence = sequence
        self.scalars = scalars

    def __call__(self, setting, context):
        index = len(self.calls)
        if self.error_at is not None and index == self.error_at:
            raise RuntimeError("killed: a bug, not a failed trial")
        self.calls.append(dict(setting))
        self.contexts.append(context)
        if self.fail is not None and self.fail(setting, index):
            raise search.TrialFailed("diverged: the loss went to inf")
        if self.sequence is not None:
            value = self.sequence[index]
            return {"auroc": value, "loss": value}
        return self.scalars(setting)


def _path(tmp_path: pathlib.Path, name: str = "0123456789abcdef") -> pathlib.Path:
    folder = tmp_path / "searches"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"search-{name}.json"


def _run(block: dict, objective, path: pathlib.Path, *, target=AUROC, seed: int = 0):
    return search.run_search(search.normalise(block), objective, target=_target(target), seed=seed,
                             record=search.SearchRecord(path))


def _read(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tied(tied) -> set:
    return {int(t) for t in (tied or ())}


def _comparable(record: dict) -> dict:
    out = dict(record)
    out["visits"] = [{k: v for k, v in visit.items() if k != "seconds"} for visit in record["visits"]]
    return out


# --- the names ------------------------------------------------------------------------------------


def test_a_target_is_a_frozen_dataclass_of_its_name_its_direction_and_its_source():
    assert dataclasses.is_dataclass(search.Target)
    assert [f.name for f in dataclasses.fields(search.Target)][:3] == ["name", "greater_is_better", "source"]
    target = search.Target("val/loss", False, "loss")
    assert (target.name, target.greater_is_better, target.source) == ("val/loss", False, "loss")
    with pytest.raises(dataclasses.FrozenInstanceError):
        target.greater_is_better = True


def test_a_failed_trial_is_an_exception_carrying_its_reason():
    failed = search.TrialFailed("out of memory")
    assert isinstance(failed, Exception) and failed.reason == "out of memory"


def test_the_result_holds_the_choice_and_how_the_search_ended(tmp_path):
    result = _run(GRID, Objective(), _path(tmp_path))
    for name in ("chosen", "chosen_trial", "score", "tied", "trials", "stopped_by", "n_failed"):
        assert hasattr(result, name), name


# --- what a search records ------------------------------------------------------------------------


def test_each_setting_is_given_to_the_objective_with_a_context_and_every_scalar_is_recorded(tmp_path):
    path = _path(tmp_path)
    objective = Objective()
    result = _run(GRID, objective, path)

    # The grid, in its fixed order, one at a time; each call a setting and a context.
    assert len(objective.calls) == 8
    assert objective.calls[0] == {"x": 0.1, "y": "a"} and objective.calls[-1] == {"x": 0.4, "y": "b"}
    assert all(callable(getattr(context, "report", None)) for context in objective.contexts)

    record = _read(path)
    assert record["search"] == search.normalise(GRID)
    assert record["target"]["name"] == "auroc" and record["target"]["greater_is_better"] is True
    visits = record["visits"]
    assert [v["trial"] for v in visits] == list(range(8))
    for visit, setting in zip(visits, objective.calls):
        assert H16.fullmatch(visit["setting"]), visit["setting"]
        assert visit["status"] == "ok" and visit["reason"] is None
        assert visit["scalars"] == pytest.approx(_scalars(setting))
        assert visit["score"] == pytest.approx(_value(setting))
        assert isinstance(visit["seconds"], (int, float)) and visit["seconds"] >= 0
        assert "inner_scores" in visit
    assert len({v["setting"] for v in visits}) == 8, "eight settings, eight hashes"
    assert record["stopped_by"] == "grid" and record["n_failed"] == 0

    best = max(range(8), key=lambda i: _value(objective.calls[i]))
    assert record["chosen"]["trial"] == best == result.chosen_trial
    assert record["chosen"]["setting"] == visits[best]["setting"]
    assert record["chosen"]["score"] == pytest.approx(_value(objective.calls[best]))
    assert result.chosen == objective.calls[best] == {"x": 0.3, "y": "a"}
    assert result.score == pytest.approx(_value(result.chosen))
    assert result.stopped_by == "grid" and result.n_failed == 0


def test_a_target_that_falls_is_minimised(tmp_path):
    objective = Objective()
    result = _run(GRID, objective, _path(tmp_path), target=LOSS)
    assert result.chosen == {"x": 0.3, "y": "a"}  # the smallest loss
    assert result.score == pytest.approx(1.0 - _value(result.chosen))
    record = _read(_path(tmp_path))
    assert record["target"] == {**record["target"], "name": "loss", "greater_is_better": False}
    assert record["chosen"]["score"] == pytest.approx(min(v["score"] for v in record["visits"]))


@pytest.mark.parametrize("method", ["random", "bayes"])
def test_random_and_bayes_run_n_trials(tmp_path, method):
    _needs(method)
    objective = Objective()
    result = _run(METHODS[method], objective, _path(tmp_path))
    assert len(objective.calls) == N_TRIALS[method]
    assert result.stopped_by == "n_trials" and _read(_path(tmp_path))["stopped_by"] == "n_trials"


def test_each_finished_trial_is_written_before_the_next_begins(tmp_path):
    """The record on disk holds every finished trial when the next one starts, one at a time."""
    path = _path(tmp_path)
    seen, inside = [], [False]

    def objective(setting, context):
        assert not inside[0], "two trials ran at once"
        inside[0] = True
        try:
            seen.append(len(_read(path)["visits"]) if path.exists() else 0)
            return _scalars(setting)
        finally:
            inside[0] = False

    _run(GRID, objective, path)
    assert seen == list(range(8))


# --- failures ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["grid", "random", "bayes"])
def test_a_trial_raising_trial_failed_is_recorded_failed_and_the_search_continues(tmp_path, method):
    _needs(method)
    fails_at = {1, 3}
    objective = Objective(fail=lambda setting, index: index in fails_at)
    path = _path(tmp_path)
    result = _run(METHODS[method], objective, path)

    assert len(objective.calls) == N_TRIALS[method], "the search ran every trial"
    record = _read(path)
    visits = record["visits"]
    assert len(visits) == N_TRIALS[method]
    for visit in visits:
        if visit["trial"] in fails_at:
            assert visit["status"] == "failed" and visit["score"] is None
            assert "diverged" in visit["reason"]
        else:
            assert visit["status"] == "ok" and visit["reason"] is None
    assert record["n_failed"] == result.n_failed == 2
    ok = [i for i in range(N_TRIALS[method]) if i not in fails_at]
    best = max(ok, key=lambda i: _value(objective.calls[i]))
    assert result.chosen_trial == best and record["chosen"]["trial"] == best
    assert result.chosen == objective.calls[best]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"])
def test_a_non_finite_target_is_a_failed_trial(tmp_path, bad):
    def scalars(setting):
        out = _scalars(setting)
        if setting["x"] == 0.2:
            out["auroc"] = bad
        return out

    path = _path(tmp_path)
    result = _run(GRID, Objective(scalars=scalars), path)
    visits = _read(path)["visits"]
    failed = [v for v in visits if v["status"] == "failed"]
    assert [v["trial"] for v in failed] == [2, 3]  # x = 0.2 with y = "a", then "b"
    assert all(isinstance(v["reason"], str) and v["reason"] for v in failed)
    assert all(v["score"] is None for v in failed)
    assert result.n_failed == 2 and result.chosen == {"x": 0.3, "y": "a"}


def test_any_other_exception_stops_the_search_and_propagates_leaving_the_finished_trials(tmp_path):
    path = _path(tmp_path)
    objective = Objective(error_at=3)
    with pytest.raises(RuntimeError, match="killed"):
        _run(GRID, objective, path)
    record = _read(path)
    assert [v["trial"] for v in record["visits"]] == [0, 1, 2], "the trial the error hit is not finished"
    assert all(v["status"] == "ok" for v in record["visits"])
    assert record["stopped_by"] is None and record["chosen"] is None


def test_a_search_with_no_successful_trial_fails_with_the_reason(tmp_path):
    path = _path(tmp_path)
    with pytest.raises(Exception) as failed:
        _run(GRID, Objective(fail=lambda setting, index: True), path)
    assert "diverged" in str(failed.value), str(failed.value)
    record = _read(path)
    assert len(record["visits"]) == 8 and all(v["status"] == "failed" for v in record["visits"])
    assert record["n_failed"] == 8 and record["chosen"] is None


# --- stopping -----------------------------------------------------------------------------------------


def _random(n_trials: int = 10, **stop) -> dict:
    block = {"method": "random", "seed": 0, "n_trials": n_trials,
             "parameters": {"x": {"distribution": "uniform", "min": 0.0, "max": 1.0}}}
    if stop:
        block["stop"] = stop
    return block


@pytest.mark.parametrize("target, sequence, threshold", [
    (AUROC, [0.5, 0.7, 0.8, 0.95, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99], 0.8),
    (LOSS, [0.9, 0.5, 0.3, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], 0.3),
], ids=["rising", "falling"])
def test_the_search_ends_once_the_target_reaches_the_stop_value(tmp_path, target, sequence, threshold):
    """``stop.target``: the trial that reaches the value (equal counts) is the last."""
    objective = Objective(sequence=sequence)
    path = _path(tmp_path)
    result = _run(_random(target=threshold), objective, path, target=target)
    assert len(objective.calls) == 3
    assert result.stopped_by == "target" and _read(path)["stopped_by"] == "target"
    assert result.chosen_trial == 2 and result.score == pytest.approx(sequence[2])


def test_the_search_ends_after_patience_trials_without_an_improvement_above_min_delta(tmp_path):
    """Trial 1 improves by 0.1; trials 2-4 by 0, 0, 0.01, none above 0.02: three in a row, so trial 4 is the last.
    What is chosen is still the best score (0.61), ``min_delta`` deciding only when to stop."""
    sequence = [0.5, 0.6, 0.6, 0.6, 0.61, 0.95, 0.95, 0.95, 0.95, 0.95]
    objective = Objective(sequence=sequence)
    path = _path(tmp_path)
    result = _run(_random(patience=3, min_delta=0.02), objective, path)
    assert len(objective.calls) == 5
    assert result.stopped_by == "patience" and _read(path)["stopped_by"] == "patience"
    assert result.chosen_trial == 4 and result.score == pytest.approx(0.61)


def test_a_grid_runs_whole_unless_a_stop_rule_ends_it(tmp_path):
    sequence = [0.5, 0.6, 0.55, 0.55, 0.9, 0.9, 0.9, 0.9]
    whole = Objective(sequence=sequence)
    assert _run(GRID, whole, _path(tmp_path, "a" * 16)).stopped_by == "grid" and len(whole.calls) == 8
    stopped = Objective(sequence=sequence)
    block = {**GRID, "stop": {"patience": 2, "min_delta": 0.0}}
    result = _run(block, stopped, _path(tmp_path, "b" * 16))
    assert len(stopped.calls) == 4 and result.stopped_by == "patience" and result.chosen_trial == 1


def test_a_stopped_search_is_not_reopened_by_a_rerun(tmp_path):
    path = _path(tmp_path)
    sequence = [0.5, 0.7, 0.8, 0.95, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99]
    first = _run(_random(target=0.8), Objective(sequence=sequence), path)
    again = Objective(sequence=sequence)
    second = _run(_random(target=0.8), again, path)
    assert again.calls == []
    assert (second.chosen, second.chosen_trial, second.score, second.stopped_by) == (
        first.chosen, first.chosen_trial, first.score, first.stopped_by)


# --- ties -----------------------------------------------------------------------------------------


def test_a_tie_is_drawn_with_the_seed_recorded_and_drawn_alike_on_a_rerun(tmp_path):
    """Trials 1-4 tie at the best score, trial 2 fails: the draw is among 1, 3, 4, with the seed given."""
    block = {"method": "grid", "seed": 0, "parameters": {"x": {"values": [0.1, 0.2, 0.3, 0.4, 0.5]}}}

    def scalars(setting):
        return {"auroc": 1.0 if setting["x"] >= 0.2 else 0.5}

    drawn = {}
    for seed in range(12):
        path = _path(tmp_path / f"seed{seed}")
        objective = Objective(scalars=scalars, fail=lambda setting, index: index == 2)
        result = _run(block, objective, path, seed=seed)
        record = _read(path)
        assert _tied(result.tied) == {1, 3, 4} == _tied(record["chosen"]["tied"])
        assert result.chosen_trial in (1, 3, 4) and record["chosen"]["trial"] == result.chosen_trial
        assert result.score == 1.0
        again = _run(block, Objective(scalars=scalars, fail=lambda setting, index: index == 2),
                     _path(tmp_path / f"again{seed}"), seed=seed)
        assert again.chosen_trial == result.chosen_trial, "a rerun draws the same"
        drawn[seed] = result.chosen_trial
    assert len(set(drawn.values())) > 1, "the draw depends on the seed, not on the order"


def test_with_no_tie_nothing_is_drawn(tmp_path):
    result = _run(GRID, Objective(), _path(tmp_path))
    assert _tied(result.tied) - {result.chosen_trial} == set()
    assert _tied(_read(_path(tmp_path))["chosen"]["tied"]) - {result.chosen_trial} == set()


# --- resume -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method, kill_at", [("grid", 3), ("random", 2), ("bayes", 12)])
def test_a_search_killed_mid_way_and_rerun_equals_the_uninterrupted_search_trial_for_trial(tmp_path, method,
                                                                                          kill_at):
    """The kill is an objective raising a non-``TrialFailed`` error at trial *k* on the first run only; trial 1
    fails (``TrialFailed``) in every run, so a failed trial is among those the rerun skips (and, under ``bayes``,
    replays: Optuna told it failed, as it was the first time). Under ``bayes`` the kill falls past the ten
    random start-up trials, where what Optuna suggests depends on every value told before."""
    _needs(method)
    block = METHODS[method]
    probe = Objective()
    _run(block, probe, _path(tmp_path / "probe"))
    failing = probe.calls[1]

    def fail(setting, index):
        return setting == failing

    whole = Objective(fail=fail)
    uninterrupted = _run(block, whole, _path(tmp_path / "whole"))

    path = _path(tmp_path / "killed")
    with pytest.raises(RuntimeError, match="killed"):
        _run(block, Objective(fail=fail, error_at=kill_at), path)
    assert len(_read(path)["visits"]) == kill_at

    rest = Objective(fail=fail)
    resumed = _run(block, rest, path)
    assert rest.calls == whole.calls[kill_at:], "the rerun skips the finished trials and continues the sequence"
    assert _comparable(_read(path)) == _comparable(_read(_path(tmp_path / "whole")))
    assert (resumed.chosen, resumed.chosen_trial, resumed.score, resumed.stopped_by, resumed.n_failed) == (
        uninterrupted.chosen, uninterrupted.chosen_trial, uninterrupted.score, uninterrupted.stopped_by,
        uninterrupted.n_failed)
    assert _tied(resumed.tied) == _tied(uninterrupted.tied)
    assert uninterrupted.n_failed == 1


@pytest.mark.parametrize("method, short_at", [("grid", 3), ("random", 2), ("bayes", 12)])
def test_a_trial_out_of_memory_pauses_the_search_recording_nothing_and_a_rerun_chooses_as_if_it_never_had(
        tmp_path, method, short_at):
    """The computer runs out of memory in trial *k* on the first run only: never a failed trial (a smaller machine
    would otherwise choose among fewer settings than a larger one). The search pauses there, its record holding the
    *k* trials before it and nothing of trial *k*; the same call again tries trial *k* and ends as the search that
    never ran out: the same choice, trial for trial."""
    _needs(method)
    block = METHODS[method]
    whole = Objective()
    uninterrupted = _run(block, whole, _path(tmp_path / "whole"))

    class ShortOfMemory(Objective):
        def __call__(self, setting, context):
            if len(self.calls) == short_at:
                raise MemoryError("Unable to allocate 2.00 GiB for an array")
            return super().__call__(setting, context)

    path = _path(tmp_path / "short")
    with pytest.raises(search.SearchOutOfMemory) as paused:
        _run(block, ShortOfMemory(), path)
    assert isinstance(paused.value, MemoryError), "a caller that knows no search reads it as out of memory"
    assert paused.value.trial == short_at and paused.value.n_visits == short_at
    assert "ran out of memory during trial" in str(paused.value) and "Nothing was recorded" in str(paused.value)
    record = _read(path)
    assert [v["trial"] for v in record["visits"]] == list(range(short_at)), "nothing recorded for the trial"
    assert all(v["status"] == "ok" for v in record["visits"]) and record["n_failed"] == 0
    assert record["stopped_by"] == "paused" and record["chosen"] is None

    rest = Objective()
    resumed = _run(block, rest, path)
    assert rest.calls == whole.calls[short_at:], "the rerun tries the trial again, then the rest"
    assert _comparable(_read(path)) == _comparable(_read(_path(tmp_path / "whole")))
    assert (resumed.chosen, resumed.chosen_trial, resumed.score, resumed.stopped_by, resumed.n_failed) == (
        uninterrupted.chosen, uninterrupted.chosen_trial, uninterrupted.score, uninterrupted.stopped_by, 0)


@pytest.mark.parametrize("method", ["grid", "random", "bayes"])
def test_a_finished_search_rerun_calls_nothing_and_gives_the_same_result(tmp_path, method):
    _needs(method)
    path = _path(tmp_path)
    first = _run(METHODS[method], Objective(), path)
    before = _comparable(_read(path))
    again = Objective()
    second = _run(METHODS[method], again, path)
    assert again.calls == []
    assert (second.chosen, second.chosen_trial, second.score, second.stopped_by, second.n_failed) == (
        first.chosen, first.chosen_trial, first.score, first.stopped_by, first.n_failed)
    assert _comparable(_read(path)) == before


@pytest.mark.parametrize("other", [
    {"block": {**GRID, "seed": 1}},
    {"block": {**GRID, "parameters": {**GRID["parameters"], "x": {"values": [0.1, 0.2]}}}},
    {"target": LOSS},
], ids=["another-seed", "another-space", "another-target"])
def test_a_record_of_another_search_is_refused_not_resumed(tmp_path, other):
    """A rerun skips the trials of *its* search; a record at the path holding another search or target is
    refused with the reason, before any trial, and left as it was."""
    path = _path(tmp_path)
    with pytest.raises(RuntimeError):
        _run(GRID, Objective(error_at=3), path)
    before = path.read_text(encoding="utf-8")
    objective = Objective()
    with pytest.raises(ValueError):
        _run(other.get("block", GRID), objective, path, target=other.get("target", AUROC))
    assert objective.calls == [] and path.read_text(encoding="utf-8") == before


def test_the_seed_passed_draws_ties_while_the_searchs_own_seed_decides_the_candidates(tmp_path):
    """Two seeds, two jobs: ``run_search``'s ``seed`` changes no candidate."""
    first, second = Objective(), Objective()
    _run(RANDOM, first, _path(tmp_path / "a"), seed=0)
    _run(RANDOM, second, _path(tmp_path / "b"), seed=7)
    assert first.calls == second.calls
    other = Objective()
    _run({**RANDOM, "seed": 4}, other, _path(tmp_path / "c"), seed=0)
    assert other.calls != first.calls
    assert all(math.isfinite(float(c["x"])) for c in first.calls)
