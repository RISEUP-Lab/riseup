"""On a root: each protocol planned and run, its fits counted, its refits checked bit for bit.

What it pins:

- **every round planned**: ``plan.rounds`` is ``rounds_for``'s, ``nested_cv``'s
  final round included, and each rung has one job per round, but a permutation
  control, which keeps no model and so has no final round;
- **the fit counts** (``ExperimentPlan.jobs["n_fits"]`` summed per rung; *T* trials,
  a rung with nothing to choose *T* = 1): ``single_split`` *T* + 1 (*T* without a
  refit); ``nested_cv`` with ``inner: "holdout"`` *K*(*T* + 1) + 1 (the final round one
  fit under grid, random or no search; *K*·*T* + 1 under ``bayes``); with ``inner:
  "cv"`` *K*((*K* − 1)*T* + 1) + (*K*·*T* + 1). A rung with nothing to choose still
  gets its selection score in every round, which costs its inner fits; a control's
  count has no final round's term;
- **refused at planning**: a ``tuned`` threshold under ``inner: "holdout"``, and
  ``nested_cv`` over a split drawn from fractions alone, which has no parts;
- **the units order**: rows reach a model in the units table's order, so a fixed learner's refit
  round -- ``hgb`` without early stopping, ``dummy_prior``, and ``dummy_random``'s
  draws (one per unit and seed, whatever the order) -- predicts exactly what a direct
  fit of the same people, taken in the units table's order, predicts: under ``nested_cv`` the people of every
  part but *k*, under ``single_split`` those of ``task_fit`` and ``task_select``;
- **the control**: ``permute_targets: "persons"`` permutes each person's class
  within the outer part (the task set under ``single_split``), drawn once per rung
  seed and the same in every round of the rung; under ``nested_cv`` the scored rows
  hold the evaluate parts only, each part once, and the control writes no final round
  and records none.

The root is written here (:func:`write_root`): two recording sessions per invented
person, of unequal lengths, so people hold unequal numbers of units, their per-person
weights are not all 1, and the order rows reach a model in moves a sum at its last bit
(checked by :func:`test_this_root_can_tell_the_units_order_from_parts_concatenated`).
Everything is invented: ids ``pr000``..., dates in 2031.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.models import experiment as ex
from riseup.models import fit, registry
from riseup.models.data import split_files, tabular
from riseup.models.tasks import units as task_units
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic
from tests.preprocessing.outcomes.test_split_files import write_split

pytest.importorskip("sklearn")

LABELLING = "mood"
SPLIT = "parts_v1"
#: One class per person (both sessions in one state), so a permutation control can run at any level.
TASK = {
    "task": "trait_supervised",
    "labelling": LABELLING,
    "level": "participant",
    "classes": {"unwell": ["unwell"], "well": ["well"]},
    "positive_class": "unwell",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": SPLIT,
    "representative": "all",
}
HGB = {"max_iter": 20, "early_stopping": False, "min_samples_leaf": 5}
#: A grid search file (``models/search.py``, W&B's syntax). Four candidates.
GRID = {"method": "grid", "seed": 0,
        "parameters": {"max_leaf_nodes": {"values": [3, 15]}, "learning_rate": {"values": [0.05, 0.3]}}}
#: Three trials of Optuna's TPE.
BAYES = {"method": "bayes", "seed": 0, "n_trials": 3,
         "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3}}}
TUNED = {"policy": "tuned", "objective": "youden"}
VARIANTS = [("single_split", None), ("nested_cv", "holdout"), ("nested_cv", "cv")]
KEY = ["participant_id", "window_start", "window_end"]
_PID = "participant_id"


def write_root(directory: pathlib.Path, *, n_parts: int, n_people: int = 48, seed: int = 0) -> pathlib.Path:
    """A root of ``n_people`` invented people in ``n_parts`` parts, with task sets from whole parts.

    Each person is ``unwell`` or ``well`` (alternately) in both of two sessions of
    7 to 39 days, months apart, starting on a day drawn across the year; the split
    deals the people to the parts within their class, and its task sets are the
    default mapping over the parts (part 0 evaluates, part 1 selects, the rest fit).
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Protocols fixture", "Acronym": "protocols_fixture", "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people = [], [], []
    for i in range(n_people):
        pid = f"pr{i:03d}"
        state = ("unwell", "well")[i % 2]
        first = pd.Timestamp("2031-01-05") + pd.Timedelta(int(rng.integers(0, 300)), "D")
        days_1, days_2 = (int(d) for d in rng.integers(7, 40, size=2))
        second = first + pd.Timedelta(days_1 + int(rng.integers(20, 60)), "D")
        sessions = [("ses-1", first, state, days_1), ("ses-2", second, state, days_2)]
        epochs.append(_episodic._epochs(pid, sessions, rng))
        for _, start, session_state, days in sessions:
            labels.append({"participant_id": pid, "label_start": start,
                           "label_end": start + pd.Timedelta(days - 1, "D"), "label_state": session_state})
        people.append({"participant_id": pid, "age": float(30 + i % 25), "sex": "F" if i % 2 else "M"})
    canonical.write_canonical_tables({"epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)},
                                     directory)
    (directory / "labels").mkdir()
    pd.DataFrame(labels).astype({"participant_id": "string", "label_state": "string",
                                 "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"}).to_parquet(
        directory / "labels" / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(people).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    ids = [p["participant_id"] for p in people]
    split = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string"),
        # Dealt within each class, so every part holds every class.
        "task_fold": pd.array([(i // 2) % n_parts for i in range(len(ids))], dtype="Int64"),
        "n_valid_days": pd.array([40] * len(ids), dtype="Int64"),
    })
    write_split(directory, split, name=SPLIT)
    split_files.add_subsets(directory, SPLIT)
    return directory


@pytest.fixture(scope="module")
def root3(tmp_path_factory):
    return write_root(tmp_path_factory.mktemp("protocols3") / "root", n_parts=3)


@pytest.fixture(scope="module")
def root4(tmp_path_factory):
    return write_root(tmp_path_factory.mktemp("protocols4") / "root", n_parts=4)


def _spec(directory, protocol, inner=None, *, rungs, task=None, name="experiment.json", threshold_policy=None,
          **fields) -> pathlib.Path:
    if inner is not None:
        fields["inner"] = inner
    return _episodic.experiment_spec(directory, rungs=rungs, protocol=protocol, task=dict(TASK if task is None else task),
                                     threshold_policy=threshold_policy, name=name, **fields)


def _plan(root, directory, protocol, inner=None, **kwargs):
    return ex.plan_experiment(root, ex.load_experiment(_spec(directory, protocol, inner, **kwargs)))


def _names_inner(message: str, inner: str) -> bool:
    return re.search(rf"inner\W{{1,6}}{inner}\b", message) is not None


def expected_fits(protocol: str, inner: str | None, k_parts: int, n_trials: int, *, refit: bool = True,
                  bayes: bool = False, control: bool = False) -> int:
    """The pinned counts. A permutation control (``control``) keeps no model, so under ``nested_cv`` it has no
    final round to count."""
    if protocol == "single_split":
        return n_trials + 1 if refit else n_trials
    if inner == "holdout":
        final = 0 if control else (k_parts * n_trials + 1 if bayes else 1)
        return k_parts * (n_trials + 1) + final
    final = 0 if control else k_parts * n_trials + 1
    return k_parts * ((k_parts - 1) * n_trials + 1) + final


def _fits_per_rung(plan) -> dict[str, int]:
    return {str(k): int(v) for k, v in plan.jobs.groupby("rung")["n_fits"].sum().items()}


# --- the plans: every round listed, the fits counted ---------------------------------------

#: Rung name -> (the rung, its trials T). ``stopping`` chooses its iteration count; ``control`` models nothing.
COUNTED = {
    "dummy": ({"model": "dummy_random", "seeds": [0, 1], "sources": []}, 1),
    "prior": ({"model": "dummy_prior", "sources": []}, 1),
    "fixed": ({"model": "hgb", "params": HGB, "sources": ["calendar"]}, 1),
    "stopping": ({"model": "hgb", "params": {"max_iter": 50, "early_stopping": True}, "sources": ["calendar"]}, 1),
    "grid": ({"model": "hgb", "params": HGB, "sources": ["calendar"], "search": GRID}, 4),
    "control": ({"model": "hgb", "params": HGB, "sources": ["calendar"], "permute_targets": "persons"}, 1),
}


def _expanded(name: str) -> list[str]:
    body, _ = COUNTED[name]
    return [f"{name}@seed{s}" for s in body["seeds"]] if "seeds" in body else [name]


@pytest.mark.parametrize("protocol, inner", VARIANTS, ids=lambda v: str(v))
@pytest.mark.parametrize("k_parts", [3, 4])
def test_every_round_is_planned_and_its_fits_counted(request, tmp_path, protocol, inner, k_parts):
    root = request.getfixturevalue(f"root{k_parts}")
    plan = _plan(root, tmp_path, protocol, inner, rungs={n: body for n, (body, _) in COUNTED.items()})
    assert plan.rounds == ex.rounds_for(protocol, k_parts, inner=inner)
    rows_per_rung = plan.jobs.groupby("rung").size().to_dict()
    expected_names = [r for name in COUNTED for r in _expanded(name)]
    assert sorted(rows_per_rung) == sorted(expected_names)
    # Every round a job, nested_cv's final round included (listed, hashed, counted), but for a permutation control:
    # the final round's one product is the kept model, and a control keeps none.
    controls = {r for name, (body, _) in COUNTED.items() if body.get("permute_targets") for r in _expanded(name)}
    finals = sum(r.outer == ex.FINAL_ROUND for r in plan.rounds)
    assert {rows_per_rung[r] for r in expected_names if r not in controls} == {len(plan.rounds)}
    assert {rows_per_rung[r] for r in controls} == {len(plan.rounds) - finals}
    fits = _fits_per_rung(plan)
    for name, (body, n_trials) in COUNTED.items():
        for rung in _expanded(name):
            assert fits[rung] == expected_fits(protocol, inner, k_parts, n_trials,
                                               control=bool(body.get("permute_targets"))), (rung, fits[rung])


@pytest.mark.parametrize("protocol, inner", VARIANTS, ids=lambda v: str(v))
def test_a_bayesian_search_is_counted_with_its_final_search(root3, tmp_path, protocol, inner):
    """Under inner holdout the final round of a ``bayes`` search is one more search, each trial fitted K times;
    under inner cv it is the inner scheme over all K parts, as for any search."""
    pytest.importorskip("optuna")
    rungs = {"bayes": {"model": "hgb", "params": HGB, "sources": ["calendar"], "search": BAYES}}
    plan = _plan(root3, tmp_path, protocol, inner, rungs=rungs)
    assert _fits_per_rung(plan)["bayes"] == expected_fits(protocol, inner, 3, 3, bayes=True)


def test_single_split_without_a_refit_fits_its_trials_only(root3, tmp_path):
    """Under a tuned threshold the chosen select round's model scores task_evaluate; no refit round."""
    rungs = {"fixed": COUNTED["fixed"][0], "grid": COUNTED["grid"][0]}
    plan = _plan(root3, tmp_path, "single_split", rungs=rungs, threshold_policy=TUNED)
    assert plan.spec.raw["refit"] is False
    assert _fits_per_rung(plan) == {"fixed": 1, "grid": 4}


def test_a_tuned_threshold_under_inner_holdout_is_refused_at_planning(root3, tmp_path):
    """The rounds would validate another procedure than the final refit; use inner cv."""
    rungs = {"fixed": COUNTED["fixed"][0]}
    with pytest.raises(ex.ExperimentError) as error:
        _plan(root3, tmp_path, "nested_cv", "holdout", rungs=rungs, threshold_policy=TUNED)
    message = str(error.value)
    assert "tuned" in message and _names_inner(message, "cv"), message
    # Its remedy plans, and refits.
    plan = _plan(root3, tmp_path, "nested_cv", "cv", rungs=rungs, threshold_policy=TUNED, name="cv.json")
    assert plan.spec.raw["refit"] is True


def _split_main(argv) -> int:
    from riseup.run import split as split_runner

    try:
        return split_runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def test_nested_cv_over_a_split_drawn_from_fractions_alone_is_refused_at_planning(tmp_path):
    """A split drawn from fractions alone has task sets and no parts, so only single_split reads it."""
    root = write_root(tmp_path / "root", n_parts=3)
    assert _split_main(["--data-root", root, "--name", "frac_v1", "--seed", 0,
                        "--fractions", "fit=0.5,select=0.25,evaluate=0.25"]) == 0
    task = {**TASK, "split": "frac_v1"}
    rungs = {"fixed": COUNTED["fixed"][0]}
    for inner in ("holdout", "cv"):
        with pytest.raises(ex.ExperimentError) as error:
            _plan(root, tmp_path, "nested_cv", inner, rungs=rungs, task=task, name=f"{inner}.json")
        message = str(error.value)
        assert re.search(r"\bparts?\b|task_fold|--n-folds", message), message
    plan = _plan(root, tmp_path, "single_split", rungs=rungs, task=task, name="single.json")
    assert len(plan.rounds) == 1 and plan.rounds[0].subsets == {
        "fit": "task_fit", "select": "task_select", "evaluate": "task_evaluate"}
    assert _fits_per_rung(plan) == {"fixed": 2}


# --- the dry run --------------------------------------------------------------------------


@pytest.mark.parametrize("protocol, inner", VARIANTS, ids=lambda v: str(v))
def test_the_dry_run_plans_each_protocol(root3, tmp_path, capsys, protocol, inner):
    from riseup.run import experiment as runner

    rungs = {"fixed": COUNTED["fixed"][0], "prior": COUNTED["prior"][0]}
    path = _spec(tmp_path, protocol, inner, rungs=rungs)
    assert runner.main(["--data-root", str(root3), "--experiment", str(path), "--dry-run"]) == 0
    assert protocol in capsys.readouterr().out


@pytest.mark.parametrize("old, replacement", [("holdout", "single_split"), ("cv", "nested_cv"),
                                              ("cv_tuned", "nested_cv"), ("nested", "nested_cv")])
def test_the_dry_run_refuses_a_retired_protocol_naming_its_replacement(root3, tmp_path, capsys, old, replacement):
    from riseup.run import experiment as runner

    path = _spec(tmp_path, old, rungs={"fixed": COUNTED["fixed"][0]})
    assert runner.main(["--data-root", str(root3), "--experiment", str(path), "--dry-run"]) not in (0, None)
    assert replacement in capsys.readouterr().err


# --- the runs: the units order and the control, bit for bit -----------------------------------

#: Rung name -> (model, params, seed) for the direct fits; the experiment's seed is 0.
RUN_RUNGS = {
    "dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
    "prior": {"model": "dummy_prior", "sources": []},
    "classical": {"model": "hgb", "params": HGB, "sources": ["calendar"]},
    "classical_permuted": {"model": "hgb", "params": HGB, "sources": ["calendar"], "permute_targets": "persons",
                           "seeds": [0, 1]},
}
FIXED = {"dummy@seed0": ("dummy_random", {}, 0), "prior": ("dummy_prior", {}, 0), "classical": ("hgb", HGB, 0)}
CONTROLS = {"classical_permuted@seed0": ("hgb", HGB, 0), "classical_permuted@seed1": ("hgb", HGB, 1)}


@dataclasses.dataclass
class Ran:
    protocol: str
    inner: str | None
    plan: ex.ExperimentPlan
    outcome: ex.ExperimentOutcome
    units: pd.DataFrame
    inputs: tabular.TableInputs

    @property
    def part_column(self) -> str:
        """Where a control's classes are permuted: the task set under single_split, else the outer part."""
        return task_units.TASK_SET_COLUMN if self.protocol == "single_split" else "outer_fold"

    def rounds(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each outer round's (people fitted on by its refit, people it scores), as masks over the units table."""
        if self.protocol == "single_split":
            subset = self.units[task_units.TASK_SET_COLUMN].astype(str).to_numpy()
            return [(np.isin(subset, ["task_fit", "task_select"]), subset == "task_evaluate")]
        part = self.units["outer_fold"].astype("int64").to_numpy()
        k_parts = int(part.max()) + 1
        return [(part != k, part == k) for k in range(k_parts)]


@pytest.fixture(scope="module", params=VARIANTS, ids=lambda v: f"{v[0]}-{v[1]}")
def ran(request, root3, tmp_path_factory):
    """One experiment per protocol on ``root3``, run with its rows left unit-level (one value per unit)."""
    protocol, inner = request.param
    directory = tmp_path_factory.mktemp(f"run-{protocol}-{inner}")
    plan = ex.plan_experiment(root3, ex.load_experiment(_spec(directory, protocol, inner, rungs=RUN_RUNGS)))
    real = ex.run_experiment

    def unreduced(plan, **kwargs):
        kwargs["reduce_rows"] = None
        return real(plan, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ex, "run_experiment", unreduced)
        outcome = experiments.run_rounds(plan, progress=False)
    assert outcome.rows["window_start"].notna().all(), "the rows reached this test reduced over units"
    units = plan.task_units.units.reset_index(drop=True)
    inputs = tabular.assemble(units[list(task_units.OBSERVATION_COLUMNS)], ["calendar"], root3,
                              unit=plan.spec.task.unit)
    return Ran(protocol, inner, plan, outcome, units, inputs)


def _direct(ran: Ran, table: pd.DataFrame, model: str, params: dict, seed: int, fit_mask, predict_mask) -> pd.DataFrame:
    """A registered model fitted directly on ``table``'s rows under ``fit_mask``, in the units table's order."""
    task = ran.plan.spec.task
    fitted, scored = table.loc[fit_mask], table.loc[predict_mask]
    estimator = registry.MODELS.build(model, **fit.resolve_params(model, params))
    estimator.fit(ran.inputs.take(fitted), fit.class_indices(fitted["target"], task.class_names, task.positive_class),
                  fit.person_weights(fitted[_PID], ran.plan.spec.weighting), n_classes=len(task.class_names),
                  seed=seed)
    # The units' key: the random floor scores each unit by it.
    proba = estimator.predict_proba(ran.inputs.take(scored), keys=scored[KEY].reset_index(drop=True))
    return scored[KEY].reset_index(drop=True).astype({_PID: str}).assign(
        expected=proba[:, 1], expected_target=scored["target"].astype(str).to_numpy())


def _assert_equal(rows: pd.DataFrame, rung: str, expected: pd.DataFrame) -> pd.DataFrame:
    got = rows.loc[((rows["rung"] == rung) & (rows["analysis"] == "unmatched")).to_numpy(dtype=bool)]
    got = got[KEY + ["fold", "target", "value"]].astype({_PID: str}).reset_index(drop=True)
    joined = expected.merge(got, on=KEY, how="outer", indicator=True, validate="one_to_one")
    assert (joined["_merge"] == "both").all(), (rung, joined["_merge"].value_counts().to_dict())
    value, wanted = joined["value"].to_numpy(dtype="float64"), joined["expected"].to_numpy(dtype="float64")
    assert np.array_equal(value, wanted), (rung, float(np.max(np.abs(value - wanted))))
    return joined


def test_this_root_can_tell_the_units_order_from_parts_concatenated(ran):
    """The fixture's guard: fitted on the same people with their rows concatenated part by part, dummy_prior's
    base rate or hgb's scores move at their last bit in some round, so the equalities below would see a refit
    that broke the units order."""
    by_part = ran.units.sort_values(ran.part_column, kind="stable")
    moved = []
    for fit_mask, predict_mask in ran.rounds():
        for rung in ("prior", "classical"):
            model, params, seed = FIXED[rung]
            in_order = _direct(ran, ran.units, model, params, seed, fit_mask, predict_mask)
            concatenated = _direct(ran, by_part, model, params, seed, fit_mask[by_part.index],
                                   predict_mask[by_part.index])
            both = in_order.merge(concatenated, on=KEY, suffixes=("", "_concatenated"), validate="one_to_one")
            moved.append(not np.array_equal(both["expected"].to_numpy(), both["expected_concatenated"].to_numpy()))
    assert any(moved)


@pytest.mark.parametrize("rung", sorted(FIXED))
def test_a_fixed_learners_refit_equals_a_direct_fit_of_the_same_people_in_the_units_order(ran, rung):
    """Under nested_cv the round scoring part k is fitted on every other part
    (with inner holdout too: its select part joins its fit parts in the refit); under single_split on
    task_fit and task_select. Rows reach the model in the units table's order, so the values are equal bit for bit."""
    model, params, seed = FIXED[rung]
    expected = pd.concat([_direct(ran, ran.units, model, params, seed, fit_mask, predict_mask)
                          for fit_mask, predict_mask in ran.rounds()], ignore_index=True)
    _assert_equal(ran.outcome.rows, rung, expected)


def test_the_control_is_permuted_once_per_seed_within_the_outer_part(ran):
    """Each person's class permuted among the people of their outer part (task set under single_split),
    drawn once with the rung's seed, the same draw in every round: so every round's refit equals a direct fit
    on one permuted units table, and the rows are scored on its targets."""
    drawn = {}
    for rung, (model, params, seed) in CONTROLS.items():
        permuted = ex.permute_targets(ran.units, seed=seed, within=ran.part_column)
        expected = pd.concat([_direct(ran, permuted, model, params, seed, fit_mask, predict_mask)
                              for fit_mask, predict_mask in ran.rounds()], ignore_index=True)
        joined = _assert_equal(ran.outcome.rows, rung, expected)
        assert (joined["target"].astype(str) == joined["expected_target"]).all(), rung
        drawn[rung] = permuted["target"].astype(str).to_numpy()
    first, second = drawn.values()
    assert not np.array_equal(first, second), "two seeds, two draws"


def test_under_nested_cv_the_rows_hold_each_evaluate_part_once(ran):
    """The scored rows are the evaluate parts only, each unit once, in the round that held its part out."""
    if ran.protocol != "nested_cv":
        pytest.skip("nested_cv only")
    part_of = ran.units[KEY].astype({_PID: str}).assign(part=ran.units["outer_fold"].astype("int64").to_numpy())
    for rung in [*FIXED, *CONTROLS]:
        rows = ran.outcome.rows
        mine = rows.loc[((rows["rung"] == rung) & (rows["analysis"] == "unmatched")).to_numpy(dtype=bool)]
        mine = mine[KEY + ["fold"]].astype({_PID: str})
        joined = part_of.merge(mine, on=KEY, how="outer", indicator=True, validate="one_to_one")
        assert (joined["_merge"] == "both").all(), rung
        assert (joined["fold"].astype(int) == joined["part"]).all(), rung


def test_under_nested_cv_a_control_fits_and_records_no_final_round(ran, root3):
    """A permutation control keeps no model, and nested_cv's final round's one product is the kept model: the
    control's record holds its outer rounds only, its learner's directory holds no round without an outer label (the
    final round's, and its own inner rounds'), and leaderboard (b) reads no final setting for it. A real rung keeps
    its final round."""
    if ran.protocol != "nested_cv":
        pytest.skip("nested_cv only")
    from riseup.analysis import leaderboard
    from riseup.models.io import runs

    record = ran.outcome.record
    n_outer = sum(r.outer != ex.FINAL_ROUND for r in ran.plan.rounds)
    for rung in CONTROLS:
        outers = [str(entry["outer"]) for entry in record["runs"][rung]]
        assert ex.FINAL_ROUND not in outers and len(outers) == n_outer, (rung, outers)
        assert leaderboard._final_setting(record, rung) == (None, None)
        learner = runs.level_dirs(root3, record["runs"][rung][0]["run_id"])["learner"]
        unlabelled = sorted(path.name for path in pathlib.Path(learner).glob("setting-*/round-*")
                            if not re.match(r"round-o\d+-", path.name))
        assert unlabelled == [], (rung, unlabelled)
    for rung in FIXED:
        assert ex.FINAL_ROUND in [str(entry["outer"]) for entry in record["runs"][rung]], rung


def test_under_single_split_test_select_is_scored_by_the_select_rounds_model(ran):
    """On the selection side, each rung fitted on task_fit scores task_select."""
    if ran.protocol != "single_split":
        pytest.skip("single_split only")
    subset = ran.units[task_units.TASK_SET_COLUMN].astype(str).to_numpy()
    fit_mask, predict_mask = subset == "task_fit", subset == "task_select"
    for rung, (model, params, seed) in FIXED.items():
        expected = _direct(ran, ran.units, model, params, seed, fit_mask, predict_mask)
        _assert_equal(ran.outcome.selection.rows, rung, expected)
    for rung, (model, params, seed) in CONTROLS.items():
        permuted = ex.permute_targets(ran.units, seed=seed, within=task_units.TASK_SET_COLUMN)
        expected = _direct(ran, permuted, model, params, seed, fit_mask, predict_mask)
        _assert_equal(ran.outcome.selection.rows, rung, expected)


# --- a task class absent from a part is the experiment's refusal, not the splitter's --------------------------


def _four_part_split_with_a_scarce_class(root: pathlib.Path, name: str) -> None:
    """A second split over ``root``'s people, four parts, the ``unwell`` class dealt to parts 0-2 only (fewer
    holders than parts for a task that maps it to a class of its own), ``well`` to every part."""
    people = pd.read_parquet(root / "participants.parquet")["participant_id"].astype(str).tolist()
    unwell = [p for i, p in enumerate(people) if i % 2 == 0]
    well = [p for i, p in enumerate(people) if i % 2 == 1]
    part = {p: (unwell.index(p) % 3 if p in unwell else well.index(p) % 4) for p in people}
    split = pd.DataFrame({
        "participant_id": pd.array(people, dtype="string"),
        "status": pd.array(["included"] * len(people), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(people), dtype="string"),
        "task_fold": pd.array([part[p] for p in people], dtype="Int64"),
        "n_valid_days": pd.array([40] * len(people), dtype="Int64"),
    })
    write_split(root, split, name=name)
    split_files.add_subsets(root, name)


def test_a_class_absent_from_a_part_is_refused_at_planning_under_nested_cv_naming_the_class_and_the_parts(
        tmp_path, capsys):
    """The splitter balances on a labelling's states and cannot know a task's classes, so it only warns where a
    state has fewer holders than parts; the experiment's planning refuses a nested_cv whose class has no unit in
    some part, naming the class and the parts, in --dry-run too. The same split runs
    under single_split when every task set holds every class (the subset check)."""
    from riseup.run import experiment as runner

    root = write_root(tmp_path / "root", n_parts=3)
    _four_part_split_with_a_scarce_class(root, "scarce_v1")
    task = {**TASK, "split": "scarce_v1"}
    rungs = {"fixed": COUNTED["fixed"][0]}
    for inner in ("holdout", "cv"):
        with pytest.raises(ex.ExperimentError) as error:
            _plan(root, tmp_path, "nested_cv", inner, rungs=rungs, task=task, name=f"{inner}.json")
        message = str(error.value)
        assert "unwell" in message and re.search(r"\b(part|fold) 3\b", message), message
    path = _spec(tmp_path, "nested_cv", "holdout", rungs=rungs, task=task, name="dry.json")
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "unwell" in err and "REFUSED" in err
    # The subsets (part 0 evaluates, 1 selects, parts 2-3 fit) each hold both classes: single_split plans.
    plan = _plan(root, tmp_path, "single_split", rungs=rungs, task=task, name="single.json")
    assert len(plan.rounds) == 1 and _fits_per_rung(plan) == {"fixed": 2}


def test_a_class_absent_from_a_part_of_the_matched_units_only_is_refused_at_planning_under_nested_cv():
    """The per-part check runs on the matched units too. Every class in every part of
    the unmatched units, one class missing from part 1 inside the matched sets: refused naming the class, the
    part and the remedy (drop 'matched'); without the matched units it plans."""
    import types

    def frame(rows):
        return pd.DataFrame(rows, columns=[_PID, "outer_fold", "target"]).astype({"outer_fold": "Int64"})

    people = [("a", 0, "unwell"), ("b", 0, "well"), ("c", 1, "unwell"), ("d", 1, "well"), ("e", 2, "unwell"),
              ("f", 2, "well")]
    unmatched = types.SimpleNamespace(units=frame(people), n_folds=3, split_record=None, mixed_participants_excluded=None)
    spec = ex.load_experiment({
        "task": dict(TASK), "protocol": "nested_cv", "inner": "holdout", "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"fixed": COUNTED["fixed"][0]}, "selection": {"metric": "auroc", "level": "person"},
        "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0}, "seed": 0})
    ex._check_nested_cv(unmatched, spec, matched=None)
    in_sets = types.SimpleNamespace(units=frame([r for r in people if r != ("c", 1, "unwell")]))
    with pytest.raises(ex.ExperimentError) as error:
        ex._check_nested_cv(unmatched, spec, matched=in_sets)
    message = str(error.value)
    assert "unwell" in message and "part 1" in message and "matched" in message, message
    ex._check_nested_cv(unmatched, spec, matched=types.SimpleNamespace(units=frame(people)))


@pytest.mark.parametrize("protocol, inner", VARIANTS, ids=lambda v: str(v))
def test_a_person_both_fitted_and_scored_in_an_outer_round_is_refused_before_the_fit(root3, tmp_path, monkeypatch,
                                                                                      protocol, inner):
    """A direct check, person by person, that no outer round fits (or chooses) on a
    person it scores. The split's gate rules it out, so the units are corrupted here after planning: one
    unit of a person scored in the first round is moved into a part (or task set) that round fits on.
    Refused before any fit, naming the round; the twin is the second line of defence, not the only one."""
    plan = _plan(root3, tmp_path, protocol, inner, rungs={"prior": COUNTED["prior"][0]})
    units = plan.task_units.units.reset_index(drop=True).copy()
    first = plan.rounds[0]
    if protocol == "single_split":
        column, scored, fitted = task_units.TASK_SET_COLUMN, first.subsets["evaluate"], first.subsets["fit"]
    else:
        column, scored, fitted = "outer_fold", first.evaluate_part, first.fit_parts[0]
    counts = units.loc[units[column] == scored, _PID].value_counts()
    person = counts.index[counts >= 2][0]  # still scored in the round, by their other units
    moved = units.index[units[_PID] == person][0]
    units.loc[moved, column] = fitted
    corrupted = dataclasses.replace(plan, task_units=dataclasses.replace(plan.task_units, units=units))

    def no_fit(*args, **kwargs):
        raise AssertionError("a round was fitted")

    monkeypatch.setattr(fit, "fit", no_fit)
    with pytest.raises(ValueError, match="both fitted and scored") as error:
        ex.run_experiment(corrupted, progress=False)
    assert "1 participant" in str(error.value)


@pytest.mark.parametrize("protocol, inner", VARIANTS, ids=lambda v: str(v))
def test_the_run_permutes_a_control_within_the_column_its_plan_decided(root3, tmp_path, monkeypatch, protocol,
                                                                         inner):
    """The column a control's classes are permuted within is
    decided once, at planning, and hashed into the control's run ids (``RunSpec.permute_within``); the run reads
    that value and never decides it again. The plan's value is replaced here by a marker no rule could derive,
    and the draw is stopped as soon as the run asks for it: it must ask within the marker."""
    plan = _plan(root3, tmp_path, protocol, inner, rungs={"control": COUNTED["control"][0]})
    decided = {spec.permute_within for spec in plan.run_specs.values()}
    assert decided == {task_units.TASK_SET_COLUMN if protocol == "single_split" else "outer_fold"}
    marker = "the_plans_column"
    replaced = dataclasses.replace(plan, run_specs={key: dataclasses.replace(spec, permute_within=marker)
                                                    for key, spec in plan.run_specs.items()})
    asked = []

    class Drawn(Exception):
        pass

    def draw(units, *, seed, within, target_kind="classes", level=None):
        asked.append(within)
        raise Drawn

    def no_fit(*args, **kwargs):
        raise AssertionError("a round was fitted before its control's draw")

    monkeypatch.setattr(ex, "permute_targets", draw)
    monkeypatch.setattr(fit, "fit", no_fit)
    with pytest.raises(Drawn):
        ex.run_experiment(replaced, progress=False)
    assert asked == [marker]
