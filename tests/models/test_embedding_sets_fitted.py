"""Embedding sets whose embedder fits its input on people (PAT's per-minute z-score): one run per job.

A job's statistics are fitted on the people its first fit is fitted on, never on
people any choice in the job is made on, nor on those it predicts. On the fitted fake
(``tests.models.foundation._fake.FittedFakeEmbedder``, which records every statistics object it is given) and the
hourly kept-models root (``tests.models._kept_root``):

- **resolution**: one run per job, keyed by the round's ``outer``: ``task_fit`` under ``single_split``, an outer
  round's fit parts under ``nested_cv`` with ``inner: "holdout"`` and every part for its final round, everyone under
  ``descriptive``; the people the job chooses on and predicts never among them; refused at load, ``inner: "cv"`` and a
  ``bayes`` search under ``nested_cv`` (its final round would refit the outer rounds' select rounds on statistics
  fitted on every part); a split without task sets refused;
- **the job-level leakage test**: each job's fits read its own run, whose statistics were fitted on
  exactly its fit people (the stored table and what the fake was handed agree), under a grid, a random or a
  ``single_split`` bayes search, seeded rungs included; a permutation control reads its base rung's runs;
  ``kept.json`` names the kept job's run; the record keeps a fitted rung's inputs by round, and Results still reads
  it as a readout;
- **the plan**: the set's entry counts its runs, prices them all and refuses to fit until every one is complete; a
  pinned run of a fitted embedder, other people's statistics and a missing statistics table are each refused.
"""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from riseup.models import experiment as ex
from riseup.models.data import tabular
from riseup.models.foundation import cache
from riseup.models.io import runs
from riseup.models.tasks import support, units as task_units
from tests.models import _kept_root as kr
from tests.models.foundation import _fake

pytest.importorskip("sklearn")

SET = {"embedder": _fake.FITTED_KEY, "params": {"pooling": "summary"}, "channels": ["steps", "hr_avg"],
       "transforms": {"steps": "raw", "hr_avg": "raw"}}
GRID = {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.01, 1.0]}}}
RANDOM = {"method": "random", "seed": 0, "n_trials": 2,
          "parameters": {"C": {"distribution": "log_uniform_values", "min": 0.01, "max": 1.0}}}
BAYES = {"method": "bayes", "seed": 0, "n_trials": 2,
         "parameters": {"C": {"distribution": "log_uniform_values", "min": 0.01, "max": 1.0}}}
READOUT = {"model": "logreg", "sources": ["embeddings:fitted"], "search": GRID}
FLOOR = {"model": "dummy_prior", "sources": []}


@pytest.fixture(autouse=True)
def _registered(monkeypatch):
    _fake.register(monkeypatch)
    _fake.register_fitted(monkeypatch)


def _spec(directory, protocol="single_split", inner=None, *, rungs=None):
    return kr.spec(directory, protocol, inner, rungs=rungs or {"floor": dict(FLOOR), "probe": copy.deepcopy(READOUT)},
                   embedding_sets={"fitted": copy.deepcopy(SET)})


def _task(root, spec) -> support.TaskUnits:
    return support.build_task(root, dataclasses.replace(spec.task, matched=False))


def _people(units, mask) -> list[str]:
    return sorted(set(units.loc[mask, "participant_id"].astype(str)))


def _fit_and_other(units, protocol: str, outer, k: int) -> tuple[list[str], list[str]]:
    """The job's fit people and the people it chooses on or predicts, read from the units' own columns."""
    if protocol == "single_split":
        subset = units[task_units.TASK_SET_COLUMN]
        return _people(units, subset == "task_fit"), _people(units, subset != "task_fit")
    fold = units["outer_fold"]
    if outer == ex.FINAL_ROUND:
        return _people(units, fold.notna()), []
    held = [outer, (outer + 1) % k]
    return _people(units, ~fold.isin(held)), _people(units, fold.isin(held))


CASES = [("single_split", None), ("nested_cv", "holdout")]
#: The job-level leakage test's experiments: the protocols, each search the final round may read, seeds.
LEAK_CASES = [("single_split", None, GRID, None), ("nested_cv", "holdout", GRID, None),
              ("single_split", None, BAYES, None), ("nested_cv", "holdout", RANDOM, [0, 1])]


@pytest.mark.parametrize("protocol, inner", CASES)
def test_a_fitted_set_has_one_run_per_job_fitted_on_its_fit_people_only(tmp_path, protocol, inner):
    root = kr.write_root(tmp_path / "root")
    spec = ex.load_experiment(_spec(tmp_path, protocol, inner))
    task = _task(root, spec)
    resolved = ex.embedding_plans(root, spec, task=task)["fitted"]
    k = task.n_folds
    assert list(resolved) == ([0] if protocol == "single_split" else [*range(k), ex.FINAL_ROUND])
    for outer, planned in resolved.items():
        fit, other = _fit_and_other(task.units, protocol, outer, k)
        assert list(planned.fit_ids) == fit and not set(fit) & set(other), outer
        assert planned.spec.normalisation["standardisation"]["fitted_on"] == runs.people_fingerprint(fit)
        assert len(planned.grid) == len(cache.unit_grid(task.units))  # every window, under the job's statistics
    assert len({p.run_id for p in resolved.values()}) == len(resolved)


def test_inner_cv_a_nested_bayes_search_and_a_split_without_test_subsets_are_refused(tmp_path):
    root = kr.write_root(tmp_path / "root")
    with pytest.raises(ex.ExperimentError, match="every training person is a selection person in some inner round"):
        ex.load_experiment(_spec(tmp_path, "nested_cv", "cv"))
    bayes = {"floor": dict(FLOOR), "probe": {**copy.deepcopy(READOUT), "search": copy.deepcopy(BAYES)}}
    with pytest.raises(ex.ExperimentError, match=r"rung\(s\) \['probe'\] read an embedding set .* with a bayes search "
                                                 r"under nested_cv: its final round is one more search"):
        ex.load_experiment(_spec(tmp_path, "nested_cv", "holdout", rungs=bayes))
    ex.load_experiment(_spec(tmp_path, "single_split", rungs=bayes))  # no final round: nothing refitted on it
    unfitted = kr.spec(tmp_path, "nested_cv", "holdout", name="unfitted.json",
                       rungs={"probe": {**copy.deepcopy(READOUT), "search": copy.deepcopy(BAYES),
                                        "sources": ["embeddings:plain"]}},
                       embedding_sets={"plain": {**copy.deepcopy(SET), "embedder": _fake.KEY}})
    ex.load_experiment(unfitted)  # a set fitted on nobody: a bayes search under nested_cv as before
    single = ex.load_experiment(_spec(tmp_path, "single_split"))
    task = _task(root, single)
    bare = dataclasses.replace(task, units=task.units.drop(columns=[task_units.TASK_SET_COLUMN]))
    with pytest.raises(ex.ExperimentError, match="read from the split: the units carry no task sets"):
        ex.embedding_plans(root, single, task=bare)


@pytest.mark.parametrize("fitted_input, protocol, inner, search, expected", [
    ("per_position_zscore", "nested_cv", "cv", "grid", ex.FITTED_INPUT_INNER_CV),
    ("per_position_zscore", "nested_cv", "cv", "bayes", ex.FITTED_INPUT_INNER_CV),  # the inner rounds said first
    ("per_position_zscore", "nested_cv", "cv", None, ex.FITTED_INPUT_INNER_CV),
    ("per_position_zscore", "nested_cv", "holdout", "bayes", ex.FITTED_INPUT_NESTED_BAYES),
    ("per_position_zscore", "nested_cv", "holdout", "grid", None),
    ("per_position_zscore", "nested_cv", "holdout", "random", None),
    ("per_position_zscore", "nested_cv", None, "grid", None),  # not answered yet: nothing to refuse
    ("per_position_zscore", "single_split", None, "bayes", None),
    ("per_position_zscore", "descriptive", None, None, None),
    (None, "nested_cv", "cv", "bayes", None),  # nothing fitted on people: never refused
])
def test_the_one_rule_for_a_design_refusing_an_embedder_fitted_on_people(fitted_input, protocol, inner, search,
                                                                         expected):
    """``fitted_input_refusal``: pure, generic (any declared fitted input step), the loader's and the page's rule."""
    assert ex.fitted_input_refusal(fitted_input, protocol=protocol, inner=inner, search_method=search) == expected
    assert set(ex.FITTED_INPUT_REFUSALS) == {ex.FITTED_INPUT_INNER_CV, ex.FITTED_INPUT_NESTED_BAYES}


def test_the_loader_refuses_by_the_one_rule_in_its_own_words(tmp_path, monkeypatch):
    """The refusal under inner 'cv' is word for word as before the rule was lifted, and the loader asks the rule:
    with the rule answering nothing, the same spec loads."""
    kr.write_root(tmp_path / "root")
    spec = _spec(tmp_path, "nested_cv", "cv")
    with pytest.raises(ex.ExperimentError) as refused:
        ex.load_experiment(spec)
    assert str(refused.value).endswith(
        "rung(s) ['probe'] read an embedding set whose model is standardised with statistics fitted on the people a "
        "job is fitted on, never on people the job chooses on; under nested_cv with inner 'cv' every training person "
        "is a selection person in some inner round. Use inner 'holdout' or single_split")
    asked = []

    def nothing(fitted_input, **design):
        asked.append((fitted_input, design))
        return None

    monkeypatch.setattr(ex, "fitted_input_refusal", nothing)
    ex.load_experiment(spec)
    assert asked == [(_fake.FittedFakeEmbedder.FITTED_INPUT,
                      {"protocol": "nested_cv", "inner": "cv", "search_method": "grid"})]


def _compute_all(root, spec) -> dict:
    return {outer: cache.compute(planned, batch_size=16, progress=False)
            for outer, planned in ex.embedding_plans(root, spec)["fitted"].items()}


@pytest.mark.parametrize("protocol, inner, search, seeds", LEAK_CASES)
def test_each_job_reads_its_own_run_whose_statistics_saw_only_its_fit_people(tmp_path, protocol, inner, search, seeds):
    root = kr.write_root(tmp_path / "root")
    probe = {**copy.deepcopy(READOUT), "search": copy.deepcopy(search), **({"seeds": seeds} if seeds else {})}
    rungs = {"floor": dict(FLOOR), "probe": probe,
             "probe_permuted": {**copy.deepcopy(READOUT), "permute_targets": "persons"}}
    path = _spec(tmp_path, protocol, inner, rungs=rungs)
    spec = ex.load_experiment(path)
    task = _task(root, spec)
    manifests = _compute_all(root, spec)
    resolved = ex.embedding_plans(root, spec)["fitted"]
    # What the fake was handed is what each run stored, one per run.
    stored = {outer: runs.read_standardisation(root, planned.run_id) for outer, planned in resolved.items()}
    assert {s.digest() for s in _fake.SEEN} == {m["standardisation"]["digest"] for m in manifests.values()}
    for outer, planned in resolved.items():
        fit, _ = _fit_and_other(task.units, protocol, outer, task.n_folds)
        assert stored[outer]["n_people"].max() == len(fit) == manifests[outer]["standardisation"]["n_people"]
    assert kr.run_experiment(root, path) == 0
    # Every fit round of a rung reading the set names its own job's run, never another's; the control included.
    reading = [r for r in kr.tree(root) if any(
        e.get("source") == "embeddings:fitted" for e in r.manifest()["spec"]["inputs"] if isinstance(e, dict))]
    assert {r.model_of(["logreg", "dummy_prior"]) for r in reading} == {"logreg"} and len(reading) > len(resolved)
    for found in reading:
        manifest = found.manifest()
        (entry,) = [e for e in manifest["spec"]["inputs"] if e["source"] == "embeddings:fitted"]
        assert entry["embedding_run"] == resolved[manifest["outer"]].run_id, found.rel
    assert sorted(p.name for p in (root / "runs").glob("predict-*")) == sorted(p.run_id for p in resolved.values())
    (analysis_id,) = kr.analysis_ids(root)
    probe_name = "probe@seed0" if seeds else "probe"
    kept = json.loads((kr.kept_round(root, analysis_id, "probe").path / kr.KEPT_JSON).read_text(encoding="utf-8"))
    kept_job = 0 if protocol == "single_split" else ex.FINAL_ROUND
    assert kept["inputs"]["embedding_runs"] == {"fitted": resolved[kept_job].run_id}
    # The record keeps each round's inputs where they differ (one run per job), the single form otherwise.
    record = kr.record(root, analysis_id)
    recorded = record["inputs"][probe_name]
    if protocol == "single_split":
        assert isinstance(recorded, list) and recorded[0]["embedding_run"] == resolved[0].run_id
    else:
        assert sorted(recorded) == sorted(str(outer) for outer in resolved)
        assert {k: v[0]["embedding_run"] for k, v in recorded.items()} == {
            str(outer): planned.run_id for outer, planned in resolved.items()}
    assert record["inputs"]["floor"] == []  # a rung reading no fitted set: one form, as before
    from riseup.experiments import results as results_view

    assert results_view.readouts(record)[probe_name]["sets"] == ["fitted"]


def test_the_plan_counts_prices_and_waits_for_every_run(tmp_path):
    root = kr.write_root(tmp_path / "root")
    path = _spec(tmp_path, "nested_cv", "holdout")
    spec = ex.load_experiment(path)
    plan = ex.plan_experiment(root, spec)
    entry = plan.embeddings["fitted"]
    resolved = ex.embedding_plans(root, spec)["fitted"]
    assert entry["run_id"] is None and entry["n_runs"] == len(resolved) and entry["n_runs_complete"] == 0
    assert entry["state"] == "absent" and [r["outer"] for r in entry["runs"]] == list(resolved)
    assert entry["estimated_bytes"] == sum(p.estimated_bytes for p in resolved.values()) == \
        plan.priced["embeddings:fitted"]
    assert plan.embedding_runs_for(1) == {"fitted": resolved[1].run_id}
    from riseup.experiments import compose

    summary = compose.plan_summary(plan)
    assert json.dumps(summary["embeddings"]) and summary["embed_command"] == ex.EMBED_COMMAND.format(
        root=root, spec=path, sets="fitted")
    first = next(iter(resolved.values()))
    cache.compute(first, batch_size=16, progress=False)
    entry = ex.plan_experiment(root, spec).embeddings["fitted"]
    assert entry["n_runs_complete"] == 1 and entry["state"] == "absent" and entry["n_not_embeddable"] is None
    with pytest.raises(ex.ExperimentError, match=r"embedding set\(s\) fitted \(absent\) are not computed yet"):
        ex.run_experiment(ex.plan_experiment(root, spec))
    manifests = _compute_all(root, spec)
    entry = ex.plan_experiment(root, spec).embeddings["fitted"]
    assert entry["state"] == "complete" and entry["n_runs_complete"] == len(resolved)
    assert {m["n_not_embeddable"] for m in manifests.values()} == {entry["n_not_embeddable"]}


def test_a_pinned_fitted_run_other_peoples_statistics_and_a_missing_table_are_refused(tmp_path):
    root = kr.write_root(tmp_path / "root")
    spec = ex.load_experiment(_spec(tmp_path))
    manifests = _compute_all(root, spec)
    run_id = manifests[0]["run_id"]
    pinned = _spec(tmp_path, rungs={"probe": {"model": "logreg", "params": {"C": 1.0},
                                              "sources": [f"embeddings:{run_id}"]}})
    raw = json.loads(pinned.read_text(encoding="utf-8"))
    del raw["embedding_sets"]
    with pytest.raises(ex.ExperimentError, match="belongs to that job alone; name its embedding set"):
        ex.plan_experiment(root, ex.load_experiment(raw))
    planned = ex.embedding_plans(root, spec)["fitted"][0]
    check = dict(run_id=run_id, grid_hash=planned.spec.data["unit_grid"], n_windows=len(planned.grid),
                 filesystem=None)
    source = tabular.parse_source("embeddings:fitted")
    ex._check_embeddings(root, source, spec.task.unit,
                         fitted_on=planned.spec.normalisation["standardisation"]["fitted_on"], **check)
    with pytest.raises(ex.ExperimentError, match="holds input statistics fitted on other people"):
        ex._check_embeddings(root, source, spec.task.unit, fitted_on="0" * 16, **check)
    (root / "runs" / run_id / runs.STANDARDISATION_FILENAME).unlink()
    with pytest.raises(ex.ExperimentError, match="holds no input statistics"):
        ex._check_embeddings(root, source, spec.task.unit,
                             fitted_on=planned.spec.normalisation["standardisation"]["fitted_on"], **check)


def test_under_descriptive_the_statistics_are_fitted_on_everyone(tmp_path):
    root = kr.write_root(tmp_path / "root")
    spec = ex.load_experiment(_spec(tmp_path))
    task = _task(root, spec)
    described = dataclasses.replace(spec, protocol="descriptive", inner=None)
    (only,) = ex.embedding_plans(root, described, task=task)["fitted"].items()
    assert only[0] == 0 and list(only[1].fit_ids) == sorted(set(task.units["participant_id"].astype(str)))


def test_the_experiment_runner_says_a_fitted_sets_runs(tmp_path, capsys):
    root = kr.write_root(tmp_path / "root")
    path = _spec(tmp_path, "nested_cv", "holdout")
    n_runs = len(ex.embedding_plans(root, ex.load_experiment(path))["fitted"])
    assert kr.run_experiment(root, path, "--dry-run") == 0
    said = capsys.readouterr().out
    assert f"; {n_runs} runs, one per job, 0 complete (0/{n_runs} parts)" in said and "run None" not in said
