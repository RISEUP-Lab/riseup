"""Embedding sets: declared in the experiment spec, resolved to their runs at planning, checked, read by a readout.

On the weight-free embedder (``tests.models.foundation._fake``) and the hourly kept-models root
(``tests.models._kept_root``: 7-day windows of hourly ``steps`` and ``hr_avg``, 168 slots per channel):

- **at load** (no root): each field required, unknown fields refused; an embedder outside the catalogue, a
  missing or extra setting, a missing or misbound transform, a set named like a run id, a set no rung reads and a
  rung reading an undeclared set, each refused; ``--rungs`` drops the sets its rungs do not read; a spec with no set
  records none; a novelty spec refuses the field; a window longer than the embedder reads is refused in
  ``base.series_length_problem``'s one wording; the set is recorded as the file holds it;
- **resolution**: ``embedding_plans`` is ``cache.plan`` over the unmatched units; a matched task resolves to the same
  run; the run id moves with the canonical build and the unit length, not with the selection metric or the grid;
- **plan and run**: a set not computed is planned and priced (``cache.price``) and refused at fitting, naming the
  command; computed, the readout runs under ``nested_cv`` (``holdout``, ``cv``) and ``single_split``, a permutation
  control reading the same run; a rebuild resolves to a new run and a new experiment id;
- **``_check_embeddings``**: a half-finished run, a missing part, other windows, another count, each refused.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import pathlib

import pytest

from riseup.models import experiment as ex
from riseup.models.data import tabular
from riseup.models.foundation import cache
from riseup.models.io import runs
from tests.models import _kept_root as kr
from tests.models.foundation import _fake

pytest.importorskip("sklearn")

SET = {"embedder": _fake.KEY, "params": {"pooling": "summary"}, "channels": ["steps", "hr_avg"],
       "transforms": {"steps": "raw", "hr_avg": "raw"}}
READOUT = {"model": "logreg", "sources": ["embeddings:fake"],
           "search": {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.01, 1.0]}}}}
FLOOR = {"model": "dummy_prior", "sources": []}


@pytest.fixture(autouse=True)
def _registered(monkeypatch):
    _fake.register(monkeypatch)


def _raw(**changes) -> dict:
    raw = {"task": dict(kr.TASK), "protocol": "single_split", "weighting": "per_person",
           "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
           "rungs": {"floor": dict(FLOOR), "probe": copy.deepcopy(READOUT)},
           "selection": {"metric": "auroc", "level": "participant"},
           "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 5, "seed": 0}, "seed": 0,
           "embedding_sets": {"fake": copy.deepcopy(SET)}}
    raw.update(changes)
    return raw


def _with_set(**fields) -> dict:
    body = copy.deepcopy(SET)
    for key, value in fields.items():
        if value is None:
            body.pop(key)
        else:
            body[key] = value
    return _raw(embedding_sets={"fake": body})


# --- at load --------------------------------------------------------------------------------------------------


def test_a_set_is_read_through_its_source_and_recorded_as_the_file_holds_it():
    spec = ex.load_experiment(_raw(), overrides=["embedding_sets.fake.transforms.steps=log1p"])
    body = spec.embedding_sets["fake"]
    assert body == ex.EmbeddingSet(name="fake", embedder=_fake.KEY, params=(("pooling", "summary"),),
                                   channels=("steps", "hr_avg"), transforms=(("steps", "log1p"), ("hr_avg", "raw")))
    assert spec.raw["embedding_sets"] == {"fake": {**SET, "transforms": {"steps": "log1p", "hr_avg": "raw"}}}
    assert body.record() == {"embedder": _fake.KEY, "params": {"pooling": "summary"},
                             "channels": ["steps", "hr_avg"], "transforms": {"steps": "log1p", "hr_avg": "raw"}}


@pytest.mark.parametrize("field", ["embedder", "params", "channels", "transforms"])
def test_every_field_of_a_set_is_required(field):
    with pytest.raises(ex.ExperimentError, match=rf"is missing \['{field}'\].*none has a default"):
        ex.load_experiment(_with_set(**{field: None}))


@pytest.mark.parametrize("changes, refused", [
    ({"window": 7}, r"unknown field\(s\) \['window'\]"),
    ({"embedder": "gpt_tiny"}, "unknown embedder 'gpt_tiny'"),
    ({"params": {}}, r"takes exactly \['pooling'\].*\['pooling'\] missing"),
    ({"params": {"pooling": "summary", "gap_fill": "linear"}}, r"not \['gap_fill'\]"),
    ({"params": {"pooling": "max"}}, "pooling must be one of"),
    ({"channels": []}, "at least one channel"),
    ({"channels": ["steps", "steps"], "transforms": {"steps": "raw"}}, "none twice"),
    ({"transforms": {"steps": "raw"}}, "exactly one transform per channel"),
    ({"transforms": {"steps": "raw", "hr_avg": "log1p"}}, "log1p"),
])
def test_what_a_set_gets_wrong_is_refused_naming_it(changes, refused):
    with pytest.raises(ex.ExperimentError, match=refused):
        ex.load_experiment(_with_set(**changes))


def test_a_set_named_like_a_run_id_is_refused():
    name = "predict-0123456789abcdef"
    raw = _raw(embedding_sets={name: copy.deepcopy(SET)})
    raw["rungs"]["probe"]["sources"] = [f"embeddings:{name}"]
    with pytest.raises(ex.ExperimentError, match="has the form of a run id"):
        ex.load_experiment(raw)


def test_an_unread_set_and_an_undeclared_one_are_refused_on_the_whole_spec():
    with pytest.raises(ex.ExperimentError, match=r"embedding set\(s\) \['other'\] are read by no rung"):
        ex.load_experiment(_raw(embedding_sets={"fake": copy.deepcopy(SET), "other": copy.deepcopy(SET)}))
    with pytest.raises(ex.ExperimentError, match="read embeddings:fake, which embedding_sets does not declare"):
        ex.load_experiment(_raw(embedding_sets={}))
    # Checked before --rungs drops the rung that reads it: a subset never hides a spec's mistake.
    with pytest.raises(ex.ExperimentError, match="are read by no rung"):
        ex.load_experiment(_raw(embedding_sets={"fake": copy.deepcopy(SET), "other": copy.deepcopy(SET)}),
                           only_rungs=["floor"])


def test_rungs_drops_the_sets_its_rungs_do_not_read_and_a_spec_without_one_records_none():
    subset = ex.load_experiment(_raw(), only_rungs=["floor"])
    assert subset.embedding_sets == {} and "embedding_sets" not in subset.raw
    plain = _raw(rungs={"floor": dict(FLOOR)})
    del plain["embedding_sets"]
    assert "embedding_sets" not in ex.load_experiment(plain).raw
    assert subset.raw == ex.load_experiment(plain).raw  # the same question: the same identity


def test_a_pinned_run_id_needs_no_declaration():
    raw = _raw(rungs={"floor": dict(FLOOR), "probe": {"model": "logreg", "params": {"C": 1.0},
                                                       "sources": ["embeddings:predict-0123456789abcdef"]}})
    del raw["embedding_sets"]
    spec = ex.load_experiment(raw)
    assert spec.embedding_sets == {} and "embedding_sets" not in spec.raw


def test_a_window_longer_than_the_embedder_reads_is_refused_in_the_one_wording():
    task = {**kr.TASK, "unit": {"epoch_length_s": 3600, "length": 31, "step_size": 31, "max_gap_days": 1}}
    with pytest.raises(ex.ExperimentError, match=r"fake_embedder reads at most 720 slots per channel; a window of "
                                                 r"31 days x 24 slots is 744"):
        ex.load_experiment(_raw(task=task))


def test_a_novelty_experiment_refuses_embedding_sets():
    from tests.models.novelty.test_experiment_spec import SPEC

    raw = copy.deepcopy(SPEC)
    raw["embedding_sets"] = {"fake": copy.deepcopy(SET)}
    with pytest.raises(ex.ExperimentError, match="embedding_sets is refused for a novelty experiment: a stream model "
                                                 "reads the streamed day only"):
        ex.load_experiment(raw)


def test_the_spec_file_it_was_read_from_is_kept_absolute_and_outside_the_identity(tmp_path, monkeypatch):
    path = tmp_path / "e.json"
    path.write_text(json.dumps(_raw()), encoding="utf-8", newline="\n")
    spec = ex.load_experiment(path)
    assert spec.path == str(path.resolve()) and str(path) not in json.dumps(spec.raw)
    monkeypatch.chdir(tmp_path)
    relative = ex.load_experiment("e.json")  # a relative --experiment: the command names the file from anywhere
    assert relative.path == str(path.resolve()) and relative.raw == spec.raw
    assert ex.load_experiment(_raw()).path is None


def test_an_embeddings_source_resolves_through_its_set_or_reads_a_pinned_run():
    pinned = "predict-0123456789abcdef"
    assert tabular.embedding_run_of(tabular.parse_source("embeddings:fake"), {"fake": pinned}) == pinned
    assert tabular.embedding_run_of(tabular.parse_source(f"embeddings:{pinned}"), None) == pinned
    with pytest.raises(ValueError, match="names set 'other', which embedding_runs does not resolve"):
        tabular.embedding_run_of(tabular.parse_source("embeddings:other"), {"fake": pinned})


# --- resolution on a root -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> pathlib.Path:
    return kr.write_root(tmp_path_factory.mktemp("sets") / "root")


def _task(root, spec):
    from riseup.models.tasks import support

    return support.build_task(root, dataclasses.replace(spec.task, matched=False))


def test_a_set_resolves_to_cache_plan_over_the_unmatched_units(root):
    spec = ex.load_experiment(_raw())
    resolved = ex.embedding_plans(root, spec)
    direct = cache.plan(root, _task(root, spec).units, embedder=_fake.KEY, params={"pooling": "summary"},
                        channels=["steps", "hr_avg"], epoch_length_s=3600,
                        transforms={"steps": "raw", "hr_avg": "raw"})
    assert resolved["fake"][None].run_id == direct.run_id
    matched = dataclasses.replace(spec, task=dataclasses.replace(spec.task, matched=True))
    assert ex.embedding_plans(root, matched)["fake"][None].run_id == direct.run_id


def test_the_run_moves_with_the_build_and_the_windows_never_with_a_choice(root):
    spec = ex.load_experiment(_raw())
    base = ex.embedding_plans(root, spec)["fake"][None].run_id
    other_metric = ex.load_experiment(_raw(selection={"metric": "brier", "level": "participant"}))
    other_grid = _raw()
    other_grid["rungs"]["probe"]["search"]["parameters"]["C"]["values"] = [10.0]
    assert ex.embedding_plans(root, other_metric)["fake"][None].run_id == base
    assert ex.embedding_plans(root, ex.load_experiment(other_grid))["fake"][None].run_id == base
    longer = {**kr.TASK, "unit": {"epoch_length_s": 3600, "length": 14, "step_size": 14, "max_gap_days": 1}}
    assert ex.embedding_plans(root, ex.load_experiment(_raw(task=longer)))["fake"][None].run_id != base
    try:
        kr.set_build(root, "a" * 32)
        rebuilt = ex.embedding_plans(root, spec)["fake"][None].run_id
        kr.set_build(root, "b" * 32)
        assert rebuilt != base and ex.embedding_plans(root, spec)["fake"][None].run_id not in (base, rebuilt)
    finally:
        kr.set_build(root, None)
    assert ex.embedding_plans(root, spec)["fake"][None].run_id == base  # no build record: unknown, never out of date


def test_a_channel_the_root_cannot_give_is_refused_before_anything_is_priced(root):
    spec = ex.load_experiment(_with_set(channels=["steps", "eda_scl_mean"],
                                        transforms={"steps": "raw", "eda_scl_mean": "raw"}))
    with pytest.raises(ex.ExperimentError, match=r"embedding set 'fake' reads channel\(s\) \['eda_scl_mean'\]"):
        ex.embedding_plans(root, spec)


# --- plan, refusal, compute, fit ----------------------------------------------------------------------------


def _spec_file(directory: pathlib.Path, protocol: str = "single_split", inner: str | None = None, *,
               rungs: dict | None = None, name: str = "experiment.json") -> pathlib.Path:
    return kr.spec(directory, protocol, inner, rungs=rungs or {"floor": dict(FLOOR), "probe": copy.deepcopy(READOUT)},
                   name=name, embedding_sets={"fake": copy.deepcopy(SET)})


def _compute(root, spec) -> dict:
    planned = ex.embedding_plans(root, spec)["fake"][None]
    return cache.compute(planned, batch_size=16, progress=False)


def test_a_set_not_computed_is_planned_priced_and_refused_at_fitting_naming_the_command(tmp_path):
    root = kr.write_root(tmp_path / "root")
    path = _spec_file(tmp_path)
    spec = ex.load_experiment(path)
    plan = ex.plan_experiment(root, spec)
    entry = plan.embeddings["fake"]
    assert entry["state"] == "absent" and entry["n_parts_done"] == 0 and entry["n_not_embeddable"] is None
    assert entry["d"] == 6 and entry["estimated_bytes"] == cache.price(entry["n_windows"], 6)
    assert entry["series_length"] == 7 * 24  # a 7-day hourly window: the slots each channel holds
    assert plan.priced["embeddings:fake"] == entry["estimated_bytes"]  # never unpriced
    from riseup.experiments import compose

    summary = compose.plan_summary(plan)
    assert summary["embeddings"]["fake"] == entry and json.dumps(summary["embeddings"])
    command = ex.EMBED_COMMAND.format(root=root, spec=path, sets="fake")
    assert summary["embed_command"] == command
    with pytest.raises(ex.ExperimentError, match="embedding set\\(s\\) fake \\(absent\\) are not computed yet") as error:
        ex.run_experiment(plan)
    assert command in str(error.value)
    with pytest.raises(ex.ExperimentError, match="not computed yet"):
        ex.run_experiment(plan, rescore=True)
    assert not (root / "runs").exists() or not list((root / "runs").glob("task-*"))


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout"), ("nested_cv", "cv")])
def test_the_readout_reads_the_computed_set_under_every_protocol(tmp_path, protocol, inner):
    root = kr.write_root(tmp_path / "root")
    rungs = {"floor": dict(FLOOR), "probe": copy.deepcopy(READOUT)}
    if protocol == "single_split":
        rungs["probe_permuted"] = {**copy.deepcopy(READOUT), "permute_targets": "persons", "seeds": [0, 1]}
    path = _spec_file(tmp_path, protocol, inner, rungs=rungs)
    spec = ex.load_experiment(path)
    manifest = _compute(root, spec)
    assert manifest["status"] == "complete"
    assert kr.run_experiment(root, path) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = kr.record(root, analysis_id)
    inputs = record["inputs"]["probe"]
    assert inputs == [{"source": "embeddings:fake", "set": spec.embedding_sets["fake"].record(),
                       "embedding_run": manifest["run_id"]}]
    assert record["spec"]["embedding_sets"] == {"fake": SET}
    assert [p.name for p in (root / "runs").glob("predict-*")] == [manifest["run_id"]]  # the control read it too
    kept = json.loads((kr.kept_round(root, analysis_id, "probe").path / kr.KEPT_JSON).read_text(encoding="utf-8"))
    assert kept["inputs"]["embedding_runs"] == {"fake": manifest["run_id"]}
    assert kept["inputs"]["embedding_sets"] == {"fake": spec.embedding_sets["fake"].record()}


def test_a_rebuild_resolves_to_a_new_run_and_a_new_experiment(tmp_path):
    root = kr.write_root(tmp_path / "root")
    path = _spec_file(tmp_path, rungs={"probe": {"model": "logreg", "params": {"C": 1.0},
                                                 "sources": ["embeddings:fake"]}})
    spec = ex.load_experiment(path)
    kr.set_build(root, "a" * 32)
    first = _compute(root, spec)["run_id"]
    assert kr.run_experiment(root, path) == 0
    before = kr.analysis_ids(root)
    kr.set_build(root, "b" * 32)
    plan = ex.plan_experiment(root, spec)
    assert plan.embeddings["fake"]["run_id"] != first and plan.embeddings["fake"]["state"] == "absent"
    assert kr.run_experiment(root, path) == 1  # refused until the rebuilt tables are read again
    second = _compute(root, spec)["run_id"]
    assert kr.run_experiment(root, path) == 0
    assert second != first and len(kr.analysis_ids(root) - before) == 1


def test_the_plan_counts_the_parts_the_run_was_written_in(tmp_path):
    """A run written in parts of 100 windows (never hashed) is the same run as the plan's of 4,096: its own count
    is reported once it has a manifest, the plan's only before it starts."""
    root = kr.write_root(tmp_path / "root")
    spec = ex.load_experiment(_raw())
    assert ex.plan_experiment(root, spec).embeddings["fake"]["n_parts"] == 1  # not started: the plan's
    cache.compute(ex.embedding_plans(root, spec, part_units=100)["fake"][None], batch_size=16, progress=False)
    entry = ex.plan_experiment(root, spec).embeddings["fake"]
    assert entry["state"] == "complete" and entry["n_parts"] == entry["n_parts_done"] == 3


# --- _check_embeddings on a set's run -------------------------------------------------------------------------


@pytest.fixture
def computed(tmp_path):
    root = kr.write_root(tmp_path / "root")
    spec = ex.load_experiment(_raw())
    planned = ex.embedding_plans(root, spec, part_units=100)
    manifest = cache.compute(planned["fake"][None], batch_size=16, progress=False)
    return root, spec, planned["fake"][None], manifest


def _check(root, spec, planned, **changes):
    kwargs = {"run_id": planned.run_id, "grid_hash": planned.spec.data["unit_grid"],
              "n_windows": len(planned.grid), **changes}
    ex._check_embeddings(root, tabular.parse_source("embeddings:fake"), spec.task.unit, filesystem=None, **kwargs)


def test_a_complete_set_run_passes_and_each_defect_is_refused(computed):
    root, spec, planned, manifest = computed
    assert manifest["n_parts"] == 3
    _check(root, spec, planned)
    with pytest.raises(ex.ExperimentError, match="computed over other windows"):
        _check(root, spec, planned, grid_hash="0" * 16)
    with pytest.raises(ex.ExperimentError, match="covers 216 window\\(s\\).*the task has 215"):
        _check(root, spec, planned, n_windows=len(planned.grid) - 1)
    (root / "runs" / planned.run_id / runs.EMBEDDINGS_DIRNAME / "part-00001.parquet").unlink()
    with pytest.raises(ex.ExperimentError, match=r"counts 3 part\(s\) and part\(s\) \[1\] are missing"):
        _check(root, spec, planned)
    directory = runs.run_dir(root, planned.run_id)
    runs.write_manifest(directory, {**runs.read_manifest(directory), "status": "failed"})
    with pytest.raises(ex.ExperimentError, match="is failed, not complete; finish it with python -m riseup.run.embed"):
        _check(root, spec, planned)
