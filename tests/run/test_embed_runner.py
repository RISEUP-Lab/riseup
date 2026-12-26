"""``python -m riseup.run.embed``: an experiment's embedding sets computed, on the weight-free embedder.

On the hourly kept-models root (``tests.models._kept_root``) with ``tests.models.foundation._fake``:

- the dry run prices the read and the table, reads no epoch, loads no weights and writes nothing (exit 0), and says
  what a run here would be refused for without refusing it;
- a spec with no set, and ``--sets`` naming one it does not declare, are bad arguments (exit 2);
- an embedder whose weights are not on this machine is refused without ``--download-weights`` (exit 1), naming
  the flag; with it, a repository this machine's account cannot read fails the set (exit 1) in plain words, after
  ``FAILED:``, the line the Models tab shows under a reading that stopped with an error; for a set fitted on people,
  before any epoch is read (the weights are resolved before the statistics' pass);
- computed (0), the same command again is refused as complete (3), ``--overwrite`` computes it again (0); of two
  sets, one complete, the other is computed and the first left as it is (0);
- a read over the byte budget is refused (2); a run directory held by a live run is refused (4).
"""

from __future__ import annotations

import copy
import json
import os
import pathlib

import pytest

from riseup.models.foundation import base, weights
from riseup.models.io import runs
from riseup.run import _entry
from riseup.run import embed
from tests.models import _kept_root as kr
from tests.models.foundation import _fake

#: ``weights.resolve`` itself, before the autouse fixture replaces it.
REAL_RESOLVE = weights.resolve

SET = {"embedder": _fake.KEY, "params": {"pooling": "summary"}, "channels": ["steps", "hr_avg"],
       "transforms": {"steps": "raw", "hr_avg": "raw"}}


@pytest.fixture(autouse=True)
def _fake_with_weights(monkeypatch):
    """The fake registered, and its (absent) weights taken as on this machine: the weight-free embedder loads none."""
    _fake.register(monkeypatch)
    monkeypatch.setattr(weights, "resolve", lambda key, **_: pathlib.Path("."))


@pytest.fixture
def root(tmp_path) -> pathlib.Path:
    return kr.write_root(tmp_path / "root")


def _spec(directory: pathlib.Path, sets: dict | None = None, *, name: str = "experiment.json") -> pathlib.Path:
    sets = {"fake": copy.deepcopy(SET)} if sets is None else sets
    rungs = {f"probe_{n}": {"model": "logreg", "params": {"C": 1.0}, "sources": [f"embeddings:{n}"]} for n in sets}
    rungs["floor"] = {"model": "dummy_prior", "sources": []}
    return kr.spec(directory, "single_split", rungs=rungs, name=name,
                   **({"embedding_sets": sets} if sets else {}))


def _main(root, spec, *extra, outcome: pathlib.Path | None = None, monkeypatch=None) -> int:
    if outcome is not None:
        monkeypatch.setenv(_entry.RESULT_ENV, str(outcome))
    try:
        return embed.main(["--data-root", str(root), "--experiment", str(spec), "--device", "cpu",
                           *[str(e) for e in extra]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def _predict_runs(root) -> list[pathlib.Path]:
    return sorted((root / "runs").glob("predict-*")) if (root / "runs").exists() else []


def test_the_dry_run_prices_and_reads_no_epoch_and_loads_no_weights(root, tmp_path, monkeypatch, capsys):
    from riseup.models.data import arrays

    def no_read(*_, **__):
        raise AssertionError("an epoch was read")

    def no_load(*_, **__):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(arrays, "assemble", no_read)
    monkeypatch.setattr(_fake.FakeEmbedder, "load", no_load)
    outcome = tmp_path / "outcome.json"
    assert _main(root, _spec(tmp_path), "--dry-run", outcome=outcome, monkeypatch=monkeypatch) == 0
    printed = capsys.readouterr().out
    assert "epochs read      : ~" in printed and "tables written   : ~" in printed and "--dry-run" in printed
    assert _predict_runs(root) == []
    reported = json.loads(outcome.read_text(encoding="utf-8"))["sets"]["fake"]
    assert reported["state_before"] == "absent" and reported["library"] is True and reported["weights"] is True
    assert reported["run_id"].startswith("predict-")


def test_the_plan_names_each_step_the_adapter_takes_before_the_model(root, tmp_path, monkeypatch, capsys):
    """What the run's spec records about how a series is fed (``resampled_to``, ``shift``) the plan says in words: a
    resampling model's length on the ``embedder`` line (MantisV2), and a ``shift`` line where the adapter subtracts a
    value from each series first (TimesFM 2.5); neither for a model that takes no such step."""
    assert _main(root, _spec(tmp_path), "--dry-run") == 0
    plain = capsys.readouterr().out
    assert f"  embedder       : {_fake.KEY} {{'pooling': 'summary'}}\n" in plain and "  shift " not in plain
    monkeypatch.setattr(_fake.FakeEmbedder, "RESAMPLES_TO", 64)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESAMPLE_METHOD", "linear_half_pixel")
    monkeypatch.setattr(_fake.FakeEmbedder, "SHIFTS_BY", "first_observed")
    assert _main(root, _spec(tmp_path), "--dry-run") == 0
    stepped = capsys.readouterr().out
    assert (f"  embedder       : {_fake.KEY} {{'pooling': 'summary'}}, each series resampled to 64\n"
            "  shift          : each measure's first recorded value in the window is subtracted before the model\n"
            "  channels       : ") in stepped


def test_a_dry_run_says_what_a_run_would_be_refused_for_and_still_plans(root, tmp_path, monkeypatch, capsys):
    def absent(key, **_):
        raise weights.WeightsUnavailable("not in the local cache")

    monkeypatch.setattr(weights, "resolve", absent)
    assert _main(root, _spec(tmp_path), "--dry-run") == 0
    assert "would be refused : set fake:" in capsys.readouterr().out
    assert _main(root, _spec(tmp_path)) == 1
    refused = capsys.readouterr().err
    assert "--download-weights" in refused and "are not on this machine" in refused
    assert _predict_runs(root) == []


def test_the_completion_line_gives_both_reasons_a_window_gets_no_vector(root, tmp_path, monkeypatch, capsys):
    """A window gets no vector for a channel never recorded, or, under MOMENT and PAT, for no block of a channel
    recorded whole: the line counts them under both reasons."""
    from riseup.models.foundation import cache

    def computed(plan, **_):
        return {"status": "complete", "n_windows": 10, "n_embedded": 7, "n_not_embeddable": 3,
                "run_dir": f"runs/{plan.run_id}"}

    monkeypatch.setattr(cache, "compute", computed)
    assert _main(root, _spec(tmp_path)) == 0
    printed = capsys.readouterr().out
    assert ("complete: 7 of 10 windows embedded; 3 given no vector and counted: a channel never recorded in the "
            "window, or, for a model that reads blocks of values (MOMENT, PAT), no block of a channel recorded whole"
            in printed)


def test_weights_not_cached_are_refused_naming_the_commands_option_and_one_unit(root, tmp_path, monkeypatch,
                                                                                capsys):
    """The command names its own option, never the Python call the function's message names, and gives the size
    once, in the unit of every other size it prints."""
    def not_cached(key, **_):
        raise weights.WeightsNotCached(f"the {key!r} checkpoint (test/fake at 000000000000, 0.0 MiB) is not in the "
                                       f"local cache. Download it with riseup.models.foundation.weights.download("
                                       f"{key!r}), or pass download=True.")

    monkeypatch.setattr(weights, "resolve", not_cached)
    assert _main(root, _spec(tmp_path), "--dry-run") == 0
    printed = capsys.readouterr().out
    line = next(text for text in printed.splitlines() if text.startswith("would be refused : set fake:"))
    assert line.endswith(f"set fake: {_fake.KEY}'s weights (0.0 MiB, on Hugging Face as test/fake at 000000000000) "
                         "are not on this machine. Pass --download-weights to fetch them, or --weights-dir with a "
                         "copy made by hand.")
    assert "weights.download" not in line and "download=True" not in line and " MB" not in line


def test_a_repository_this_account_cannot_read_fails_the_set_in_plain_words(root, tmp_path, monkeypatch, capsys):
    """``--download-weights`` on a private, gated or missing repository: the Hub's error said as
    ``weights.WeightsUnavailable``'s plain words, which ``jobs.tail`` hands the Models tab; nothing downloaded."""
    pytest.importorskip("torch")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    import httpx
    from huggingface_hub import errors

    response = httpx.Response(401, request=httpx.Request("GET", "https://huggingface.co/api/models/test/fake/tree"))

    def private(repo_id, **_):
        raise errors.RepositoryNotFoundError("401 Client Error. Repository Not Found", response=response)

    monkeypatch.setattr(weights, "resolve", REAL_RESOLVE)
    monkeypatch.setattr(_fake.FakeEmbedder, "load", base.Embedder.load)  # the real route to the weights
    monkeypatch.setattr(huggingface_hub, "snapshot_download", private)
    assert _main(root, _spec(tmp_path), "--download-weights") == 1
    said = capsys.readouterr().err
    assert (f"FAILED: set fake: the '{_fake.KEY}' checkpoint (test/fake at 000000000000) could not be fetched: the "
            "repository is private, gated or not found for this machine's Hugging Face account. To fetch it, log in "
            "with `hf auth login`") in said


def test_a_fitted_set_whose_weights_are_refused_stops_before_any_epoch_is_read(root, tmp_path, monkeypatch, capsys):
    """A set whose embedder fits its input on people (the fitted fake, as PAT): the weights are resolved first, so a
    repository this account cannot read fails the set (exit 1) before the statistics' pass reads any epoch; no
    statistics are written."""
    pytest.importorskip("torch")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    import httpx
    from huggingface_hub import errors

    from riseup.models.data import arrays

    _fake.register_fitted(monkeypatch)
    response = httpx.Response(401, request=httpx.Request("GET", "https://huggingface.co/api/models/test/fake/tree"))

    def private(repo_id, **_):
        raise errors.RepositoryNotFoundError("401 Client Error. Repository Not Found", response=response)

    def no_read(*_, **__):
        raise AssertionError("an epoch was read")

    monkeypatch.setattr(weights, "resolve", REAL_RESOLVE)
    monkeypatch.setattr(_fake.FittedFakeEmbedder, "load", base.Embedder.load)  # the real route to the weights
    monkeypatch.setattr(huggingface_hub, "snapshot_download", private)
    monkeypatch.setattr(arrays, "assemble", no_read)
    spec = _spec(tmp_path, sets={"fitted": {**copy.deepcopy(SET), "embedder": _fake.FITTED_KEY}})
    assert _main(root, spec, "--download-weights") == 1
    said = capsys.readouterr().err
    assert "FAILED: set fitted" in said and "the repository is private, gated or not found" in said
    assert "an epoch was read" not in said
    assert not list((root / "runs").glob("predict-*/standardisation.parquet"))


def test_bad_arguments_are_refused_before_anything_is_read(root, tmp_path, capsys):
    assert _main(root, _spec(tmp_path, sets={})) == 2
    assert "declares no embedding set" in capsys.readouterr().err
    assert _main(root, _spec(tmp_path), "--sets", "chronos") == 2
    assert "--sets names ['chronos'], which the experiment does not declare" in capsys.readouterr().err
    bad = _spec(tmp_path, sets={"fake": {**SET, "params": {}}}, name="bad.json")
    assert _main(root, bad) == 2


def test_computed_again_refused_then_overwritten(root, tmp_path, capsys):
    spec = _spec(tmp_path)
    assert _main(root, spec) == 0
    (run_dir,) = _predict_runs(root)
    manifest = runs.read_manifest(run_dir)
    assert manifest["status"] == "complete" and manifest["n_windows"] == manifest["n_embedded"] > 0
    assert _main(root, spec) == _entry.EXIT_ALREADY_COMPLETE
    assert "every named set is complete" in capsys.readouterr().err
    (run_dir / "left_by_the_first_run").write_text("", encoding="utf-8", newline="\n")
    assert _main(root, spec, "--overwrite") == 0
    assert runs.read_manifest(run_dir)["status"] == "complete"
    assert not (run_dir / "left_by_the_first_run").exists()  # cleared, then computed again
    assert _predict_runs(root) == [run_dir]


def test_of_two_sets_the_missing_one_is_computed_and_the_complete_one_left(root, tmp_path, monkeypatch):
    sets = {"both": copy.deepcopy(SET),
            "steps_only": {**copy.deepcopy(SET), "channels": ["steps"], "transforms": {"steps": "log1p"}}}
    spec = _spec(tmp_path, sets=sets)
    assert _main(root, spec, "--sets", "both") == 0
    (first,) = _predict_runs(root)
    before = runs.read_manifest(first)
    outcome = tmp_path / "outcome.json"
    assert _main(root, spec, outcome=outcome, monkeypatch=monkeypatch) == 0
    assert len(_predict_runs(root)) == 2 and runs.read_manifest(first) == before
    reported = json.loads(outcome.read_text(encoding="utf-8"))["sets"]
    assert reported["both"]["state_before"] == "complete" and reported["steps_only"]["state_before"] == "absent"
    assert reported["steps_only"]["status"] == "complete"


def test_a_read_over_the_budget_is_refused(root, tmp_path, capsys):
    assert _main(root, _spec(tmp_path), "--byte-budget-gib", "0.0000001") == 2
    assert _predict_runs(root) == []


def test_a_run_directory_held_by_a_live_run_is_refused(root, tmp_path):
    from riseup.models import experiment as ex
    from riseup.preprocessing.io import run_marker

    spec = _spec(tmp_path)
    planned = ex.embedding_plans(root, ex.load_experiment(spec))["fake"][None]
    directory = runs.run_dir(root, planned.run_id)
    directory.mkdir(parents=True)
    with run_marker.hold(directory, command="another embed"):
        assert _main(root, spec) == _entry.EXIT_RUN_IN_PROGRESS


def test_two_sets_of_the_same_content_are_one_run_computed_once(root, tmp_path, monkeypatch):
    """Two names, one embedder with the same settings, channels and transforms: one run id, computed once (under
    --overwrite too, so the second never clears the first), reported under both names."""
    from riseup.models.foundation import cache

    calls = []
    compute = cache.compute

    def counted(plan, **kwargs):
        calls.append(plan.run_id)
        return compute(plan, **kwargs)

    monkeypatch.setattr(cache, "compute", counted)
    spec = _spec(tmp_path, sets={"first": copy.deepcopy(SET), "again": copy.deepcopy(SET)})
    outcome = tmp_path / "outcome.json"
    for extra in ([], ["--overwrite"]):
        calls.clear()
        assert _main(root, spec, *extra, outcome=outcome, monkeypatch=monkeypatch) == 0
        reported = json.loads(outcome.read_text(encoding="utf-8"))["sets"]
        assert len(calls) == 1 and reported["first"]["run_id"] == reported["again"]["run_id"] == calls[0]
        assert reported["first"]["status"] == reported["again"]["status"] == "complete"
    assert len(_predict_runs(root)) == 1
    assert _main(root, spec) == _entry.EXIT_ALREADY_COMPLETE


def test_a_set_fitted_on_people_computes_one_run_per_job(root, tmp_path, monkeypatch, capsys):
    """An embedder with a fitted input step: every job's run computed (0), each with its statistics, then refused as
    complete (3); the epochs priced at two passes per run (its statistics, then every window)."""
    from riseup.models import experiment as ex

    _fake.register_fitted(monkeypatch)
    fitted = {**copy.deepcopy(SET), "embedder": _fake.FITTED_KEY}
    rungs = {"probe": {"model": "logreg", "params": {"C": 1.0}, "sources": ["embeddings:fitted"]},
             "floor": {"model": "dummy_prior", "sources": []}}
    spec = kr.spec(tmp_path, "nested_cv", "holdout", rungs=rungs, embedding_sets={"fitted": fitted})
    planned = ex.embedding_plans(root, ex.load_experiment(spec))["fitted"]
    outcome = tmp_path / "outcome.json"
    assert _main(root, spec, "--dry-run", outcome=outcome, monkeypatch=monkeypatch) == 0
    said = capsys.readouterr().out
    assert f"{len(planned)} runs" in said and f"({2 * len(planned)} pass(es)" in said
    assert not (root / "runs").exists() or not list((root / "runs").glob("predict-*"))
    assert _main(root, spec, outcome=outcome, monkeypatch=monkeypatch) == 0
    reported = json.loads(outcome.read_text(encoding="utf-8"))["sets"]["fitted"]
    assert reported["run_id"] is None and [r["outer"] for r in reported["runs"]] == list(planned)
    assert {r["status"] for r in reported["runs"]} == {"complete"}
    for plan in planned.values():
        assert runs.read_manifest(runs.run_dir(root, plan.run_id))["status"] == "complete"
        assert runs.read_standardisation(root, plan.run_id) is not None
    assert len(_fake.SEEN) == len(planned)
    assert _main(root, spec) == _entry.EXIT_ALREADY_COMPLETE


def _fitted_spec(directory, protocol="nested_cv", inner="holdout"):
    fitted = {**copy.deepcopy(SET), "embedder": _fake.FITTED_KEY}
    return kr.spec(directory, protocol, inner, rungs={"probe": {"model": "logreg", "params": {"C": 1.0},
                                                                "sources": ["embeddings:fitted"]}},
                   embedding_sets={"fitted": fitted})


def test_a_set_fitted_on_people_under_inner_cv_is_a_spec_the_loader_refuses(root, tmp_path, monkeypatch, capsys):
    _fake.register_fitted(monkeypatch)
    assert _main(root, _fitted_spec(tmp_path, inner="cv"), "--dry-run") == 2
    assert "every training person is a selection person in some inner round" in capsys.readouterr().err


def test_a_split_without_the_task_sets_a_fitted_set_reads_is_refused(root, tmp_path, monkeypatch, capsys):
    """The statistics are fitted on each job's fit people, read from the split: a task whose units carry no task
    sets (a split drawn without them) is refused, exit 1, before anything is read or written."""
    import dataclasses

    from riseup.models.tasks import support, units as task_units

    _fake.register_fitted(monkeypatch)
    built = support.build_task

    def without_subsets(*args, **kwargs):
        task = built(*args, **kwargs)
        return dataclasses.replace(task, units=task.units.drop(columns=[task_units.TASK_SET_COLUMN]))

    monkeypatch.setattr(support, "build_task", without_subsets)
    assert _main(root, _fitted_spec(tmp_path, protocol="single_split", inner=None), "--dry-run") == 1
    assert "read from the split: the units carry no task sets" in capsys.readouterr().err
    assert not _predict_runs(root)


def test_a_fitted_set_resumes_partway_through_its_runs(root, tmp_path, monkeypatch):
    """Some of a set's runs complete (a run stopped after them): the same command computes the rest and leaves the
    complete ones as they are, reporting each."""
    from riseup.models import experiment as ex
    from riseup.models.foundation import cache

    _fake.register_fitted(monkeypatch)
    spec = _fitted_spec(tmp_path)
    planned = ex.embedding_plans(root, ex.load_experiment(spec))["fitted"]
    done = list(planned)[:2]
    for outer in done:
        cache.compute(planned[outer], batch_size=16, progress=False)
    before = {outer: runs.read_manifest(runs.run_dir(root, planned[outer].run_id))["finished_utc"] for outer in done}
    _fake.SEEN.clear()  # from here, what the runner computes
    outcome = tmp_path / "outcome.json"
    assert _main(root, spec, outcome=outcome, monkeypatch=monkeypatch) == 0
    reported = {r["outer"]: r for r in json.loads(outcome.read_text(encoding="utf-8"))["sets"]["fitted"]["runs"]}
    assert {outer: reported[outer]["state_before"] for outer in planned} == {
        outer: ("complete" if outer in done else "absent") for outer in planned}
    assert all(r["status"] == "complete" for r in reported.values())
    assert {outer: runs.read_manifest(runs.run_dir(root, planned[outer].run_id))["finished_utc"]
            for outer in done} == before  # left as they were
    assert len(_fake.SEEN) == len(planned) - len(done)


def test_a_set_the_computer_ran_out_of_memory_for_is_said_plainly_and_recorded(root, tmp_path, monkeypatch, capsys):
    """A ``MemoryError`` computing a set is not one more failure to read in the log: said plainly, recorded as
    ``out_of_memory`` for the Models tab (``_entry.OUT_OF_MEMORY_KEY``), and exit 6; a ceiling the run was given
    (``processes.MemoryCeiling``) stays a failure in its own words."""
    from riseup.models.foundation import cache
    from riseup.preprocessing.io import processes

    def out_of_memory(plan, **_):
        raise MemoryError("Unable to allocate 3.1 GiB")

    monkeypatch.setattr(cache, "compute", out_of_memory)
    outcome = tmp_path / "outcome.json"
    assert _main(root, _spec(tmp_path), outcome=outcome, monkeypatch=monkeypatch) == _entry.EXIT_OUT_OF_MEMORY
    said = capsys.readouterr().err
    assert "OUT OF MEMORY: set fake: this computer ran out of memory" in said and "FAILED" not in said
    recorded = json.loads(outcome.read_text(encoding="utf-8"))
    assert recorded[_entry.OUT_OF_MEMORY_KEY] is True and recorded["sets"]["fake"]

    def ceiling(plan, **_):
        raise processes.MemoryCeiling("the arrays would hold 9 GiB, above the limit of 4 GiB")

    monkeypatch.setattr(cache, "compute", ceiling)
    outcome.unlink()
    assert _main(root, _spec(tmp_path), outcome=outcome, monkeypatch=monkeypatch) == 1
    assert "FAILED: set fake: the arrays would hold 9 GiB" in capsys.readouterr().err
    assert _entry.OUT_OF_MEMORY_KEY not in json.loads(outcome.read_text(encoding="utf-8"))


def test_the_experiments_plan_gives_a_window_with_no_vector_the_same_reasons():
    """``riseup.run.experiment`` prints the plan's count of windows given no vector with the words this runner's
    completion line uses (``models.foundation.base.NOT_EMBEDDABLE_WORDS``), never its own single reason."""
    import inspect

    from riseup.run import experiment

    source = inspect.getsource(experiment._print_plan)
    assert "base.NOT_EMBEDDABLE_WORDS" in source and "(a channel never" not in source


def test_one_registration_covers_every_run_of_the_command_and_none_starts_under_a_held_marker(root, tmp_path,
                                                                                              monkeypatch, capsys):
    """Between two rounds of a fitted set nothing would be read, and a short writer (a label file, a split) could
    start there: the run registers once, for every set and round it computes, under ``runs/``. While a run holds the
    dataset's marker it refuses before computing anything (exit 4)."""
    from riseup.models.foundation import cache
    from riseup.preprocessing.io import run_marker

    _fake.register_fitted(monkeypatch)
    fitted = {**copy.deepcopy(SET), "embedder": _fake.FITTED_KEY}
    rungs = {"probe": {"model": "logreg", "params": {"C": 1.0}, "sources": ["embeddings:fitted"]},
             "floor": {"model": "dummy_prior", "sources": []}}
    spec = kr.spec(tmp_path, "nested_cv", "holdout", rungs=rungs, embedding_sets={"fitted": fitted})
    with run_marker.hold(root, command="python -m riseup.run.labels --overwrite"):
        assert _main(root, spec) == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert not (root / "runs").exists() or not list((root / "runs").iterdir())

    seen = []
    compute = cache.compute

    def watched(plan, **kwargs):
        seen.append([(path, record["run_directory"], record["reads"]) for path, record in run_marker.read_readers(root)])
        return compute(plan, **kwargs)

    monkeypatch.setattr(cache, "compute", watched)
    assert _main(root, spec) == 0
    assert len(seen) > 1 and all(registered == seen[0] for registered in seen)
    ((_, directory, reads),) = seen[0]
    assert directory == str(root / "runs") and reads["tables"] is True
    assert not (root / run_marker.READING).exists()


#: An experiment's command line, as a registration names it.
_EXPERIMENT = "python -m riseup.run.experiment --data-root root --experiment experiment.json"


def test_overwriting_a_complete_set_is_refused_while_an_experiment_reads_it(root, tmp_path, capsys):
    """``--overwrite`` would clear a run an experiment is reading: it refuses before touching it (exit 4), naming the
    run and the experiment, and the run is left as it was."""
    from riseup.preprocessing.io import run_marker

    spec = _spec(tmp_path)
    assert _main(root, spec) == 0
    (run_dir,) = _predict_runs(root)
    before = sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file())
    capsys.readouterr()
    reads = run_marker.parts(tables=True, embeddings=[run_dir.name])
    with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs", reads=reads):
        assert _main(root, spec, "--overwrite") == _entry.EXIT_RUN_IN_PROGRESS
    err = capsys.readouterr().err
    assert "REFUSING TO START: A model run is reading" in err and f"embedding run '{run_dir.name}'" in err
    assert _EXPERIMENT in err
    assert sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file()) == before
    assert runs.read_manifest(run_dir)["status"] == "complete"
    assert run_marker.read_marker(root) is None and not (root / run_marker.READING).exists()


def test_while_a_complete_set_is_replaced_no_experiment_starts_reading_it_and_no_other_command_writes(
        root, tmp_path, monkeypatch):
    """The dataset's marker is held for the run, saying it writes that set: an experiment reading the set refuses, one
    reading another set starts, and every other writer refuses, as under any held marker."""
    from riseup.models.foundation import cache
    from riseup.preprocessing.io import run_marker

    spec = _spec(tmp_path)
    assert _main(root, spec) == 0
    (run_dir,) = _predict_runs(root)
    seen = []
    compute = cache.compute

    def watched(plan, **kwargs):
        seen.append((run_marker.read_marker(root) or {}).get("writes"))
        with pytest.raises(run_marker.RunInProgress, match=f"embedding run '{plan.run_id}', which this run reads"):
            with run_marker.reading(root, command=_EXPERIMENT,
                                    reads=run_marker.parts(tables=True, embeddings=[plan.run_id])):
                pytest.fail("an experiment started reading a set being replaced")
        with run_marker.reading(root, command=_EXPERIMENT,
                                reads=run_marker.parts(tables=True, embeddings=["predict-0123456789abcdef"])):
            pass  # another set: read beside it
        with pytest.raises(run_marker.RunInProgress):
            with run_marker.hold(root, command="python -m riseup.run.labels", writes=run_marker.parts(labels=["x"])):
                pytest.fail("a label file was written while the folder's marker was held")
        return compute(plan, **kwargs)

    monkeypatch.setattr(cache, "compute", watched)
    assert _main(root, spec, "--overwrite") == 0
    assert seen == [run_marker.parts(embeddings=[run_dir.name])]
    assert run_marker.read_marker(root) is None and not (root / run_marker.READING).exists()
    assert runs.read_manifest(run_dir)["status"] == "complete"


def test_a_set_not_yet_computed_holds_no_marker_on_the_folder(root, tmp_path, monkeypatch):
    """No experiment reads an unfinished set, so computing or resuming one leaves the folder to other writers."""
    from riseup.models.foundation import cache
    from riseup.preprocessing.io import run_marker

    seen = []
    compute = cache.compute

    def watched(plan, **kwargs):
        seen.append(run_marker.read_marker(root))
        return compute(plan, **kwargs)

    monkeypatch.setattr(cache, "compute", watched)
    assert _main(root, _spec(tmp_path)) == 0
    assert seen == [None]
    seen.clear()
    (run_dir,) = _predict_runs(root)
    manifest = runs.read_manifest(run_dir)
    runs.write_manifest(run_dir, {**manifest, "status": "running"})  # left unfinished: --overwrite starts it again
    assert _main(root, _spec(tmp_path), "--overwrite") == 0
    assert seen == [None]


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="a folder's write permission is not enforced here")
def test_overwriting_a_complete_set_on_a_folder_it_cannot_mark_is_refused_in_one_line(root, tmp_path, capsys):
    """``runs/`` can be written but the folder cannot be marked as being written: replacing the set could not keep
    an experiment off it, so it is refused in one line, no traceback, and the run is left as it was."""
    spec = _spec(tmp_path)
    assert _main(root, spec) == 0
    (run_dir,) = _predict_runs(root)
    before = sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file())
    capsys.readouterr()
    root.chmod(0o555)
    try:
        code = _main(root, spec, "--overwrite")
    finally:
        root.chmod(0o755)
    err = capsys.readouterr().err
    assert code == 1 and "Traceback" not in err
    assert (f"REFUSED: --overwrite cannot replace a complete set here: the dataset folder {root} cannot be marked as "
            "being written (Permission denied)") in err
    assert sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file()) == before


def test_mps_for_a_model_that_cannot_run_there_is_refused_before_anything_is_written(root, tmp_path, monkeypatch,
                                                                                     capsys):
    """``MPS_PROBLEM``: ``--device mps`` is said by the dry run and refused before a run directory is made, in the
    one wording ``Embedder.load`` uses."""
    monkeypatch.setattr(_fake.FakeEmbedder, "MPS_PROBLEM", "a step computes in float64")
    said = base.mps_problem(_fake.KEY, "a step computes in float64")
    spec = _spec(tmp_path)
    assert _main(root, spec, "--dry-run", "--device", "mps") == 0
    assert f"would be refused : set fake: {said}" in capsys.readouterr().out
    assert _main(root, spec, "--device", "mps") == 1
    assert f"REFUSED: set fake: {said}" in capsys.readouterr().err
    assert _predict_runs(root) == []
