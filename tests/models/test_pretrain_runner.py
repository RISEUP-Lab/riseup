"""``python -m riseup.run.pretrain`` end to end on a tiny store."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from riseup.models import schema  # noqa: E402
from riseup.models.data import normalise  # noqa: E402
from riseup.models.io import runs  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from riseup.run import _entry  # noqa: E402
from riseup.run import pretrain as runner  # noqa: E402
from tests.models import _helpers  # noqa: E402

SMALL = [
    "--window-len", "3", "--split-strategy", "permutation", "--pretrain-select-fraction", "0.25",
    "--pretrain-held-out-fraction", "0.25", "--batch-size", "8", "--d-model", "16", "--n-heads", "2",
    "--n-layers", "1", "--device", "cpu", "--norm-shards", "0",
    "--max-gap-days", "7", "--day-start-hour", "0",
]


def _argv(root, *extra, model="causal_transformer", objective="next_token"):
    return ["--data-root", str(root), "--model", model, "--objective", objective, *SMALL, *extra]


def _only_run(root):
    (directory,) = sorted((root / runs.RUNS_DIRNAME).iterdir())
    return directory


def test_a_dry_run_reads_no_epoch_row_and_writes_nothing(tmp_path, monkeypatch, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run read the epochs table")

    monkeypatch.setattr(canonical, "read_canonical_tables", refuse)
    assert runner.main(_argv(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "epochs read" in out and "(pretrain_held_out, the people held out from pre-training, is never read)" in out
    # training re-reads its shards per pass; validation and normalisation once
    assert "for the validation sample" in out and "each once" in out
    assert "run              : pretrain-" in out and "(absent)" in out
    assert not (root / runs.RUNS_DIRNAME).exists()
    assert not (root / normalise.NORMALISATION_DIRNAME).exists()


def test_a_root_declaring_no_acronym_is_refused_at_planning_before_any_read(tmp_path, monkeypatch, capsys):
    """The run records its cohort, so a root declaring none is refused, not "unknown"."""
    from riseup.models.data import reader

    root = _helpers.store(tmp_path / "store", n_participants=8)
    description = root / canonical.DESCRIPTION_NAME
    declared = json.loads(description.read_text(encoding="utf-8"))
    assert declared.get("Acronym")
    description.write_text(json.dumps({k: v for k, v in declared.items() if k != "Acronym"}), encoding="utf-8", newline="\n")

    def refuse(*args, **kwargs):
        raise AssertionError("the store was read before the Acronym check")

    monkeypatch.setattr(reader, "cohort_shards", refuse)
    assert runner.main(_argv(root, "--dry-run")) == 2
    assert "no Acronym in dataset_description.json" in capsys.readouterr().err
    assert not (root / runs.RUNS_DIRNAME).exists()


def test_the_small_cohort_waiver_is_gone(monkeypatch, capsys):
    """No cohort is refused for its size, so the option that waived the refusal is no option any more."""
    def refuse(*args, **kwargs):
        raise AssertionError("the root was resolved before the refusal")

    monkeypatch.setattr(runner, "resolve", refuse)
    with pytest.raises(SystemExit) as stop:
        runner.main(_argv("gs://a-bucket/a-root", "--dry-run", "--allow-small-cohort"))
    assert stop.value.code == 2 and "unrecognized arguments: --allow-small-cohort" in capsys.readouterr().err


@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_a_run_writes_its_whole_directory_under_a_content_hash(tmp_path, model, objective):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "6", "--val-every", "3", "--checkpoint-every", "3",
                 "--log-every", "2", model=model, objective=objective)
    assert runner.main(argv) == 0

    directory = _only_run(root)
    assert schema.RUN_ID_PATTERN.fullmatch(directory.name) and directory.name.startswith("pretrain-")
    assert {p.name for p in directory.iterdir()} == {
        "manifest.json", "scalars.jsonl", "tensorboard", "checkpoints", "model.safetensors",
        "spec.json",
    }
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["steps"] == 6
    assert manifest["run_id"] == directory.name
    assert runs.compute_run_id(runs.RunSpec.from_payload(manifest["spec"])) == directory.name
    assert manifest["spec"]["cohort"] == "test" and manifest["spec"]["max_steps"] == 6
    assert manifest["spec"]["model"] == {"key": model, "d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.1}
    assert manifest["split"]["n"] == {"pretrain_fit": 4, "pretrain_select": 2, "pretrain_held_out": 2}
    from riseup.preprocessing.outcomes import splits

    assert manifest["spec"]["split_id"] == splits.split_id(
        strategy="permutation", seed=1234, pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25
    )
    assert manifest["normalisation"]["fitted_this_run"] is True
    assert manifest["canonical_build_id"] is None  # no build record: unknown, not out of date
    assert manifest["ledger"]["device_type"] == "cpu" and manifest["ledger"]["windows"] > 0
    assert manifest["train_config"]["model"] == model

    spec = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    assert spec["channels"] == ["steps", "hr_avg"] and spec["normalisation"]["transforms"] == ["log1p", "raw"]
    assert spec["run_id"] == directory.name and spec["epochs_per_day"] == 24
    assert manifest["data"]["day_start_hour"] == spec["day_start_hour"] == 0

    names = {json.loads(line)["name"] for line in (directory / "scalars.jsonl").read_text(encoding="utf-8").splitlines()}
    assert {"train/loss", "train/reference_mse", "val/loss", "train/lr"} <= names


def test_a_run_reads_registered_so_no_run_writes_the_dataset_under_it_and_none_starts_while_one_does(
        tmp_path, monkeypatch, capsys):
    from riseup.models import pretrain as verb
    from riseup.preprocessing.io import run_marker

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "2")
    with run_marker.hold(root, command="python -m riseup.run.axivity --overwrite"):
        assert runner.main(argv) == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert not (root / runs.RUNS_DIRNAME).exists() and not (root / normalise.NORMALISATION_DIRNAME).exists()

    seen, original = [], verb.pretrain

    def watched(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(root))
        with pytest.raises(run_marker.TablesBeingRead):
            with run_marker.hold(root, command="python -m riseup.run.coverage --apply"):
                pass
        return original(*args, **kwargs)

    monkeypatch.setattr(verb, "pretrain", watched)
    assert runner.main(argv) == 0
    (record,) = seen
    assert record["command"].startswith("python -m riseup.run.pretrain")
    assert record["run_directory"] == str(_only_run(root))
    assert not (root / run_marker.READING).exists()


def test_the_test_participants_are_never_read(tmp_path, monkeypatch):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    seen = set()
    original = canonical.read_canonical_tables

    def spy(*args, participant_ids=None, **kwargs):
        seen.update(participant_ids or [])
        return original(*args, participant_ids=participant_ids, **kwargs)

    monkeypatch.setattr(canonical, "read_canonical_tables", spy)
    assert runner.main(_argv(root, "--max-steps", "4", "--val-every", "2")) == 0

    from riseup.models.data import reader
    from riseup.preprocessing.outcomes import splits

    index = reader.cohort_shards(root, epoch_length_s=3600)
    parts = splits.assign(index["participant_id"], pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25, seed=1234,
                          strategy="permutation")
    assert seen and seen <= set(parts["pretrain_fit"]) | set(parts["pretrain_select"])
    assert not seen & set(parts["pretrain_held_out"])


def test_under_a_frozen_split_the_test_participants_are_never_read_and_predict_finds_them(tmp_path, monkeypatch):
    from riseup.models.data import reader
    from riseup.preprocessing.outcomes import splits
    from riseup.run import predict as predict_runner
    from tests.preprocessing.outcomes.test_split_files import _frame, write_split

    root = _helpers.store(tmp_path / "store", n_participants=8)
    ids = reader.cohort_shards(root, epoch_length_s=3600)["participant_id"].astype(str).tolist()
    sets = ["pretrain_fit"] * 4 + ["pretrain_select"] * 2 + ["pretrain_held_out"] * 2
    frame = _frame([(pid, s, 30, 0 if s == "pretrain_held_out" else None) for pid, s in zip(ids, sets)])
    write_split(root, frame)
    seen = set()
    original = canonical.read_canonical_tables

    def spy(*args, participant_ids=None, **kwargs):
        seen.update(participant_ids or [])
        return original(*args, participant_ids=participant_ids, **kwargs)

    monkeypatch.setattr(canonical, "read_canonical_tables", spy)
    argv = _argv(root, "--max-steps", "4", "--val-every", "2", "--split-strategy", "frozen",
                 "--split-name", "my_split_v1", "--split-min", "n_valid_days=1")
    assert runner.main(argv) == 0
    test = set(ids[6:])
    assert seen and not seen & test

    manifest = json.loads((_only_run(root) / "manifest.json").read_text(encoding="utf-8"))
    frozen_hash = splits.assignment_hash(splits.parts_from_frame(frame))
    assert manifest["spec"]["split_id"] == splits.frozen_split_id(
        name="my_split_v1", assignment_hash=frozen_hash, minimums=[("n_valid_days", 1)])
    seen.clear()
    assert predict_runner.main(["--data-root", str(root), "--run", manifest["run_id"], "--split", "pretrain_held_out"]) == 0
    assert seen == test


def test_the_second_run_reuses_the_normalisation_and_a_disagreeing_one_is_refused(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, "--max-steps", "2")) == 0
    # A different run length is a different run; the same split and transforms
    # mean the same normalisation, reused.
    assert runner.main(_argv(root, "--max-steps", "3")) == 0
    directories = sorted((root / runs.RUNS_DIRNAME).iterdir())
    assert len(directories) == 2
    fitted = [json.loads((d / "manifest.json").read_text(encoding="utf-8"))["normalisation"]["fitted_this_run"]
              for d in directories]
    assert sorted(fitted) == [False, True]

    n_runs = len(list((root / runs.RUNS_DIRNAME).iterdir()))
    assert runner.main(_argv(root, "--max-steps", "2", "--channel-transform", "steps=raw")) == 1
    assert "different settings" in capsys.readouterr().err
    assert len(list((root / runs.RUNS_DIRNAME).iterdir())) == n_runs  # a refusal leaves nothing


def _finish_a_build(root):
    build_id = canonical.start_build(root, command="test", overwrite=True)
    canonical.finish_build(root, build_id)
    return build_id


def test_a_rebuilt_store_refuses_the_old_statistics_until_overwrite(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    first = _finish_a_build(root)
    assert runner.main(_argv(root, "--max-steps", "2")) == 0
    manifest = json.loads((_only_run(root) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["normalisation"]["canonical_build_id"] == manifest["canonical_build_id"] == first

    second = _finish_a_build(root)
    assert runner.main(_argv(root, "--max-steps", "2")) == 1   # a new build is a new run id
    assert "rebuilt" in capsys.readouterr().err
    assert runner.main(_argv(root, "--max-steps", "2", "--overwrite")) == 0
    built = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (root / runs.RUNS_DIRNAME).iterdir()]
    latest = next(m for m in built if m["canonical_build_id"] == second)
    assert latest["normalisation"]["canonical_build_id"] == second
    assert latest["normalisation"]["fitted_this_run"] is True

    assert runner.main(_argv(root, "--max-steps", "2", "--channel-transform", "steps=raw", "--overwrite")) == 0


def test_the_same_specification_twice_is_refused_as_complete_and_overwrite_run_redoes_it(tmp_path, capsys):
    """🛑 The same spec names the same directory; a finished result is refused
    rather than silently redone, and the refusal names the code version."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "2")
    assert runner.main(argv) == 0
    directory = _only_run(root)
    finished = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["finished_utc"]

    assert runner.main(argv) == _entry.EXIT_ALREADY_COMPLETE
    err = capsys.readouterr().err
    assert "already complete" in err and "--overwrite-run" in err
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["finished_utc"] == finished

    # Discarding is a clean slate: nothing of the old directory survives.
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    assert runner.main([*argv, "--overwrite-run"]) == 0
    assert _only_run(root) == directory
    assert not stray.exists()
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["status"] == "complete"


def test_a_stopped_run_of_the_same_specification_is_resumed_without_a_flag(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "4", "--checkpoint-every", "2")
    assert runner.main(argv) == 0
    directory = _only_run(root)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    (directory / "manifest.json").write_text(json.dumps({**manifest, "status": "stopped"}), encoding="utf-8", newline="\n")

    assert runner.main(argv) == 0
    assert "(resumable" in capsys.readouterr().out
    resumed = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert resumed["status"] == "complete" and resumed["resumed_from_step"] == 4 and resumed["steps"] == 4


def test_a_failed_run_with_no_checkpoint_trains_again_on_a_record_of_its_own(tmp_path, monkeypatch):
    """With nothing to resume from, the retry trains from step 0: the record the failed attempt left
    is removed, so each step is logged once and the event files are the retry's alone."""
    import collections

    from riseup.models.train import engine

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "4", "--log-every", "1", "--val-every", "100", "--checkpoint-every", "100")
    real_step = engine.Trainer._train_step

    def failing_step(self, batches, meter):
        if self.step == 2:
            raise engine.NonFiniteLoss(f"non-finite loss at step {self.step}")
        return real_step(self, batches, meter)

    monkeypatch.setattr(engine.Trainer, "_train_step", failing_step)
    with pytest.raises(engine.NonFiniteLoss):
        runner.main(argv)
    directory = _only_run(root)
    assert runs.run_state(directory) == "resumable" and not (directory / "checkpoints" / "latest.pt").exists()

    monkeypatch.setattr(engine.Trainer, "_train_step", real_step)
    assert runner.main(argv) == 0
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["resumed_from_step"] is None
    rows = [json.loads(line) for line in (directory / runs.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    counts = collections.Counter((row["name"], row["step"]) for row in rows)
    assert counts and max(counts.values()) == 1
    assert len(list((directory / runs.TENSORBOARD_DIRNAME).iterdir())) == 1


def test_a_run_resumed_from_its_checkpoint_logs_each_step_once(tmp_path, monkeypatch):
    """A run that fails after its checkpoint is resumed from it and logs again the steps the failed attempt logged
    after it: the record keeps that attempt's rows up to the checkpoint's step only, and the resumed attempt's event
    file tells TensorBoard to drop the events after it, so each (name, step) is in the record once and TensorBoard
    reads each step once."""
    import collections
    import itertools

    from tensorboard.backend.event_processing import event_accumulator

    from riseup.models.train import engine

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "4", "--log-every", "1", "--val-every", "100", "--checkpoint-every", "2")
    real_step = engine.Trainer._train_step
    # TensorBoard reads a directory's event files in name order: each attempt's named in order, whatever second
    # it starts in.
    seconds, real_name = itertools.count(1_700_000_000), runs.event_file_name
    monkeypatch.setattr(runs, "event_file_name", lambda **_: real_name(seconds=next(seconds)))

    def failing_step(self, batches, meter):
        if self.step == 3:
            raise engine.NonFiniteLoss(f"non-finite loss at step {self.step}")
        return real_step(self, batches, meter)

    monkeypatch.setattr(engine.Trainer, "_train_step", failing_step)
    with pytest.raises(engine.NonFiniteLoss):
        runner.main(argv)
    directory = _only_run(root)
    logged = [json.loads(line) for line in (directory / runs.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    assert {row["step"] for row in logged} == {1, 2, 3}, "the failed attempt logged a step after its checkpoint"

    monkeypatch.setattr(engine.Trainer, "_train_step", real_step)
    assert runner.main(argv) == 0
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["resumed_from_step"] == 2
    rows = [json.loads(line) for line in (directory / runs.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    counts = collections.Counter((row["name"], row["step"]) for row in rows)
    assert max(counts.values()) == 1, [key for key, n in counts.items() if n > 1]
    assert sorted(row["step"] for row in rows if row["name"] == "train/loss") == [1, 2, 3, 4]
    events = event_accumulator.EventAccumulator(str(directory / runs.TENSORBOARD_DIRNAME))
    events.Reload()
    assert [event.step for event in events.Scalars("train/loss")] == [1, 2, 3, 4]


def test_a_run_whose_clear_was_killed_is_never_resumed_from_the_old_checkpoint(tmp_path, monkeypatch):
    """A clear killed midway leaves the discarded run's checkpoints and no manifest. The next run starts afresh, and,
    stopped before its own first checkpoint, still leaves nothing of that run to continue from."""
    from riseup.models.train import checkpoint, engine

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "2")
    assert runner.main(argv) == 0
    directory = _only_run(root)
    assert checkpoint.exists(directory)
    (directory / runs.MANIFEST_NAME).unlink()  # what clear_run_dir removes first

    def crash(self):
        raise RuntimeError("simulated crash")

    with monkeypatch.context() as patch:
        patch.setattr(engine.Trainer, "fit", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            runner.main(argv)
    assert not checkpoint.exists(directory)
    assert runner.main(argv) == 0
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["resumed_from_step"] is None


def test_overwrite_run_leaves_a_complete_run_whole_until_it_holds_the_marker(tmp_path, monkeypatch, capsys):
    """An overwrite discards a complete run only once it holds the run marker, after the normalisation: a refusal
    before then (a refused normalisation; another run taking the marker first) leaves the complete run whole."""
    from riseup.preprocessing.io import run_marker

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "2")
    assert runner.main(argv) == 0
    directory = _only_run(root)
    files = sorted(p.relative_to(directory) for p in directory.rglob("*"))

    def whole() -> bool:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        return manifest["status"] == "complete" and sorted(p.relative_to(directory) for p in directory.rglob("*")
                                                           if p.name != run_marker.MARKER) == files

    def refused(*args, **kwargs):
        raise ValueError("the normalisation refuses")

    with monkeypatch.context() as patch:
        patch.setattr(normalise, "load_or_fit", refused)
        assert runner.main([*argv, "--overwrite-run"]) == 1
    assert whole()

    real = normalise.load_or_fit
    taken = []

    def another_run_starts(*args, **kwargs):
        # Another run takes the marker while this one fits its normalisation.
        held = run_marker.hold(directory, command="another run")
        held.__enter__()
        taken.append(held)
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(normalise, "load_or_fit", another_run_starts)
        assert runner.main([*argv, "--overwrite-run"]) == _entry.EXIT_RUN_IN_PROGRESS
    assert whole()
    taken[0].__exit__(None, None, None)

    # Holding the marker, it discards the run whole: nothing of the old directory survives.
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    assert runner.main([*argv, "--overwrite-run"]) == 0
    assert not stray.exists() and not (directory / run_marker.MARKER).exists()
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["status"] == "complete"


def test_an_explicit_resume_reads_the_configuration_back_and_refuses_a_complete_run(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, "--max-steps", "4", "--checkpoint-every", "2")) == 0
    run_id = _only_run(root).name

    assert runner.main(["--data-root", str(root), "--resume", run_id]) == _entry.EXIT_ALREADY_COMPLETE
    out = capsys.readouterr()
    assert "configuration read from its manifest" in out.out
    assert f"run              : {run_id}  (complete" in out.out

    assert runner.main(["--data-root", str(root), "--resume", run_id, "--overwrite-run"]) == 0
    assert _only_run(root).name == run_id

    assert runner.main(["--data-root", str(root), "--resume", "pretrain-0123456789abcdef"]) == 2
    assert runner.main(["--data-root", str(root), "--resume", "no-such-run"]) == 2


def test_a_flag_the_model_ignores_does_not_change_the_run(tmp_path, capsys):
    """The run id hashes only the parameters the model consumes."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, "--dry-run", "--lr", "1e-3")) == 0
    first = capsys.readouterr().out
    assert runner.main(_argv(root, "--dry-run", "--lr", "1e-3", "--mask-ratio", "0.9")) == 0
    second = capsys.readouterr().out
    assert runner.main(_argv(root, "--dry-run", "--lr", "2e-3")) == 0
    third = capsys.readouterr().out

    def run_line(text):
        return next(line for line in text.splitlines() if line.startswith("run              :"))

    assert run_line(first) == run_line(second)
    assert run_line(first) != run_line(third)


def test_a_model_is_refused_under_an_objective_it_does_not_support(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, model="masked_encoder", objective="next_token")) == 2
    assert "supports ['masked_reconstruction']" in capsys.readouterr().err
    assert runner.main(_argv(root, *_helpers.FORECAST_FLAGS, model="causal_transformer",
                             objective="forecast")) == 2
    assert "supports ['next_token']" in capsys.readouterr().err


@pytest.mark.parametrize("model, objective", _helpers.CONTROL_PAIRS)
def test_a_control_pretrains_end_to_end(tmp_path, model, objective):
    """The controls run through the identical loop, loss
    and run store as everything else -- a control scored by a different code
    path is not a control."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    flags = _helpers.FORECAST_FLAGS if objective == "forecast" else []
    argv = _argv(root, "--max-steps", "4", "--val-every", "2", "--checkpoint-every", "2",
                 *flags, model=model, objective=objective)
    assert runner.main(argv) == 0
    directory = _only_run(root)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["steps"] == 4
    # Only what the control consumes is in its identity: no transformer sizes.
    assert manifest["spec"]["model"] == (
        {"key": model} if model == "dummy" else {"key": model, "period_days": 7}
    )
    assert manifest["spec"]["data"]["target_horizon_days"] == (1 if flags else None)
    assert (directory / "model.safetensors").exists()


def test_the_forecast_objective_and_the_reader_must_agree_on_a_target(tmp_path, capsys):
    """A configuration that does not fit together is bad arguments (exit 2), refused at planning."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, model="dummy", objective="forecast")) == 2
    assert "none is configured" in capsys.readouterr().err
    assert runner.main(_argv(root, *_helpers.FORECAST_FLAGS, model="dummy", objective="next_token")) == 2
    assert "ignores" in capsys.readouterr().err
    assert not (root / runs.RUNS_DIRNAME).exists()  # a refusal leaves nothing


@pytest.mark.parametrize("model, objective, extra, reason", [
    ("dummy", "forecast", [], "none is configured"),
    ("dummy", "next_token", _helpers.FORECAST_FLAGS, "ignores"),
    ("masked_encoder", "next_token", [], "is not trained under objective"),
], ids=["forecast-without-a-target", "a-target-nothing-reads", "model-and-objective"])
def test_a_dry_run_refuses_what_the_run_would_refuse(tmp_path, capsys, model, objective, extra, reason):
    """The dry run checks the configuration the run would check, so it never names a run that would be
    refused; and the configurations that fit still plan."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, *extra, "--dry-run", model=model, objective=objective)) == 2
    err = capsys.readouterr().err
    assert "bad configuration" in err and reason in err, err
    assert not (root / runs.RUNS_DIRNAME).exists()
    assert runner.main(_argv(root, *_helpers.FORECAST_FLAGS, "--dry-run", model="dummy", objective="forecast")) == 0
    assert runner.main(_argv(root, "--dry-run", model="dummy", objective="next_token")) == 0


def test_model_and_objective_are_required_without_resume(tmp_path):
    assert runner.main(["--data-root", str(tmp_path)]) == 2


def test_the_gap_budget_has_no_default(tmp_path, capsys):
    """max_gap_days is value-deciding, so it is required."""
    argv = [a for a in _argv(tmp_path, "--dry-run") if a not in ("--max-gap-days", "7")]
    assert runner.main(argv) == 2
    assert "--max-gap-days is required" in capsys.readouterr().err


def test_the_day_start_hour_has_no_default(tmp_path, capsys):
    """The hour a window's days start at decides which hours it holds, so it is required."""
    argv = _argv(tmp_path, "--dry-run")
    at = argv.index("--day-start-hour")
    del argv[at:at + 2]
    assert runner.main(argv) == 2
    assert "--day-start-hour is required" in capsys.readouterr().err


def test_the_day_start_hour_is_part_of_what_a_run_is(tmp_path, capsys):
    """Two runs that differ only in their days' start hour hold different windows, so they are two runs."""
    root = _helpers.store(tmp_path / "store", n_participants=8)

    def run_line(hour: str) -> str:
        argv = _argv(root, "--dry-run")
        argv[argv.index("--day-start-hour") + 1] = hour
        assert runner.main(argv) == 0
        out = capsys.readouterr().out
        assert f"day_start_hour={hour}" in out
        return next(line for line in out.splitlines() if line.startswith("run              :"))

    assert run_line("0") != run_line("12")


def test_a_record_from_before_the_day_start_hour_is_not_resumed():
    manifest = {"data": {"epoch_length_s": 3600, "channels": ["steps"], "window_len": 3, "step_size": 1,
                         "max_gap_days": 7, "batch_size": 8}, "train_config": {}}
    with pytest.raises(ValueError, match="predates day_start_hour"):
        runner._configs_from_manifest(manifest, "data/AoU")


def test_the_command_line_offers_every_parameter_a_part_declares(tmp_path):
    """A declared parameter with no flag would be consumed at its builder's
    default and recorded nowhere, so changing that default would not change
    the run's identity. Every ``params`` name has a flag, for every entry."""
    from riseup.models import registry

    for model in runner.PRETRAINABLE_MODELS:
        objective = registry.MODELS.get(model).spec.objectives[0]
        args = runner.get_args(_argv(tmp_path, model=model, objective=objective))
        _, train_config, _ = runner._configs(args, tmp_path)
        assert set(train_config.model_params) == set(registry.MODELS.get(model).params), model
        assert set(train_config.objective_params) == set(registry.OBJECTIVES.get(objective).params)
    for key in registry.OPTIMISERS.keys():
        args = runner.get_args(_argv(tmp_path, "--optimiser", key))
        _, train_config, _ = runner._configs(args, tmp_path)
        offered = set(train_config.optimiser_params)
        # `betas` and `lr_multipliers` are the fine-tuning knobs no command line sets
        # yet; a run records their defaults through the manifest's train_config,
        # never silently through the id.
        assert offered <= set(registry.OPTIMISERS.get(key).params) and "lr" in offered
    for key in registry.SCHEDULERS.keys():
        args = runner.get_args(_argv(tmp_path, "--scheduler", key))
        _, train_config, _ = runner._configs(args, tmp_path)
        assert set(train_config.scheduler_params) <= set(registry.SCHEDULERS.get(key).params)


@pytest.mark.parametrize(
    "owner, name, flag",
    [("objectives", "LOSSES", "--loss"), ("config", "PRECISIONS", "--precision"), ("config", "DEVICES", "--device")],
)
def test_the_command_lines_choices_are_read_from_their_one_definition(monkeypatch, owner, name, flag):
    """A loss, precision or device added where it is defined is offered at once: no flag respells the list."""
    from riseup.models import objectives
    from riseup.models.train import config

    module = {"objectives": objectives, "config": config}[owner]
    extended = (*getattr(module, name), "another")
    monkeypatch.setattr(module, name, extended)
    assert list(runner.build_parser()._option_string_actions[flag].choices) == list(extended)


def test_every_default_the_command_line_gives_a_trainconfig_field_is_the_fields_own(monkeypatch):
    """A flag filling a TrainConfig field defaults to that field's default, read from it, so the two cannot drift."""
    import dataclasses

    from riseup.models.train.config import TrainConfig

    moved = {}
    for field in dataclasses.fields(TrainConfig):
        default = field.default
        if isinstance(default, bool) or not isinstance(default, (int, float, str)):
            continue  # required, a factory, None, or a switch (store_true)
        moved[field.name] = "moved" if isinstance(default, str) else default + 7
        monkeypatch.setattr(TrainConfig, field.name, moved[field.name])
    actions = runner.build_parser()._option_string_actions
    offered = {name: actions["--" + name.replace("_", "-")].default for name in moved}
    assert offered == moved


def _run_id(root, *extra, capsys):
    assert runner.main(_argv(root, "--dry-run", *extra)) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("run "))
    return line.split(":", 1)[1].split()[0]


def test_the_validation_settings_are_part_of_what_a_run_is(tmp_path, capsys):
    """Validation picks the shipped weights and may end the run, so its
    settings change the id; how often a run logs or checkpoints does not."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    base = _run_id(root, capsys=capsys)
    assert _run_id(root, "--patience", "3", capsys=capsys) != base
    assert _run_id(root, "--val-windows-per-participant", "1", capsys=capsys) != base
    assert _run_id(root, "--val-every", "7", capsys=capsys) != base
    assert _run_id(root, "--log-every", "7", "--checkpoint-every", "7", capsys=capsys) == base


def test_early_stopping_ends_complete_and_ships_the_best_weights(tmp_path, capsys):
    """A run early stopping chose to end is finished, not resumable, and
    its artifact is its best-validation weights, recorded as such."""
    import torch
    from safetensors.torch import load_file

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "40", "--val-every", "2", "--patience", "1",
                 "--min-delta", "1e9")
    assert runner.main(argv) == 0
    directory = _only_run(root)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["stop_reason"] == "early_stop"
    assert manifest["steps"] == 4
    assert manifest["artifact_from"]["checkpoint"] == "best"
    assert manifest["artifact_from"]["val_loss"] is not None
    assert manifest["spec"]["selection"]["patience"] == 1
    assert manifest["byte_budget_bytes"] > 0 and "epochs_completed" in manifest

    shipped = load_file(str(directory / "model.safetensors"))
    best_state = torch.load(directory / "checkpoints" / "best.pt", weights_only=False)
    assert manifest["artifact_from"]["step"] == best_state["step"]
    best = best_state["model"]
    assert shipped.keys() == best.keys()
    assert all(torch.equal(shipped[k], best[k]) for k in shipped)
    assert runner.main(argv) == _entry.EXIT_ALREADY_COMPLETE


def test_patience_without_a_pre_training_selection_set_is_refused(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, "--max-steps", "4", "--patience", "2")
    argv[argv.index("--pretrain-select-fraction") + 1] = "0"
    assert runner.main(argv) == 2
    assert "no validation sample" in capsys.readouterr().err
    assert runner.main([*argv, "--dry-run"]) == 2
    assert "no validation sample" in capsys.readouterr().err
    assert not (root / runs.RUNS_DIRNAME).exists()


def test_the_training_menus_add_adam_and_sgd_to_pretraining_and_change_nothing_else(tmp_path):
    """--optimiser lists OPTIMISERS' keys, so adam and sgd become pre-training
    choices; its default stays adamw, and --scheduler keeps its two per-step schedulers (the epoch schedulers are a
    separate registry)."""
    from riseup.models.train.config import TrainConfig

    parser = runner.build_parser()
    actions = {a.dest: a for a in parser._actions}
    assert sorted(actions["optimiser"].choices) == ["adam", "adamw", "sgd"]
    assert actions["optimiser"].default == TrainConfig.optimiser == "adamw"
    assert sorted(actions["scheduler"].choices) == ["constant", "warmup_cosine"]
    args = runner.get_args(_argv(tmp_path))
    _, train_config, _ = runner._configs(args, tmp_path)
    assert train_config.optimiser == "adamw"
