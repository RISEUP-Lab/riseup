"""``python -m riseup.run.predict``: a run's artifact applied to a split, into a predictions run."""

from __future__ import annotations

import dataclasses
import json
import os

import pytest

pytest.importorskip("torch")

from riseup.models import predict as verb  # noqa: E402
from riseup.models import schema  # noqa: E402
from riseup.models.io import runs  # noqa: E402
from riseup.run import _entry  # noqa: E402
from riseup.run import predict as runner  # noqa: E402
from riseup.run import pretrain as pretrain_runner  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models.test_pretrain_runner import _argv as _pretrain_argv  # noqa: E402


def _pretrained(root, model="dummy", objective="forecast", **kwargs):
    flags = _helpers.FORECAST_FLAGS if objective == "forecast" else []
    argv = _pretrain_argv(root, "--max-steps", "4", "--val-every", "2", "--checkpoint-every", "2",
                          *flags, model=model, objective=objective)
    assert pretrain_runner.main(argv) == 0
    return next(r for r in runs.list_runs(root) if r.startswith("pretrain-"))


def _argv(root, run_id, *extra, split="pretrain_held_out", checkpoint=None):
    chosen = [] if checkpoint is None else ["--checkpoint", checkpoint]
    return ["--data-root", str(root), "--run", run_id, "--split", split, *chosen,
            "--batch-size", "8", "--device", "cpu", *extra]


def _manifest(root, run_id):
    return json.loads((runs.run_dir(root, run_id) / runs.MANIFEST_NAME).read_text(encoding="utf-8"))


@pytest.mark.parametrize("model, objective", _helpers.CONTROL_PAIRS + _helpers.PAIRS)
def test_a_predict_run_writes_one_row_per_test_window(tmp_path, model, objective):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root, model=model, objective=objective)
    assert runner.main(_argv(root, source)) == 0

    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    manifest = _manifest(root, run_id)
    assert manifest["status"] == "complete"
    assert manifest["spec"]["source"] == {"run_id": source, "split": "pretrain_held_out", "checkpoint": "artifact"}
    assert manifest["spec"]["model"] == _manifest(root, source)["spec"]["model"]
    assert manifest["output_kind"] == "error" and manifest["outputs"] == ["surprise"]

    table = runs.read_predictions(root, run_id)
    schema.assert_predictions(table)
    assert len(table) == manifest["n_rows"] == manifest["n_windows"] - manifest["n_windows_unscored"]
    assert set(table["output"]) == {"surprise"} and (table["value"] >= 0).all()
    assert table["run_id"].eq(run_id).all()
    assert (table["window_end"] - table["window_start"]).eq(pd_days(3)).all()

    from riseup.models.data import reader
    from riseup.preprocessing.outcomes import splits

    index = reader.cohort_shards(root, epoch_length_s=3600)
    parts = splits.assign(index["participant_id"], pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25, seed=1234,
                          strategy="permutation")
    assert set(table["participant_id"]) <= set(parts["pretrain_held_out"])


def pd_days(n):
    import pandas as pd

    return pd.Timedelta(n, "D")


def test_the_same_artifact_on_two_splits_is_two_runs_and_twice_on_one_is_refused(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    assert runner.main(_argv(root, source, split="pretrain_held_out")) == 0
    assert runner.main(_argv(root, source, split="pretrain_select")) == 0
    assert len([r for r in runs.list_runs(root) if r.startswith("predict-")]) == 2

    assert runner.main(_argv(root, source, split="pretrain_held_out")) == _entry.EXIT_ALREADY_COMPLETE
    assert "--overwrite-run" in capsys.readouterr().err
    assert runner.main(_argv(root, source, "--overwrite-run", split="pretrain_held_out")) == 0
    assert len([r for r in runs.list_runs(root) if r.startswith("predict-")]) == 2


def test_overwrite_run_leaves_a_complete_prediction_whole_until_it_holds_the_marker(tmp_path, monkeypatch, capsys):
    """An overwrite discards a complete prediction only once it holds the run marker: a refusal before then (the
    normalisation refused; another run taking the marker first) leaves the complete prediction whole, and the run
    holding the marker discards all of it."""
    from riseup.models.data import normalise
    from riseup.preprocessing.io import run_marker

    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    argv = _argv(root, source)
    assert runner.main(argv) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    directory = runs.run_dir(root, run_id)
    files = sorted(p.relative_to(directory) for p in directory.rglob("*"))

    def whole() -> bool:
        return _manifest(root, run_id)["status"] == "complete" and sorted(
            p.relative_to(directory) for p in directory.rglob("*") if p.name != run_marker.MARKER) == files

    def refused(*args, **kwargs):
        raise ValueError("the normalisation refuses")

    with monkeypatch.context() as patch:
        patch.setattr(normalise, "transform_from_state_dict", refused)
        assert runner.main([*argv, "--overwrite-run"]) == 1
    assert whole()

    real = normalise.transform_from_state_dict
    taken = []

    def another_run_starts(*args, **kwargs):
        # Another run takes the marker while this one reads its normalisation.
        held = run_marker.hold(directory, command="another run")
        held.__enter__()
        taken.append(held)
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(normalise, "transform_from_state_dict", another_run_starts)
        assert runner.main([*argv, "--overwrite-run"]) == _entry.EXIT_RUN_IN_PROGRESS
    assert whole()
    taken[0].__exit__(None, None, None)

    # Holding the marker, it discards the run whole: nothing of the old directory survives.
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    assert runner.main([*argv, "--overwrite-run"]) == 0
    assert not stray.exists() and not (directory / run_marker.MARKER).exists()
    assert _manifest(root, run_id)["status"] == "complete"


def test_a_prediction_completed_before_this_one_held_the_marker_is_refused_and_left_whole(tmp_path, monkeypatch):
    """What the directory holds under the marker decides: one another process completed after this one first looked
    is never redone without ``--overwrite-run``."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, _pretrained(root))
    assert runner.main(argv) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    directory = runs.run_dir(root, run_id)
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    with monkeypatch.context() as patch:
        patch.setattr(runs, "run_state", lambda *args, **kwargs: "absent")  # the first look, before it was complete
        assert runner.main(argv) == _entry.EXIT_ALREADY_COMPLETE
    assert {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


def test_a_prediction_whose_clear_was_killed_finishes_it_first(tmp_path):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = _argv(root, _pretrained(root))
    assert runner.main(argv) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    directory = runs.run_dir(root, run_id)
    (directory / runs.MANIFEST_NAME).unlink()  # what clear_run_dir removes first
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    assert runner.main(argv) == 0
    assert not stray.exists() and _manifest(root, run_id)["status"] == "complete"


def test_the_last_weights_are_a_different_run_from_the_shipped_artifact(tmp_path):
    """The default is what the run shipped; ``last`` is the weights it ended on."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root, model="causal_transformer", objective="next_token")
    assert runner.main(_argv(root, source)) == 0
    assert runner.main(_argv(root, source, checkpoint="last")) == 0
    ids = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    assert len(ids) == 2
    assert {_manifest(root, r)["spec"]["source"]["checkpoint"] for r in ids} == {"artifact", "last"}


def test_a_dry_run_prices_the_read_and_writes_nothing(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    before = runs.list_runs(root)
    assert runner.main(_argv(root, source, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "epochs read" in out and "run              : predict-" in out
    assert runs.list_runs(root) == before


def test_a_source_that_did_not_finish_or_does_not_exist_is_refused(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    directory = runs.run_dir(root, source)
    manifest = _manifest(root, source)
    (directory / runs.MANIFEST_NAME).write_text(json.dumps({**manifest, "status": "failed"}), encoding="utf-8", newline="\n")
    assert runner.main(_argv(root, source)) == 1
    assert "not complete" in capsys.readouterr().err

    assert runner.main(_argv(root, "pretrain-0123456789abcdef")) == 2
    assert runner.main(_argv(root, "not-a-run-id")) == 2


def test_the_predictions_carry_no_truth_and_no_session(tmp_path):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    assert runner.main(_argv(root, source)) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    table = runs.read_predictions(root, run_id)
    assert list(table.columns) == schema.PREDICTION_COLUMNS
    assert not {"observed", "label", "session_id", "target"} & set(table.columns)


def test_a_window_with_nothing_scored_gets_no_row_and_is_counted(tmp_path, monkeypatch, capsys):
    """🛑 An all-gap window is enumerable; a surprise of zero for it would be a
    computed-nothing that reads as data. The summary counts it apart from the windows scored."""
    import torch

    from riseup.models import objectives

    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    original = objectives.Forecast.step

    def unscored_first_window(self, model, batch, transform, *, device, generator=None):
        output = original(self, model, batch, transform, device=device, generator=generator)
        surprise = output.per_window["surprise"].clone()
        surprise[0] = float("nan")
        return output._replace(per_window={"surprise": surprise})

    monkeypatch.setattr(objectives.Forecast, "step", unscored_first_window)
    assert runner.main(_argv(root, source)) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    manifest = _manifest(root, run_id)
    assert manifest["n_windows_unscored"] >= 1
    table = runs.read_predictions(root, run_id)
    assert len(table) == manifest["n_windows"] - manifest["n_windows_unscored"]
    assert table["value"].notna().all()
    assert (f"{len(table):,} scored of {manifest['n_windows']:,}; {manifest['n_windows_unscored']:,} with "
            "nothing scored and no row") in capsys.readouterr().out


def test_a_source_from_before_the_day_start_hour_is_not_applied():
    """Its record does not say which hours a window held, so nothing applied to it could say what it scored."""
    manifest = {"run_id": "pretrain-0123456789abcdef",
                "data": {"epoch_length_s": 3600, "channels": ["steps"], "window_len": 3, "max_gap_days": 7}}
    with pytest.raises(ValueError, match="predates day_start_hour"):
        verb.reader_config_from_manifest(manifest, "data/AoU")


def test_the_split_is_required_and_the_checkpoint_defaults_to_the_artifact():
    with pytest.raises(SystemExit):
        runner.get_args(["--data-root", "x", "--run", "pretrain-0123456789abcdef"])
    args = runner.get_args(["--data-root", "x", "--run", "pretrain-0123456789abcdef", "--split", "pretrain_held_out"])
    assert args.checkpoint == "artifact"
    source = {"run_id": "pretrain-0123456789abcdef", "spec": runs.RunSpec(
        verb="pretrain", model={"key": "dummy"}).payload()}
    with pytest.raises(ValueError, match="split must be one of"):
        verb.build_predict_spec(source, split="all", checkpoint="artifact", canonical_build_id=None)
    with pytest.raises(ValueError, match="checkpoint must be one of"):
        verb.build_predict_spec(source, split="pretrain_held_out", checkpoint="best", canonical_build_id=None)


def test_a_predict_runs_id_names_the_build_it_reads():
    """On a root rebuilt since the source run, the predictions are another run;
    on the source's build, the id is the one it always was."""
    built = runs.RunSpec(verb="pretrain", model={"key": "dummy"}, canonical_build_id="a" * 32)
    source = {"run_id": "pretrain-0123456789abcdef", "spec": built.payload()}
    same = verb.build_predict_spec(source, split="pretrain_held_out", checkpoint="artifact", canonical_build_id="a" * 32)
    rebuilt = verb.build_predict_spec(source, split="pretrain_held_out", checkpoint="artifact", canonical_build_id="b" * 32)
    assert same.canonical_build_id == "a" * 32 and rebuilt.canonical_build_id == "b" * 32
    assert runs.compute_run_id(same) != runs.compute_run_id(rebuilt)
    old = dataclasses.replace(built, verb="predict", optimiser={}, scheduler={}, max_steps=None, grad_clip=None,
                              selection=None, source={"run_id": source["run_id"], "split": "pretrain_held_out",
                                                      "checkpoint": "artifact"})
    assert runs.compute_run_id(same) == runs.compute_run_id(old)


def test_a_prediction_registers_while_it_reads_and_none_starts_while_a_run_writes_the_dataset(tmp_path, capsys):
    from riseup.preprocessing.io import run_marker

    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    with run_marker.hold(root, command="python -m riseup.run.coverage --apply"):
        assert runner.main(_argv(root, source)) == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert [r for r in runs.list_runs(root) if r.startswith("predict-")] == []
    seen = []
    predict = verb.predict

    def watched(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(root))
        return predict(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(verb, "predict", watched)
        assert runner.main(_argv(root, source)) == 0
    ((record),) = seen
    assert record["command"].startswith("python -m riseup.run.predict") and record["reads"]["tables"] is True
    assert not (root / run_marker.READING).exists()


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="a folder's write permission is not "
                                                                            "enforced here")
def test_a_prediction_from_a_folder_it_cannot_write_runs_unregistered_with_one_warning(tmp_path, capsys):
    """Its predictions go elsewhere (--output-dir), so it runs on a folder shared read-only: one warning line says it
    is not registered as reading the folder, and nothing is written there."""
    from riseup.preprocessing.io import run_marker

    root = _helpers.store(tmp_path / "store", n_participants=8)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert pretrain_runner.main(_pretrain_argv(root, "--max-steps", "4", "--val-every", "2", "--checkpoint-every", "2",
                                               *_helpers.FORECAST_FLAGS, "--output-dir", str(elsewhere),
                                               model="dummy", objective="forecast")) == 0
    source = next(r for r in runs.list_runs(elsewhere) if r.startswith("pretrain-"))
    in_root = sorted(root.rglob("*"))
    capsys.readouterr()
    root.chmod(0o555)
    try:
        with pytest.warns(run_marker.NotRegistered) as warned:  # printed by the runner as one "Warning: ..." line
            assert runner.main(_argv(root, source, "--output-dir", str(elsewhere))) == 0
    finally:
        root.chmod(0o755)
    assert [str(w.message).split(":")[0] for w in warned if w.category is run_marker.NotRegistered] == [
        "this run is not registered as reading the dataset"]
    assert "Traceback" not in capsys.readouterr().err
    assert any(r.startswith("predict-") for r in runs.list_runs(elsewhere))
    assert sorted(root.rglob("*")) == in_root  # nothing written to the dataset folder


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="a folder's write permission is not "
                                                                            "enforced here")
def test_a_prediction_into_a_folder_it_cannot_write_is_refused_in_one_line(tmp_path, capsys):
    """Its predictions would go under the dataset folder, which it cannot write: refused, exit 1, one line and no
    traceback, before anything is read."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert pretrain_runner.main(_pretrain_argv(root, "--max-steps", "4", "--val-every", "2", "--checkpoint-every", "2",
                                               *_helpers.FORECAST_FLAGS, model="dummy", objective="forecast")) == 0
    source = next(r for r in runs.list_runs(root) if r.startswith("pretrain-"))
    before = sorted(root.rglob("*"))
    capsys.readouterr()
    root.chmod(0o555)
    (root / "runs").chmod(0o555)
    try:
        assert runner.main(_argv(root, source)) == 1
    finally:
        (root / "runs").chmod(0o755)
        root.chmod(0o755)
    err = capsys.readouterr().err
    assert "REFUSED: this run cannot register as reading the dataset: " in err and "where it writes its results" in err
    assert "Traceback" not in err
    assert sorted(root.rglob("*")) == before  # nothing written
