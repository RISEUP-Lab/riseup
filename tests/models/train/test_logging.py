"""The local record keeps everything; the W&B sink lets through floats over enough people."""

from __future__ import annotations

import json
import sys
import types

import pytest

pytest.importorskip("torch")

from riseup.models.train.logging import local  # noqa: E402
from riseup.models.train.logging import wandb_sink  # noqa: E402
from riseup.models.train.meters import Scalar  # noqa: E402
from riseup.preprocessing import schema  # noqa: E402


class _FakeRun:
    def __init__(self):
        self.logged, self.finished = [], None

    def log(self, values, step):
        self.logged.append((step, values))

    def finish(self, exit_code=0):
        self.finished = exit_code


@pytest.fixture
def fake_wandb(monkeypatch):
    module = types.ModuleType("wandb")
    module.calls = []
    module.run = _FakeRun()
    module.Settings = lambda **kwargs: kwargs

    def init(**kwargs):
        module.calls.append(kwargs)
        return module.run

    module.init = init
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def _sink(**kwargs):
    defaults = dict(project="p", name="run-1", config={"train": {"lr": 1e-3}, "root_kind": "local"})
    defaults.update(kwargs)
    return wandb_sink.WandbSink(**defaults)


def test_wandb_is_initialised_with_no_console_code_git_or_metadata(fake_wandb, tmp_path):
    sink = _sink()
    (call,) = fake_wandb.calls
    assert call["settings"] == {
        "console": "off",
        "save_code": False,
        "disable_git": True,
        "x_disable_meta": True,
        "x_disable_stats": False,  # system metrics stay on: they describe the machine
        "x_save_requirements": False,  # no package list (no metadata)
        "host": wandb_sink.NEUTRAL_HOST,  # W&B's run record names the machine even with metadata off
        "quiet": True,  # one W&B run per round: no block of W&B's own output per round
        "reinit": "finish_previous",  # a run left open is finished, never extended by the next round's
    }
    assert wandb_sink.NEUTRAL_HOST == "riseup"
    assert call["name"] == "run-1" and call["config"]["root_kind"] == "local"
    scratch = call["dir"]
    sink.close(0)
    assert fake_wandb.run.finished == 0
    import os

    assert not os.path.exists(scratch)


def test_a_value_over_too_few_participants_is_withheld_and_counted(fake_wandb):
    sink = _sink()
    floor = schema.DISCLOSURE_FLOOR
    # The floor is the largest count withheld: a value over 19 or 20 people stays, over 21 it is sent.
    sink.log_scalars([
        Scalar("train/loss", 0.5, 10, floor + 1),
        Scalar("val/loss", 0.6, 10, floor - 1),
        Scalar("val/acc", 0.7, 10, floor),
        Scalar("train/lr", 1e-3, 10, None),
        Scalar("train/mse", float("nan"), 10, floor + 1),
    ])
    assert fake_wandb.run.logged == [(10, {"train/loss": 0.5, "train/lr": 1e-3})]
    assert (sink.n_sent, sink.n_withheld) == (2, 2)


@pytest.mark.parametrize(
    "bad",
    [
        Scalar("train/loss", "0.5", 1, 50),
        Scalar("train/loss", [0.5], 1, 50),
        Scalar("train/loss", True, 1, 50),
        Scalar("sub-001", 0.5, 1, 50),
        Scalar("train/Sub 001", 0.5, 1, 50),
    ],
)
def test_anything_but_a_named_float_is_refused(fake_wandb, bad):
    with pytest.raises((TypeError, ValueError)):
        _sink().log_scalars([bad])
    assert fake_wandb.run.logged == []


def test_the_sink_has_no_route_for_weights_text_or_images(fake_wandb):
    sink = _sink()
    for name in ("watch", "save", "log_artifact", "log_model", "log_text", "log_histogram", "log_figure"):
        assert not hasattr(sink, name), name


@pytest.mark.parametrize(
    "config",
    [
        {"data_root": "somewhere"},
        {"data": {"participant_ids": ["a"]}},
        {"note": "gs://bucket-name/x"},
        {"note": "data/AoU"},
        {"thing": object()},
    ],
)
def test_a_config_naming_a_place_or_a_person_is_refused_before_anything_is_sent(fake_wandb, config):
    with pytest.raises((TypeError, ValueError)):
        _sink(config=config)
    assert fake_wandb.calls == []


def test_the_local_record_keeps_what_the_sink_withholds(tmp_path):
    logger = local.LocalLogger(tmp_path / "run")
    logger.log_scalars([Scalar("val/loss", 0.6, 10, 3)])
    logger.log_text("note", "anything", 10)
    logger.close()
    (row,) = [json.loads(line) for line in (tmp_path / "run" / local.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    assert row == {"name": "val/loss", "value": 0.6, "step": 10, "n_participants": 3}
    assert list((tmp_path / "run" / local.TENSORBOARD_DIRNAME).iterdir())


def test_the_record_is_written_at_the_names_the_run_store_defines(tmp_path, monkeypatch):
    """``io/runs.py`` defines every name under ``runs/``: the record follows it, keeping no copy of its own."""
    from riseup.models.io import runs

    monkeypatch.setattr(runs, "SCALARS_NAME", "record.jsonl")
    monkeypatch.setattr(runs, "TENSORBOARD_DIRNAME", "events")
    logger = local.LocalLogger(tmp_path / "run")
    logger.log_scalars([Scalar("train/loss", 0.5, 1, 30)])
    logger.close()
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["events", "record.jsonl"]


def test_a_bucket_run_is_written_to_scratch_mirrored_and_the_scratch_deleted(tmp_path):
    from pyarrow import fs

    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    (tmp_path / "bucket").mkdir()
    logger = local.LocalLogger("gs://bucket/runs/r1", filesystem=bucket)
    scratch = logger.directory
    assert tmp_path not in scratch.parents

    logger.log_scalars([Scalar("train/loss", 1.0, 1, 40)])
    logger.mirror()
    published = tmp_path / "bucket" / "runs" / "r1"
    assert (published / local.SCALARS_NAME).read_text(encoding="utf-8").count("\n") == 1

    logger.log_scalars([Scalar("train/loss", 0.9, 2, 40)])
    logger.close()
    assert (published / local.SCALARS_NAME).read_text(encoding="utf-8").count("\n") == 2
    assert list((published / local.TENSORBOARD_DIRNAME).iterdir())
    assert not scratch.exists()


@pytest.mark.parametrize("on_a_bucket", [False, True])
def test_a_resumed_run_continues_the_record(tmp_path, on_a_bucket):
    """A second logger on the same run directory (a resume) adds to the record; on a bucket the
    published file is replaced whole, so the scratch copy starts from it."""
    from pyarrow import fs

    if on_a_bucket:
        (tmp_path / "bucket").mkdir()
        run_dir, filesystem = "gs://bucket/runs/r1", fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
        published = tmp_path / "bucket" / "runs" / "r1"
    else:
        run_dir = published = tmp_path / "runs" / "r1"
        filesystem = None
    for step, value in ((20, 1.0), (40, 0.9)):
        logger = local.LocalLogger(run_dir, filesystem=filesystem, tensorboard=False)
        logger.log_scalars([Scalar("train/loss", value, step, 40)])
        logger.close()
    rows = [json.loads(line) for line in (published / local.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [20, 40]


@pytest.mark.parametrize("on_a_bucket", [False, True])
def test_a_run_continued_from_its_checkpoint_keeps_its_record_up_to_it(tmp_path, on_a_bucket):
    """A run resumed from its checkpoint logs the steps after it again: ``continue_from`` keeps the record's rows up
    to the checkpoint's step (a torn row dropped), here and in the copy a bucket publishes."""
    from pyarrow import fs

    if on_a_bucket:
        (tmp_path / "bucket").mkdir()
        run_dir, filesystem = "gs://bucket/runs/r1", fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
        published = tmp_path / "bucket" / "runs" / "r1"
    else:
        run_dir = published = tmp_path / "runs" / "r1"
        filesystem = None
    logger = local.LocalLogger(run_dir, filesystem=filesystem, tensorboard=False)
    logger.log_scalars([Scalar("train/loss", 1.0 - step / 10, step, 40) for step in (1, 2, 3)])
    logger.close()
    with open(published / local.SCALARS_NAME, "a", encoding="utf-8", newline="\n") as torn:
        torn.write('{"name": "train/loss", "val')
    logger = local.LocalLogger(run_dir, filesystem=filesystem, tensorboard=False)
    logger.continue_from(2)
    logger.log_scalars([Scalar("train/loss", 0.6, 3, 40)])
    logger.close()
    rows = [json.loads(line) for line in (published / local.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
    assert [(row["step"], row["value"]) for row in rows] == [(1, 0.9), (2, 0.8), (3, 0.6)]


def test_a_continuation_killed_while_it_rewrites_the_record_leaves_the_record_whole(tmp_path, monkeypatch):
    """``continue_from`` rewrites ``scalars.jsonl`` beside it and renames it into place: a process killed while it
    writes (here, a write that truncates its file and dies) leaves the record as it was."""
    import pathlib

    run_dir = tmp_path / "runs" / "r1"
    logger = local.LocalLogger(run_dir, tensorboard=False)
    logger.log_scalars([Scalar("train/loss", 1.0 - step / 10, step, 40) for step in (1, 2, 3)])
    logger.close()
    before = (run_dir / local.SCALARS_NAME).read_bytes()

    def killed(self, *args, **kwargs):
        open(self, "wb").close()  # the file opened for writing, truncated, then the process dies
        raise KeyboardInterrupt

    logger = local.LocalLogger(run_dir, tensorboard=False)
    monkeypatch.setattr(pathlib.Path, "write_text", killed)
    monkeypatch.setattr(pathlib.Path, "write_bytes", killed)
    with pytest.raises(KeyboardInterrupt):
        logger.continue_from(2)
    monkeypatch.undo()
    assert (run_dir / local.SCALARS_NAME).read_bytes() == before
    assert sorted(p.name for p in run_dir.iterdir()) == [local.SCALARS_NAME]  # no temporary file left behind


def test_the_event_file_names_no_machine_and_reads_back_in_tensorboard(tmp_path):
    """The run's TensorBoard file is named by the run store (``runs.event_file_name``: the neutral host, never the
    machine's name), and its scalars, text, histograms and figures read back in TensorBoard; a run continued from its
    checkpoint purges TensorBoard's events after it."""
    import os
    import re

    import numpy as np

    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from tensorboard.backend.event_processing import event_accumulator

    from riseup.models.io import runs

    logger = local.LocalLogger(tmp_path / "run")
    logger.log_scalars([Scalar("train/loss", 0.6, 1, 30), Scalar("train/loss", 0.5, 2, 30)])
    logger.log_text("note", "anything", 1)
    logger.log_histogram("weights", np.arange(10.0), 1)
    figure = Figure()
    figure.add_subplot().plot([0, 1], [1, 0])
    logger.log_figure("curve", figure, 1)
    logger.continue_from(1)
    logger.log_scalars([Scalar("train/loss", 0.4, 2, 30)])
    logger.close()
    (event_file,) = (tmp_path / "run" / local.TENSORBOARD_DIRNAME).iterdir()
    assert re.fullmatch(rf"events\.out\.tfevents\.\d{{10}}\.{re.escape(runs.NEUTRAL_HOST)}\.{os.getpid()}\.[0-9a-f]+",
                        event_file.name), event_file.name
    events = event_accumulator.EventAccumulator(str(event_file.parent), size_guidance={"tensors": 0, "images": 0})
    events.Reload()
    tags = events.Tags()
    assert [(event.step, event.value) for event in events.Scalars("train/loss")] == [
        (1, pytest.approx(0.6)), (2, pytest.approx(0.4))]
    assert "weights" in tags["histograms"] and "curve" in tags["images"]
    assert any(tag.startswith("note") for tag in tags["tensors"]), tags["tensors"]
