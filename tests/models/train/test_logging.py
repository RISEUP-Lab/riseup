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
