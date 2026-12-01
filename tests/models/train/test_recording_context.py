"""The recording context itself, the pre-training engine through it, the sink's floor, the one ``wandb`` importer.

The names it pins:
``riseup.models.train.logging.recording.RecordingContext`` (implements ``TrialContext``:
``directory``, ``report(step, scalars, *, epoch=None)``) and
``recording.recording_factory(*, wandb=None)`` returning a ``ContextFactory``
(``(round directory, the round's identity labels) -> context``). What it pins:

- the factory makes a ``RecordingContext`` for the round directory it is given, with the
  protocol's ``report``; ``wandb`` is keyword-only and ``None`` by default;
- **a report becomes rows of ``history.parquet``**: one per scalar, ``set`` and
  ``name`` split from the scalar's ``<set>/<name>``, its step, the epoch reported, its value
  and participant count (``None`` as a missing count), the seconds since the round began;
  the local record keeps what an export would withhold (a NaN, a value over two people);
- **without W&B the context never imports ``wandb``** (checked in a fresh process) and
  writes no ``wandb/``;
- **the pre-training engine reports per optimiser step through the same context**:
  the round's history holds, at every step, the training loss, learning rate, gradient
  norm and throughput, and its TensorBoard holds them; **its existing local record and
  TensorBoard keep working** (``scalars.jsonl`` and event files in the run directory, the
  scalars those of a run without a context);
- **the sink's floor**: it refuses ``floor=None`` or anything below
  ``schema.DISCLOSURE_FLOOR`` (W&B receives nothing over 20 participants or fewer, on any
  root), withholds a value over that many or fewer, and its default stays ``schema.DISCLOSURE_FLOOR``;
- ``wandb_sink.py`` stays the only importer of ``wandb``, and the sweep that says so
  (``tests/models/test_import_purity.py``) covers the new module.

A context may finish its round's files on ``close()``: where it has one, the tests call it
once the round's reports are done (``TrialContext`` declares only ``directory`` and ``report``).
"""

from __future__ import annotations

import inspect
import json
import math
import pathlib
import subprocess
import sys
import textwrap

import pandas as pd
import pytest

from riseup.models.train import meters
from riseup.models.train.logging import wandb_sink
from tests.models import _recording as rc

H = "0123456789abcdef"
#: A round's identity labels, as the experiment runner gives them: readable, no data.
LABELS = {"task": f"task-mood-{H}", "learner": f"learner-mlp-{H}", "setting": f"setting-{H}",
          "round": f"round-select-{H}"}


def _recording():
    """The module under test, imported per test so each test fails on its own while it is missing."""
    from riseup.models.train.logging import recording

    return recording


def _round_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "runs" / LABELS["task"] / LABELS["learner"] / LABELS["setting"] / LABELS["round"]


def _close(context) -> None:
    close = getattr(context, "close", None)
    if callable(close):
        close()


# --- the factory and the context ---------------------------------------------------------------


def test_recording_factory_takes_wandb_by_keyword_defaulting_to_none():
    parameters = inspect.signature(_recording().recording_factory).parameters
    assert "wandb" in parameters, list(parameters)
    assert parameters["wandb"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["wandb"].default is None


def test_the_factory_makes_a_recording_context_for_the_round_it_is_given(tmp_path):
    recording = _recording()
    factory = recording.recording_factory()
    assert callable(factory)
    round_dir = _round_dir(tmp_path)
    context = factory(round_dir, LABELS)
    assert isinstance(context, recording.RecordingContext)
    assert pathlib.Path(str(context.directory)) == round_dir
    parameters = inspect.signature(type(context).report).parameters
    assert list(parameters)[:3] == ["self", "step", "scalars"]
    assert parameters["epoch"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["epoch"].default is None
    _close(context)


def test_a_report_becomes_history_rows_with_the_pinned_columns(tmp_path):
    round_dir = _round_dir(tmp_path)
    context = _recording().recording_factory()(round_dir, LABELS)
    context.report(1, [meters.Scalar("fit/loss", 0.69, 1, 12), meters.Scalar("fit/lr", 1e-3, 1, None)], epoch=1)
    context.report(2, iter([meters.Scalar("select/auroc", float("nan"), 2, 12),
                            meters.Scalar("select/brier", 0.25, 2, 2)]), epoch=1)
    context.report(3, [meters.Scalar("fit/loss", 0.61, 3, 12)])
    _close(context)

    history = rc.read_history(round_dir)
    assert {c: str(d) for c, d in history.dtypes.items()} == rc.HISTORY_DTYPES
    assert list(history.columns) == list(rc.HISTORY_DTYPES)
    rows = history.sort_values(["step", "set", "name"]).reset_index(drop=True)
    assert rows[["step", "set", "name"]].values.tolist() == [
        [1, "fit", "loss"], [1, "fit", "lr"], [2, "select", "auroc"], [2, "select", "brier"], [3, "fit", "loss"]]
    assert rows["epoch"].iloc[:4].tolist() == [1, 1, 1, 1]
    assert rows["n_participants"].iloc[[0, 2, 3, 4]].tolist() == [12, 12, 2, 12]
    assert pd.isna(rows["n_participants"].iloc[1]), "a learning rate is a statistic of nobody's data"
    assert rows["value"].iloc[0] == 0.69 and rows["value"].iloc[3] == 0.25 and rows["value"].iloc[4] == 0.61
    assert math.isnan(rows["value"].iloc[2]), "the local record keeps a value no export would send"
    assert rows["seconds"].notna().all() and (rows["seconds"] >= 0).all()
    assert not (round_dir / rc.WANDB_DIR).exists(), "W&B is off"


def test_one_rule_for_a_reported_value_with_wandb_on_as_off(tmp_path, monkeypatch):
    """A numpy number the report gate takes, the sink takes too (``wandb_sink.is_number``), sent
    as a Python float; a bool or a string is refused by both, so recording never passes what W&B would refuse."""
    import numpy as np

    recording = _recording()
    fake = rc.install_fake_wandb(monkeypatch)
    target = recording.WandbTarget(project="p", mode="offline", floor=20)
    round_dir = _round_dir(tmp_path)
    context = recording.recording_factory(wandb=target)(round_dir, LABELS)
    context.report(np.int64(3), [meters.Scalar("fit/loss", np.float32(0.5), np.int64(3), np.int64(24)),
                                 meters.Scalar("fit/lr", np.float64(1e-3), 3, None)], epoch=np.int64(1))
    sink = wandb_sink.WandbSink(project="p", name="bare", config={}, floor=20)  # the sink on its own
    for bad in (True, "0.5", None):
        with pytest.raises(TypeError):
            context.report(4, [meters.Scalar("fit/loss", bad, 4, 12)], epoch=1)
        with pytest.raises(TypeError):
            sink.log_scalars([meters.Scalar("fit/loss", bad, 4, 12)])
    sink.close(0)
    _close(context)

    run = fake.runs[0]  # the context's
    assert run.logged[0] == (3, {"fit/loss": 0.5, "fit/lr": 1e-3}), run.logged
    step, values = run.logged[0]
    assert type(step) is int and all(type(v) is float for v in values.values())
    history = rc.read_history(round_dir)
    assert history[["step", "set", "name"]].values.tolist() == [[3, "fit", "loss"], [3, "fit", "lr"]]
    assert history["value"].tolist() == [0.5, 1e-3] and history["epoch"].tolist() == [1, 1]


def test_without_wandb_the_context_never_imports_it(tmp_path):
    code = textwrap.dedent("""
        import pathlib, sys
        from riseup.models.train import meters
        from riseup.models.train.logging import recording
        context = recording.recording_factory()(pathlib.Path(sys.argv[1]), {"round": "round-select-0123456789abcdef"})
        context.report(1, [meters.Scalar("fit/loss", 0.5, 1, 30)], epoch=1)
        close = getattr(context, "close", None)
        if callable(close):
            close()
        print("wandb" in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", code, str(_round_dir(tmp_path))], capture_output=True, text=True,
                             timeout=300, check=False, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "False", "wandb imported with W&B off"


# --- the pre-training engine through the context ------------------------------------------------

STEPS = 4


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    pytest.importorskip("torch")
    from tests.models import _helpers

    return _helpers.store(tmp_path_factory.mktemp("ms4-engine") / "store")


def _trainer_kwargs(run_dir, root, loggers):
    import torch

    from riseup.models import registry
    from riseup.models.train.config import TrainConfig
    from tests.models import _helpers

    config = TrainConfig(model="causal_transformer", objective="next_token", device="cpu", max_steps=STEPS,
                         log_every=2, val_every=1000, checkpoint_every=1000, seed=5)
    torch.manual_seed(config.seed)
    net = registry.MODELS.build("causal_transformer", n_channels=2, epochs_per_day=24, window_len=3, d_model=16,
                                n_heads=2, n_layers=1, dropout=0.1)
    optimiser = registry.OPTIMISERS.build("adamw", model=net, lr=3e-3)
    scheduler = registry.SCHEDULERS.build("warmup_cosine", optimiser=optimiser, total_steps=config.max_steps)
    return {"model": net, "objective": registry.OBJECTIVES.build("next_token"), "transform": _helpers.TRANSFORM,
                "optimiser": optimiser, "scheduler": scheduler, "train_loader": _helpers.loader(root, batch_size=4),
                "validation": None, "config": config, "device": torch.device("cpu"), "precision": "fp32", "run_dir": run_dir,
                "loggers": list(loggers), "progress": False}


def _train(kwargs, context=None):
    """Train, the context given to whichever of the engine's entry points takes it (either may)."""
    from riseup.models.train.engine import Trainer

    if context is None:
        trainer = Trainer(**kwargs)
        trainer.fit()
    elif "context" in inspect.signature(Trainer.__init__).parameters:
        trainer = Trainer(**kwargs, context=context)
        trainer.fit()
    elif "context" in inspect.signature(Trainer.fit).parameters:
        trainer = Trainer(**kwargs)
        trainer.fit(context=context)
    else:
        pytest.fail("the pre-training engine takes no trial context")
    for logger in kwargs["loggers"]:
        logger.close()
    return trainer


@pytest.fixture(scope="module")
def engine_runs(store, tmp_path_factory):
    """Two identical trainings writing the engine's local record, one also reporting through a recording context."""
    from riseup.models.train.logging import local

    directory = tmp_path_factory.mktemp("ms4-engine-runs")
    plain_dir, watched_dir, round_dir = directory / "plain", directory / "watched", directory / "round"
    _train(_trainer_kwargs(plain_dir, store, [local.LocalLogger(plain_dir)]))
    context = _recording().recording_factory()(round_dir, LABELS)
    _train(_trainer_kwargs(watched_dir, store, [local.LocalLogger(watched_dir)]), context)
    _close(context)
    return plain_dir, watched_dir, round_dir


def _training_names(history: pd.DataFrame) -> dict[int, set[str]]:
    rows = history[history["set"].isin(("train", "fit"))]
    assert len(rows), f"no training rows: sets {sorted(history['set'].unique())}"
    return {int(step): set(group["name"]) for step, group in rows.groupby("step")}


def test_the_engine_records_every_optimiser_step_in_the_rounds_history(engine_runs):
    _, _, round_dir = engine_runs
    history = rc.read_history(round_dir)
    assert {c: str(d) for c, d in history.dtypes.items()} == rc.HISTORY_DTYPES
    by_step = _training_names(history)
    steps = sorted(by_step)
    assert steps[0] in (0, 1) and steps == list(range(steps[0], steps[0] + STEPS)), steps
    for step, names in by_step.items():
        missing = [what for what, matched in {
            "loss": "loss" in names,
            "learning rate": bool(names & {"lr", "learning_rate"}),
            "gradient norm": any("grad" in n for n in names),
            "throughput": any("per_s" in n or "throughput" in n for n in names),
        }.items() if not matched]
        assert not missing, f"step {step}: no {missing} in {sorted(names)}"
    duplicated = history[history.duplicated(["step", "set", "name"], keep=False)]
    assert duplicated.empty, duplicated.to_string()


def test_the_engines_round_holds_tensorboard_events_of_its_history(engine_runs):
    pytest.importorskip("tensorboard")
    _, _, round_dir = engine_runs
    assert rc.event_files(round_dir), "the round holds no TensorBoard event file"
    tags = rc.tensorboard_scalars(round_dir)
    history = rc.read_history(round_dir)
    for (set_name, name), series in history.groupby(["set", "name"]):
        assert tags.get(f"{set_name}/{name}") == {int(s) for s in series["step"]}, (set_name, name, sorted(tags))


def test_the_engines_local_record_and_tensorboard_keep_working_beside_the_context(engine_runs):
    from riseup.models.train.logging import local

    plain_dir, watched_dir, _ = engine_runs

    def record(run_dir):
        lines = [json.loads(line) for line in (run_dir / local.SCALARS_NAME).read_text(encoding="utf-8").splitlines()]
        return [(r["name"], r["step"], r["value"], r["n_participants"]) for r in lines
                if not r["name"].endswith("windows_per_s")]

    assert record(watched_dir) == record(plain_dir), "a context changed what the run logs locally"
    assert any(name == "train/loss" for name, *_ in record(watched_dir))
    assert list((watched_dir / local.TENSORBOARD_DIRNAME).rglob("events.out.tfevents.*")), "no TensorBoard in the run"


# --- the sink's floor ----------------------------------------------------------------------------


def test_the_sink_refuses_no_floor_and_withholds_what_is_over_twenty_or_fewer(monkeypatch):
    """W&B receives nothing aggregating data from 20 participants or fewer, on any root."""
    recording = _recording()
    fake = rc.install_fake_wandb(monkeypatch)
    for floor in (None, 0, 19):
        with pytest.raises(ValueError, match="at least 20"):
            wandb_sink.WandbSink(project="p", name="r", config={}, floor=floor)
        with pytest.raises(ValueError, match="at least 20"):
            recording.WandbTarget(project="p", mode="offline", floor=floor)
    sink = wandb_sink.WandbSink(project="p", name="r", config={"lr": 1e-3}, floor=20)
    sink.log_scalars([meters.Scalar("select/auroc", 0.7, 1, 1), meters.Scalar("fit/loss", 0.5, 1, 12),
                      meters.Scalar("fit/f1", 0.6, 1, 19), meters.Scalar("fit/recall", 0.4, 1, 20),
                      meters.Scalar("fit/acc", 0.8, 1, 21), meters.Scalar("fit/lr", 1e-3, 1, None),
                      meters.Scalar("fit/grad", float("inf"), 1, 25)])
    assert fake.runs[-1].logged == [(1, {"fit/acc": 0.8, "fit/lr": 1e-3})]
    assert sink.n_withheld == 4
    sink.close(0)


def test_the_sinks_default_floor_stays():
    from riseup.preprocessing import schema

    default = inspect.signature(wandb_sink.WandbSink.__init__).parameters["floor"].default
    assert default == schema.DISCLOSURE_FLOOR


# --- the one importer of wandb --------------------------------------------------------------------


def test_the_wandb_sweep_covers_the_recording_module_and_it_imports_no_wandb():
    from tests.models import test_import_purity as purity

    module = purity.ROOT / "train" / "logging" / "recording.py"
    assert module.exists(), "riseup/models/train/logging/recording.py"
    assert module in purity._modules(purity.RISEUP), "the sweep does not reach the recording module"
    assert not purity._imports_package(module, "wandb"), "only wandb_sink.py imports wandb"
