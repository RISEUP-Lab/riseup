"""The engine's promises: it learns, it resumes exactly, it stops cleanly, it refuses NaN."""

from __future__ import annotations

import os
import signal

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from riseup.models.objectives import StepOutput  # noqa: E402
from riseup.models.train import checkpoint  # noqa: E402
from riseup.models.train import engine  # noqa: E402
from tests.models import _helpers  # noqa: E402


@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_it_overfits_one_batch(tmp_path, model, objective):
    """The end-to-end check that gradients reach every part that should learn."""
    batch = next(iter(_helpers.loader(_helpers.store(tmp_path / "store"), batch_size=4)))
    recorder = _helpers.Recorder()
    trainer = _helpers.trainer(
        tmp_path / "run", [batch], model=model, objective=objective, loggers=[recorder],
        dropout=0.0, lr=1e-2, max_steps=150, val_every=1000, checkpoint_every=1000,
        grad_clip=None,
    )
    trainer.fit()
    losses = [s.value for s in recorder.scalars if s.name == "train/loss"]
    assert losses[-1] < 0.25 * losses[0]


class _StopAt:
    """Sends this process a real SIGTERM once ``step`` has been logged.

    On Windows ``os.kill`` with SIGTERM is ``TerminateProcess``, which would end the test run itself; there
    the signal is raised within the process (``signal.raise_signal``), reaching the engine's handler as the
    dashboard's stop does (``processes.listen_for_stop``)."""

    def __init__(self, step):
        self.step = step

    def log_scalars(self, scalars):
        if any(s.step == self.step for s in scalars):
            if os.name == "nt":
                signal.raise_signal(signal.SIGTERM)
            else:
                os.kill(os.getpid(), signal.SIGTERM)

    def mirror(self):
        pass

    def close(self, exit_code=0):
        pass


def test_the_stopped_exit_code_has_one_definition():
    """The engine's stop and the runners' SIGTERM exit with one code, defined once (``run_marker.EXIT_STOPPED``)."""
    import ast
    import pathlib

    import riseup

    package = pathlib.Path(riseup.__file__).parent
    literal = []
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            target = node.target if isinstance(node, ast.AnnAssign) else (
                node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
            if isinstance(target, ast.Name) and target.id == "EXIT_STOPPED" and isinstance(node.value, ast.Constant):
                literal.append(path.relative_to(package).as_posix())
    assert literal == ["preprocessing/io/run_marker.py"]


@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_a_stopped_and_resumed_run_is_the_uninterrupted_run_bitwise(tmp_path, model, objective):
    """N steps == k steps, SIGTERM, resume, N - k steps. Dropout is on, the data crosses shard
    and epoch boundaries, and the objective draws random masks -- every stream must be restored."""
    root = _helpers.store(tmp_path / "store")

    straight = _helpers.trainer(tmp_path / "a", _helpers.loader(root), model=model, objective=objective)
    straight.fit()

    first = _helpers.trainer(
        tmp_path / "b", _helpers.loader(root), model=model, objective=objective,
        loggers=[_StopAt(5)],
    )
    with pytest.raises(SystemExit) as stopped:
        first.fit()
    assert stopped.value.code == engine.EXIT_STOPPED
    assert first.step == 5

    torch.manual_seed(999)  # a resumed process starts from an unrelated RNG state
    second = _helpers.trainer(tmp_path / "b", _helpers.loader(root), model=model, objective=objective)
    assert second.resume()
    assert second.step == 5
    second.fit()

    assert second.step == straight.step == 12
    assert second.epoch == straight.epoch  # the pass count survives the stop, from the data's record
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(tensor, second.model.state_dict()[name]), name


def test_the_loop_knows_which_pass_it_is_in(tmp_path):
    """6 participants x 6 windows at batch 8 is 5 batches a pass, so 12 steps
    finish two passes and are in the third."""
    root = _helpers.store(tmp_path / "store")
    recorder = _helpers.Recorder()
    trainer = _helpers.trainer(tmp_path / "run", _helpers.loader(root), loggers=[recorder])
    summary = trainer.fit()
    assert summary["epochs_completed"] == trainer.epoch == 2
    logged = [s.value for s in recorder.scalars if s.name == "train/epoch"]
    assert logged == sorted(logged) and logged[0] == 0 and logged[-1] == 2
    assert checkpoint.load(tmp_path / "run")["data"]["epoch"] == 2


def test_early_stopping_ends_the_run_with_break_not_a_stop(tmp_path):
    """No validation after the first can beat best - 1e9, so patience 1 ends the
    run at the second validation -- as a finished run, not a resumable stop."""
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root),
        patience=1, min_delta=1e9, max_steps=40,
    )
    summary = trainer.fit()  # no SystemExit
    assert summary["stop_reason"] == "early_stop" and trainer.step == 8
    assert checkpoint.load(tmp_path / "run")["step"] == 8  # latest.pt is the step it stopped on
    assert checkpoint.load(tmp_path / "run", checkpoint.BEST)["step"] == summary["best_step"]


def test_best_is_the_lowest_loss_and_min_delta_governs_patience_only(tmp_path, monkeypatch):
    """With min_delta 0.5, step 8's 1.1 beats step 4's 1.2 by
    less than min_delta, so it becomes best.pt yet does not reset patience; step 12's
    0.6 beats the patience reference (1.2) by more, so it resets it."""
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root),
        patience=2, min_delta=0.5, max_steps=12,
    )
    losses = iter([1.2, 1.1, 0.6])
    monkeypatch.setattr(
        trainer, "validate", lambda: [engine.Scalar("val/loss", next(losses), trainer.step, 6)]
    )
    counts = []
    real_save = trainer.save

    def save(name):
        if name == checkpoint.BEST:
            counts.append((trainer.step, trainer.patience_count))
        real_save(name)

    monkeypatch.setattr(trainer, "save", save)
    summary = trainer.fit()
    assert counts == [(4, 0), (8, 0), (12, 1)]  # saved before patience is updated
    assert summary["best_step"] == 12 and trainer.best_val == pytest.approx(0.6)
    assert trainer.patience_ref == pytest.approx(0.6) and trainer.patience_count == 0
    assert summary["stop_reason"] == "budget"


def test_best_moves_without_resetting_patience(tmp_path, monkeypatch):
    """The measured case: the lower loss ships, and patience still ends the run."""
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root),
        patience=2, min_delta=0.5, max_steps=40,
    )
    losses = iter([1.1895, 1.1453, 1.17])
    monkeypatch.setattr(
        trainer, "validate", lambda: [engine.Scalar("val/loss", next(losses), trainer.step, 6)]
    )
    summary = trainer.fit()
    assert summary["stop_reason"] == "early_stop" and trainer.step == 12
    assert summary["best_step"] == 8
    assert checkpoint.load(tmp_path / "run", checkpoint.BEST)["step"] == 8


def test_a_run_that_reaches_its_budget_says_so(tmp_path):
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root), patience=50,
    )
    assert trainer.fit()["stop_reason"] == "budget" and trainer.step == 12


def test_a_resume_in_the_middle_of_patience_is_the_uninterrupted_run(tmp_path):
    """Stopped after one unimproved validation (step 9), resumed, and the second
    unimproved validation still ends it at step 12, with the same weights."""
    root = _helpers.store(tmp_path / "store")
    kwargs = dict(patience=2, min_delta=1e9, max_steps=40)

    straight = _helpers.trainer(tmp_path / "a", _helpers.loader(root),
                                validation=_helpers.validation(root), **kwargs)
    straight.fit()
    assert straight.step == 12 and straight.stop_reason == "early_stop"

    first = _helpers.trainer(tmp_path / "b", _helpers.loader(root),
                             validation=_helpers.validation(root), loggers=[_StopAt(9)], **kwargs)
    with pytest.raises(SystemExit):
        first.fit()
    assert first.patience_count == 1

    torch.manual_seed(999)
    second = _helpers.trainer(tmp_path / "b", _helpers.loader(root),
                              validation=_helpers.validation(root), **kwargs)
    assert second.resume() and second.patience_count == 1
    second.fit()
    assert second.step == 12 and second.stop_reason == "early_stop"
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(tensor, second.model.state_dict()[name]), name


def test_resume_reports_when_there_is_nothing_to_resume(tmp_path):
    root = _helpers.store(tmp_path / "store")
    assert not _helpers.trainer(tmp_path / "run", _helpers.loader(root)).resume()


def test_checkpoints_are_pruned_and_carry_the_input_transform(tmp_path):
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root),
        keep_checkpoints=1,
    )
    trainer.fit()
    names = sorted(p.name for p in (tmp_path / "run" / "checkpoints").iterdir())
    assert names == ["best.pt", "latest.pt", "step_00000012.pt"]
    state = checkpoint.load(tmp_path / "run")
    assert state["transform"] == _helpers.TRANSFORM.state_dict()
    assert state["step"] == 12 and state["data"]["epoch"] >= 0


def test_validation_is_held_fixed_and_logged_with_its_participant_count(tmp_path):
    root = _helpers.store(tmp_path / "store")
    recorder = _helpers.Recorder()
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root), validation=_helpers.validation(root, k=2),
        loggers=[recorder],
    )
    trainer.fit()
    val = [s for s in recorder.scalars if s.name == "val/loss"]
    assert [s.step for s in val] == [4, 8, 12]
    assert all(s.n_participants == 6 for s in val)
    # lr and throughput are statistics of nobody's data
    assert {s.n_participants for s in recorder.scalars if s.name == "train/lr"} == {None}
    # the same held windows, an eval-mode model and a re-seeded generator:
    first, second = trainer.validate(), trainer.validate()
    assert [s.value for s in first] == [s.value for s in second]


class _ErrorIsTheParticipantNumber:
    """An objective whose per-window error is the participant's number, NaN for sub-003."""

    outputs = ("surprise",)
    output_kind = "error"

    def step(self, model, batch, transform, *, device, generator=None):
        numbers = [float(p.split("-")[1]) for p in batch["participant_id"]]
        error = torch.tensor([float("nan") if n == 3 else n for n in numbers])
        loss = sum(p.sum() for p in model.parameters()) * 0.0 + torch.nanmean(error)
        return StepOutput(loss, {"loss": loss.detach()}, torch.tensor(len(numbers)), {"surprise": error})


def test_the_validation_loss_counts_each_participant_once(tmp_path):
    """sub-001 has 2 windows, sub-002 has 8; a window mean would be 1.8, a
    participant mean is 1.5. sub-003 scores nothing and is counted, not averaged."""
    from riseup.preprocessing.io import canonical
    from tests.models.data.test_reader import _epochs

    root = tmp_path / "store"
    root.mkdir()
    (root / "dataset_description.json").write_text(
        '{"Acronym": "test", "TabularFileFormat": "parquet", "DeploymentRegime": "continuous"}', encoding="utf-8", newline="\n"
    )
    epochs = pd.concat([_epochs(1, n_days=4), _epochs(2, n_days=10), _epochs(3, n_days=5)])
    canonical.write_canonical_tables({"epochs": epochs}, root, persons_per_shard=2)

    validation = _helpers.validation(root, k=0, batch_size=3)
    assert validation.n_windows == 2 + 8 + 3 and validation.n_participants == 3
    trainer = _helpers.trainer(tmp_path / "run", _helpers.loader(root), validation=validation)
    trainer.objective = _ErrorIsTheParticipantNumber()
    scalars = {s.name: s for s in trainer.validate()}
    assert scalars["val/loss"].value == pytest.approx(1.5)
    assert scalars["val/loss"].n_participants == 2
    assert scalars["val/participants_unscored"].value == 1


def test_a_non_finite_loss_stops_the_run(tmp_path):
    class Broken:
        def step(self, model, batch, transform, *, device, generator=None):
            loss = sum(p.sum() for p in model.parameters()) * float("nan")
            return StepOutput(loss, {"loss": loss.detach()}, torch.tensor(0))

    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(tmp_path / "run", _helpers.loader(root))
    trainer.objective = Broken()
    with pytest.raises(engine.NonFiniteLoss):
        trainer.fit()


def test_gradient_accumulation_consumes_that_many_batches_per_step(tmp_path):
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(
        tmp_path / "run", _helpers.loader(root, batch_size=4), grad_accum=3, max_steps=2,
        val_every=100, checkpoint_every=100,
    )
    trainer.fit()
    assert trainer.ledger.windows == 2 * 3 * 4


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device")),
        pytest.param("cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device")),
    ],
)
@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_a_step_runs_on_every_device_there_is(tmp_path, device, model, objective):
    from riseup.models import registry
    from riseup.models.train import device as devices

    target = devices.resolve_device(device)
    precision = devices.resolve_precision("auto", target)
    batch = next(iter(_helpers.loader(_helpers.store(tmp_path / "store"), batch_size=4)))
    net = registry.MODELS.build(model, n_channels=2, epochs_per_day=24, window_len=3, d_model=16,
                                n_heads=2, n_layers=1).to(target)
    dtype = devices.autocast_dtype(precision)
    context = torch.autocast(target.type, dtype=dtype) if dtype else torch.autocast(target.type, enabled=False)
    with context:
        output = registry.OBJECTIVES.build(objective).step(
            net, batch, _helpers.TRANSFORM, device=target,
            generator=torch.Generator().manual_seed(0),
        )
    output.loss.backward()
    assert torch.isfinite(output.loss).item()
    assert all(torch.isfinite(v).item() for v in output.scalars.values())


def test_the_ledger_reports_what_machine_sizing_needs(tmp_path):
    root = _helpers.store(tmp_path / "store")
    trainer = _helpers.trainer(tmp_path / "run", _helpers.loader(root), max_steps=2)
    summary = trainer.fit()["ledger"]
    assert summary["steps"] == 2 and summary["windows"] == 16 and summary["wall_seconds"] > 0
    assert summary["peak_rss_bytes"] > 50 * 1024**2  # a torch process is never smaller
    assert summary["device"] == "cpu" and summary["peak_memory_bytes"] is None
