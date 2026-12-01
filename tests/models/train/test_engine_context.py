"""The pre-training engine takes a trial context and reports once per optimiser step.

What it pins: the
engine (``train/engine.py``) takes a context and calls ``report`` **once per
optimiser step** -- with gradient accumulation, once per step and not once per
micro-batch -- each call's scalars ``meters.Scalar``s named ``<set>/<name>`` as
``wandb_sink.SCALAR_NAME`` requires, the step's loss among them; and a context only
observes: the run it watches trains exactly as the run without one (same weights,
same logged scalars).

Either of the engine's two entry points may take the context (``Trainer(...)`` or
``Trainer.fit(...)``); :func:`_train` accepts either.
"""

from __future__ import annotations

import inspect
import math

import pytest

torch = pytest.importorskip("torch")

from riseup.models.train import meters  # noqa: E402
from riseup.models.train.logging import wandb_sink  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models._contexts import Recording  # noqa: E402

#: Optimiser steps run, and micro-batches per step: the engine must report per step, not per micro-batch.
STEPS, GRAD_ACCUM = 4, 2


def _trainer_kwargs(run_dir, root, recorder):
    from riseup.models import registry
    from riseup.models.train.config import TrainConfig

    config = TrainConfig(model="causal_transformer", objective="next_token", device="cpu", max_steps=STEPS,
                         grad_accum=GRAD_ACCUM, log_every=2, val_every=1000, checkpoint_every=1000, seed=5)
    torch.manual_seed(config.seed)
    net = registry.MODELS.build("causal_transformer", n_channels=2, epochs_per_day=24, window_len=3, d_model=16,
                                n_heads=2, n_layers=1, dropout=0.1)
    optimiser = registry.OPTIMISERS.build("adamw", model=net, lr=3e-3)
    scheduler = registry.SCHEDULERS.build("warmup_cosine", optimiser=optimiser, total_steps=config.max_steps)
    return dict(model=net, objective=registry.OBJECTIVES.build("next_token"), transform=_helpers.TRANSFORM,
                optimiser=optimiser, scheduler=scheduler, train_loader=_helpers.loader(root, batch_size=4),
                validation=None, config=config, device=torch.device("cpu"), precision="fp32", run_dir=run_dir,
                loggers=[recorder], progress=False)


def _train(kwargs, context=None):
    """Train with ``context`` given to whichever of the engine's entry points takes it; ``None`` gives none."""
    from riseup.models.train.engine import Trainer

    if context is None:
        trainer = Trainer(**kwargs)
        trainer.fit()
        return trainer
    if "context" in inspect.signature(Trainer.__init__).parameters:
        trainer = Trainer(**kwargs, context=context)
        trainer.fit()
        return trainer
    if "context" in inspect.signature(Trainer.fit).parameters:
        trainer = Trainer(**kwargs)
        trainer.fit(context=context)
        return trainer
    pytest.fail("the pre-training engine takes no trial context (neither Trainer(...) nor Trainer.fit(...))")


def test_the_engine_takes_a_context_defaulting_to_none():
    from riseup.models.train.engine import Trainer

    parameters = {**inspect.signature(Trainer.__init__).parameters, **inspect.signature(Trainer.fit).parameters}
    assert "context" in parameters, "the pre-training engine takes no trial context"
    assert parameters["context"].default is None


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return _helpers.store(tmp_path_factory.mktemp("context-engine") / "store")


def test_the_pretraining_engine_reports_once_per_optimiser_step(tmp_path, store):
    context = Recording(tmp_path / "run")
    _train(_trainer_kwargs(tmp_path / "run", store, _helpers.Recorder()), context)
    steps = [call.step for call in context.calls]
    assert len(steps) == STEPS, f"{len(steps)} reports for {STEPS} optimiser steps of {GRAD_ACCUM} micro-batches"
    assert steps[0] in (0, 1) and steps == list(range(steps[0], steps[0] + STEPS)), steps
    for call in context.calls:
        assert call.scalars, f"step {call.step} reported no scalar"
        assert all(isinstance(s, meters.Scalar) for s in call.scalars)
        names = [s.name for s in call.scalars]
        assert all(wandb_sink.SCALAR_NAME.match(n) for n in names), names
        losses = [s.value for s in call.scalars if s.name.endswith("/loss")]
        assert losses and all(math.isfinite(v) for v in losses), names


def test_a_context_only_watches_the_run(tmp_path, store):
    """Reporting changes nothing: the weights and the logged scalars are those of the run without a context."""
    plain, watched = _helpers.Recorder(), _helpers.Recorder()
    without = _train(_trainer_kwargs(tmp_path / "plain", store, plain))
    with_context = _train(_trainer_kwargs(tmp_path / "watched", store, watched), Recording(tmp_path / "watched"))
    a, b = without.model.state_dict(), with_context.model.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), "a trial context changed the weights it watched"

    def logged(recorder):
        return [(s.name, s.step, s.value) for s in recorder.scalars if not s.name.endswith("windows_per_s")]

    assert logged(plain) == logged(watched)


def test_a_steps_training_scalars_are_its_micro_batches_mean_unchanged(tmp_path, store):
    """The micro-batches' values stay on the device and reach the host once per step; the number
    reported is still each scalar's mean over the step's micro-batches, summed in their order as Python floats."""
    from riseup.models.train import context as trial_context

    kwargs = _trainer_kwargs(tmp_path / "run", store, _helpers.Recorder())
    objective, seen = kwargs["objective"], []
    real = objective.step

    def step(*args, **kw):
        out = real(*args, **kw)
        seen.append({name: float(value.detach()) for name, value in out.scalars.items()})
        return out

    objective.step = step
    context = Recording(tmp_path / "run")
    _train(kwargs, context)
    assert len(seen) == STEPS * GRAD_ACCUM and len(context.calls) == STEPS
    for i, call in enumerate(context.calls):
        micro = seen[i * GRAD_ACCUM:(i + 1) * GRAD_ACCUM]
        reported = {s.name: s.value for s in call.scalars}
        for name in micro[0]:
            expected = sum(m[name] for m in micro) / GRAD_ACCUM
            assert reported[trial_context.scalar_name("train", name)] == expected, (call.step, name)
