"""Shared builders for the models tests: a tiny store, a transform, a trainer."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from riseup.models import registry
from riseup.models.data import normalise
from riseup.models.data import reader
from riseup.models.train.config import TrainConfig
from riseup.models.train.engine import Trainer
from riseup.preprocessing.io import paths
from tests.models.data.test_reader import _config
from tests.models.data.test_reader import _store

#: The two learned placeholders, under the objective each supports.
PAIRS = [("causal_transformer", "next_token"), ("masked_encoder", "masked_reconstruction")]

#: The controls, under every objective each supports.
CONTROL_PAIRS = [
    ("dummy", "next_token"),
    ("dummy", "masked_reconstruction"),
    ("dummy", "forecast"),
    ("seasonal_naive", "forecast"),
]

#: The reader flags a forecasting objective needs.
FORECAST_FLAGS = ["--target-gap-days", "0", "--target-horizon-days", "1"]

TRANSFORM = normalise.ChannelTransform(
    channels=("steps", "hr_avg"), transforms=("log1p", "raw"), mean=(3.0, 70.0), std=(2.0, 12.0)
)


def store(tmp_path, **kwargs):
    defaults = dict(n_participants=6, persons_per_shard=2, n_days=8)
    defaults.update(kwargs)
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _store(tmp_path, **defaults)


def loader(root, *, batch_size=8, **config_kwargs):
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, **config_kwargs)
    resolved, filesystem = paths.resolve(root)
    index = reader.cohort_shards(resolved, epoch_length_s=config.epoch_length_s)
    dataset = reader.CanonicalWindowDataset(
        config,
        index["participant_id"].astype(str).tolist(),
        root=resolved,
        filesystem=filesystem,
        shard_index=index,
    )
    return DataLoader(dataset, batch_size=batch_size)


def validation(root, *, k=0, batch_size=8, **config_kwargs):
    """A fixed validation sample over every participant and every shard of ``root``."""
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, **config_kwargs)
    resolved, filesystem = paths.resolve(root)
    index = reader.cohort_shards(resolved, epoch_length_s=config.epoch_length_s)
    return reader.ValidationSample(
        config,
        index["participant_id"].astype(str).tolist(),
        root=resolved,
        filesystem=filesystem,
        shard_index=index,
        shards=sorted(int(s) for s in index["shard_idx"].unique()),
        windows_per_participant=k,
        batch_size=batch_size,
    )


def trainer(run_dir, train_loader, *, model="causal_transformer", objective="next_token",
            validation=None, loggers=(), dropout=0.1, lr=3e-3, **config_kwargs):
    defaults = dict(max_steps=12, log_every=1, val_every=4, checkpoint_every=4, seed=5)
    defaults.update(config_kwargs)
    config = TrainConfig(model=model, objective=objective, device="cpu", **defaults)
    torch.manual_seed(config.seed)
    net = registry.MODELS.build(model, n_channels=2, epochs_per_day=24, window_len=3, d_model=16,
                                n_heads=2, n_layers=1, dropout=dropout)
    optimiser = registry.OPTIMISERS.build("adamw", model=net, lr=lr)
    scheduler = registry.SCHEDULERS.build(
        "warmup_cosine", optimiser=optimiser, total_steps=config.max_steps
    )
    return Trainer(
        model=net,
        objective=registry.OBJECTIVES.build(objective),
        transform=TRANSFORM,
        optimiser=optimiser,
        scheduler=scheduler,
        train_loader=train_loader,
        validation=validation,
        config=config,
        device=torch.device("cpu"),
        precision="fp32",
        run_dir=run_dir,
        loggers=list(loggers),
        progress=False,
    )


class Recorder:
    """A logger that keeps what it is given."""

    def __init__(self):
        self.scalars = []

    def log_scalars(self, scalars):
        self.scalars.extend(scalars)

    def mirror(self):
        pass

    def close(self, exit_code=0):
        pass
