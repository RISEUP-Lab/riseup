"""The pre-training runner hands the W&B sink its floor, 20 on every root, and a run's id does not move.

One rule for every caller of the sink: ``wandb_sink.floor_for_root(root)`` --
``max(declared, schema.DISCLOSURE_FLOOR)`` on every root, local or ``gs://``,
declared or not (W&B receives nothing aggregating data
from 20 participants or fewer: the floor is the largest count withheld). The floor is hashed nowhere, so a
``runs/pretrain-*`` id is the same with and without W&B.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

pytest.importorskip("torch")

from riseup.models import pretrain  # noqa: E402
from riseup.models.train.config import TrainConfig  # noqa: E402
from riseup.models.train.logging import wandb_sink  # noqa: E402
from riseup.preprocessing import schema  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models.data.test_reader import _config  # noqa: E402


class _FakeRun:
    def log(self, values, step):
        return None

    def finish(self, exit_code=0):
        return None


@pytest.fixture
def fake_wandb(monkeypatch):
    module = types.ModuleType("wandb")
    module.Settings = lambda **kwargs: kwargs
    module.init = lambda **kwargs: _FakeRun()
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def _train(store, out, *, wandb=None, seed=5):
    reader_config = _config(store)
    planned = pretrain.plan(reader_config, norm_shards=0, val_shards=0)
    config = TrainConfig(model="dummy", objective="next_token", device="cpu", max_steps=2, log_every=1,
                         val_every=1, checkpoint_every=1, val_shards=0, seed=seed)
    return pretrain.pretrain(reader_config, config, planned, batch_size=8, output_dir=out,
                             tensorboard=False, progress=False, wandb=wandb)


def test_the_sink_receives_the_roots_floor_and_the_run_id_does_not_move(tmp_path, fake_wandb, monkeypatch):
    store = _helpers.store(tmp_path / "store", n_participants=8)
    # A root that declares a higher floor: the sink receives max(declared, 20), one definition (floor_for_root).
    description = store / "dataset_description.json"
    description.write_text(json.dumps({**json.loads(description.read_text(encoding="utf-8")), "DisclosureFloor": 25}), encoding="utf-8", newline="\n")
    assert wandb_sink.floor_for_root(store) == 25
    captured = []
    real_init = wandb_sink.WandbSink.__init__

    def init(self, **kwargs):
        captured.append(dict(kwargs))
        real_init(self, **kwargs)

    monkeypatch.setattr(wandb_sink.WandbSink, "__init__", init)
    without = _train(store, tmp_path / "without")
    with_wandb = _train(store, tmp_path / "with", wandb={"project": "p"})
    assert with_wandb["run_id"] == without["run_id"], "the W&B floor is hashed nowhere"
    (call,) = captured
    assert call["floor"] == wandb_sink.floor_for_root(store) == 25
    assert "mode" not in call, "pre-training's sink keeps W&B's own default; mode_for_root is a round's"


def test_a_local_root_declaring_no_floor_sends_nothing_over_twenty_or_fewer(tmp_path, fake_wandb, monkeypatch):
    """The sink receives 20 on a local root that declares nothing, so a run over 8 people sends no statistic."""
    store = _helpers.store(tmp_path / "store", n_participants=8)
    assert wandb_sink.floor_for_root(store) == schema.DISCLOSURE_FLOOR
    captured = []
    real_init = wandb_sink.WandbSink.__init__

    def init(self, **kwargs):
        captured.append(dict(kwargs))
        real_init(self, **kwargs)

    monkeypatch.setattr(wandb_sink.WandbSink, "__init__", init)
    manifest = _train(store, tmp_path / "with", wandb={"project": "p"})
    assert manifest["status"] == "complete"
    (call,) = captured
    assert call["floor"] == schema.DISCLOSURE_FLOOR
    assert manifest["wandb_withheld"] > 0, "a scalar over 8 people reached W&B"


def test_the_floor_for_a_root_is_never_below_twenty(tmp_path):
    store = _helpers.store(tmp_path / "store", n_participants=8)
    description = store / "dataset_description.json"
    assert wandb_sink.floor_for_root(store) == 20
    for declared, expected in ((5, 20), (20, 20), (40, 40)):
        description.write_text(json.dumps({**json.loads(description.read_text(encoding="utf-8")), "DisclosureFloor": declared}), encoding="utf-8", newline="\n")
        assert wandb_sink.floor_for_root(store) == expected


@pytest.mark.parametrize("floor", [None, 0, 5, 19, True, 20.0, "20"])
def test_the_sink_refuses_a_floor_below_twenty_or_none(floor):
    with pytest.raises(ValueError, match="at least 20"):
        wandb_sink.check_floor(floor)
    assert wandb_sink.check_floor(20) == 20 and wandb_sink.check_floor(25) == 25
