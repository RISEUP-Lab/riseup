"""Pre-training as a consumer of the search service, at toy scale, library-level.

The service is not supervised-shaped, and pre-training
proves it -- a toy search over a tiny model, three trials, its target the validation loss,
killed and resumed. Pre-training has no search command surface, so the consumer is
library-level and tested here, and ``riseup.run.pretrain`` gains no flag.

**The entry point is an assumption, stated.** The library has no pre-training search
function. The library's pre-training entry is ``models.pretrain.pretrain`` (with
``models.pretrain.plan``), which trains one configuration and returns its finished manifest
(``best_val_loss``: the best participant-mean ``val/loss``). So the consumer here is an
objective that trains the setting it is handed -- ``optimiser.lr``, a dotted name --
through that entry and returns the scalars it measured; ``run_search`` searches it with a
``Target`` whose source is ``"loss"``. The tiny model is the smallest learned backbone
(``causal_transformer``, one layer of width 16, as ``tests/models/_helpers.py`` builds it):
``dummy`` has no weights, so every learning rate would tie.

**The loss registry** (a small registry of losses a training loop reports,
``val/loss``, direction ``min``) has no pinned name either: assumed here as
``search.loss_target(name) -> Target``, refusing a name it does not hold. It is pinned by
one test only (:func:`test_the_loss_registry_gives_the_validation_loss_a_falling_direction`),
so a builder who names it otherwise renames one call.

What it pins: the three trials each train a run of their own (content-addressed, so a
trial trained twice would be refused as complete: a resumed search must not retrain a
finished trial); a search killed at its second trial (an error raised in the objective,
first run only) and rerun trains only the two trials left and ends as the same search run
uninterrupted, trial for trial (the settings exactly, the losses to rounding), choosing the
smallest validation loss.
"""

from __future__ import annotations

import json
import pathlib

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from riseup.models import pretrain, search  # noqa: E402
from riseup.models.train.config import TrainConfig  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models.data.test_reader import _config  # noqa: E402

SEARCH = {"method": "random", "seed": 0, "n_trials": 3,
          "parameters": {"optimiser.lr": {"distribution": "log_uniform_values", "min": 0.0003, "max": 0.03}}}


def _val_loss():
    """The target: built when a test runs, so a missing name fails that test, not the module's collection."""
    return search.Target(name="val/loss", greater_is_better=False, source="loss")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return _helpers.store(tmp_path_factory.mktemp("pretraining-search") / "store", n_participants=8)


class Trainer:
    """The objective: pre-train one setting through the library's entry point, into ``output_dir``."""

    def __init__(self, store: pathlib.Path, output_dir: pathlib.Path, *, kill_at: int | None = None):
        self.reader_config = _config(store)
        self.planned = pretrain.plan(self.reader_config, norm_shards=0, val_shards=0)
        self.output_dir = output_dir
        self.kill_at = kill_at
        self.calls: list[dict] = []

    def __call__(self, setting, context):
        if self.kill_at is not None and len(self.calls) == self.kill_at:
            raise RuntimeError("killed mid-way: the machine went down")
        self.calls.append(dict(setting))
        config = TrainConfig(
            model="causal_transformer", objective="next_token", device="cpu",
            model_params={"d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.1},
            optimiser_params={"lr": float(setting["optimiser.lr"])},
            max_steps=4, log_every=2, val_every=2, checkpoint_every=2, val_shards=0, seed=5)
        manifest = pretrain.pretrain(self.reader_config, config, self.planned, batch_size=8,
                                     output_dir=self.output_dir, tensorboard=False,
                                     progress=False)
        assert manifest["status"] == "complete"
        return {"val/loss": float(manifest["best_val_loss"]), "steps": float(manifest["steps"])}


def _record_path(tmp_path: pathlib.Path) -> pathlib.Path:
    folder = tmp_path / "searches"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "search-00000000000000aa.json"


def _run(objective, path: pathlib.Path, *, target=None):
    return search.run_search(search.normalise(SEARCH), objective, target=target or _val_loss(), seed=0,
                             record=search.SearchRecord(path))


def _visits(path: pathlib.Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["visits"]


def test_the_loss_registry_gives_the_validation_loss_a_falling_direction():
    """A loss's direction comes from the registry, never the user (name assumed: module docstring)."""
    assert search.loss_target("val/loss") == _val_loss()
    with pytest.raises(ValueError, match="nonsense"):
        search.loss_target("val/nonsense")


def test_a_pretraining_search_killed_and_resumed_equals_the_uninterrupted_one(store, tmp_path):
    whole = Trainer(store, tmp_path / "whole-runs")
    uninterrupted = _run(whole, _record_path(tmp_path / "whole"))
    assert len(whole.calls) == 3
    assert len({json.dumps(c, sort_keys=True) for c in whole.calls}) == 3
    assert len(list((tmp_path / "whole-runs" / "runs").glob("pretrain-*"))) == 3, "one run per trial"
    losses = [v["scalars"]["val/loss"] for v in _visits(_record_path(tmp_path / "whole"))]
    assert uninterrupted.stopped_by == "n_trials"
    assert uninterrupted.score == pytest.approx(min(losses))
    assert uninterrupted.chosen == whole.calls[losses.index(min(losses))]

    path = _record_path(tmp_path / "killed")
    with pytest.raises(RuntimeError, match="killed"):
        _run(Trainer(store, tmp_path / "killed-runs", kill_at=1), path)
    assert len(_visits(path)) == 1

    rest = Trainer(store, tmp_path / "killed-runs")
    resumed = _run(rest, path)
    assert rest.calls == whole.calls[1:], "the finished trial is not trained again"
    got, wanted = _visits(path), _visits(_record_path(tmp_path / "whole"))
    assert [(v["trial"], v["setting"], v["status"]) for v in got] == [
        (v["trial"], v["setting"], v["status"]) for v in wanted]
    assert [v["score"] for v in got] == pytest.approx([v["score"] for v in wanted], rel=1e-6)
    assert (resumed.chosen, resumed.chosen_trial, resumed.stopped_by) == (
        uninterrupted.chosen, uninterrupted.chosen_trial, uninterrupted.stopped_by)


def test_pretraining_gains_no_search_flag():
    """No flag: a user-facing search would be a pre-training experiment with rungs."""
    from riseup.run import pretrain as runner

    flags = {option for action in runner.build_parser()._actions for option in action.option_strings}
    assert not any("search" in flag for flag in flags), sorted(flags)
