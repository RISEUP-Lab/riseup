"""An experiment's refit replays its select round's learning rates.

Through ``models/fit.py``'s array job, on the invented root of ``tests/models/_recording.py``
(``single_split``: the select round fits 12 people and chooses on 12, the refit fits all 24 for the
chosen number of epochs): under each scheduler, the refit's ``train/lr`` series in its
``history.parquet`` holds, at each optimiser step, the rate the select round's series held at the
same fraction of the same epoch -- the same rate for the whole epoch where the select round's was
constant over it. The refit's manifest names the round its rates came from. A round with no record
(fitted without a recording context) is replayed from its schedule where that reads no score, and a
``plateau`` is refused. ``nested_cv``'s final round follows the schedule every outer round ran, and
refuses a ``plateau``. And ``early_stopping_on: "loss"``'s side in the
array job: a selection holding ``"by": "validation_loss"`` gives the network no chooser, whatever
else it holds.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

from tests.models import _recording as rc

pytest.importorskip("sklearn")
pytest.importorskip("torch")

#: Every scheduler of the menus, set to move the rate within the select round's few epochs.
SCHEDULES = {
    "step": {"scheduler": "step", "step_epochs": 1, "gamma": 0.5},
    "warmup_cosine": {"scheduler": "warmup_cosine", "warmup_fraction": 0.3, "final_fraction": 0.1},
    "plateau": {"scheduler": "plateau", "plateau_factor": 0.5, "plateau_patience": 0},
}


def _run(root: pathlib.Path, spec: pathlib.Path) -> None:
    from riseup import experiments

    with pytest.MonkeyPatch.context() as patch:
        rc.install_fake_wandb(patch)
        experiments.run(root, spec, progress=False, device="cpu")


@pytest.fixture(scope="module")
def rounds(tmp_path_factory):
    """``{schedule: {"select": round dir, "refit": round dir}}``, one experiment (and root) per schedule."""
    out = {}
    for name, setting in SCHEDULES.items():
        directory = tmp_path_factory.mktemp(f"refit-rates-{name}")
        root = rc.write_root(directory / "root")
        rung = {"model": "mlp", "params": {**rc.MLP, "max_epochs": 4, **setting}, "channels": ["steps", "hr_avg"]}
        _run(root, rc.spec(directory, {"net": rung}))
        out[name] = rc.rounds_of(root, "mlp", ("mlp",))
    return out


def _rates(round_dir: pathlib.Path) -> list[list[float]]:
    history = rc.read_history(round_dir)
    rows = history[(history["set"] == "train") & (history["name"] == "lr")]
    return [group.sort_values("step")["value"].tolist() for _, group in rows.groupby("epoch", sort=True)]


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_the_refit_replays_its_select_rounds_rates(rounds, name):
    select, refit = (_rates(rounds[name][role]) for role in ("select", "refit"))
    assert len(refit) >= 1 and len(select) >= len(refit)
    assert len(refit[0]) > len(select[0]), "the refit has more rows, so more steps per epoch"
    for epoch, (theirs, mine) in enumerate(zip(select, refit), start=1):
        assert mine == [theirs[k * len(theirs) // len(mine)] for k in range(len(mine))], (name, epoch)
        if name != "warmup_cosine":
            assert set(mine) == set(theirs) and len(set(mine)) == 1, (name, epoch)


def test_the_select_rounds_moved_their_rates(rounds):
    """The replay is not trivial: each schedule moved the select round's rate."""
    for name in SCHEDULES:
        select = _rates(rounds[name]["select"])
        assert len({r for row in select for r in row}) > 1, name


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_the_refits_record_names_where_its_rates_came_from(rounds, name):
    manifest = json.loads((rounds[name]["refit"] / "manifest.json").read_text(encoding="utf-8"))
    rates = manifest["chosen"]["refit"]["rates"]
    assert set(rates) == {"round", "from"} and rates["from"] == "history"
    assert rounds[name]["select"].as_posix().endswith(rates["round"])


def test_a_round_with_no_record_is_replayed_from_its_schedule_or_refused(tmp_path):
    """Fitted without a recording context, a round holds no history: a schedule reading no score is the same in every
    fit of the setting, so its rates are computed; a plateau's depend on the scores, so the refit is refused."""
    from riseup.models import fit, registry

    root = tmp_path / "root"
    (root / "runs").mkdir(parents=True)
    run_id = "task-t-0000000000000000/learner-mlp-0000000000000000/setting-0000000000000000/round-select-0000000000000000"
    shape = {"n_channels": 2, "epochs_per_day": 24, "window_len": 7}
    params = {"batch_size": 8, **SCHEDULES["step"]}
    rates, source = fit._replayed_rates(root, run_id, key="mlp", fit_params=params, shape=shape, n_rows=20,
                                        max_epochs=4, n_epochs=3, filesystem=None)
    expected = registry.MODELS.build("mlp", **shape, **params).scheduled_rates(20, max_epochs=4, n_epochs=3)
    assert source == "schedule" and rates == expected and rates[1] == [5e-4] * 3
    with pytest.raises(ValueError, match="records none"):
        fit._replayed_rates(root, run_id, key="mlp", fit_params={"batch_size": 8, **SCHEDULES["plateau"]},
                            shape=shape, n_rows=20, max_epochs=4, n_epochs=3, filesystem=None)


# --- early_stopping_on: the array job's side (the rung field is models/experiment.py's) --------------------------


def test_a_selection_by_the_validation_loss_gives_no_chooser():
    """``early_stopping_on: "loss"`` resolves to a selection holding ``"by": "validation_loss"`` (and, in a
    nested_cv final round, the metric and level as well, for ranking the outer rounds' trials): the network then
    stops early on its weighted validation loss, so the array job hands it no chooser."""
    from riseup.models import fit

    index = pd.DataFrame({"participant_id": ["a"], "window_start": [pd.Timestamp("2031-01-01")],
                          "window_end": [pd.Timestamp("2031-01-08")], "target": ["unwell"]})

    def scorer(metrics):
        raise AssertionError("no metric is scored for a fit that stops on its loss")

    for selection in ({"by": "validation_loss"},
                      {"by": "validation_loss", "metric": "auroc", "level": "participant"}):
        assert fit._selection(selection, scorer, index, class_names=["unwell", "well"], positive_class="unwell",
                              output_kind="probability") is None
    # A selection by the metric still gives one (early_stopping_on: "selection", the default).
    chooser = fit._selection({"metric": "auroc", "level": "participant"},
                             lambda metrics: (lambda rows: {"auroc": 0.5}, {"auroc": "max"}), index,
                             class_names=["unwell", "well"], positive_class="unwell", output_kind="probability")
    assert chooser is not None and chooser[1] == "max"


# --- nested_cv's final round: the schedule every outer round ran, or a refusal ----------------------------------


def _nested(directory: pathlib.Path, setting: dict) -> tuple[pathlib.Path, pathlib.Path]:
    from tests.models import _episodic

    root = rc.write_root(directory / "root")
    rung = {"model": "mlp", "params": {**rc.MLP, "max_epochs": 4, **setting}, "channels": ["steps", "hr_avg"]}
    spec = _episodic.experiment_spec(directory, rungs={"net": rung}, protocol="nested_cv", task=dict(rc.TASK),
                                     metrics=rc.TRACKED)
    return root, spec


def test_nested_cvs_final_round_follows_the_schedule_every_outer_round_ran(tmp_path):
    """No one select round stands behind it: its rate is the schedule over the rung's max_epochs, stopped at the
    chosen count, on its own batches -- each outer round's rate at the same fraction of the same epoch."""
    from riseup.models import registry

    root, spec = _nested(tmp_path, SCHEDULES["warmup_cosine"])
    _run(root, spec)
    (final,) = [d for d in rc.round_dirs(root) if rc.role_of(d) == "final"]
    rates = _rates(final)
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert len(rates) == int(manifest["chosen_iteration"])
    steps = len(rates[0])
    model = registry.MODELS.build("mlp", n_channels=2, epochs_per_day=24, window_len=7,
                                  **{k: v for k, v in {**rc.MLP, **SCHEDULES["warmup_cosine"]}.items()
                                     if k != "max_epochs"})
    assert rates == model.scheduled_rates(steps * rc.MLP["batch_size"], max_epochs=4, n_epochs=len(rates))


def test_nested_cv_refuses_a_plateau_before_any_round_is_fitted(tmp_path):
    """A final round would replay the median of the outer rounds' plateau rates, a rule not built yet, so the
    experiment loader refuses a plateau network under nested_cv, with the reason, before any outer round spends its
    fit."""
    root, spec = _nested(tmp_path, SCHEDULES["plateau"])
    with pytest.raises(ValueError, match="replay the median of the outer rounds' rates, a rule settled but not built"):
        _run(root, spec)
    assert not rc.fitted_rounds(root)
