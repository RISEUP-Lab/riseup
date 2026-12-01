"""The day tokeniser and its objective, wired into the registry, the runner and predict.

What this file holds: an hour's state is read from three facts; the model takes one hourly day of two channels
and gives a token and every hour's parameters, finite even for a day with no hour in span; the objective scores
the eligible days and leaves the others NaN, draws the same mask from the same generator state and refuses a
batch or statistics it cannot read; a trained model's head does worse with another day's token;
the declarations agree with the registry; an unset flag takes each part's own default, so no earlier run's
identity moves; and the pair pretrains and predicts end to end on a tiny store.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from riseup.models import day_reconstruction, objectives, registry, schema  # noqa: E402
from riseup.models.backbones import day_tokeniser  # noqa: E402
from riseup.models.data import normalise  # noqa: E402
from tests.models import _helpers  # noqa: E402

CPU = torch.device("cpu")

#: Friday 6 March 2026 at noon: the start of the day dated Saturday.
START = pd.Timestamp("2026-03-06 12:00")

TRANSFORM = normalise.RobustTransform(
    channels=("steps", "hr_avg"), transforms=("log1p", "raw"), centre=(3.0, 70.0), scale=(2.0, 12.0),
    target_transforms=("log_positive", "raw"), target_centre=(4.0, 70.0), target_scale=(1.5, 12.0),
)


def _batch(n=4, *, seed=0, worn=None, in_span=None):
    """``n`` noon days; every hour worn and in span unless said otherwise. An out-of-span hour carries no row:
    no value and no flag. An unworn hour keeps its values, as a vendor's can."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 0.0, 30.0, 400.0, 2_500.0], size=(n, 24))
    hr = rng.normal(75.0, 10.0, size=(n, 24))
    values = np.stack([steps, hr], axis=-1)
    worn = np.ones((n, 24), bool) if worn is None else np.asarray(worn, bool)
    in_span = np.ones((n, 24), bool) if in_span is None else np.asarray(in_span, bool)
    flags = np.where(worn, 1.0, 0.0)
    values[~in_span] = np.nan
    flags[~in_span] = np.nan
    return {
        "values": torch.tensor(values, dtype=torch.float32)[:, None],
        "mask": torch.tensor(np.isfinite(values))[:, None],
        "flags": torch.tensor(flags, dtype=torch.float32)[:, None, :, None],
        "in_span": torch.tensor(in_span)[:, None],
        "window_start_ns": torch.full((n,), START.value, dtype=torch.int64),
        "participant_id": [f"sub-{i:03d}" for i in range(n)],
    }


def _model(**kwargs):
    torch.manual_seed(0)
    sizes = dict(d_model=16, n_layers=1, n_heads=2, dropout=0.0, n_queries=2, d_day=8, d_head=16)
    sizes.update(kwargs)
    return day_tokeniser.DayTokeniser(2, epochs_per_day=24, window_len=1, **sizes)


def _step(model, batch, *, objective=None, seed=3):
    objective = objective or day_reconstruction.DayReconstruction()
    return objective.step(model, batch, TRANSFORM, device=CPU, generator=torch.Generator().manual_seed(seed))


# --- the model ------------------------------------------------------------------------------------------------


def test_an_hours_state_is_read_from_three_facts():
    worn = torch.tensor([[True, False, True, False, True]])
    in_span = torch.tensor([[True, True, True, True, False]])
    hidden = torch.tensor([[False, False, True, True, True]])
    states = day_tokeniser.hour_states(worn, in_span, hidden)[0].tolist()
    assert [day_tokeniser.STATES[s] for s in states] == ["OBS", "OFF", "HID", "HID", "OUT"]
    assert day_tokeniser.hour_states(worn, in_span, None)[0, 2] == day_tokeniser.OBS


def test_coverage_is_the_worn_share_of_the_in_span_hours_and_nan_with_none():
    night = torch.zeros(2, 24, dtype=torch.bool)
    night[:, 10:20] = True
    worn = torch.zeros(2, 24, dtype=torch.bool)
    worn[0, 10:15] = True
    in_span = torch.ones(2, 24, dtype=torch.bool)
    in_span[1] = False
    kappa = day_tokeniser.coverage(worn, in_span, night)
    assert kappa[0].tolist() == pytest.approx([5 / 24, 5 / 10, 0.0])
    assert torch.isnan(kappa[1]).all()


@pytest.mark.parametrize("shape", [dict(n_channels=3), dict(window_len=7), dict(epochs_per_day=48)])
def test_the_tokeniser_reads_one_hourly_day_of_two_channels_only(shape):
    given = dict(n_channels=2, epochs_per_day=24, window_len=1)
    given.update(shape)
    with pytest.raises(ValueError, match="one hourly day of steps and hr_avg"):
        day_tokeniser.DayTokeniser(given.pop("n_channels"), **given)
    with pytest.raises(ValueError, match="divide by n_heads"):
        day_tokeniser.DayTokeniser(2, epochs_per_day=24, window_len=1, d_model=10, n_heads=4)


def test_a_token_and_every_hours_parameters_come_out_finite_even_with_no_hour_in_span():
    model = _model().eval()
    n = 3
    values, present = torch.randn(n, 24, 2), torch.ones(n, 24, 2, dtype=torch.bool)
    worn, in_span = torch.ones(n, 24, dtype=torch.bool), torch.ones(n, 24, dtype=torch.bool)
    in_span[2] = False  # all OUT: the guard keeps the softmax finite
    night = torch.zeros(n, 24, dtype=torch.bool)
    covariates = torch.zeros(n, 6)
    token, kappa, params = model(values, present, worn, in_span, night, covariates)
    assert token.shape == (n, 8) and kappa.shape == (n, 3)
    assert set(params) == {"wear_logit", "hurdle_logit", "steps_mean", "steps_log_scale", "hr_mean",
                           "hr_log_scale"}
    assert all(p.shape == (n, 24) and torch.isfinite(p).all() for p in params.values())
    assert torch.isfinite(token).all()


def test_the_default_model_is_about_a_million_parameters():
    model = day_tokeniser.DayTokeniser(2, epochs_per_day=24, window_len=1)
    assert 0.5e6 < sum(p.numel() for p in model.parameters()) < 1.5e6


# --- the objective --------------------------------------------------------------------------------------------


def test_a_step_scores_the_eligible_days_and_leaves_the_rest_nan():
    worn = np.ones((4, 24), bool)
    worn[0, 5:] = False  # five worn hours: below min_worn_hours
    output = _step(_model().train(), _batch(worn=worn))
    nll = output.per_window["nll"]
    assert torch.isnan(nll[0]) and torch.isfinite(nll[1:]).all()
    assert torch.isfinite(output.loss) and output.n_scored > 0
    output.loss.backward()
    for name in ("wear", "steps", "hr"):
        for part in ("visible", "hidden"):
            assert torch.isfinite(output.scalars[f"nll_{name}_{part}"])
    assert output.scalars["eligible_fraction"] == pytest.approx(0.75)
    assert "nll_token_shuffled" not in output.scalars


def test_in_evaluation_the_step_reports_the_shuffled_token_beside_its_own_nll():
    with torch.no_grad():
        output = _step(_model().eval(), _batch(n=6))
    assert output.scalars["nll"] == pytest.approx(float(output.loss))
    assert torch.isfinite(output.scalars["nll_token_shuffled"])


def test_the_same_generator_state_hides_the_same_hours():
    model, batch = _model().eval(), _batch()
    with torch.no_grad():
        first, again, other = _step(model, batch, seed=5), _step(model, batch, seed=5), _step(model, batch, seed=6)
    assert torch.equal(first.per_window["nll"], again.per_window["nll"])
    assert not torch.equal(first.per_window["nll"], other.per_window["nll"])


def test_the_objective_refuses_a_batch_or_statistics_it_cannot_read():
    model, batch = _model(), _batch()
    objective = day_reconstruction.DayReconstruction()
    with pytest.raises(TypeError, match="robust statistics"):
        objective.step(model, batch, _helpers.TRANSFORM, device=CPU)
    with pytest.raises(KeyError, match="flags"):
        objective.step(model, {k: v for k, v in batch.items() if k != "flags"}, TRANSFORM, device=CPU)
    swapped = normalise.RobustTransform(
        channels=("hr_avg", "steps"), transforms=("raw", "log1p"), centre=(70.0, 3.0), scale=(12.0, 2.0),
        target_transforms=("raw", "log_positive"), target_centre=(70.0, 4.0), target_scale=(12.0, 1.5),
    )
    with pytest.raises(ValueError, match="in that order"):
        objective.step(model, batch, swapped, device=CPU)


def _routine_batch(n, rng):
    """Days told apart only by **when** they are active: a morning day (clock hours 06 to 11) or an evening one
    (18 to 23). Every day starts at the same noon, so the calendar cannot tell them apart, and both hold the
    same values in a different order, so a token that pools its hours without their positions cannot either."""
    morning = rng.random(n) < 0.5
    clock = (12 + np.arange(24)) % 24
    active = np.where(morning[:, None], (clock >= 6) & (clock < 12), clock >= 18)
    steps = np.where(active, rng.uniform(800, 1_500, (n, 24)), 0.0)
    hr = np.where(active, rng.normal(110, 5, (n, 24)), rng.normal(60, 3, (n, 24)))
    batch = _batch(n)
    batch["values"] = torch.tensor(np.stack([steps, hr], -1), dtype=torch.float32)[:, None]
    batch["mask"] = torch.isfinite(batch["values"])
    return batch


def test_another_days_token_scores_worse_after_training():
    """The information path: the head given another day's token does worse.

    It also holds the hour embedding's scales: with the position table started a fiftieth of the state's,
    this fixture stayed at the position-only optimum for 2,000 steps (shuffled and own tokens scoring the
    same); started on one scale, the path opens by step 500 on every seed tried."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = _model(dropout=0.0)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    objective = day_reconstruction.DayReconstruction()
    generator = torch.Generator().manual_seed(0)
    for _ in range(700):
        output = objective.step(model, _routine_batch(32, rng), TRANSFORM, device=CPU, generator=generator)
        optimiser.zero_grad()
        output.loss.backward()
        optimiser.step()
    model.eval()
    with torch.no_grad():
        output = objective.step(model, _routine_batch(64, rng), TRANSFORM, device=CPU,
                                generator=torch.Generator().manual_seed(1))
    assert float(output.scalars["nll_token_shuffled"]) - float(output.scalars["nll"]) > 0.3


@pytest.mark.parametrize("settings", [
    dict(hidden_fraction=0.0), dict(hidden_fraction=1.0), dict(min_block_hours=4, max_block_hours=3),
    dict(p_night=1.5), dict(min_worn_hours=0), dict(hr_weight=-1.0),
])
def test_settings_out_of_range_are_refused(settings):
    with pytest.raises(ValueError):
        day_reconstruction.DayReconstruction(**settings)


# --- the registry and the runner ------------------------------------------------------------------------------


def test_the_declarations_agree_with_the_registry_and_the_output_contract():
    spec = registry.MODELS.get("day_tokeniser").spec
    objective = registry.OBJECTIVES.resolve("day_reconstruction")
    assert spec.objectives == ("day_reconstruction",)
    assert spec.channels == day_reconstruction.INPUT_CHANNELS + objective.needs_flags
    assert (spec.epoch_length_s, spec.window_days) == (3600, 1)
    assert objective.statistic in normalise.STATISTICS and objective.worn_column in objective.needs_flags
    assert objective.output_kind in schema.OUTPUT_KINDS
    assert normalise.ROBUST_TARGET_TRANSFORMS["steps"] == day_reconstruction.TARGET_TRANSFORMS[0]
    assert objectives.per_window_error(objective) == "nll"
    assert schema.metrics_apply_to("nll") == frozenset({"discrimination"})


def test_an_unset_flag_takes_each_parts_own_default_so_no_earlier_run_moves(tmp_path):
    """The placeholders' and controls' parameters are what the command line's old defaults gave them, so their
    run ids are unchanged; the tokeniser takes its own; a flag that is set wins."""
    from riseup.run import pretrain as runner

    def configured(model, objective, *extra):
        args = runner.get_args(["--data-root", str(tmp_path), "--model", model, "--objective", objective,
                                "--max-gap-days", "7", "--day-start-hour", "0", *extra])
        _, train_config, _ = runner._configs(args, tmp_path)
        return train_config.model_params, train_config.objective_params

    placeholder = {"d_model": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.1}
    assert configured("causal_transformer", "next_token") == (placeholder, {"loss": "mse"})
    assert configured("masked_encoder", "masked_reconstruction") == (placeholder,
                                                                      {"mask_ratio": 0.3, "loss": "mse"})
    assert configured("seasonal_naive", "forecast", *_helpers.FORECAST_FLAGS)[0] == {"period_days": 7}
    model, objective = configured("day_tokeniser", "day_reconstruction")
    assert model == {"d_model": 128, "n_layers": 4, "n_heads": 4, "dropout": 0.1, "n_queries": 4, "d_day": 64,
                     "d_head": 128}
    assert objective == registry.OBJECTIVES.defaults("day_reconstruction")
    model, objective = configured("day_tokeniser", "day_reconstruction", "--d-model", "32", "--p-night", "0.5")
    assert model["d_model"] == 32 and objective["p_night"] == 0.5


def test_the_pair_pretrains_and_predicts_end_to_end_at_noon(tmp_path):
    from riseup.models.io import runs
    from riseup.run import pretrain as runner
    from riseup.run import predict as predict_runner

    root = _helpers.store(tmp_path / "store", n_participants=8)
    argv = ["--data-root", str(root), "--model", "day_tokeniser", "--objective", "day_reconstruction",
            "--window-len", "1", "--day-start-hour", "12", "--max-gap-days", "7", "--split-strategy", "permutation",
            "--pretrain-select-fraction", "0.25", "--pretrain-held-out-fraction", "0.25", "--batch-size", "8", "--d-model", "16", "--n-heads", "2",
            "--n-layers", "1", "--d-day", "8", "--d-head", "16", "--device", "cpu", "--norm-shards", "0",
            "--max-steps", "4", "--log-every", "2", "--val-every", "2", "--checkpoint-every", "2"]
    assert runner.main(argv) == 0
    (source,) = runs.list_runs(root)
    manifest = runs.read_manifest(runs.run_dir(root, source))
    assert manifest["input_spec"]["normalisation"]["kind"] == "robust"
    assert manifest["data"]["flag_channels"] == ["wear_flag"]
    assert predict_runner.main(["--data-root", str(root), "--run", source, "--split", "pretrain_held_out", "--device", "cpu"]) == 0
    (predicted,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    table = runs.read_predictions(root, predicted)
    assert len(table) and set(table["output"]) == {"nll"} and table["value"].notna().all()
    assert (table["window_start"].dt.hour == 12).all()
    assert (table["window_end"] - table["window_start"] == pd.Timedelta(1, "D")).all()
