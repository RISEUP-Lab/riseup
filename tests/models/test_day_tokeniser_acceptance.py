"""The day tokeniser's acceptance criteria, one block each.

1. **Alignment** is ``tests/models/data/test_reader_day_start.py``: every slot of every noon window equals the
   canonical row at its instant. A DST transition cannot be represented on All of Us, which records no zone.
2. **The mask sampler**: an out-of-span hour is never hidden or scored; the hidden share and the visible worn
   hours hold, or the day is marked infeasible; the first block is forced onto the night at the stated rate; the
   same seed gives the same mask.
3. **The information path** is ``tests/models/test_day_tokeniser.py::test_another_days_token_scores_worse_after_training``:
   a tiny model trained on days told apart only by when they are active scores worse with another day's token.
4. **Leakage**: no participant held out from pre-training is read, the robust fit included.
5. **The losses**: the likelihoods are scipy's; the worked example's numbers; an off hour enters the wear
   term only; an out-of-span hour carries no gradient; the scales do not read the token; every logged NLL is
   finite.
6. **End to end** is ``tests/models/test_day_tokeniser.py::test_the_pair_pretrains_and_predicts_end_to_end_at_noon``,
   and the dry run below prices its read without reading.
7. **Aggregates only**: every scalar is a batch mean, and the W&B sink floors them as it does every other run's.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
stats = pytest.importorskip("scipy.stats")

from riseup.models import day_reconstruction  # noqa: E402
from riseup.models.data import calendar  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models.test_day_tokeniser import CPU, START, TRANSFORM, _batch, _model, _step  # noqa: E402

DEFAULTS = dict(hidden_fraction=0.5, min_block_hours=2, max_block_hours=6, p_night=0.3, min_visible_worn_hours=4)
NIGHT = calendar.night_mask(np.array([START.value]), epochs_per_day=24)[0]


def _draw(in_span, worn, *, seed, eligible=None, **settings):
    in_span, worn = np.atleast_2d(in_span), np.atleast_2d(worn)
    night = np.broadcast_to(NIGHT, in_span.shape)
    eligible = np.ones(len(in_span), bool) if eligible is None else np.asarray(eligible)
    return day_reconstruction.draw_day_mask(in_span, worn, night, eligible, rng=np.random.default_rng(seed),
                                            **{**DEFAULTS, **settings})


def _runs(row):
    """The lengths of the maximal runs of True in a row."""
    edges = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


# --- 2. the mask sampler ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("span", [(0, 24), (0, 12), (12, 24), (3, 20)])
def test_the_mask_hides_whole_blocks_of_in_span_hours_up_to_its_target(span):
    """A partial first or last day (its hours outside the span in state ``OUT``) as well as a whole one."""
    in_span = np.zeros(24, bool)
    in_span[span[0]:span[1]] = True
    worn = in_span.copy()
    worn[span[0]:span[0] + 2] = False  # an off hour is hidden like any other
    target = math.ceil(DEFAULTS["hidden_fraction"] * in_span.sum())
    for seed in range(200):
        hidden, infeasible = _draw(in_span, worn, seed=seed)
        hidden = hidden[0]
        assert not (hidden & ~in_span).any()
        if infeasible[0]:
            assert not hidden.any()
            continue
        assert target <= hidden.sum() < target + DEFAULTS["max_block_hours"]
        assert (_runs(hidden) >= DEFAULTS["min_block_hours"]).all()
        assert (worn & ~hidden).sum() >= DEFAULTS["min_visible_worn_hours"]


def test_a_day_that_cannot_keep_enough_worn_hours_visible_is_infeasible_and_unmasked():
    worn = np.zeros(24, bool)
    worn[:5] = True  # five worn hours, four must stay visible, and half the day must be hidden
    infeasible = [bool(_draw(np.ones(24, bool), worn, seed=seed, min_visible_worn_hours=5)[1][0])
                  for seed in range(50)]
    assert any(infeasible)
    for seed in range(50):
        hidden, flag = _draw(np.ones(24, bool), worn, seed=seed, min_visible_worn_hours=5)
        assert flag[0] or (worn & ~hidden[0]).sum() >= 5
        assert not flag[0] or not hidden[0].any()


def test_a_day_that_is_not_eligible_hides_nothing():
    hidden, infeasible = _draw(np.ones((2, 24), bool), np.ones((2, 24), bool), seed=0, eligible=[False, True])
    assert not hidden[0].any() and hidden[1].any() and not infeasible.any()


def test_the_first_block_is_forced_onto_the_night_at_its_rate():
    """One block is enough at a 5 % target, so a hidden hour at night means the first block was there."""
    day = np.ones(24, bool)

    def night_rate(p_night):
        hits = [(_draw(day, day, seed=seed, hidden_fraction=0.05, p_night=p_night)[0][0] & NIGHT).any()
                for seed in range(400)]
        return np.mean(hits)

    assert night_rate(1.0) == 1.0
    uniform = night_rate(0.0)
    assert 0.2 < uniform < 0.95  # a uniform start lands on the night some of the time, not always
    assert night_rate(0.3) == pytest.approx(0.3 + 0.7 * uniform, abs=0.08)


def test_the_same_seed_gives_the_same_mask():
    day = np.ones((8, 24), bool)
    first, again, other = (_draw(day, day, seed=s)[0] for s in (11, 11, 12))
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_an_out_of_span_hour_is_never_scored():
    in_span = np.ones((4, 24), bool)
    in_span[:, 18:] = False
    batch = _batch(in_span=in_span)
    objective = day_reconstruction.DayReconstruction()
    values, present, raw, target, worn, span, night, covariates = objective.facts(batch, TRANSFORM, CPU)
    params = _model()(values, present, worn, span, night, covariates)[2]
    for terms, where in objective.nll_terms(params, raw, target, present, worn, span).values():
        assert not where[:, 18:].any()


# --- 5. the losses ---------------------------------------------------------------------------------------------


def test_the_likelihoods_are_scipys():
    x, mean, log_scale = np.linspace(-4, 6, 41), 0.7, np.log(1.3)
    as_tensor = (torch.tensor(x, dtype=torch.float64), torch.tensor(mean, dtype=torch.float64),
                 torch.tensor(log_scale, dtype=torch.float64))
    gaussian = day_reconstruction._gaussian_log_density(*as_tensor).numpy()
    student = day_reconstruction._student_t_log_density(*as_tensor).numpy()
    np.testing.assert_allclose(gaussian, stats.norm.logpdf(x, loc=mean, scale=1.3))
    np.testing.assert_allclose(student, stats.t.logpdf(x, df=day_reconstruction.STUDENT_T_DF, loc=mean, scale=1.3))


def _one_hour_terms(**params):
    """The NLL terms of one worn hour of zero steps and 70 bpm under the given head parameters."""
    zeros = {name: torch.zeros(1, 1) for name in ("wear_logit", "hurdle_logit", "steps_mean", "steps_log_scale",
                                                  "hr_mean", "hr_log_scale")}
    zeros.update({name: torch.full((1, 1), float(value)) for name, value in params.items()})
    raw = torch.tensor([[[0.0, 70.0]]])
    target = TRANSFORM.apply_target(raw)
    present, worn = torch.ones(1, 1, 2, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)
    return day_reconstruction.DayReconstruction().nll_terms(zeros, raw, target, present, worn, worn)


@pytest.mark.parametrize("pi, nats", [(0.05, 0.051), (0.6, 0.916)])
def test_the_hurdle_cost_of_an_hour_asleep_with_zero_steps(pi, nats):
    """An hour asleep, zero steps: a confident hurdle costs 0.051 nats, a wrong one 0.916."""
    terms, where = _one_hour_terms(hurdle_logit=math.log(pi / (1 - pi)))["steps"]
    assert bool(where[0, 0]) and float(terms[0, 0]) == pytest.approx(nats, abs=5e-4)


def test_an_off_hour_enters_the_wear_term_only():
    worn = np.ones((4, 24), bool)
    worn[:, 5] = False
    batch = _batch(worn=worn)
    poisoned = {**batch, "values": batch["values"].clone()}
    poisoned["values"][:, 0, 5] = torch.tensor([1e6, 300.0])  # whatever an unworn hour carries
    model = _model().eval()
    with torch.no_grad():
        assert torch.equal(_step(model, batch).loss, _step(model, poisoned).loss)
    objective = day_reconstruction.DayReconstruction()
    values, present, raw, target, worn_t, span, night, covariates = objective.facts(batch, TRANSFORM, CPU)
    terms = objective.nll_terms(model(values, present, worn_t, span, night, covariates)[2], raw, target, present,
                                worn_t, span)
    assert terms["wear"][1][:, 5].all() and not terms["steps"][1][:, 5].any() and not terms["hr"][1][:, 5].any()


def test_an_out_of_span_hour_carries_no_gradient():
    in_span = np.ones((4, 24), bool)
    in_span[:, :6] = False
    batch = _batch(in_span=in_span)
    batch["values"][:, 0, :6] = torch.tensor([500.0, 80.0])  # finite, so a leak would carry a gradient
    batch["values"].requires_grad_(True)
    _step(_model().train(), batch).loss.backward()
    grad = batch["values"].grad[:, 0]
    assert (grad[:, :6] == 0).all() and (grad[:, 6:] != 0).any()


def test_the_scales_do_not_read_the_token():
    head = _model().head
    covariates, steps_in, present = torch.randn(3, 6), torch.randn(3, 24), torch.ones(3, 24, dtype=torch.bool)
    first = head(torch.randn(3, 8), covariates, steps_in, present)
    second = head(torch.randn(3, 8), covariates, steps_in, present)
    for name in ("steps_log_scale", "hr_log_scale"):
        assert torch.equal(first[name], second[name])
    for name in ("wear_logit", "hurdle_logit", "steps_mean", "hr_mean"):
        assert not torch.equal(first[name], second[name])


# --- 4. leakage, and 6. the read priced before it is made -------------------------------------------------------


def _argv(root, *extra):
    return ["--data-root", str(root), "--model", "day_tokeniser", "--objective", "day_reconstruction",
            "--window-len", "1", "--day-start-hour", "12", "--max-gap-days", "7", "--split-strategy", "permutation",
            "--pretrain-select-fraction", "0.25", "--pretrain-held-out-fraction", "0.25", "--batch-size", "8", "--d-model", "16", "--n-heads", "2",
            "--n-layers", "1", "--d-day", "8", "--d-head", "16", "--device", "cpu", "--norm-shards", "0", *extra]


def test_no_test_participant_is_read_by_the_robust_fit_training_or_validation(tmp_path, monkeypatch):
    from riseup.models.data import reader
    from riseup.preprocessing.outcomes import splits
    from riseup.run import pretrain as runner

    root = _helpers.store(tmp_path / "store", n_participants=8)
    seen = set()
    original = canonical.read_canonical_tables

    def spy(*args, participant_ids=None, **kwargs):
        seen.update(participant_ids or [])
        return original(*args, participant_ids=participant_ids, **kwargs)

    monkeypatch.setattr(canonical, "read_canonical_tables", spy)
    assert runner.main(_argv(root, "--max-steps", "4", "--val-every", "2")) == 0
    index = reader.cohort_shards(root, epoch_length_s=3600)
    parts = splits.assign(index["participant_id"], pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25, seed=1234,
                          strategy="permutation")
    assert seen and seen <= set(parts["pretrain_fit"]) | set(parts["pretrain_select"])
    assert not seen & set(parts["pretrain_held_out"])


def test_a_dry_run_prices_the_read_and_reads_no_epoch_row(tmp_path, monkeypatch, capsys):
    from riseup.run import pretrain as runner

    root = _helpers.store(tmp_path / "store", n_participants=8)

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run read the epochs table")

    monkeypatch.setattr(canonical, "read_canonical_tables", refuse)
    assert runner.main(_argv(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "epochs read" in out and "median/IQR-scaled" in out and "day_start_hour=12" in out


def test_every_logged_nll_is_finite_after_a_short_run(tmp_path):
    import json

    from riseup.models.io import runs
    from riseup.run import pretrain as runner

    root = _helpers.store(tmp_path / "store", n_participants=8)
    assert runner.main(_argv(root, "--max-steps", "4", "--log-every", "2", "--val-every", "2")) == 0
    (run_id,) = runs.list_runs(root)
    log = runs.run_dir(root, run_id) / "scalars.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    names = {row["name"] for row in rows}
    for loop_set in ("train", "val"):  # the training loop's scalar sets, not the split's parts
        for channel in day_reconstruction.CHANNELS:
            for part in ("visible", "hidden"):
                assert f"{loop_set}/nll_{channel}_{part}" in names
    assert {"val/nll", "val/nll_token_shuffled"} <= names
    assert all(math.isfinite(row["value"]) for row in rows if "/nll" in row["name"])
