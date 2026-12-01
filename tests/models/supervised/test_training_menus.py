"""The training menus of a supervised array network.

What this file holds, on made-up arrays (no data root):

- the menus are the registries': each domain offers exactly ``registry.OPTIMISERS``' keys, the
  schedulers of ``SCHEDULERS`` and ``EPOCH_SCHEDULERS``, and the losses serving its task kinds;
  ``base.BUILDER_ARGUMENTS`` reads, for each choice, exactly the settings the domain says it reads
  (``read_when``), and gives each builder only names its registry entry declares;
- every optimiser, scheduler and loss trains, and each changes the fit;
- a setting set that its choice does not read is refused -- in a rung's ``params``, in a search's
  space (an ``@one_of`` alternative per choice passes), by the domain's own validator -- and a
  setting a fit could never run is refused when the model is built;
- ``plateau`` needs a tuning fold; replayed rates are a refit's (no tuning fold) and cover its epochs;
- :meth:`ArrayModelBase.scheduled_rates` gives the rates a fit applies, step by step;
- **a refit replays its select round's rates**: exactly for ``constant``, ``step`` and
  ``plateau``, at the same fraction of the same epoch for ``warmup_cosine``, though the refit has
  more rows per epoch.

Torch is held to two CPU threads: other work shares the machine.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riseup.models import domains, registry, search  # noqa: E402
from riseup.models.supervised import base  # noqa: E402
from riseup.models.train import context as trial_context  # noqa: E402

L, E, C = 2, 24, 2
SMALL = {"hidden_dim": 16}
ARRAY_KEYS = registry.supervised_keys(input_kind="array")


@pytest.fixture(autouse=True)
def _two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def _units(n: int, *, seed: int, regression: bool = False):
    rng = np.random.default_rng(seed)
    signal = rng.integers(0, 2, size=n)
    values = rng.normal(size=(n, L, E, C)).astype(np.float32)
    values[..., 0] += signal[:, None, None].astype(np.float32)
    mask = rng.random(size=values.shape) < 0.8
    values[~mask] = 0.0
    y = (30.0 + 5.0 * signal + rng.normal(0, 0.5, n)) if regression else np.array([f"class{k}" for k in signal])
    return values, mask, y


def _build(key: str = "mlp", **params):
    return registry.MODELS.build(key, n_channels=C, epochs_per_day=E, window_len=L, **{**SMALL, "batch_size": 16,
                                                                                       **params})


class _Recorder:
    """A trial context that keeps every ``train/lr`` it is told: ``{epoch: [rate of each step, in order]}``."""

    def __init__(self) -> None:
        self.directory = None
        self.rates: dict[int, list[float]] = {}

    def report(self, step: int, scalars: t.Iterable[t.Any], *, epoch: int | str | None = None) -> None:
        rows = sorted((s.step, s.value) for s in scalars if s.name == trial_context.scalar_name("train", "lr"))
        self.rates.setdefault(int(epoch), []).extend(value for _, value in rows)

    def by_epoch(self) -> list[list[float]]:
        return [self.rates[e] for e in sorted(self.rates)]


def _creeping():
    """A selection score rising by a hair each epoch: early stopping (strict) keeps every later epoch, and
    ``plateau`` (torch's relative threshold of 1e-4) sees no improvement, so it lowers the rate every epoch."""
    calls = []

    def score(y_true, proba):
        calls.append(1)
        return 0.5 + 1e-9 * len(calls)

    return (score, "max")


def _fit(model, values, mask, y, *, tune=None, rates=None, max_epochs=4, selection=None):
    """Fit and record the rate of every step."""
    recorder = _Recorder()
    ids = np.array([f"p{i % 7}" for i in range(len(values))])
    watch = {"fit": base.Watched(participant_ids=ids)}
    if tune is not None:
        watch["select"] = base.Watched(participant_ids=np.array([f"q{i % 5}" for i in range(len(tune["y"]))]))
    model.fit(values, mask, y, tune=tune, rates=rates, selection=selection, device="cpu", seed=0,
              max_epochs=max_epochs, context=recorder, watch=watch)
    return recorder.by_epoch()


# --- the menus are the registries' ------------------------------------------------------------------


def test_each_domain_offers_the_registries_keys():
    for key in ARRAY_KEYS:
        model = registry.MODELS.get(key).spec.params_model
        fields = model.model_fields
        assert set(t.get_args(fields["optimiser"].annotation)) == set(registry.OPTIMISERS.keys()), key
        assert set(t.get_args(fields["scheduler"].annotation)) == (
            set(registry.SCHEDULERS.keys()) | set(registry.EPOCH_SCHEDULERS.keys())), key
    assert set(base.BUILDER_ARGUMENTS["optimiser"]) == set(registry.OPTIMISERS.keys())
    assert set(base.BUILDER_ARGUMENTS["scheduler"]) == (set(registry.SCHEDULERS.keys())
                                                        | set(registry.EPOCH_SCHEDULERS.keys()))
    assert set(base.BUILDER_ARGUMENTS["loss"]) == set(registry.TRAINING_LOSSES.keys())


class _Reading:
    """Records which attributes of the model a builder-argument function reads."""

    def __init__(self, model) -> None:
        self._model, self.read = model, set()

    def __getattr__(self, name):
        self.read.add(name)
        return getattr(self._model, name)


@pytest.mark.parametrize("key", ["mlp", "mlp_regressor"])
def test_builder_arguments_read_what_the_domain_says_each_choice_reads(key):
    """One declaration of which choice reads which setting (the domain's read_when), held against BUILDER_ARGUMENTS:
    a choice's function reads exactly the conditional settings declared for it, beside the always-read rate and
    decay, and gives its builder only names its registry entry takes."""
    model = _build(key)
    rules = domains.reads(registry.MODELS.get(key).spec.params_model)
    registries = {"optimiser": registry.OPTIMISERS, "loss": registry.TRAINING_LOSSES}
    for kind, functions in base.BUILDER_ARGUMENTS.items():
        offered = t.get_args(registry.MODELS.get(key).spec.params_model.model_fields[kind].annotation)
        for choice in offered:
            reading = _Reading(model)
            arguments = functions[choice](reading)
            declared = {name for name, (by, readers) in rules.items() if by == kind and choice in readers}
            assert reading.read - {"lr", "weight_decay"} == declared, (kind, choice)
            reg = registries.get(kind) or (registry.SCHEDULERS if choice in registry.SCHEDULERS.keys()
                                           else registry.EPOCH_SCHEDULERS)
            assert set(arguments) <= set(reg.get(choice).params), (kind, choice)


@pytest.mark.parametrize("key, loss", [("mlp", "cross_entropy"), ("mlp_regressor", "mse")])
def test_the_defaults_are_todays_training(key, loss):
    """AdamW with torch's betas, a constant rate with no warm-up, the cross-entropy or the squared error."""
    model = _build(key)
    assert (model.optimiser, (model.beta1, model.beta2), model.scheduler, model.warmup_fraction, model.loss) == (
        "adamw", base.ADAMW_BETAS, "constant", 0.0, loss)


# --- every choice trains ----------------------------------------------------------------------------

#: One choice changed at a time from the defaults, with a setting that makes it differ.
CHOICES = {
    "adam": {"optimiser": "adam"},
    "sgd": {"optimiser": "sgd", "lr": 0.05, "momentum": 0.8, "nesterov": True},
    "warmup_cosine": {"scheduler": "warmup_cosine", "warmup_fraction": 0.2, "final_fraction": 0.1},
    "constant_warm_up": {"scheduler": "constant", "warmup_fraction": 0.5},
    "step": {"scheduler": "step", "step_epochs": 1, "gamma": 0.5},
    "plateau": {"scheduler": "plateau", "plateau_factor": 0.5, "plateau_patience": 0},
    "focal": {"loss": "focal", "focal_gamma": 2.0},
}


@pytest.mark.parametrize("choice", sorted(CHOICES))
def test_every_choice_trains_and_changes_the_fit(choice):
    values, mask, y = _units(64, seed=1)
    tv, tm, ty = _units(32, seed=2)
    tune = {"values": tv, "mask": tm, "y": ty}
    plain = _build("mlp", patience=10)
    plain.fit(values, mask, y, tune=tune, selection=_creeping(), device="cpu", seed=0, max_epochs=4)
    chosen = _build("mlp", patience=10, **CHOICES[choice])
    chosen.fit(values, mask, y, tune=tune, selection=_creeping(), device="cpu", seed=0, max_epochs=4)
    proba = chosen.predict_proba(values, mask)
    assert np.isfinite(proba).all()
    assert not np.array_equal(proba, plain.predict_proba(values, mask)), choice
    assert {k: chosen.get_params()[k] for k in CHOICES[choice]} == CHOICES[choice]


@pytest.mark.parametrize("loss", ["mae", "huber"])
def test_every_loss_of_values_trains_and_changes_the_fit(loss):
    values, mask, y = _units(64, seed=3, regression=True)
    plain = _build("mlp_regressor").fit(values, mask, y, device="cpu", seed=0, max_epochs=3)
    other = _build("mlp_regressor", loss=loss).fit(values, mask, y, device="cpu", seed=0, max_epochs=3)
    assert np.isfinite(other.predict(values, mask)).all()
    assert not np.array_equal(other.predict(values, mask), plain.predict(values, mask))


# --- refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize("params, words", [
    ({"momentum": 0.5}, "momentum is read only when optimiser is one of \\['sgd'\\]"),
    ({"beta1": 0.8, "optimiser": "sgd"}, "beta1 is read only when optimiser"),
    ({"final_fraction": 0.1}, "final_fraction is read only when scheduler is one of \\['warmup_cosine'\\]"),
    ({"warmup_fraction": 0.1, "scheduler": "step"}, "warmup_fraction is read only when scheduler"),
    ({"plateau_patience": 1}, "plateau_patience"),
    ({"step_epochs": 3, "scheduler": "plateau"}, "step_epochs"),
    ({"focal_gamma": 1.0}, "focal_gamma is read only when loss is one of \\['focal'\\]"),
])
def test_a_setting_set_that_its_choice_does_not_read_is_refused(params, words):
    """In a rung's params, and by the domain's own validator (model_fields_set), naming the choice that would."""
    with pytest.raises(ValueError, match=words):
        search.check_domains(None, model="mlp", params={"max_epochs": 2, **params})
    with pytest.raises(ValueError, match=words):
        domains.MLP(max_epochs=2, **params)


def test_hubers_delta_is_read_under_huber_only():
    with pytest.raises(ValueError, match="huber_delta is read only when loss"):
        search.check_domains(None, model="mlp_regressor", params={"max_epochs": 2, "huber_delta": 0.5})
    search.check_domains(None, model="mlp_regressor", params={"max_epochs": 2, "loss": "huber", "huber_delta": 0.5})


def test_a_setting_read_by_its_choice_passes():
    for params in ({"optimiser": "sgd", "momentum": 0.5, "nesterov": True}, {"optimiser": "adam", "beta2": 0.99},
                   {"scheduler": "warmup_cosine", "warmup_fraction": 0.1, "final_fraction": 0.05},
                   {"scheduler": "plateau", "plateau_factor": 0.3, "plateau_patience": 1},
                   {"loss": "focal", "focal_gamma": 1.0}, {"warmup_fraction": 0.1}):
        assert search.check_domains(None, model="mlp", params={"max_epochs": 2, **params}) is None
        domains.MLP(max_epochs=2, **params)


def test_a_search_keeps_each_choice_with_its_settings_in_a_one_of_alternative():
    """A setting drawn beside a choice that may not read it is refused (half the trials would ignore it); one
    alternative per choice passes, and a setting fixed in params counts as set."""
    mixed = {"method": "grid", "seed": 0, "parameters": {"optimiser": {"values": ["adamw", "sgd"]},
                                                         "momentum": {"values": [0.5, 0.9]}}}
    with pytest.raises(ValueError, match="optimiser may be 'adamw'.*one_of"):
        search.check_domains(mixed, model="mlp", params={"max_epochs": 2})
    apart = {"method": "grid", "seed": 0, "parameters": {"lr": {"values": [1e-3, 1e-2]}},
             "one_of": [{"optimiser": {"value": "adamw"}, "beta1": {"values": [0.8, 0.9]}},
                        {"optimiser": {"value": "sgd"}, "momentum": {"values": [0.5, 0.9]}}]}
    assert search.check_domains(apart, model="mlp", params={"max_epochs": 2}) is None
    fixed = {"method": "grid", "seed": 0, "parameters": {"optimiser": {"values": ["adamw", "sgd"]}}}
    with pytest.raises(ValueError, match="momentum"):
        search.check_domains(fixed, model="mlp", params={"max_epochs": 2, "momentum": 0.9})


@pytest.mark.parametrize("params, words", [
    ({"optimiser": "rmsprop"}, "optimiser must be one of"), ({"scheduler": "cyclic"}, "scheduler must be one of"),
    ({"loss": "mse"}, "loss must be one of \\['cross_entropy', 'focal'\\]"), ({"beta1": 1.0}, "beta1"),
    ({"beta2": -0.1}, "beta2"), ({"momentum": -0.5}, "momentum"), ({"nesterov": 1}, "nesterov"),
    ({"optimiser": "sgd", "momentum": 0.0, "nesterov": True}, "nesterov needs a momentum"),
    ({"warmup_fraction": 1.5}, "warmup_fraction"), ({"final_fraction": -0.1}, "final_fraction"),
    ({"step_epochs": 0}, "step_epochs"), ({"step_epochs": 2.0}, "step_epochs"), ({"gamma": 0.0}, "gamma"),
    ({"plateau_factor": 1.0}, "plateau_factor"), ({"plateau_patience": -1}, "plateau_patience"),
    ({"focal_gamma": -1.0}, "focal_gamma"),
])
def test_a_setting_no_fit_could_run_is_refused_when_the_model_is_built(params, words):
    with pytest.raises(ValueError, match=words):
        _build("mlp", **params)


def test_plateau_needs_a_tuning_fold_or_replayed_rates():
    values, mask, y = _units(32, seed=4)
    model = _build("mlp", scheduler="plateau")
    with pytest.raises(ValueError, match="needs a tuning fold"):
        model.fit(values, mask, y, device="cpu", seed=0, max_epochs=2)
    model.fit(values, mask, y, device="cpu", seed=0, max_epochs=2, rates=[[1e-3] * 2, [5e-4] * 2])


def test_replayed_rates_are_a_refits_and_cover_its_epochs():
    values, mask, y = _units(32, seed=5)
    tune = dict(zip(("values", "mask", "y"), _units(16, seed=6)))
    with pytest.raises(ValueError, match="only without a tuning fold"):
        _build("mlp").fit(values, mask, y, tune=tune, rates=[[1e-3]] * 2, device="cpu", seed=0, max_epochs=2)
    with pytest.raises(ValueError, match="hold 1 epoch"):
        _build("mlp").fit(values, mask, y, rates=[[1e-3]], device="cpu", seed=0, max_epochs=2)
    with pytest.raises(ValueError, match="finite, non-negative"):
        _build("mlp").fit(values, mask, y, rates=[[1e-3], [float("nan")]], device="cpu", seed=0, max_epochs=2)


# --- the rates a fit applies, and a refit's replay --------------------------------------------------------

#: Every scheduler, with settings that move the rate within a few epochs (a constant rate without them).
SCHEDULES = {
    "constant": {},
    "constant_warm_up": {"scheduler": "constant", "warmup_fraction": 0.3},
    "warmup_cosine": {"scheduler": "warmup_cosine", "warmup_fraction": 0.2, "final_fraction": 0.1},
    "step": {"scheduler": "step", "step_epochs": 2, "gamma": 0.5},
    "plateau": {"scheduler": "plateau", "plateau_factor": 0.5, "plateau_patience": 0},
}


@pytest.mark.parametrize("name", ["constant", "constant_warm_up", "warmup_cosine", "step"])
def test_scheduled_rates_are_the_rates_a_fit_applies(name):
    """Without fitting: the rate of every optimiser step, by epoch, as a fit of that many rows over that budget
    applies them (stopped early or not)."""
    values, mask, y = _units(40, seed=7)  # 40 rows, batches of 16: three steps per epoch
    applied = _fit(_build("mlp", **SCHEDULES[name]), values, mask, y, max_epochs=5)
    assert _build("mlp", **SCHEDULES[name]).scheduled_rates(40, max_epochs=5, n_epochs=5) == applied
    assert _build("mlp", **SCHEDULES[name]).scheduled_rates(40, max_epochs=5, n_epochs=3) == applied[:3]
    if name != "constant":
        assert len({r for row in applied for r in row}) > 1, "the schedule moved the rate"


def test_scheduled_rates_of_a_score_reading_scheduler_are_refused():
    with pytest.raises(ValueError, match="known only from a fit that recorded them"):
        _build("mlp", **SCHEDULES["plateau"]).scheduled_rates(40, max_epochs=5, n_epochs=3)


#: The schedules whose rate moves within an epoch (a warm-up, the cosine): replayed at the same fraction of it.
WITHIN_EPOCH = ("constant_warm_up", "warmup_cosine")


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_a_refit_replays_its_select_rounds_rates(name):
    """The refit, on more rows and with no tuning fold, takes the select
    round's rate at the same fraction of the same epoch -- each epoch's rate exactly where it was constant over the
    epoch (constant without a warm-up, step, plateau), the warm-up's and the cosine's shape kept."""
    values, mask, y = _units(40, seed=8)  # the select round's fit rows: 3 steps per epoch
    tune = dict(zip(("values", "mask", "y"), _units(24, seed=9)))
    select = _fit(_build("mlp", patience=10, **SCHEDULES[name]), values, mask, y, tune=tune, max_epochs=5,
                  selection=_creeping())
    both = tuple(np.concatenate([a, b]) for a, b in zip((values, mask, y), (tune["values"], tune["mask"], tune["y"])))
    refit = _fit(_build("mlp", patience=10, **SCHEDULES[name]), *both, rates=select, max_epochs=5)  # 4 steps
    assert [len(row) for row in select] == [3] * 5 and [len(row) for row in refit] == [4] * 5
    for epoch, (theirs, mine) in enumerate(zip(select, refit), start=1):
        assert mine == [theirs[k * len(theirs) // len(mine)] for k in range(len(mine))], (name, epoch)
        if name not in WITHIN_EPOCH:
            assert set(mine) == set(theirs) and len(set(mine)) == 1, (name, epoch)
    moved = len({r for row in select for r in row}) > 1
    assert moved == (name != "constant"), "the select round's schedule moved the rate"


def test_the_default_refit_replays_a_constant_rate_and_fits_as_today():
    """Under the defaults the replayed rates are the constant rate, and the refit is the fit without them, bit for
    bit (what the equivalence fixture pins against the code before the menus)."""
    values, mask, y = _units(40, seed=10)
    plain = _build("mlp").fit(values, mask, y, device="cpu", seed=0, max_epochs=3)
    replayed = _build("mlp").fit(values, mask, y, device="cpu", seed=0, max_epochs=3,
                                 rates=_build("mlp").scheduled_rates(30, max_epochs=8, n_epochs=3))
    for a, b in zip(plain.network_.state_dict().values(), replayed.network_.state_dict().values()):
        assert torch.equal(a, b)
