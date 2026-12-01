"""The equivalence fixture of the training menus: today's supervised array training, recorded before it changes.

Why it exists
-------------
Every supervised array model has a
menu of losses, optimisers and schedulers, and the menus promise that **the defaults
reproduce today's training exactly**: a seeded fit under the defaults gives the
same weights and predictions as the code before the menus. The expected values
are **generated before any change**, so the test cannot be written to agree
with the change it checks.
This module is that generator, committed with its fixture and alone, ahead of
the menus; ``test_default_training_equivalence.py`` later runs the same cases
with the new code and compares.

What a case is
--------------
One supervised array model (every classifier and every regressor in
``registry.MODELS``), one target (binary or multiclass classes, or a value) and
one way of fitting it, on small synthetic arrays built here from a seeded
generator (no data root):

- ``tune_loss`` -- weighted fit rows, a weighted tuning fold, early stopping on
  the weighted validation loss (``selection=None``);
- ``tune_selection`` -- the same, early stopping on a selection callable (the
  experiment path: ``models/fit.py`` hands the array model a chooser);
- ``fixed_epochs`` -- weighted fit rows, no tuning fold, a fixed number of
  epochs (the refit's path).

Each case records the network's final ``state_dict``, its predictions on a
held-out set (a classifier's probabilities, a regressor's numbers) and how the
loop ended (its epochs, its best epoch, its per-epoch losses and scores).

Only the public interface of the base commit is used --
``registry.MODELS.build(key, n_channels, epochs_per_day, window_len, **sizes)``
and ``fit(values, mask, y, sample_weight, *, tune, selection, device, seed,
max_epochs, classes, unit_mask, day_offset)`` -- so the same cases run, with
the defaults, on the code after the change.

Determinism
-----------
CPU only, one torch thread for the duration of each case (a reduction's order
may depend on the thread count), every draw seeded. On one platform -- the
same torch, the same operating system and processor -- a fit is then
bit-for-bit repeatable, and :func:`platform_signature` is recorded so the test
can tell whether an exact comparison is meaningful where it runs.

Running it
----------
``uv run python tests/models/supervised/_equivalence.py --overwrite`` writes
``equivalence_fixture.safetensors`` (the tensors: never a pickle) and
``equivalence_fixture.json`` (the record) beside this file. It refuses to
overwrite an existing fixture without ``--overwrite`` (``OVERWRITE``), and to
run when ``riseup/`` differs from the commit it records: a fixture generated
from uncommitted code would describe no commit.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import typing as t
from pathlib import Path

import numpy as np

#: Refuse to replace an existing fixture unless asked (``--overwrite``).
OVERWRITE = False

HERE = Path(__file__).resolve().parent
#: The tensors: each case's weights and predictions.
FIXTURE = HERE / "equivalence_fixture.safetensors"
#: The record: the commit, the platform, the settings, how each case's loop ended.
RECORD = HERE / "equivalence_fixture.json"

#: Window length (days), epochs per day, channels: the input shape of every case.
L, E, C = 2, 24, 2

#: Small sizes, so every case fits in a fraction of a second.
SIZES: dict[str, dict[str, t.Any]] = {
    "mlp": {"hidden_dim": 16},
    "cnn": {"n_filters": 8, "n_layers": 2},
    "lstm": {"hidden_dim": 16},
    "transformer": {"d_model": 16, "n_layers": 1, "n_heads": 2},
    "seq_lstm": {"trunk_filters": 8, "trunk_layers": 2, "d_model": 16},
    "seq_transformer": {"trunk_filters": 8, "trunk_layers": 2, "d_model": 16, "seq_layers": 1, "n_heads": 2},
    "mlp_regressor": {"hidden_dim": 16},
    "cnn_regressor": {"n_filters": 8, "n_layers": 2},
    "lstm_regressor": {"hidden_dim": 16},
    "transformer_regressor": {"d_model": 16, "n_layers": 1, "n_heads": 2},
}

#: The sequence-level models (``unit_mask`` and ``day_offset`` given).
SEQUENCE_MODELS: tuple[str, ...] = ("seq_lstm", "seq_transformer")

#: The training settings every case shares beside the model's sizes: three batches per epoch on the fit rows.
TRAINING: dict[str, t.Any] = {"batch_size": 16, "patience": 2}
#: Rows of the fit set, the tuning fold and the predicted set.
N_FIT, N_TUNE, N_PREDICT = 48, 24, 16
#: The most epochs a case fits, and the epochs of ``fixed_epochs``.
MAX_EPOCHS = 6
FIXED_EPOCHS = 4
#: The seed of the fit (initialisation, row order, dropout); the data's seeds are derived from the case.
FIT_SEED = 7

MODES: tuple[str, ...] = ("tune_loss", "tune_selection", "fixed_epochs")


def is_regressor(key: str) -> bool:
    """Whether ``key`` is an array regressor (its target a value)."""
    return key.endswith("_regressor")


def cases() -> list[tuple[str, str, str]]:
    """Every ``(model, target, mode)``: binary and regression targets under every mode, multiclass under one."""
    out = []
    for key in SIZES:
        if is_regressor(key):
            out += [(key, "regression", mode) for mode in MODES]
        else:
            out += [(key, "binary", mode) for mode in MODES] + [(key, "multiclass", "tune_loss")]
    return out


def case_name(key: str, target: str, mode: str) -> str:
    """A case's name in the fixture: ``<model>:<target>:<mode>``."""
    return f"{key}:{target}:{mode}"


def _seed_of(key: str, target: str, part: str) -> int:
    """A stable seed per (model, target, part), independent of Python's string hashing."""
    text = f"{key}|{target}|{part}"
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(text)) % (2**31 - 1))


def _classes(target: str) -> list[str]:
    return ["class0", "class1"] if target == "binary" else ["class0", "class1", "class2"]


def make_set(key: str, target: str, part: str, n: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """``(arrays, y, weights)`` of one set: the model's level's arrays, a target with a planted effect, a weight per row.

    A class ``k`` (or a value's signal) shifts channel 0's observed values; 80 %
    of slots are observed. A sequence holds 1-4 units, padded at its end. The
    weights are uneven (0.5-2.0), so the weighted losses are exercised.
    """
    rng = np.random.default_rng(_seed_of(key, target, part))
    sequence = key in SEQUENCE_MODELS
    max_units = 3 if sequence else 1
    shape = (n, max_units, L, E, C) if sequence else (n, L, E, C)
    values = rng.normal(size=shape).astype(np.float32)
    mask = rng.random(size=shape) < 0.8
    if target == "regression":
        signal = rng.normal(size=n)
        y: np.ndarray = 30.0 + 6.0 * signal + rng.normal(0.0, 0.5, n)
    else:
        labels = rng.integers(0, len(_classes(target)), size=n)
        signal = labels.astype(np.float64)
        y = np.array([f"class{k}" for k in labels])
    shift = signal.reshape((n,) + (1,) * (len(shape) - 2)).astype(np.float32)
    values[..., 0] += shift
    arrays: dict[str, np.ndarray] = {}
    if sequence:
        lengths = rng.integers(1, max_units + 1, size=n)
        unit_mask = np.arange(max_units)[None, :] < lengths[:, None]
        mask[~unit_mask] = False
        arrays["unit_mask"] = unit_mask
        arrays["day_offset"] = np.where(unit_mask, np.arange(max_units)[None, :] * L, 0).astype(np.int64)
    values[~mask] = 0.0
    arrays = {"values": values, "mask": mask, **arrays}
    weights = rng.uniform(0.5, 2.0, size=n)
    return arrays, y, weights


def _true_class_probability(classes: list[str]) -> t.Callable[[np.ndarray, np.ndarray], float]:
    """A classifier's selection callable: the mean probability given to each row's own class (higher is better)."""
    position = {c: i for i, c in enumerate(classes)}

    def score(y_true: np.ndarray, proba: np.ndarray) -> float:
        rows = np.array([position[v] for v in np.asarray(y_true).tolist()])
        return float(np.mean(proba[np.arange(len(rows)), rows]))

    return score


def _mean_absolute_error(y_true: np.ndarray, predicted: np.ndarray) -> float:
    """A regressor's selection callable: the mean absolute error, in the target's units (lower is better)."""
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - predicted)))


def run_case(key: str, target: str, mode: str, **fit_options: t.Any) -> tuple[dict[str, np.ndarray], np.ndarray,
                                                                              dict[str, t.Any]]:
    """Fit one case; return its weights (``state_dict`` as float arrays), its predictions and its loop record.

    ``fit_options`` are passed to ``fit`` beside the case's own (the test passes
    none for the defaults; a later test may pass a new keyword the base commit
    does not have).
    """
    import torch

    from riseup.models import registry

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = registry.MODELS.build(key, n_channels=C, epochs_per_day=E, window_len=L, **SIZES[key], **TRAINING)
        fit_arrays, fit_y, fit_w = make_set(key, target, "fit", N_FIT)
        predict_arrays, _, _ = make_set(key, target, "predict", N_PREDICT)
        options: dict[str, t.Any] = {"device": "cpu", "seed": FIT_SEED}
        if not is_regressor(key):
            options["classes"] = _classes(target)
        if mode == "fixed_epochs":
            options.update(tune=None, selection=None, max_epochs=FIXED_EPOCHS)
        else:
            tune_arrays, tune_y, tune_w = make_set(key, target, "tune", N_TUNE)
            tune = {"values": tune_arrays["values"], "mask": tune_arrays["mask"], "y": tune_y,
                    "sample_weight": tune_w, "unit_mask": tune_arrays.get("unit_mask"),
                    "day_offset": tune_arrays.get("day_offset")}
            selection = None
            if mode == "tune_selection":
                selection = ((_mean_absolute_error, "min") if is_regressor(key)
                             else (_true_class_probability(_classes(target)), "max"))
            options.update(tune=tune, selection=selection, max_epochs=MAX_EPOCHS)
        options.update(fit_options)
        extra = {k: v for k, v in fit_arrays.items() if k not in ("values", "mask")}
        model.fit(fit_arrays["values"], fit_arrays["mask"], fit_y, fit_w, **extra, **options)
        predict_extra = {k: v for k, v in predict_arrays.items() if k not in ("values", "mask")}
        if is_regressor(key):
            predictions = model.predict(predict_arrays["values"], predict_arrays["mask"], **predict_extra)
        else:
            predictions = model.predict_proba(predict_arrays["values"], predict_arrays["mask"], **predict_extra)
        weights = {name: tensor.detach().cpu().numpy().copy() for name, tensor in model.network_.state_dict().items()}
        record = {
            "params": model.get_params(),
            "n_epochs": int(model.n_epochs_),
            "best_epoch": int(model.best_epoch_),
            "stopped_early": bool(model.stopped_early_),
            "history": [{k: (None if v is None else int(v) if k == "epoch" else float(v)) for k, v in entry.items()}
                        for entry in model.history_],
        }
        return weights, np.asarray(predictions, dtype=np.float64), record
    finally:
        torch.set_num_threads(before)


def platform_signature() -> dict[str, str]:
    """What a bit-for-bit comparison depends on: torch's and NumPy's versions, the operating system, the processor."""
    import torch

    return {"torch": torch.__version__, "numpy": np.__version__, "system": platform.system(),
            "machine": platform.machine()}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def generate() -> tuple[dict[str, np.ndarray], dict[str, t.Any]]:
    """Every case fitted: the tensors to save (``<case>::weights::<name>``, ``<case>::predictions``) and the record."""
    from tqdm.auto import tqdm

    tensors: dict[str, np.ndarray] = {}
    record: dict[str, t.Any] = {
        "commit": _git("rev-parse", "HEAD"),
        "signature": platform_signature(),
        "settings": {"input_shape": {"window_len": L, "epochs_per_day": E, "n_channels": C}, "sizes": SIZES,
                     "training": TRAINING, "n_fit": N_FIT, "n_tune": N_TUNE, "n_predict": N_PREDICT,
                     "max_epochs": MAX_EPOCHS, "fixed_epochs": FIXED_EPOCHS, "seed": FIT_SEED, "torch_threads": 1},
        "cases": {},
    }
    for key, target, mode in tqdm(cases(), desc="equivalence cases", unit="fit"):
        name = case_name(key, target, mode)
        weights, predictions, loop = run_case(key, target, mode)
        for parameter, array in weights.items():
            tensors[f"{name}::weights::{parameter}"] = np.ascontiguousarray(array)
        tensors[f"{name}::predictions"] = np.ascontiguousarray(predictions)
        record["cases"][name] = loop
    return tensors, record


def main(argv: t.Sequence[str] | None = None) -> int:
    """Generate the fixture (module docstring); exit 3 when it exists and ``--overwrite`` was not given."""
    from riseup.models import openmp

    openmp.load_torch_first()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE,
                        help="replace an existing fixture")
    args = parser.parse_args(argv)
    if (FIXTURE.exists() or RECORD.exists()) and not args.overwrite:
        print(f"{FIXTURE.name} exists; pass --overwrite to replace it", file=sys.stderr)
        return 3
    if _git("status", "--porcelain", "--", "riseup"):
        print("riseup/ has uncommitted changes: a fixture must describe a commit", file=sys.stderr)
        return 1
    from safetensors.numpy import save_file

    tensors, record = generate()
    save_file(tensors, str(FIXTURE), metadata={"commit": record["commit"]})
    with RECORD.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(record, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"wrote {len(record['cases'])} cases to {FIXTURE.name} and {RECORD.name} at {record['commit'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
