"""Explanation runs written by hand through the real writers and gates, for the readers, the views and the tab.

Each run is written into a root under ``tmp_path`` as the explain runner writes one: its manifest
(``runs.write_manifest``) and its tables (``runs.write_importance``, ``write_attributions``, ``write_effects``,
``write_explain_metrics``, each gated). The numbers are made up; their shapes are the contract's
(``models.explain.tables``, the manifest's fields).

- :func:`table_run` -- a table model (SHAP) pooled over three rounds, held out: permutation importance per round and
  pooled (two groups, eight inputs), SHAP's mean push, local SHAP rows for nine sampled people, ALE curves of two
  inputs (pooled and per round), ICE lines, and ``metrics.json`` with each round's score;
- :func:`table_run` with ``control=...`` -- its permutation control's, near zero, with the same settings;
- :func:`network_run` -- a network on the arrays: integrated gradients and occlusion on the hour and day axes;
- :func:`earlier_run` -- a run an earlier version wrote: a manifest without ``contract``, tables off the contract;
- :func:`write_split` -- the split whose parts say which round read each person.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models.explain import explanations
from riseup.models.explain import tables
from riseup.models.io import runs
from riseup.preprocessing.io import paths

PARTS: tuple[int, ...] = (0, 1, 2)
SPLIT: str = "nested_split"
INPUTS: tuple[str, ...] = tuple(f"steps_f{i}" for i in range(5)) + tuple(f"hr_f{i}" for i in range(3))
GROUPS: dict[str, tuple[str, ...]] = {"steps": INPUTS[:5], "hr": INPUTS[5:]}
OUTPUT: str = "case"
START = pd.Timestamp("2031-01-05")
SETTINGS: dict = {"permutation": {"n_repeats": 10, "seed": 0}, "max_people": 3}


def person(part: int, i: int) -> str:
    return f"p{part}{i:02d}"


def people(parts: tuple[int, ...] = PARTS, per_part: int = 3) -> list[str]:
    return [person(part, i) for part in parts for i in range(per_part)]


def write_split(root) -> None:
    """``splits/<SPLIT>.parquet``: everyone held out of pre-training, each in their part."""
    ids = people()
    frame = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                          "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string"),
                          "task_fold": pd.array([int(p[1]) for p in ids], dtype="Int64")})
    directory = paths.join(root, "splits")
    paths.mkdir(directory, None)
    frame.to_parquet(paths.join(directory, f"{SPLIT}.parquet"), index=False)


def _importance_rows(*, method: str, kind: str, statistic: str, scale: str, values: dict[str, list[float]],
                     interval: float | None, output: str, n_units: int = 6) -> list[dict]:
    """Each round's row and the pooled row (the mean of the rounds') of every input in ``values``."""
    rows = []
    for name, per_round in values.items():
        for part, value in zip(PARTS, per_round):
            rows.append({"method": method, "kind": kind, "input": name, "output": output, "statistic": statistic,
                         "round": tables.round_label(part), "scale": scale, "value": value,
                         "ci_low": np.nan if interval is None else value - interval,
                         "ci_high": np.nan if interval is None else value + interval, "n_people": 3,
                         "n_units": n_units})
        mean = float(np.mean(per_round))
        rows.append({"method": method, "kind": kind, "input": name, "output": output, "statistic": statistic,
                     "round": tables.ROUND_ALL, "scale": scale, "value": mean,
                     "ci_low": np.nan if interval is None else mean - interval,
                     "ci_high": np.nan if interval is None else mean + interval, "n_people": 9, "n_units": 18})
    return rows


def table_importance(*, control: bool = False) -> pd.DataFrame:
    """Permutation importance of the groups and inputs, and SHAP's mean push, per round and pooled. The model relies
    on steps (``steps_f0`` most), a little on ``hr_f0`` and not at all on the last inputs (intervals covering zero);
    its control relies on nothing."""
    scale = 0.0 if control else 1.0
    singles = {name: [scale * (0.2 - 0.03 * i) + 0.01 * k for k in range(3)] for i, name in enumerate(INPUTS)}
    groups = {"steps": [scale * 0.3 + 0.01 * k for k in range(3)], "hr": [scale * 0.05 - 0.01 * k for k in range(3)]}
    rng = np.random.default_rng(1 if control else 0)
    shap = {name: list(rng.uniform(0.05, 1.0, size=3)) if control else [1.0 / (i + 1)] * 3
            for i, name in enumerate(INPUTS)}
    rows = (_importance_rows(method="permutation", kind="input", statistic="loss_of_score", scale="auroc",
                             values=singles, interval=0.04, output=tables.ALL_OUTPUTS)
            + _importance_rows(method="permutation", kind="group", statistic="loss_of_score", scale="auroc",
                               values=groups, interval=0.04, output=tables.ALL_OUTPUTS)
            + _importance_rows(method="shap", kind="input", statistic="mean_abs", scale="log_odds", values=shap,
                               interval=None, output=OUTPUT))
    return pd.DataFrame(rows).astype(tables.IMPORTANCE_DTYPES)[tables.IMPORTANCE_COLUMNS]


def table_attributions() -> pd.DataFrame:
    """Local SHAP rows for the nine sampled people, two windows each."""
    rng = np.random.default_rng(2)
    rows = []
    for pid in people():
        for w in range(2):
            start = START + pd.Timedelta(7 * w, "D")
            for i, name in enumerate(INPUTS):
                rows.append({"method": "shap", "participant_id": pid, "window_start": start,
                             "window_end": start + pd.Timedelta(7, "D"), "output": OUTPUT, "input": name,
                             "axis": "input", "position": pd.NA, "value": float(rng.normal(scale=1.0 / (i + 1))),
                             "input_value": float(rng.normal(loc=5000, scale=1500)), "n_observed": pd.NA})
    return pd.DataFrame(rows).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def table_effects(inputs: tuple[str, ...] = INPUTS[:2]) -> pd.DataFrame:
    """ALE curves (pooled and per round) and ICE lines of ``inputs``, on one five-point grid each (1000 to 9000)."""
    grid = np.array([1000.0, 3000.0, 5000.0, 7000.0, 9000.0])
    rows = []

    def ale(name: str, round_: str, values: np.ndarray, n: int) -> None:
        for position, (x, value) in enumerate(zip(grid, values)):
            rows.append({"method": "ale", "round": round_, "input": name, "output": OUTPUT, "participant_id": None,
                         "window_start": pd.NaT, "window_end": pd.NaT, "position": position, "x": x,
                         "value": float(value), "spread": np.nan if position == 0 else 0.02 * position,
                         "scale": "probability", "n_units": pd.NA if position == 0 else n})

    for name in inputs:
        base = -np.linspace(-0.1, 0.1, len(grid))
        for part in PARTS:
            ale(name, tables.round_label(part), base * (1 + 0.1 * part), 1)
        ale(name, tables.ROUND_ALL, base, 3)
        for pid in people()[:4]:
            for position, x in enumerate(grid):
                rows.append({"method": "ice", "round": tables.round_label(int(pid[1])), "input": name,
                             "output": OUTPUT, "participant_id": pid, "window_start": START,
                             "window_end": START + pd.Timedelta(7, "D"), "position": position, "x": x,
                             "value": float(-0.02 * position), "spread": np.nan, "scale": "probability",
                             "n_units": pd.NA})
    return pd.DataFrame(rows).astype(tables.EFFECT_DTYPES)[tables.EFFECT_COLUMNS]


def counted(effects: pd.DataFrame, input: str) -> pd.DataFrame:
    """``effects`` with ``input``'s grid moved to 0, 1, 2, ...: an input taking few whole-number values (a count),
    whose grid holds every value it takes."""
    effects = effects.copy()
    rows = effects["input"] == input
    effects.loc[rows, "x"] = effects.loc[rows, "position"].astype("float64")
    return effects


def counted_attributions(attributions: pd.DataFrame, input: str) -> pd.DataFrame:
    """``attributions`` with ``input``'s values moved to 0 to 4, the grid :func:`counted` gives it."""
    attributions = attributions.copy()
    rows = attributions["input"] == input
    attributions.loc[rows, "input_value"] = (np.arange(int(rows.sum())) % 5).astype("float64")
    return attributions


def _metrics() -> dict:
    rounds = {tables.round_label(p): {"value": 0.7 + 0.02 * p, "ci_low": 0.6, "ci_high": 0.8, "n_people": 3,
                                      "n_units": 6} for p in PARTS}
    return {"metric": "auroc", "level": "participant", "value": 0.72, "ci_low": 0.65, "ci_high": 0.79,
            "n_people": 9, "n_units": 18, "rounds": rounds}


def _manifest(run_id: str, *, model: str, methods: list[str], control: str | None, kept_id: str,
              explanandum: str = "scoring_rounds", reproduced: bool | None = True, created: str,
              settings: dict | None = None, fitted_again: bool = False, effects: dict | None = None) -> dict:
    pieces = [{"round": f"round-o{p}-refit-0000", "part": p, "n_units": 6, "n_people": 3,
               "reproduction_max_error": 0.0, "model_fitted_again": fitted_again and p == 1,
               "weights_sha256": {"model": "0" * 64}} for p in PARTS]
    return {
        "run_id": run_id, "verb": "explain", "status": "complete", "created_utc": created,
        "spec": {"verb": "explain", "data": {"contract": explanations.CONTRACT, "subset": "evaluate", "split": SPLIT,
                                             "settings": dict(settings or SETTINGS)}},
        "source": {"kept": f"ex-0123456789abcdef/{model}", "kept_id": kept_id, "rung": model,
                   **({"control": control} if control else {})},
        "model": model, "task": {"split": SPLIT}, "subset": "evaluate", "in_sample": explanandum == "in_sample",
        "in_sample_reason": "fitted on everyone" if explanandum == "in_sample" else None,
        "pieces": pieces, "methods": methods, "n_participants": 9, "n_units": 18,
        "scoring": {"metric": "auroc", "level": "participant", "n_draws": 20, "seed": 0, "source": "experiment",
                    "greater_is_better": True},
        "explanandum": explanandum, "control": control, "reproduced": reproduced,
        "sample": {"max_people": 3, "n_people": {str(p): 3 for p in PARTS}},
        "effects": effects,
        "checks": {"additivity_max_error": 3e-7, "completeness_max_delta": None, "reproduction_max_error": 0.0,
                   "permutation_baseline": 0.72, "shap_expected": {str(p): {OUTPUT: -0.1} for p in PARTS},
                   "rounds": {str(p): {"additivity_max_error": 1e-7 * (p + 1), "completeness_max_delta": None,
                                       "reproduction_max_error": 0.0} for p in PARTS}},
        "notes": [], "contract": explanations.CONTRACT,
    }


def _write(root, run_id: str, manifest: dict, *, importance: pd.DataFrame, attributions: pd.DataFrame,
           effects: pd.DataFrame, metrics: dict | None) -> str:
    directory = runs.run_dir(root, run_id)
    paths.mkdir(directory, None)
    runs.write_manifest(directory, manifest)
    runs.write_importance(root, run_id, importance)
    runs.write_attributions(root, run_id, attributions)
    runs.write_effects(root, run_id, effects)
    runs.write_explain_metrics(root, run_id, metrics)
    return run_id


def table_run(root, *, run_id: str = "explain-00000000000000a1", kept_id: str = "kept-hgb",
              control: str | None = None, created: str = "2031-02-01T10:00:00+00:00",
              effects: pd.DataFrame | None = None, attributions: pd.DataFrame | None = None, **manifest) -> str:
    """A table model's explanation pooled over three rounds (or its control's, with ``control``); ``effects`` and
    ``attributions`` in place of :func:`table_effects`' and :func:`table_attributions`'."""
    effects = table_effects() if effects is None else effects
    attributions = table_attributions() if attributions is None else attributions
    record = {"inputs_rule": {"by": "permutation", "n": 10, "per_group": 2},
              "inputs": {name: {"n_units_missing": 0, "rounds_without_curve": []} for name in INPUTS[:2]}}
    body = _manifest(run_id, model="hgb", methods=["permutation", "shap", "ale"], control=control, kept_id=kept_id,
                     created=created, effects=record, **manifest)
    return _write(root, run_id, body, importance=table_importance(control=control is not None),
                  attributions=attributions, effects=effects, metrics=_metrics())


CHANNELS: tuple[str, ...] = ("steps", "hr_avg")


def network_attributions(*, control: bool = False) -> pd.DataFrame:
    """Integrated gradients' and occlusion's hour and day rows, and one person's integrated-gradients map: the model
    relies on steps in the night hours; its control on something unrelated."""
    rows = []
    rng = np.random.default_rng(5)
    for pid in people():
        start = START
        for method in ("integrated_gradients", "occlusion"):
            for channel, sign in zip(CHANNELS, (1.0, 0.2)):
                for hour in range(24):
                    observed = 0 if (channel == "hr_avg" and hour == 3) else 7
                    value = (float(rng.normal()) if control else sign * (1.0 if hour < 6 else 0.1) * (hour + 1))
                    rows.append({"method": method, "participant_id": pid, "window_start": start,
                                 "window_end": start + pd.Timedelta(7, "D"), "output": OUTPUT, "input": channel,
                                 "axis": "hour", "position": hour, "value": np.nan if observed == 0 else value,
                                 "input_value": np.nan, "n_observed": observed})
                for day in range(7):
                    rows.append({"method": method, "participant_id": pid, "window_start": start,
                                 "window_end": start + pd.Timedelta(7, "D"), "output": OUTPUT, "input": channel,
                                 "axis": "day", "position": day, "value": sign * day, "input_value": np.nan,
                                 "n_observed": 24})
    for channel in CHANNELS:
        for position in range(7 * 24):
            rows.append({"method": "integrated_gradients", "participant_id": people()[0], "window_start": pd.NaT,
                         "window_end": pd.NaT, "output": OUTPUT, "input": channel, "axis": "person_day_hour",
                         "position": position, "value": float(position % 24 - 12), "input_value": np.nan,
                         "n_observed": 4})
    return pd.DataFrame(rows).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def network_importance() -> pd.DataFrame:
    channels = {"steps": [0.2, 0.25, 0.22], "hr_avg": [0.01, -0.02, 0.0]}
    rows = (_importance_rows(method="permutation", kind="group", statistic="loss_of_score", scale="auroc",
                             values=channels, interval=0.03, output=tables.ALL_OUTPUTS)
            + _importance_rows(method="integrated_gradients", kind="group", statistic="mean_abs",
                               scale="probability", values={"steps": [0.3] * 3, "hr_avg": [0.05] * 3},
                               interval=None, output=OUTPUT, n_units=3)
            + _importance_rows(method="occlusion", kind="group", statistic="mean_abs", scale="probability",
                               values={"steps": [0.2] * 3, "hr_avg": [0.04] * 3}, interval=None, output=OUTPUT,
                               n_units=3))
    return pd.DataFrame(rows).astype(tables.IMPORTANCE_DTYPES)[tables.IMPORTANCE_COLUMNS]


def network_run(root, *, run_id: str = "explain-00000000000000b1", kept_id: str = "kept-cnn",
                control: str | None = None, created: str = "2031-02-02T10:00:00+00:00", **manifest) -> str:
    """A network's explanation pooled over three rounds (or its control's, with ``control``)."""
    body = _manifest(run_id, model="cnn", methods=["permutation", "integrated_gradients", "occlusion"],
                     control=control, kept_id=kept_id, created=created, **manifest)
    body["checks"].update(additivity_max_error=None, completeness_max_delta=0.002)
    return _write(root, run_id, body, importance=network_importance(),
                  attributions=network_attributions(control=control is not None), effects=tables.empty_effects(),
                  metrics=_metrics())


def earlier_run(root, *, run_id: str = "explain-00000000000000e1", kept_id: str = "kept-hgb") -> str:
    """A run an earlier version wrote: no ``contract`` in its manifest, and a table off the present contract (no
    ``round`` column) that a reader must never open."""
    directory = runs.run_dir(root, run_id)
    paths.mkdir(directory, None)
    runs.write_manifest(directory, {
        "run_id": run_id, "verb": "explain", "status": "complete", "created_utc": "2030-12-01T10:00:00+00:00",
        "source": {"kept": "ex-0123456789abcdef/hgb", "kept_id": kept_id, "rung": "hgb"}, "model": "hgb",
        "subset": "evaluate", "in_sample": False, "methods": ["permutation"], "n_participants": 9, "n_units": 18})
    pd.DataFrame({"method": ["permutation"], "value": [0.1]}).to_parquet(
        paths.join(directory, runs.IMPORTANCE_NAME), index=False)
    return run_id
