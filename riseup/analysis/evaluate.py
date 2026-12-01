"""Run outputs, plus a truth, become a results table.

The single-run path: read a prediction run's directory, score it, write
``analysis/<analysis_id>/results.parquet``. Stratified reporting and comparison
across runs are an experiment's (``analysis.experiment.evaluate``), and
episode-level scoring is online novelty detection's (``analysis.novelty``, with
``metrics/episodes.py``).

🛑 **What this does not do, and must not start doing.** It does not read a
model, it does not import ``torch``, and it does not know what a window means.
It reads two tables and joins them. That is what makes one implementation serve
the dummy baseline, gradient boosting and a fine-tuned foundation model alike,
and it is why the answers to episode detection's scoring questions live in
``metrics/episodes.py`` rather than in N training loops.
"""

from __future__ import annotations

import typing as t

import pandas as pd

from riseup.analysis.io import results as results_io
from riseup.analysis.metrics import regression
from riseup.analysis.metrics import registry
from riseup.models import schema
from riseup.models.io import runs

__all__ = ["evaluate_run", "STRATUM_ALL"]

#: The name of the stratum covering everybody. A literal rather than a null, so
#: `stratum` is total and a groupby over it needs no special case -- the same
#: reasoning that keeps every column in these tables populated.
STRATUM_ALL: str = "all"


def evaluate_run(
    root,
    run_id: str,
    truth: pd.DataFrame,
    *,
    output_kind: str,
    labelling_id: str | None = None,
    metrics: t.Sequence[str] = ("mse",),
    seed: int = 0,
    filesystem=None,
) -> pd.DataFrame:
    """Score one run's predictions against a truth table.

    Parameters
    ----------
    root
        A dataset root holding ``runs/<run_id>/``.
    run_id : str
    truth : pd.DataFrame
        The observed values, keyed like the predictions -- ``participant_id``,
        ``window_start``, ``window_end``, ``output`` -- with an ``observed``
        column. 🛑 **Passed in, never stored**: labels are joined when
        wanted, so that a family of labellings costs nothing and a result can be
        re-scored under each.
    output_kind : str
        One of ``models.schema.OUTPUT_KINDS``. Decides which metrics are even
        askable; a metric outside the admitted families is refused rather than
        coerced.
    metrics : sequence of str
        Metric names to compute.

    Returns
    -------
    pd.DataFrame
        Conforming to ``models.schema.RESULT_COLUMNS``, one row per
        (stratum, metric), each carrying a participant-clustered interval.
    """
    families = schema.metrics_apply_to(output_kind)
    unknown = [m for m in metrics if m not in _PER_ROW or registry.family_of(m) not in families]
    if unknown:
        raise schema.SchemaError(
            f"metric(s) {unknown} do not apply to output_kind {output_kind!r}, "
            f"which admits {sorted(families)}. A metric asked for on the wrong "
            "kind is refused rather than coerced."
        )

    predictions = runs.read_predictions(root, run_id, filesystem=filesystem)
    key = ["participant_id", "window_start", "window_end", "output"]
    joined = predictions.merge(truth, on=key, how="inner", validate="one_to_one")

    analysis_id = results_io.compute_analysis_id(
        run_ids=[run_id], labelling_id=labelling_id, metrics=metrics
    )

    rows = []
    for metric in metrics:
        scored = _score(joined, metric)
        estimate, low, high = regression.clustered_interval(
            scored, value_column="_score", seed=seed
        )
        rows.append(
            {
                "analysis_id": analysis_id,
                "run_id": run_id,
                # A string, not None: `labelling_id` is required, and an
                # unsupervised run genuinely has "none" rather than a missing
                # value someone must interpret.
                "labelling_id": labelling_id or "none",
                "stratum": STRATUM_ALL,
                "metric": metric,
                "value": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_participants": int(joined["participant_id"].nunique()),
            }
        )

    out = pd.DataFrame(rows, columns=schema.RESULT_COLUMNS)
    return out.astype(schema.RESULT_DTYPES)


#: The metrics this path computes: each is the mean of a per-row quantity
#: (:func:`_score`), which the participant-clustered interval resamples. Whether
#: one applies to the run's ``output_kind`` is its registered family
#: (``metrics.registry.family_of``) against ``models.schema.metrics_apply_to``,
#: the one applicability list; a metric outside this tuple is refused before
#: anything is read, whatever its family.
_PER_ROW: tuple[str, ...] = ("mse", "mae")


def _score(joined: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-row contribution to a metric, so the bootstrap can resample it.

    A metric is computed as the *mean of a per-row quantity*, which is what lets
    the participant-clustered bootstrap work on it unchanged. A metric that is
    not a mean of anything -- AUROC, say -- is resampled by ``analysis.bootstrap``
    instead.
    """
    residual = joined["value"] - joined["observed"]
    if metric == "mse":
        return joined.assign(_score=residual**2)
    if metric == "mae":
        return joined.assign(_score=residual.abs())
    raise schema.SchemaError(f"unknown metric {metric!r}")
