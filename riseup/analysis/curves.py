"""The curves behind a rung's scores: ROC, calibration, predicted against observed. Frames, for a figure to draw.

A result row (``analysis.experiment``) says how well a rung ranks or calibrates its
people as one number with an interval; the curves say the same thing in full, for a
reader who wants to see where a model ranks well and where its probabilities run high
or low (the Results tab draws them).
Each takes **scored rows** reduced to the task's scoring level -- the rows ``analysis``
scores (``models.schema.scored_row_columns``; ``riseup.experiments.readers.scored_rows``
rebuilds a recorded experiment's) -- for one rung, and returns a frame; drawing is
``riseup.viz.render``'s.

Each wraps scikit-learn's validated computation (``sklearn.metrics.roc_curve``,
``sklearn.calibration.calibration_curve``), on the rows' own values: an unscored row
(``value`` missing, counted by ``analysis`` as ``n_unscored``) is left out here, and the
frame's ``n`` says how many rows each curve was drawn from.

**A calibration curve is drawn on the people drawn from the population only.** It compares
each predicted probability with the share of the positive class among the people read, so,
like the Brier score, it depends on how common that class is: in a study that chose how many
people to recruit in each class it describes that choice, not a clinic or a population. So it
reads the rows the prevalence-dependent metrics are reported on
(``analysis.experiment.prevalence_rows``, the task's ``representative``), and is refused where
the task names none. The ROC curve does not depend on it and reads every row.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import experiment

__all__ = ["CALIBRATION_STRATEGIES", "calibration_curve", "predicted_observed", "roc_curve"]

#: How a calibration curve's bins are cut: by equal counts of people (``quantile``) or equal widths
#: (``uniform``), scikit-learn's two strategies.
CALIBRATION_STRATEGIES: tuple[str, ...] = ("quantile", "uniform")


def _one_output(rows: pd.DataFrame, output: str) -> tuple[np.ndarray, np.ndarray]:
    """``(y, score)`` of one class's output: whether each row's target is that class, and its score for it."""
    mine = rows.loc[(rows["output"].astype(str) == output).to_numpy(dtype=bool)
                    & rows["value"].notna().to_numpy(dtype=bool)]
    return (mine["target"].astype(str) == output).to_numpy(dtype=bool), mine["value"].to_numpy(dtype=float)


def roc_curve(rows: pd.DataFrame, *, classes: t.Sequence[str]) -> pd.DataFrame:
    """The ROC curve of each class's output, one against the rest: the rate of true and false alarms by threshold.

    Parameters
    ----------
    rows : pandas.DataFrame
        One rung's scored rows of a task with classes, reduced to its scoring level.
    classes : sequence of str
        The classes whose outputs to draw: a binary task's positive class (its
        one output), or every class of a multiclass task.

    Returns
    -------
    pandas.DataFrame
        ``class``, ``false_positive_rate``, ``true_positive_rate``,
        ``threshold``, ``n`` (the rows the curve is drawn from) and ``n_positive``;
        no row for a class whose rows hold one class only (no curve to draw).
    """
    from sklearn import metrics

    parts = []
    for output in classes:
        y, score = _one_output(rows, str(output))
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, thresholds = metrics.roc_curve(y, score)
        parts.append(pd.DataFrame({"class": str(output), "false_positive_rate": fpr, "true_positive_rate": tpr,
                                   "threshold": thresholds, "n": len(y), "n_positive": int(y.sum())}))
    columns = ["class", "false_positive_rate", "true_positive_rate", "threshold", "n", "n_positive"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def calibration_curve(rows: pd.DataFrame, *, positive_class: str, representative: t.Any, n_bins: int,
                      strategy: str) -> pd.DataFrame:
    """A binary task's calibration curve: in each bin of predicted probability, the share that is the positive class.

    Parameters
    ----------
    rows : pandas.DataFrame
        One rung's scored rows of a binary task, reduced to its scoring level;
        its values probabilities (a calibration claim is made on a probability
        only, as ``analysis.metrics`` admits it).
    positive_class : str
    representative : None, object or "all"
        The task spec's ``representative``: the curve is drawn on the rows
        ``analysis.experiment.prevalence_rows`` gives (module docstring).
    n_bins : int
        How many bins; a bin holding nobody is left out.
    strategy : str
        :data:`CALIBRATION_STRATEGIES`.

    Returns
    -------
    pandas.DataFrame
        ``mean_predicted``, ``observed`` (the positive share), ``n`` (rows drawn from).

    Raises
    ------
    ValueError
        An unknown strategy; rows whose values are not probabilities; or no
        people drawn from the population to draw it on (the task names no
        representative sample, or no row is in it).
    """
    from sklearn import calibration

    if strategy not in CALIBRATION_STRATEGIES:
        raise ValueError(f"strategy must be one of {CALIBRATION_STRATEGIES}, got {strategy!r}")
    kinds = set(rows["output_kind"].dropna().astype(str))
    if kinds - {"probability"}:
        raise ValueError(f"a calibration curve reads probabilities, and these rows hold {sorted(kinds)}")
    drawn = experiment.prevalence_rows(rows, representative)
    if drawn is None:
        raise ValueError("a calibration curve depends on how common the positive class is, so it is drawn on people "
                         "drawn from the population only, and "
                         + ("the task names none" if representative is None else "no row scored is among them"))
    y, score = _one_output(drawn, str(positive_class))
    columns = ["mean_predicted", "observed", "n"]
    if len(np.unique(y)) < 2:
        return pd.DataFrame(columns=columns)
    observed, predicted = calibration.calibration_curve(y, score, n_bins=int(n_bins), strategy=strategy)
    return pd.DataFrame({"mean_predicted": predicted, "observed": observed, "n": len(y)})[columns]


def predicted_observed(rows: pd.DataFrame) -> pd.DataFrame:
    """A value task's rows as pairs: each scoring key's observed value and the rung's prediction.

    Returns
    -------
    pandas.DataFrame
        ``participant_id``, ``session_id``, ``occasion_id``, ``observed``,
        ``predicted``; unscored rows left out.
    """
    scored = rows.loc[rows["value"].notna().to_numpy(dtype=bool)]
    return pd.DataFrame({
        "participant_id": scored["participant_id"].to_numpy(),
        "session_id": scored["session_id"].to_numpy(),
        "occasion_id": scored["occasion_id"].to_numpy(),
        "observed": scored["target_value"].to_numpy(dtype=float),
        "predicted": scored["value"].to_numpy(dtype=float),
    })
