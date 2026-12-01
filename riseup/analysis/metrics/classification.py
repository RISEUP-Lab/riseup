"""Classification metrics, registered in ``metrics.registry``; every one wraps ``sklearn.metrics``.

Binary (one score per row, ``y_true`` 0/1):

========================  ===========  ===================  ==================
metric                    threshold    prevalence-dependent  needs probability
========================  ===========  ===================  ==================
``auroc``                 no           no                    no
``auprc``                 no           yes                   no
``brier``                 no           yes                   yes
``log_loss``              no           yes                   yes
``accuracy``              yes          yes                   no
``balanced_accuracy``     yes          no                    no
``precision``             yes          yes                   no
``recall``                yes          no                    no
``specificity``           yes          no                    no
``f1``                    yes          yes                   no
``fpr`` / ``fnr``         yes          no                    no
========================  ===========  ===================  ==================

"Needs probability" is the ``calibration`` family (``registry.Metric.family``,
read against ``models.schema.metrics_apply_to``): the Brier score and the log
loss. Every other metric here is in ``discrimination``, admitted on a
probability and on an uncalibrated score alike.

At a threshold a row is called positive when its score is **at or above** the
threshold (``score >= threshold``), everywhere in this package.

Multiclass (an ``(n, k)`` score array, ``y_true`` the class index):
``auroc_ovr_macro``, ``auroc_ovr:<class>`` (one class against the rest),
``log_loss``, and ``accuracy``, ``balanced_accuracy``, ``precision_macro``,
``recall_macro``, ``f1_macro`` at the **most probable class**. A multiclass
decision is the argmax, which needs no threshold policy.

Two departures from the metric table's first design: ``accuracy`` and ``log_loss``
are flagged prevalence-dependent too (accuracy is prevalence × sensitivity +
(1 − prevalence) × specificity; a log loss's expected value moves with the base
rate exactly as the Brier score's does).

**Precision with no row decided positive is undefined**, never 0: it is the
share of positive decisions that are right, and with none there is no share
(TP + FP = 0). ``precision`` then raises ``ValueError`` (no row is decided
positive at this threshold), as ``registry.Metric.fn`` says an undefined value
does, and ``precision_macro`` does the same when some class is the most
probable class of no row. The evaluator counts such a fold as undefined
(``analysis.experiment.undefined_metric``) and drops such a bootstrap draw from
the interval: a classifier that never says yes has no precision to report,
which a 0 would hide. A ``tuned`` threshold never makes precision largest
(``analysis.thresholds.EXTREME_OBJECTIVES``).
"""

from __future__ import annotations

import numpy as np

from riseup.analysis.metrics.registry import DECISIONS, SCORES, Metric
from riseup.analysis.metrics.registry import MetricError
from riseup.analysis.metrics.registry import register
from riseup.models import schema

__all__: list[str] = []

_B = (schema.BINARY,)
_M = (schema.MULTICLASS,)

#: The two families a classification metric is in (``models.schema.metrics_apply_to``): a ranking or a
#: decision is a discrimination claim, admitted on a probability and on an uncalibrated score; a proper score
#: (Brier, log loss) is a calibration claim, admitted on a probability only. Checked by ``Metric``.
_DISCRIMINATION = "discrimination"
_CALIBRATION = "calibration"


def _decide(y_score, threshold) -> np.ndarray:
    """Binary decisions at ``threshold``: positive when ``score >= threshold``."""
    if threshold is None:
        raise MetricError("this metric needs a threshold; state a threshold policy")
    return (np.asarray(y_score, dtype="float64") >= float(threshold)).astype(int)


def _argmax(y_score) -> np.ndarray:
    return np.asarray(y_score, dtype="float64").argmax(axis=1)


def _labels(y_score) -> list[int]:
    return list(range(np.asarray(y_score).shape[1]))


# --- binary, no threshold ------------------------------------------------------


def _auroc(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score, sample_weight=sample_weight))


def _auprc(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_score, sample_weight=sample_weight))


def _brier(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import brier_score_loss

    return float(brier_score_loss(y_true, y_score, sample_weight=sample_weight))


def _log_loss(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import log_loss

    return float(log_loss(y_true, y_score, sample_weight=sample_weight, labels=[0, 1]))


# --- binary, at a threshold ----------------------------------------------------


def _accuracy(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import accuracy_score

    return float(accuracy_score(y_true, _decide(y_score, threshold), sample_weight=sample_weight))


def _balanced_accuracy(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(
        y_true, _decide(y_score, threshold), sample_weight=sample_weight))


def _precision(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """TP / (TP + FP) at ``threshold``; ``ValueError`` when no row is decided positive (module docstring)."""
    from sklearn.metrics import precision_score

    value = float(precision_score(
        y_true, _decide(y_score, threshold), sample_weight=sample_weight, zero_division=np.nan))
    if np.isnan(value):
        raise ValueError("precision is undefined: no row is decided positive at this threshold")
    return value


def _recall(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import recall_score

    return float(recall_score(
        y_true, _decide(y_score, threshold), sample_weight=sample_weight, zero_division=0))


def _specificity(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import recall_score

    return float(recall_score(
        y_true, _decide(y_score, threshold), pos_label=0, sample_weight=sample_weight,
        zero_division=0))


def _f1(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(
        y_true, _decide(y_score, threshold), sample_weight=sample_weight, zero_division=0))


def _fpr(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    return 1.0 - _specificity(y_true, y_score, sample_weight=sample_weight, threshold=threshold)


def _fnr(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    return 1.0 - _recall(y_true, y_score, sample_weight=sample_weight, threshold=threshold)


# --- multiclass ------------------------------------------------------------------


def _auroc_ovr_macro(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(
        y_true, y_score, sample_weight=sample_weight, multi_class="ovr", average="macro",
        labels=_labels(y_score)))


def _log_loss_multiclass(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import log_loss

    return float(log_loss(y_true, y_score, sample_weight=sample_weight, labels=_labels(y_score)))


def _accuracy_multiclass(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import accuracy_score

    return float(accuracy_score(y_true, _argmax(y_score), sample_weight=sample_weight))


def _balanced_accuracy_multiclass(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(y_true, _argmax(y_score), sample_weight=sample_weight))


def _precision_macro(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """Per-class precision at the most probable class, averaged; ``ValueError`` when some class is decided for no
    row, whose precision is undefined as a binary one with no positive decision is (module docstring)."""
    from sklearn.metrics import precision_score

    per_class = precision_score(
        y_true, _argmax(y_score), sample_weight=sample_weight, average=None, labels=_labels(y_score),
        zero_division=np.nan)
    undecided = np.flatnonzero(np.isnan(per_class))
    if undecided.size:
        raise ValueError(f"precision_macro is undefined: no row is decided class {undecided.tolist()} (indices into "
                         "the sorted classes) at the most probable class")
    return float(np.mean(per_class))


def _macro(function_name: str):
    def fn(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
        import sklearn.metrics

        score = getattr(sklearn.metrics, function_name)
        return float(score(
            y_true, _argmax(y_score), sample_weight=sample_weight, average="macro",
            labels=_labels(y_score), zero_division=0))

    return fn


for _metric in (
    Metric("auroc", _B, False, False, _auroc, reads=SCORES, family=_DISCRIMINATION, chance=0.5,
           description="area under the ROC curve: the chance a random positive outscores a random negative"),
    Metric("auprc", _B, False, True, _auprc, reads=SCORES, family=_DISCRIMINATION,
           description="average precision, the area under the precision-recall curve"),
    Metric("brier", _B, False, True, _brier, reads=SCORES, greater_is_better=False, family=_CALIBRATION,
           description="mean squared difference between the probability and the 0/1 answer"),
    Metric("log_loss", _B, False, True, _log_loss, reads=SCORES, greater_is_better=False, family=_CALIBRATION,
           description="mean negative log-likelihood of the correct answer"),
    Metric("accuracy", _B, True, True, _accuracy, reads=DECISIONS, family=_DISCRIMINATION,
           description="share of correct decisions; never reported without balanced_accuracy"),
    Metric("balanced_accuracy", _B, True, False, _balanced_accuracy, reads=DECISIONS, family=_DISCRIMINATION,
           description="mean of sensitivity and specificity"),
    Metric("precision", _B, True, True, _precision, reads=DECISIONS, family=_DISCRIMINATION,
           description="share of positive decisions that are positives (PPV)"),
    Metric("recall", _B, True, False, _recall, reads=DECISIONS, family=_DISCRIMINATION,
           description="share of positives decided positive (sensitivity)"),
    Metric("specificity", _B, True, False, _specificity, reads=DECISIONS, family=_DISCRIMINATION,
           description="share of negatives decided negative"),
    Metric("f1", _B, True, True, _f1, reads=DECISIONS, family=_DISCRIMINATION,
           description="harmonic mean of precision and recall"),
    Metric("fpr", _B, True, False, _fpr, reads=DECISIONS, family=_DISCRIMINATION, greater_is_better=False,
           description="false-positive rate, 1 - specificity"),
    Metric("fnr", _B, True, False, _fnr, reads=DECISIONS, family=_DISCRIMINATION, greater_is_better=False,
           description="false-negative rate, 1 - recall"),
    Metric("auroc_ovr_macro", _M, False, False, _auroc_ovr_macro, reads=SCORES, family=_DISCRIMINATION, chance=0.5,
           description="one-vs-rest AUROC averaged over classes"),
    Metric("log_loss", _M, False, True, _log_loss_multiclass, reads=SCORES, greater_is_better=False,
           family=_CALIBRATION, description="mean negative log-likelihood of the correct class"),
    Metric("accuracy", _M, False, True, _accuracy_multiclass, reads=DECISIONS, family=_DISCRIMINATION,
           description="share of people whose most probable class is correct"),
    Metric("balanced_accuracy", _M, False, False, _balanced_accuracy_multiclass, reads=DECISIONS,
           family=_DISCRIMINATION, description="mean per-class recall at the most probable class"),
    Metric("precision_macro", _M, False, True, _precision_macro, reads=DECISIONS, family=_DISCRIMINATION,
           description="per-class precision at the most probable class, averaged"),
    Metric("recall_macro", _M, False, False, _macro("recall_score"), reads=DECISIONS, family=_DISCRIMINATION,
           description="per-class recall at the most probable class, averaged"),
    Metric("f1_macro", _M, False, True, _macro("f1_score"), reads=DECISIONS, family=_DISCRIMINATION,
           description="per-class F1 at the most probable class, averaged"),
):
    register(_metric)

register(
    Metric("auroc_ovr", _B, False, False, _auroc, reads=SCORES, family=_DISCRIMINATION,
           description="one class against the rest, as a binary AUROC"),
    one_vs_rest_family=True,
)
