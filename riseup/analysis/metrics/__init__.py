"""Metric families, split by what they claim.

``classification`` -- the classification tasks' metrics, behind one registry
(``registry.get_metric``): each declares the task kinds it applies to, its
family (what it claims, the one fact its applicability to an output kind is
read from), whether it needs a threshold and whether it is
prevalence-dependent, so the caller never has to know.
``values`` -- the regression task's metrics (a point prediction against a
number), in the same registry: MAE, MSE, RMSE, R², skill, the two calibration
readings and the concordance a regression's permutation control is read on.
``regression`` -- the single-run path's helpers (``evaluate_run``):
``masked_mse``, ``skill(model_error, control_error)`` (the ratio the
registered ``skill`` computes with) and the participant-clustered interval.
``clustering`` -- the clustering task's metrics, in the same registry: AMI
and ARI against the classes, the cluster-score AUROC, and the label-free
criteria the fitted models report.
``episodes`` -- online novelty detection's episode metrics, in the same
registry (task kind ``novelty``): what a true positive is when the target is
the start of an episode (the hit, the matched control's chance hit, the false
alarm per person-year).
``draws`` -- a registered metric under many people-resampling draws at
once: one draw's value by the metric's own function (``value``), and every
draw's together (``values``), vectorised across the draws for the metrics of
the scores alone that permutation importance is scored by, one draw at a time
for any other.

Which families an output admits is declared by ``models.schema.metrics_apply_to``,
so a calibration curve cannot be drawn for an uncalibrated score.

🛑 **The metric functions live here, once**: one
definition per rule. ``riseup.models`` imports nothing from ``riseup.analysis``;
where a fit chooses by a metric (early stopping, a search's trials),
``riseup.experiments`` lends it the function. Selecting a model with a metric
is a training device; the claim is still made here.
"""

from riseup.analysis.metrics.regression import masked_mse
from riseup.analysis.metrics.regression import skill
from riseup.analysis.metrics.registry import Metric
from riseup.analysis.metrics.registry import MetricError
from riseup.analysis.metrics.registry import get_metric
from riseup.analysis.metrics.registry import metric_names

__all__ = ["Metric", "MetricError", "get_metric", "masked_mse", "metric_names", "skill"]
