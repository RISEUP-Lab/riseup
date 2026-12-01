"""The clustering metrics.

A clustering task (``models.schema.CLUSTERING``) puts each scoring key -- a
person, a session or an occasion -- in a cluster (its **assignment**, an index
that means nothing across fits) and gives it a **score** per cluster.
Where the task has a labelling, its clusters are read against its classes:

- ``ami`` -- the adjusted mutual information between assignment and class
  (``sklearn.metrics.adjusted_mutual_info_score``): 0 for chance agreement, 1
  for a perfect match, the same whatever the clusters are numbered. **The
  headline**.
- ``ari`` -- the adjusted Rand index (``sklearn.metrics.adjusted_rand_score``),
  beside it.
- ``cluster_auroc`` -- the AUROC of the score of the cluster with the largest
  share of the positive class (``analysis.clustering.positive_cluster``): that
  cluster is identified on the round's selection data with the model that
  scores the evaluation data, never on the rows it reads here, and the caller
  hands this function that cluster's scores. It needs a ``positive_class``.

``ami`` and ``ari`` **depend on the class mix**, so they are
``prevalence_dependent`` and read on the representative subsample only;
``cluster_auroc`` does not. Neither adjusted index takes weights,
so a bootstrap draw's whole-number weights (people drawn with replacement) are
applied by repeating rows, the same computation.

The **label-free criteria** read no label: the silhouette, a mixture's held-out
mean log-likelihood, and the Davies-Bouldin and Calinski-Harabasz indices. They
need the features, which scored rows never carry, so the fitted model computes
them (``models.tabular.models.ClusterModel.report_selection``, in its
standardised space) and a round records them in its ``metrics.json``: they are
registered here as **model-reported** (``Metric.model_reported``, no function)
so a spec may name them and the gate check them. The silhouette and the
log-likelihood may choose; the two indices are tracked, never targets.
"""

from __future__ import annotations

import numpy as np

from riseup.analysis.metrics.registry import SCORES, Metric, register
from riseup.models import schema

__all__ = ["LABEL_FREE", "adjusted_mutual_information", "adjusted_rand", "cluster_auroc", "repeated"]

_C = (schema.CLUSTERING,)

#: The model-reported label-free criteria (``models.tabular.models.LABEL_FREE_CRITERIA``, the same names; a test
#: holds the two equal).
LABEL_FREE: tuple[str, ...] = ("silhouette", "log_likelihood", "davies_bouldin", "calinski_harabasz")


def repeated(y_true, y_score, sample_weight=None) -> tuple[np.ndarray, np.ndarray]:
    """``y_true`` and ``y_score`` with each row repeated by its whole-number weight: a bootstrap draw of people.

    Raises
    ------
    TypeError
        A weight that is not a whole number (a caller's error, never an undefined value).
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    if sample_weight is None:
        return y_true, y_score
    weights = np.asarray(sample_weight, dtype="float64")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.all(weights == np.round(weights)):
        raise TypeError("a clustering index takes whole-number weights (a draw of people), got fractional ones")
    counts = weights.astype("int64")
    return np.repeat(y_true, counts), np.repeat(y_score, counts)


def _labels(y_true, y_score, sample_weight) -> tuple[np.ndarray, np.ndarray]:
    labels, assigned = repeated(y_true, y_score, sample_weight)
    if labels.size < 2:
        raise ValueError("an adjusted index needs at least two keys")
    return labels, np.asarray(assigned, dtype="float64").astype("int64")


def adjusted_mutual_information(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """``ami``: the adjusted mutual information of class and assignment (``y_score``, a cluster index per key)."""
    from sklearn.metrics import adjusted_mutual_info_score

    labels, assigned = _labels(y_true, y_score, sample_weight)
    return float(adjusted_mutual_info_score(labels, assigned))


def adjusted_rand(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """``ari``: the adjusted Rand index of class and assignment."""
    from sklearn.metrics import adjusted_rand_score

    labels, assigned = _labels(y_true, y_score, sample_weight)
    return float(adjusted_rand_score(labels, assigned))


def cluster_auroc(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """``cluster_auroc``: the AUROC of the positive-richest cluster's score (identified elsewhere), 0/1 ``y_true``.

    Raises
    ------
    ValueError
        One class only among the keys.
    """
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        raise ValueError("the cluster-score AUROC needs both classes among the keys")
    return float(roc_auc_score(y_true, np.asarray(y_score, dtype="float64"), sample_weight=sample_weight))


_CLUSTERING = "clustering"
_DISCRIMINATION = "discrimination"

for _metric in (
    Metric("ami", _C, False, True, adjusted_mutual_information, reads=SCORES, family=_CLUSTERING, chance=0.0,
           description="adjusted mutual information between assignment and class: 0 is chance, 1 a perfect match"),
    Metric("ari", _C, False, True, adjusted_rand, reads=SCORES, family=_CLUSTERING, chance=0.0,
           description="adjusted Rand index between assignment and class: 0 is chance, 1 a perfect match"),
    Metric("cluster_auroc", _C, False, False, cluster_auroc, reads=SCORES, family=_DISCRIMINATION, chance=0.5,
           description="AUROC of the score of the cluster with the largest share of the positive class, that "
                       "cluster identified on the selection data"),
    Metric("silhouette", _C, False, False, None, reads=SCORES, family=_CLUSTERING, model_reported=True,
           description="mean silhouette of the keys in the fitted standardised space: how much closer a key is to "
                       "its own cluster than to the next; label-free"),
    Metric("log_likelihood", _C, False, False, None, reads=SCORES, family=_CLUSTERING, model_reported=True,
           description="a Gaussian mixture's mean log-likelihood of the keys (GaussianMixture.score); label-free"),
    Metric("davies_bouldin", _C, False, False, None, reads=SCORES, family=_CLUSTERING, model_reported=True,
           greater_is_better=False, selectable=False,
           description="Davies-Bouldin index in the fitted standardised space (lower is tighter); tracked, never a "
                       "target"),
    Metric("calinski_harabasz", _C, False, False, None, reads=SCORES, family=_CLUSTERING, model_reported=True,
           selectable=False,
           description="Calinski-Harabasz index in the fitted standardised space; tracked, never a target"),
):
    register(_metric)
