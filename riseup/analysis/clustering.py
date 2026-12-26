"""A clustering's readings: its assignments against the task's classes and against groupings.

A clustering rung puts each **scoring key** (a person, a session or an
occasion: the task's ``level``) in one cluster -- its **assignment**, an index
that means nothing across fits -- and gives it a **score** per cluster
(``cluster_<j>``). This module reads those rows; it never sees a feature.

What one experiment's clustering results say, top down
------------------------------------------------------
1. **One row per key.** The scored rows of a clustering rung are one per key
   and output already (``models.experiment.scored_rows_for_round`` at the key
   level); :func:`key_table` lays them out as one row per key with its
   assignment, its scores and its class.
2. **Against the classes**, on each scored subset: ``ami`` (the
   headline) and ``ari``, prevalence-dependent, so read on the representative
   subsample (the ``all`` stratum where everyone is representative),
   **once per person** (:data:`AGREEMENT_LEVEL`, below); and
   ``cluster_auroc``, the AUROC of the score of the cluster with the largest
   share of the positive class, that cluster identified **on the round's
   selection data with the model that scores the evaluation data**
   (:func:`positive_cluster`, handed in by the caller as ``positive_clusters``;
   never identified on the rows read here). Each with a people-resampling
   interval, as every result (``analysis.bootstrap``); per fold, then the mean
   over folds.
3. **The label-free criteria** (the silhouette, a mixture's mean
   log-likelihood, the Davies-Bouldin and Calinski-Harabasz indices) are the
   fitted models' own, read from their rounds (``reported``), never recomputed:
   one value per fold, no interval.
4. **The enrichment** per cluster and class (:func:`enrichment`): counts,
   shares and the odds ratio against the other clusters, exact, no floor.
5. **The diagnostics**: Cramér's V between cluster and person where a person
   holds several clustered keys, and between cluster and "any value
   imputed" -- :func:`cramers_v`.
6. **Against groupings**: every label file the experiment names
   in ``groupings`` -- sex, age bands, a symptom state -- read as a partition of
   the keys by :func:`overlap`, the one function the experiment record and the
   dashboard both call. A person is in a grouping's state when every unit of
   their scored keys carries that state; a person whose units carry two states
   is counted under ``mixed``, one with any unit carrying none under
   ``unlabelled``; both are reported in the contingency table and left out of
   AMI and ARI. **Groupings never choose anything.**
7. **Under case-control sampling** (``representative`` ``None``: the people
   were chosen by category, or nobody said how) AMI, ARI and the
   one-against-the-rest enrichment depend on the sampling fractions, so they
   are not read; :func:`case_control` reads what sampling by category leaves
   unchanged instead: each category's distribution over the clusters, and
   each cluster's odds ratio of every category against a reference category,
   with Woolf's interval.
8. **A cluster comparison** (``riseup.experiments.cluster_comparisons``)
   reads a finished clustering against a label file chosen afterwards, under
   that file's own sampling answer; :func:`comparison_record` lays out its
   readings and scores.

**Agreement is read once per person**.
AMI and ARI correct for chance
as if keys were independent, and a person's keys are not: their recordings
share a class (a person-level label, or a state the study saw twice) and tend
to share a cluster. Read per session, unrelated labels then give a small
positive AMI, and the permutation control, which permutes classes person by
person, reads above its chance level of 0 (a simulation of a study recording
each person several times shows it per session, and not per person). So whatever the task's level,
AMI and ARI (against the classes, against every grouping, and the permutation
control's reading) read **one row per person** (:func:`person_clusters`): a
person's cluster is the one most of their scored keys fall in, and a person
whose keys fall most often in two clusters equally is **split across
clusters** (:data:`SPLIT`), counted in the contingency table and not read; a
person's class or state follows the label rule above (two of them: ``mixed``,
not read). On a task scored per person nothing changes. The cluster sizes and
each round's enrichment stay per key, and ``cluster_auroc`` is read per key:
its chance level does not move with the keys' dependence.

The descriptive mode reads the same way, under its mark: fitted and read
on the same people, nothing held out.
"""

from __future__ import annotations

import dataclasses
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis import bootstrap
from riseup.analysis.experiment import ALPHA
from riseup.analysis.metrics import registry
from riseup.models import schema

__all__ = [
    "AGREEMENT_LEVEL",
    "AGREEMENT_METRICS",
    "CATEGORY_ORDER_ATTR",
    "CLUSTER_SIZE_COLUMNS",
    "DESCRIPTIVE_MARK",
    "GROUPING_SCORE_COLUMNS",
    "GROUPING_STRATUM_PREFIX",
    "GroupingReading",
    "MIXED",
    "NO_REPRESENTATIVE_GROUPING",
    "Overlap",
    "SAMPLINGS",
    "SAMPLING_CASE_CONTROL",
    "SAMPLING_COLUMN",
    "SAMPLING_POPULATION",
    "SPLIT",
    "UNLABELLED",
    "UNNAMED_GROUPING",
    "case_control",
    "cluster_sizes",
    "comparison_funnel",
    "comparison_record",
    "contingency_table",
    "cramers_v",
    "default_reference",
    "enrichment",
    "evaluate",
    "grouping_readings",
    "grouping_stratum",
    "key_states",
    "key_table",
    "overlap",
    "person_clusters",
    "person_states",
    "positive_cluster",
    "representative_flag",
    "row_label",
    "sampling_of",
]

#: The contingency row of a key whose units carry two states of one grouping.
MIXED: str = "mixed"
#: The contingency row of a key some unit of which carries no state of the grouping.
UNLABELLED: str = "unlabelled"
#: The contingency row of a person whose scored keys fall most often in two clusters equally: not read by AMI and
#: ARI (:func:`person_clusters`).
SPLIT: str = "split across clusters"

#: Whose row AMI and ARI read, whatever the task's level (module docstring).
AGREEMENT_LEVEL: str = "participant"
#: The metrics read once per person (:data:`AGREEMENT_LEVEL`): the adjusted indices, whose chance correction
#: assumes independent keys.
AGREEMENT_METRICS: tuple[str, ...] = ("ami", "ari")

#: The results table's stratum of a grouping's readings: ``grouping:<labelling>``.
GROUPING_STRATUM_PREFIX: str = "grouping:"

#: What a descriptive experiment's record says of every result.
DESCRIPTIVE_MARK: str = "descriptive: fitted and read on the same people; nothing held out"

#: Said where a grouping's AMI and ARI are not read: they depend on the class mix, and the task names no
#: representative sample; its contingency table and class mix are recorded all the same.
NO_REPRESENTATIVE_GROUPING: str = ("AMI and ARI depend on the class mix, and the task names no representative "
                                   "sample: the grouping's contingency table and class mix are recorded, its AMI and "
                                   "ARI are not")

#: Said where an experiment's clusters are read, on the spot, against a label file the experiment did not name
#: (``riseup.experiments.readers.overlap_with``): the task's own answer to how its people were chosen says nothing of
#: that file's people, so AMI and ARI are not read there.
UNNAMED_GROUPING: str = ("AMI and ARI against a label file this experiment did not name come from a cluster "
                         "comparison, which asks how that file's people were chosen.")

#: The ``DataFrame.attrs`` key under which a grouping frame (``riseup.experiments.pipeline.grouping_frame``) carries
#: its label file's categories in the order the file's rows first hold them: :func:`default_reference` reads it.
CATEGORY_ORDER_ATTR: str = "category_order"

#: The answers to how a label file's people were chosen (⑥) a cluster comparison takes, by name: by category
#: (case-control; ``representative`` ``None``), drawn from the population (``"all"``), or those a split-file column
#: marks (the column form, ``{"column", "values"}``). The command line's ``--sampling`` (``riseup.run.compare_clusters``)
#: and a comparison record's ``sampling``.
SAMPLING_CASE_CONTROL: str = "case-control"
SAMPLING_POPULATION: str = "population"
SAMPLING_COLUMN: str = "column"
SAMPLINGS: tuple[str, ...] = (SAMPLING_CASE_CONTROL, SAMPLING_POPULATION, SAMPLING_COLUMN)

_ASSIGNMENT = schema.ASSIGNMENT_OUTPUT


def grouping_stratum(labelling: str) -> str:
    """The results table's stratum of a grouping's readings."""
    return f"{GROUPING_STRATUM_PREFIX}{labelling}"


def representative_flag(representative: t.Any) -> bool | None:
    """How a task's ``representative`` field reads for :func:`overlap`. **Pure.**

    ``None`` (the task names no representative sample): ``None``, AMI and ARI
    are not read. ``"all"``: ``False``, every key is representative and no
    flag is read. Anything else (the column form): ``True``, the keys whose
    ``representative`` flag is set.
    """
    from riseup.analysis import experiment as base

    return None if representative is None else representative != base.REPRESENTATIVE_ALL


def sampling_of(representative: t.Any) -> str:
    """The name of a ``representative`` answer (:data:`SAMPLINGS`): the one mapping from value to name. **Pure.**"""
    from riseup.analysis import experiment as base

    if representative is None:
        return SAMPLING_CASE_CONTROL
    return SAMPLING_POPULATION if representative == base.REPRESENTATIVE_ALL else SAMPLING_COLUMN


# --- one row per key ----------------------------------------------------------------------------


def key_table(rows: pd.DataFrame, *, level: str) -> pd.DataFrame:
    """Clustering scored rows as one row per (rung, reading, fold) and scoring key.

    Columns: ``aggregation_key(level)``'s, ``assignment`` (the cluster index,
    ``NaN`` for a key the rung could not score), one ``cluster_<j>`` per score
    output, and the carried columns the rows hold (``target``,
    ``representative``). A key's rows must carry one value per output (a
    clustering rung writes one per key): several are refused.

    Raises
    ------
    SchemaError
        Rows of another output than the clustering pair, or a key with two values of one output.
    """
    key = list(aggregate_mod.aggregation_key(level))
    stray = sorted({o for o in rows["output"].astype(str) if schema.cluster_of_output(o) is None and o != _ASSIGNMENT})
    if stray:
        raise schema.SchemaError(f"clustering rows carry outputs {stray}; a clustering rung writes "
                                 f"{_ASSIGNMENT!r} and 'cluster_<j>'")
    frame = rows.assign(**{c: rows[c].astype("string") for c in key if c in ("session_id", "occasion_id")})
    counted = frame.groupby([*key, "output"], dropna=False, observed=True)["value"].nunique(dropna=True)
    if (counted > 1).any():
        raise schema.SchemaError("a scoring key carries two values of one clustering output: a clustering rung "
                                 "writes one per key")
    # One row per key present: never pivot_table(dropna=False), which reindexes onto the product of the key's
    # levels and so adds a row for every (person, session) pair that never existed.
    wide = (frame.groupby([*key, "output"], dropna=False, observed=True, sort=False)["value"].first()
            .unstack("output").reset_index())
    wide.columns.name = None
    carried = [c for c in ("target", "representative") if c in frame.columns]
    if carried:
        firsts = frame.groupby(key, dropna=False, observed=True, sort=False)[carried].first().reset_index()
        wide = wide.merge(firsts, on=key, how="left", validate="one_to_one")
    if _ASSIGNMENT not in wide.columns:
        wide[_ASSIGNMENT] = np.nan
    scores = sorted((c for c in wide.columns if schema.cluster_of_output(c) is not None),
                    key=schema.cluster_of_output)
    ordered = [*key, _ASSIGNMENT, *scores, *carried]
    return wide[ordered].sort_values(key, kind="stable").reset_index(drop=True)


def positive_cluster(table: pd.DataFrame, *, positive_class: str) -> int | None:
    """The cluster with the largest share of the positive class among its keys, or ``None`` with none to read.

    ``table`` is :func:`key_table` of **the selection data** scored by the
    model that scores the evaluation data (a refit's own selection keys): the
    one place a cluster is mapped to a class, never ``task_evaluate``. Ties go
    to the cluster holding more positive keys, then the lower index.
    """
    if table.empty or "target" not in table.columns:
        return None
    scored = table.loc[table[_ASSIGNMENT].notna()]
    if scored.empty:
        return None
    assigned = scored[_ASSIGNMENT].astype("int64").to_numpy()
    positive = (scored["target"].astype(str) == str(positive_class)).to_numpy()
    best = None
    for cluster in np.unique(assigned):
        mine = assigned == cluster
        rank = (float(positive[mine].mean()), int(positive[mine].sum()), -int(cluster))
        if best is None or rank > best[0]:
            best = (rank, int(cluster))
    return None if best is None else best[1]


def enrichment(assignment: t.Sequence, labels: t.Sequence) -> list[dict[str, t.Any]]:
    """Per cluster and class: the keys, the cluster's share of the class, the odds ratio against the rest. Exact.

    The odds ratio compares the cluster's odds of the class with the other
    clusters' (``(a d) / (b c)``); it is ``None`` where it is undefined or
    infinite (a zero count), the counts beside it saying why. No floor
    (new code in ``riseup/`` adds none).
    """
    assignment = np.asarray(assignment)
    labels = np.asarray(labels).astype(str)
    out = []
    for cluster in sorted(np.unique(assignment).tolist()):
        mine = assignment == cluster
        for label in sorted(np.unique(labels).tolist()):
            hit = labels == label
            a, b = int((mine & hit).sum()), int((mine & ~hit).sum())
            c, d = int((~mine & hit).sum()), int((~mine & ~hit).sum())
            ratio = (a * d) / (b * c) if b * c else None
            out.append({"cluster": int(cluster), "class": str(label), "n": a, "n_cluster": a + b,
                        "share": a / (a + b) if a + b else None,
                        "odds_ratio": None if ratio is None or not math.isfinite(ratio) else float(ratio)})
    return out


def default_reference(held: t.Iterable[str], order: t.Sequence[str] | None = None) -> str | None:
    """The reference category of :func:`case_control` when none is named: the one definition. **Pure.**

    The first category of ``order`` (a label file's categories in the order
    its rows first hold them, :data:`CATEGORY_ORDER_ATTR`) that someone read
    holds; without ``order``, or where none of it is held, the first held in
    sorted order; ``None`` where nobody read holds a category.
    """
    held = {str(h) for h in held}
    for category in order or ():
        if str(category) in held:
            return str(category)
    return min(held) if held else None


def _odds_ratio(a: int, b: int, c: int, d: int, *, confidence: float) -> tuple[float | None, float | None,
                                                                                 float | None]:
    """``(a d) / (b c)`` with Woolf's (logit) interval, scipy's sample odds ratio; ``None`` on any zero cell."""
    if min(a, b, c, d) == 0:
        return None, None, None
    from scipy.stats.contingency import odds_ratio

    found = odds_ratio([[a, b], [c, d]], kind="sample")
    interval = found.confidence_interval(confidence_level=confidence)
    return float(found.statistic), float(interval.low), float(interval.high)


def case_control(assignment: t.Sequence, labels: t.Sequence, *, reference: str,
                 confidence: float = 0.95) -> tuple[list[dict[str, t.Any]], list[dict[str, t.Any]]]:
    """What sampling by category leaves unchanged, per cluster and category: the one definition. Exact. **Pure.**

    Where the people were chosen by category (case-control), a cluster's
    share of a category, and its one-against-the-rest odds ratio with three
    categories or more, move with the sampling fractions; these two do not,
    which is why case-control studies report them:

    - **column shares**: each category's people read in each cluster, over
      that category's people read (its distribution over the clusters);
    - **odds ratios**: per cluster and category other than ``reference``,
      ``(a d) / (b c)`` with ``a`` the category in the cluster, ``b`` the
      category in the other clusters, ``c`` the reference in the cluster and
      ``d`` the reference in the other clusters, and Woolf's logit interval
      (``scipy.stats.contingency.odds_ratio``, ``kind="sample"``). ``None``
      on any zero cell, the four counts beside it saying why (no continuity
      correction, as :func:`enrichment`). With two categories this is the odds
      ratio of one against the other.

    No floor (new code in ``riseup/`` adds none).

    Parameters
    ----------
    assignment, labels : sequence
        One entry per person read: their cluster and their category.
    reference : str
        The category every other is compared with (:func:`default_reference`
        when the reader names none). A reference nobody read holds gives every
        odds ratio ``None``, its zero counts beside it.
    confidence : float
        The interval's coverage.

    Returns
    -------
    (column_shares, odds_ratios) : tuple of list of dict
        ``{"cluster", "category", "n", "n_category", "share"}`` per cluster and
        category held; ``{"cluster", "category", "reference", "a", "b", "c",
        "d", "odds_ratio", "ci_low", "ci_high"}`` per cluster and category held
        other than the reference.
    """
    assignment = np.asarray(assignment)
    labels = np.asarray(labels).astype(str)
    clusters = sorted(int(c) for c in np.unique(assignment).tolist())
    categories = sorted(np.unique(labels).tolist())
    shares, ratios = [], []
    is_reference = labels == str(reference)
    for cluster in clusters:
        mine = assignment == cluster
        for category in categories:
            hit = labels == category
            n, n_category = int((mine & hit).sum()), int(hit.sum())
            shares.append({"cluster": cluster, "category": str(category), "n": n, "n_category": n_category,
                           "share": n / n_category})
            if category == str(reference):
                continue
            a, b = int((mine & hit).sum()), int((~mine & hit).sum())
            c, d = int((mine & is_reference).sum()), int((~mine & is_reference).sum())
            value, low, high = _odds_ratio(a, b, c, d, confidence=confidence)
            ratios.append({"cluster": cluster, "category": str(category), "reference": str(reference),
                           "a": a, "b": b, "c": c, "d": d, "odds_ratio": value, "ci_low": low, "ci_high": high})
    return shares, ratios


def cramers_v(a: t.Sequence, b: t.Sequence) -> float | None:
    """Cramér's V between two partitions of the same keys (``scipy.stats.contingency.association``), or ``None``.

    1 where either determines the other, 0 where they are independent;
    ``None`` where it is undefined (fewer than two values on a side).
    """
    from scipy.stats import contingency

    a, b = np.asarray(a).astype(str), np.asarray(b).astype(str)
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return None
    table = pd.crosstab(a, b).to_numpy()
    return float(contingency.association(table, method="cramer"))


# --- groupings --------------------------------------------------------------------------------------


def key_states(states: pd.DataFrame, *, level: str) -> pd.DataFrame:
    """Each scoring key's state in a grouping, from its units': the state, :data:`MIXED` or :data:`UNLABELLED`.

    ``states`` holds one row per unit: the scoring key's columns of ``level``
    and ``state`` (``<NA>`` where the unit carries no state of the grouping,
    ``models.tasks.units.unit_states``). A key is in a state when every one of
    its units carries it; two states among its units make it ``mixed``; a unit
    carrying none makes it ``unlabelled``.
    """
    key = schema.scoring_key(level)
    frame = states[[*key, "state"]].copy()
    for c in key:
        frame[c] = frame[c].astype("string")
    filled = frame[key].fillna("\x00none")
    grouped = frame.assign(**{c: filled[c] for c in key}).groupby(key, observed=True, sort=True)["state"]
    n_states = grouped.nunique(dropna=True)
    any_missing = grouped.apply(lambda s: bool(s.isna().any()))
    first = grouped.first()
    state = pd.Series(np.where(n_states > 1, MIXED, np.where(any_missing.to_numpy() | (n_states == 0).to_numpy(),
                                                             UNLABELLED, first.astype(str).to_numpy())),
                      index=n_states.index, dtype="string")
    out = state.rename("state").reset_index()
    for c in key:
        out[c] = out[c].where(out[c] != "\x00none", pd.NA).astype("string")
    return out


def person_clusters(persons: t.Sequence, assigned: t.Sequence) -> pd.DataFrame:
    """Each person's cluster for AMI and ARI: the one most of their scored keys fall in (module docstring). **Pure.**

    Parameters
    ----------
    persons, assigned : sequence
        One entry per scored key: its person and its cluster index (an
        unassigned key is left out by the caller).

    Returns
    -------
    pandas.DataFrame
        One row per person, sorted: ``participant_id`` (string), ``cluster``
        (``Int64``; ``<NA>`` where two or more clusters hold the most of the
        person's keys, the person split across clusters, :data:`SPLIT`) and
        ``n_keys``.
    """
    pid = schema.CV_GROUP_KEY
    frame = pd.DataFrame({pid: np.asarray(persons).astype(str),
                          "cluster": np.asarray(assigned, dtype="float64").astype("int64")})
    counts = frame.groupby([pid, "cluster"], sort=True).size().rename("n").reset_index()
    best = counts.loc[(counts["n"] == counts.groupby(pid)["n"].transform("max")).to_numpy(dtype=bool)]
    tied = (best.groupby(pid)["cluster"].transform("size") > 1).to_numpy(dtype=bool)
    cluster = pd.array(best["cluster"].to_numpy(), dtype="Int64")
    cluster[tied] = pd.NA
    out = pd.DataFrame({pid: best[pid].to_numpy(), "cluster": cluster}).drop_duplicates(pid).reset_index(drop=True)
    out["n_keys"] = frame.groupby(pid).size().reindex(out[pid]).to_numpy(dtype="int64")
    return out.astype({pid: "string", "cluster": "Int64", "n_keys": "int64"})


def person_states(persons: t.Sequence, labels: t.Sequence) -> pd.Series:
    """Each person's class from their keys' (one class per key): the class, or :data:`MIXED` for two. **Pure.**

    :func:`key_states`' rule for a key's units, read for a person's keys.
    Indexed by ``participant_id``, sorted.
    """
    frame = pd.DataFrame({schema.CV_GROUP_KEY: np.asarray(persons).astype(str),
                          "label": np.asarray(labels).astype(str)})
    grouped = frame.groupby(schema.CV_GROUP_KEY, sort=True)["label"]
    n = grouped.nunique()
    return pd.Series(np.where(n.to_numpy() > 1, MIXED, grouped.first().to_numpy()), index=n.index, dtype="string")


def row_label(row: t.Any) -> str:
    """A contingency table's row in words: ``cluster 2``, or :data:`SPLIT` for the people split across clusters."""
    return str(row) if isinstance(row, str) else f"cluster {int(row)}"


@dataclasses.dataclass(frozen=True)
class Overlap:
    """How one clustering agrees with one grouping (:func:`overlap`).

    Attributes
    ----------
    contingency : list of dict
        ``{"cluster", "state", "n"}`` per cluster and state, :data:`MIXED` and
        :data:`UNLABELLED` included, and a ``cluster`` :data:`SPLIT` for the
        people split across clusters: exact counts of **people** (module
        docstring, :data:`AGREEMENT_LEVEL`).
    class_mix : dict
        State -> how many of the people read hold it.
    ami, ari : float or None
        Over the people read; ``None`` where not read (one state or one
        cluster among them, or case-control: ``note`` says).
    ami_interval, ari_interval : tuple of float
        People-resampling percentile intervals (``(nan, nan)`` without draws,
        or where no draw can differ from the people read: ``varies``).
    enrichment : list of dict
        :func:`enrichment` over the people read; empty under case-control,
        where it moves with the sampling fractions.
    n_keys : int
        The scoring keys assigned (sessions, on a task scored per session).
    n_mixed, n_unlabelled : int
        People in two states, and with a unit in none (neither split).
    n_read : int
        **The people read**: in one state (not mixed, not unlabelled) and one
        cluster (not split), and, under the column form, marked
        representative. They are whom AMI and ARI read; under case-control
        (no representative sample) AMI and ARI are not read, and the people
        read are everyone in one state and one cluster, whom
        :attr:`column_shares` and :attr:`odds_ratios` read.
    n_participants : int
        The people read (as :attr:`n_read`, counted from their ids).
    participants_by_state : dict
        State -> the people read holding it.
    note : str or None
    n_people, n_split : int
        Every person with an assigned key (the contingency table's total), and
        those split across clusters.
    read_per : str
        Whose row AMI and ARI read: :data:`AGREEMENT_LEVEL`.
    column_shares, odds_ratios : list of dict
        Under case-control only (else empty): :func:`case_control` over the
        people read.
    n_representative : int
        Of :attr:`n_people`, those the sampling answer marks representative:
        under the column form those its column marks, everyone where everyone
        is representative (``"all"``), nobody under case-control.
    varies : bool
        Whether a draw can differ from the people read (``bootstrap.can_vary``):
        the mean over folds has an interval where any fold's can.
    """

    contingency: list[dict[str, t.Any]]
    class_mix: dict[str, int]
    ami: float | None
    ari: float | None
    ami_interval: tuple[float, float]
    ari_interval: tuple[float, float]
    enrichment: list[dict[str, t.Any]]
    n_keys: int
    n_mixed: int
    n_unlabelled: int
    n_read: int
    n_participants: int
    participants_by_state: dict[str, int] = dataclasses.field(default_factory=dict)
    note: str | None = None
    n_people: int = 0
    n_split: int = 0
    read_per: str = AGREEMENT_LEVEL
    column_shares: list[dict[str, t.Any]] = dataclasses.field(default_factory=list)
    odds_ratios: list[dict[str, t.Any]] = dataclasses.field(default_factory=list)
    n_representative: int = 0
    draws: dict[str, np.ndarray] = dataclasses.field(default_factory=dict, repr=False, compare=False)
    varies: bool = dataclasses.field(default=True, repr=False, compare=False)

    def record(self) -> dict[str, t.Any]:
        """Plain data, for the experiment record (the bootstrap draws left out, and the intervals where none were
        drawn: the results table holds the experiment's)."""
        out = {k: v for k, v in dataclasses.asdict(self).items()
               if k not in ("draws", "varies", "ami_interval", "ari_interval")}
        for name in ("ami", "ari"):
            interval = getattr(self, f"{name}_interval")
            if all(math.isfinite(v) for v in interval):
                out[f"{name}_interval"] = [float(v) for v in interval]
        return out


def overlap(
    assignments: pd.DataFrame,
    states: pd.DataFrame,
    *,
    level: str,
    representative: bool | None = None,
    bootstrap_n: int = 0,
    seed: int = 0,
    alpha: float = ALPHA,
    reference_category: str | None = None,
) -> Overlap:
    """How a clustering's assignments agree with one grouping: the one function.

    The experiment record calls it for every grouping it names, the
    dashboard after the fact, on a finished experiment's assignments and any
    label file on the root, refitting nothing, and a cluster comparison
    (``riseup.experiments.cluster_comparisons``) under its label file's own
    sampling answer.

    Parameters
    ----------
    assignments : pandas.DataFrame
        The scored rows of one rung and one round (or one scored subset): their
        ``assignment`` rows are read (the scoring key's columns of ``level``,
        ``value`` the cluster index, ``representative``). Rows of other
        outputs are ignored; a key with no assignment value is left out.
    states : pandas.DataFrame
        One row per unit of those keys: the scoring key's columns and
        ``state`` (``<NA>`` where the unit carries no state of the grouping;
        ``models.tasks.units.unit_states`` makes it from a label file). Its
        ``attrs`` may carry the label file's categories in order
        (:data:`CATEGORY_ORDER_ATTR`, :func:`default_reference`).
    level : str
        The task's level: whose assignment one row is.
    representative : bool or None
        ``True``: AMI and ARI read the keys whose ``representative`` flag is
        set (the column form); ``False``: every key is representative (``"all"``);
        ``None``: case-control, or no representative sample named, so AMI,
        ARI and the enrichment are not read (:data:`NO_REPRESENTATIVE_GROUPING`):
        :func:`case_control` is, with the table and the mix.
    bootstrap_n, seed, alpha
        The people-resampling interval: draws, seed, and the central ``1 - alpha``
        (also the coverage of the case-control odds ratios' intervals).
    reference_category : str, optional
        Under case-control, the category the odds ratios compare each other
        with; :func:`default_reference` of the people read when ``None``.

    Returns
    -------
    Overlap
    """
    key = schema.scoring_key(level)
    pid = schema.CV_GROUP_KEY
    given = assignments.loc[(assignments["output"].astype(str) == _ASSIGNMENT).to_numpy(dtype=bool)]
    given = given.loc[given["value"].notna()]
    frame = given[[*key, "value", *(["representative"] if "representative" in given.columns else [])]].copy()
    for c in key:
        frame[c] = frame[c].astype("string")
    frame = frame.drop_duplicates(key)
    # Once per person (module docstring): a person's cluster from their keys; their state by key_states' rule over
    # the units of those keys, a key with no unit in ``states`` reading as a unit carrying none.
    joined = person_clusters(frame[pid], frame["value"])
    units = states[[*key, "state"]].copy()
    for c in key:
        units[c] = units[c].astype("string")
    held = key_states(frame[key].merge(units, on=key, how="left"), level=AGREEMENT_LEVEL)
    joined = joined.merge(held, on=pid, how="left")
    joined["state"] = joined["state"].fillna(UNLABELLED)
    if "representative" in frame.columns:
        flags = frame["representative"].fillna(False).astype(bool).groupby(frame[pid]).all()
        joined["representative"] = joined[pid].map(flags).fillna(False).astype(bool)
    split = joined["cluster"].isna().to_numpy(dtype=bool)
    row = np.array([SPLIT if s else int(c) for s, c in zip(split, joined["cluster"].fillna(-1))], dtype=object)
    state = joined["state"].astype(str).to_numpy()
    contingency = [{"cluster": r, "state": str(s), "n": int(((row == r) & (state == s)).sum())}
                   for r in sorted(set(row.tolist()), key=lambda r: (isinstance(r, str), str(r) if isinstance(
                       r, str) else r))
                   for s in sorted(set(state[row == r].tolist()))]
    in_state = ~np.isin(state, [MIXED, UNLABELLED]) & ~split
    note = None
    if representative is None:
        # Case-control: AMI and ARI are not read, and the people read are everyone in one state and one cluster.
        reading = in_state
        marked = np.zeros(len(joined), dtype=bool)
        note = NO_REPRESENTATIVE_GROUPING
    elif representative:
        marked = joined["representative"].fillna(False).to_numpy(dtype=bool)
        reading = in_state & marked
    else:
        marked = np.ones(len(joined), dtype=bool)
        reading = in_state
    labels = state[reading]
    assigned = joined.loc[reading, "cluster"].astype("int64").to_numpy()
    persons = joined.loc[reading, pid].astype(str).to_numpy()
    mix = {str(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()} if len(labels) else {}
    ami = ari = None
    ami_ci = ari_ci = (float("nan"), float("nan"))
    draws: dict[str, np.ndarray] = {}
    varies = True
    from riseup.analysis.metrics import clustering as clustering_metrics

    if representative is not None and len(np.unique(labels)) >= 2 and len(np.unique(assigned)) >= 1 \
            and len(labels) >= 2:
        codes = pd.Index(sorted(set(labels))).get_indexer(labels)
        ami = clustering_metrics.adjusted_mutual_information(codes, assigned)
        ari = clustering_metrics.adjusted_rand(codes, assigned)
        strata = bootstrap.cluster_strata(persons, codes, target_kind="classes")
        varies = bootstrap.can_vary(persons, strata)
        if bootstrap_n:
            weights = bootstrap.stratified_cluster_weights(persons, strata, int(bootstrap_n),
                                                           bootstrap.draw_seed(seed, "grouping"))
            ami_draws = np.array([_or_nan(clustering_metrics.adjusted_mutual_information, codes, assigned, w)
                                  for w in weights])
            ari_draws = np.array([_or_nan(clustering_metrics.adjusted_rand, codes, assigned, w) for w in weights])
            if varies:  # else no draw differs from the people read: no interval (bootstrap.can_vary)
                ami_ci = bootstrap.percentile_interval(ami_draws, alpha)
                ari_ci = bootstrap.percentile_interval(ari_draws, alpha)
            draws = {"ami": ami_draws, "ari": ari_draws}
    elif representative is not None:
        note = "AMI and ARI need two states among the keys read; fewer are held here"
    shares: list[dict[str, t.Any]] = []
    ratios: list[dict[str, t.Any]] = []
    if representative is None and len(labels):
        reference = reference_category if reference_category is not None else default_reference(
            labels, getattr(states, "attrs", {}).get(CATEGORY_ORDER_ATTR))
        shares, ratios = case_control(assigned, labels, reference=reference, confidence=1 - alpha)
    return Overlap(contingency=contingency, class_mix=mix, ami=ami, ari=ari, ami_interval=ami_ci,
                   ari_interval=ari_ci,
                   enrichment=enrichment(assigned, labels) if len(labels) and representative is not None else [],
                   n_keys=int(len(frame)), n_mixed=int(((state == MIXED) & ~split).sum()),
                   n_unlabelled=int(((state == UNLABELLED) & ~split).sum()), n_read=int(reading.sum()),
                   n_participants=int(len(set(persons))),
                   participants_by_state={str(k): int(len(set(persons[labels == k]))) for k in sorted(set(labels))},
                   note=note, n_people=int(len(joined)), n_split=int(split.sum()), column_shares=shares,
                   odds_ratios=ratios, n_representative=int(marked.sum()), draws=draws, varies=varies)


def _or_nan(fn, y, a, w) -> float:
    try:
        return float(fn(y, a, sample_weight=w))
    except ValueError:
        return float("nan")


# --- the clustering evaluator ------------------------------------------------------------------------


def evaluate(
    rows: pd.DataFrame,
    *,
    target_kind: str,
    level: str,
    representative: t.Any,
    positive_class: str | None,
    metrics: t.Sequence[str],
    bootstrap_n: int,
    seed: int,
    alpha: float,
    aggregation: str,
    analysis_id: str | None,
    task_set: str | None,
    marks: t.Mapping[str, tuple[str, str]] | None,
    positive_clusters: t.Mapping[tuple[str, int], int | None] | None = None,
    reported: t.Mapping[tuple[str, int], t.Mapping[str, t.Any]] | None = None,
    groupings: t.Mapping[str, pd.DataFrame] | None = None,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A clustering task's results table (``analysis.experiment.evaluate``'s clustering form; module docstring).

    Parameters
    ----------
    rows : pandas.DataFrame
        Clustering scored rows of one side (a scored subset, or the evaluate
        parts), every rung, the ``unmatched`` reading, one row per key and
        output (``scored_row_columns(target_kind)``).
    target_kind : str
        ``classes`` (a labelling) or ``none`` (no labelling: only the
        label-free criteria and the groupings are read).
    level, representative, positive_class
        The task's.
    metrics : sequence of str
        The experiment's ``metrics.report``, clustering metrics
        (``analysis.metrics.clustering``), each named once
        (``registry.check_named_once``, the piece of
        ``analysis.experiment.check_metrics`` that applies here: a clustering
        names no threshold metric, and its groupings may be read with no
        metric at all).
    bootstrap_n, seed, alpha, aggregation, analysis_id, task_set, marks
        As ``analysis.experiment.evaluate``.
    positive_clusters : mapping, optional
        ``(rung, fold) -> j``: the cluster identified on that round's selection
        data with its scoring model; a missing or ``None`` entry reads no
        ``cluster_auroc`` there.
    reported : mapping, optional
        ``(rung, fold) -> {criterion: value}``: the round's model-reported
        label-free criteria on these keys.
    groupings : mapping, optional
        Labelling -> its per-unit states (:func:`overlap`'s ``states``): one
        ``grouping:<labelling>`` stratum each, holding its ``ami`` and ``ari``,
        for every rung but a permutation control (``marks`` role ``control``),
        which permutes the task's classes alone.

    Returns
    -------
    (results, paired) : tuple of pandas.DataFrame
        The kind's results table and an empty paired table (no paired
        difference is computed between clustering rungs: cluster indices are
        per fit, so two rungs' clusters are not paired).
    """
    from riseup.analysis import experiment as base

    schema.assert_scored_rows(rows, level=level, target_kind=target_kind, task_kind=schema.CLUSTERING)
    aggregate_mod.get_aggregator(aggregation, schema.CLUSTERING)
    everyone = representative == base.REPRESENTATIVE_ALL
    column_form = representative is not None and not everyone
    resolved = {name: registry.get_metric(name, schema.CLUSTERING) for name in registry.check_named_once(metrics)}
    labelled = target_kind == "classes"
    if not labelled:
        needing = [n for n, m in resolved.items() if not m.model_reported]
        if needing:
            raise schema.SchemaError(f"metric(s) {needing} read the task's classes, and the task has no labelling: "
                                     "a clustering with no labelling is read by its label-free criteria and its "
                                     "groupings only")
    rungs = list(dict.fromkeys(rows["rung"].astype(str).tolist()))
    folds = sorted(set(rows["fold"].astype(int).tolist()))
    tables = {(r, f): key_table(rows.loc[(rows["rung"] == r).to_numpy() & (rows["fold"].astype(int) == f).to_numpy()],
                                level=level) for r in rungs for f in folds}
    classes = sorted(set(rows["target"].dropna().astype(str))) if labelled else []
    result_rows: list[dict] = []
    for rung in rungs:
        for name, metric in resolved.items():
            strata = []
            if metric.model_reported:
                strata = [base.STRATUM_ALL]
            elif metric.prevalence_dependent:
                strata = [base.STRATUM_ALL] if everyone else ([base.STRATUM_REPRESENTATIVE] if column_form else [])
            else:
                strata = [base.STRATUM_ALL] + ([base.STRATUM_REPRESENTATIVE] if column_form else [])
            for stratum in strata:
                result_rows += _metric_rows(tables, rung, folds, name, metric, stratum,
                                            positive_class=positive_class, classes=classes, target_kind=target_kind,
                                            bootstrap_n=bootstrap_n, seed=seed, alpha=alpha,
                                            positive_clusters=positive_clusters or {}, reported=reported or {})
        result_rows += _unscored(tables, rung, folds, target_kind=target_kind, positive_class=positive_class,
                                 classes=classes)
        if base._mark(rung, marks)[0] == "control":
            # A permutation control permutes the task's classes alone: its groupings would read its fit again.
            continue
        for labelling, states in (groupings or {}).items():
            result_rows += _grouping_rows(tables, rung, folds, labelling, states, level=level,
                                          representative=representative_flag(representative),
                                          bootstrap_n=bootstrap_n, seed=seed, alpha=alpha, target_kind=target_kind)
    result_rows += base._seed_summary(result_rows, target_kind)
    for row in result_rows:
        row["role"], row["choice"] = base._mark(row["rung"], marks)
    return base._tables(result_rows, [], target_kind, analysis_id, task_set)


def _people_counts(table: pd.DataFrame, *, target_kind: str, positive_class: str | None,
                   classes: list[str]) -> tuple[int, ...]:
    """The kind's people counts of a key table: everyone, then (classes) the positive class, else the smallest, and
    the people holding a key of another class, each computed by ``analysis.experiment._people_by_class``, the counts
    every result row carries (a person holding keys of two classes is counted in both)."""
    from riseup.analysis import experiment as base

    persons = table[schema.CV_GROUP_KEY].astype(str).to_numpy(dtype=object)
    if target_kind != "classes":
        return (int(pd.Series(persons, dtype=object).nunique()),)
    codes = pd.Index(classes).get_indexer(table["target"].astype(str))
    positive = classes.index(positive_class) if positive_class in classes else None
    return base._people_by_class(persons, codes, positive, len(classes))


def _arrays(table: pd.DataFrame, metric, *, positive_class, classes, cluster: int | None):
    scored = table.loc[table[_ASSIGNMENT].notna()]
    persons = scored[schema.CV_GROUP_KEY].astype(str).to_numpy()
    if metric.name in AGREEMENT_METRICS:
        # Once per person (module docstring): a person split across clusters, or holding two classes, is not read.
        people = person_clusters(persons, scored[_ASSIGNMENT])
        held = person_states(persons, scored["target"].astype(str)).reindex(people[schema.CV_GROUP_KEY])
        read = people["cluster"].notna().to_numpy(dtype=bool) & (held.to_numpy() != MIXED)
        codes = pd.Index(classes).get_indexer(held.to_numpy()[read].astype(str))
        return (people.loc[read, schema.CV_GROUP_KEY].astype(str).to_numpy(), codes, codes,
                people.loc[read, "cluster"].to_numpy(dtype="float64"))
    codes = pd.Index(classes).get_indexer(scored["target"].astype(str)) if "target" in scored.columns else None
    if metric.name == "cluster_auroc":
        column = f"{schema.CLUSTER_OUTPUT_PREFIX}{cluster}"
        y = (scored["target"].astype(str) == str(positive_class)).to_numpy(dtype=int)
        return persons, codes, y, scored[column].to_numpy(dtype="float64")
    return persons, codes, codes, scored[_ASSIGNMENT].to_numpy(dtype="float64")


def _metric_rows(tables, rung, folds, name, metric, stratum, *, positive_class, classes, target_kind, bootstrap_n,
                 seed, alpha, positive_clusters, reported) -> list[dict]:
    """One metric's per-fold and mean rows for a rung in a stratum (labelled metrics with their intervals).

    A fold where the metric is undefined (one class among a labelled metric's keys; a model-reported criterion
    recorded ``None``) is counted in one ``<metric>:n_folds_undefined`` row (``analysis.experiment.undefined_metric``)
    and the metric's values are then not reported for the rung. A rung that reports no such criterion (the floor) has
    no row for it.
    """
    from riseup.analysis import experiment as base

    out: list[dict] = []
    per_fold: dict[int, tuple[float, np.ndarray, bool]] = {}  # (estimate, draws, whether a draw can vary)
    counts: dict[str, tuple] = {}
    undefined: list[int] = []
    for fold in folds:
        table = tables[(rung, fold)]
        if stratum == base.STRATUM_REPRESENTATIVE:
            table = table.loc[table["representative"].fillna(False).to_numpy(dtype=bool)]
        counts[str(fold)] = _people_counts(table, target_kind=target_kind, positive_class=positive_class,
                                           classes=classes)
        if metric.model_reported:
            values = reported.get((rung, fold)) or {}
            if name not in values:
                return []  # not reported by this rung: the floor reads no column (an empty mapping)
            if values[name] is None:
                # Undefined on these keys (one cluster among them, as many clusters as keys): counted below, as a
                # labelled metric's undefined fold is.
                undefined.append(fold)
                continue
            per_fold[fold] = (float(values[name]), np.full(int(bootstrap_n), np.nan), False)
            continue
        cluster = None
        if name == "cluster_auroc":
            if positive_class is None:
                return []
            cluster = positive_clusters.get((rung, fold))
            if cluster is None or f"{schema.CLUSTER_OUTPUT_PREFIX}{cluster}" not in table.columns:
                return []  # no cluster identified on selection data (a final or descriptive round), or no scores
        persons, codes, y, s = _arrays(table, metric, positive_class=positive_class, classes=classes, cluster=cluster)
        if name in AGREEMENT_METRICS:
            # The people read, not the cell's: those split across clusters or in two classes are left out.
            counts[str(fold)] = _people_counts(
                pd.DataFrame({schema.CV_GROUP_KEY: persons, "target": np.asarray(classes, dtype=object)[codes]
                              if len(codes) else np.array([], dtype=object)}),
                target_kind=target_kind, positive_class=positive_class, classes=classes)
        if len(np.unique(y)) < 2:
            # The keys of this cell hold one class (a representative sample with no case): undefined, counted below,
            # never refused and never a number (as a value task's undefined metric, analysis.experiment).
            undefined.append(fold)
            continue
        estimate = float(metric.fn(y, s))
        draws = np.full(int(bootstrap_n), np.nan)
        strata = bootstrap.cluster_strata(persons, codes, target_kind="classes")
        if bootstrap_n:
            weights = bootstrap.stratified_cluster_weights(persons, strata, int(bootstrap_n),
                                                           bootstrap.draw_seed(seed, stratum, fold))
            draws = np.array([_or_nan(metric.fn, y, s, w) for w in weights])
        per_fold[fold] = (estimate, draws, bootstrap.can_vary(persons, strata))
    if undefined:
        # One row counting the folds where the metric is undefined; its values are then not reported.
        totals = tuple(np.sum(list(counts.values()), axis=0).tolist())
        return [base._count_row(rung, schema.FOLD_ALL, stratum, "unmatched", base.undefined_metric(name),
                                len(undefined), *totals, target_kind=target_kind)]
    counts[schema.FOLD_ALL] = tuple(np.sum(list(counts.values()), axis=0).tolist())
    for fold, (estimate, draws, varies) in per_fold.items():
        # No interval where no draw differs from the people read (bootstrap.can_vary).
        low, high = bootstrap.percentile_interval(draws, alpha) if varies else (float("nan"), float("nan"))
        out.append(base._row(rung=rung, fold=str(fold), stratum=stratum, analysis="unmatched", metric=name,
                             value=estimate, ci_low=low, ci_high=high, counts=counts[str(fold)],
                             target_kind=target_kind))
    estimates = np.array([e for e, _, _ in per_fold.values()])
    if bootstrap_n and not metric.model_reported and any(v for _, _, v in per_fold.values()):
        mean_draws = np.nanmean(np.vstack([d for _, d, _ in per_fold.values()]), axis=0)
        low, high = bootstrap.percentile_interval(mean_draws, alpha)
    else:
        low = high = float("nan")
    out.append(base._row(rung=rung, fold=schema.FOLD_ALL, stratum=stratum, analysis="unmatched", metric=name,
                         value=float(estimates.mean()), ci_low=low, ci_high=high, counts=counts[schema.FOLD_ALL],
                         target_kind=target_kind))
    return out


def _unscored(tables, rung, folds, *, target_kind, positive_class, classes) -> list[dict]:
    """The ``n_unscored`` rows: per fold and over folds, the people with a key the rung did not assign."""
    from riseup.analysis import experiment as base

    out, totals = [], None
    for fold in folds:
        table = tables[(rung, fold)]
        lost = table.loc[table[_ASSIGNMENT].isna()]
        counts = _people_counts(lost, target_kind=target_kind, positive_class=positive_class, classes=classes)
        totals = np.array(counts) if totals is None else totals + np.array(counts)
        out.append(base._count_row(rung, fold, base.STRATUM_ALL, "unmatched", base.N_UNSCORED, counts[0], *counts,
                                   target_kind=target_kind))
    out.append(base._count_row(rung, schema.FOLD_ALL, base.STRATUM_ALL, "unmatched", base.N_UNSCORED,
                               int(totals[0]), *totals.tolist(), target_kind=target_kind))
    return out


def _grouping_rows(tables, rung, folds, labelling, states, *, level, representative, bootstrap_n, seed, alpha,
                   target_kind) -> list[dict]:
    """A grouping's ``ami`` and ``ari`` rows for a rung: per fold and the mean over folds, its own stratum."""
    readings = _grouping_overlaps(tables, rung, folds, states, level=level, representative=representative,
                                  bootstrap_n=bootstrap_n, seed=seed, alpha=alpha)
    return _grouping_score_rows(readings, rung, labelling, bootstrap_n=bootstrap_n, alpha=alpha,
                                target_kind=target_kind)


def _grouping_overlaps(tables, rung, folds, states, *, level, representative, bootstrap_n, seed,
                       alpha, reference_category: str | None = None) -> dict[int, Overlap]:
    """A rung's :func:`overlap` with one grouping in each fold, from its key tables (fold -> reading)."""
    return {fold: overlap(_assignment_rows(tables[(rung, fold)], level=level), states, level=level,
                          representative=representative, bootstrap_n=bootstrap_n, seed=seed, alpha=alpha,
                          reference_category=reference_category)
            for fold in folds}


def _grouping_score_rows(readings: t.Mapping[int, Overlap], rung, labelling, *, bootstrap_n, alpha,
                         target_kind) -> list[dict]:
    """A grouping's ``ami`` and ``ari`` result rows for a rung from its readings per fold, and their mean."""
    from riseup.analysis import experiment as base

    stratum = grouping_stratum(labelling)

    def counts_of(reading: Overlap) -> tuple[int, ...]:
        # The kind's counts: the people read, then (classes) the smallest state's and the rest, as a macro reading.
        if target_kind != "classes":
            return (reading.n_participants,)
        smallest = min(reading.participants_by_state.values()) if reading.participants_by_state else 0
        return (reading.n_participants, smallest, max(reading.n_participants - smallest, 0))

    out = []
    for name in ("ami", "ari"):
        if any(getattr(r, name) is None for r in readings.values()):
            continue
        for fold, reading in readings.items():
            low, high = getattr(reading, f"{name}_interval")
            out.append(base._row(rung=rung, fold=str(fold), stratum=stratum, analysis="unmatched", metric=name,
                                 value=float(getattr(reading, name)), ci_low=low, ci_high=high,
                                 counts=counts_of(reading), target_kind=target_kind))
        total = tuple(np.sum([counts_of(r) for r in readings.values()], axis=0).tolist())
        low = high = float("nan")
        drawn = all(name in r.draws for r in readings.values())
        if bootstrap_n and drawn and any(r.varies for r in readings.values()):
            low, high = bootstrap.percentile_interval(
                np.nanmean(np.vstack([r.draws[name] for r in readings.values()]), axis=0), alpha)
        out.append(base._row(rung=rung, fold=schema.FOLD_ALL, stratum=stratum, analysis="unmatched", metric=name,
                             value=float(np.mean([getattr(r, name) for r in readings.values()])),
                             ci_low=low, ci_high=high, counts=total, target_kind=target_kind))
    return out


def _assignment_rows(table: pd.DataFrame, *, level: str) -> pd.DataFrame:
    """A key table's assignments as :func:`overlap` reads them: the scoring key, ``output``, ``value``, the flag."""
    key = schema.scoring_key(level)
    out = table[[*key, _ASSIGNMENT, *(["representative"] if "representative" in table.columns else [])]].rename(
        columns={_ASSIGNMENT: "value"})
    return out.assign(output=_ASSIGNMENT)


# --- read after the fact: a recorded clustering, against any grouping ----------------------------------
#
# The dashboard's Results tab reads a finished clustering
# experiment's assignments (rebuilt from its rounds by ``riseup.experiments.readers.clusters``) against any
# label file on the root the reader picks, refitting nothing. These functions are the
# numbers it shows; each is the computation the experiment record and its results table make.

#: :func:`cluster_sizes`' columns: one row per rung, fold and cluster (``<NA>``: the keys the rung did not assign).
CLUSTER_SIZE_COLUMNS: list[str] = ["rung", "fold", "cluster", "n_keys", "n_participants"]

#: :attr:`GroupingReading.scores`' columns: a rung's AMI or ARI with a grouping, per fold and over the folds.
GROUPING_SCORE_COLUMNS: list[str] = ["rung", "fold", "metric", "value", "ci_low", "ci_high", "n_participants"]


def _rungs_and_folds(rows: pd.DataFrame) -> tuple[list[str], list[int]]:
    """The rungs in the order the rows hold them, and every fold, sorted (as :func:`evaluate` reads them)."""
    return list(dict.fromkeys(rows["rung"].astype(str).tolist())), sorted(set(rows["fold"].astype(int).tolist()))


def cluster_sizes(rows: pd.DataFrame, *, level: str) -> pd.DataFrame:
    """How many scoring keys, and people, each rung put in each cluster, per fold: exact, no floor. **Pure.**

    ``rows`` are clustering scored rows of one scored side (a task set,
    the held-out parts, or a descriptive round), every rung's, one row per key
    and output; a rung's keys are read from its ``assignment`` rows through
    :func:`key_table`. A key the rung could not assign is counted on a row
    whose ``cluster`` is missing. A cluster's index means nothing across fits,
    so the sizes are per (rung, fold) and never added over folds.

    Returns
    -------
    pandas.DataFrame
        :data:`CLUSTER_SIZE_COLUMNS`, by rung (in the rows' order), fold and cluster.
    """
    rungs, folds = _rungs_and_folds(rows)
    out: list[dict[str, t.Any]] = []
    for rung in rungs:
        mine = rows.loc[(rows["rung"].astype(str) == rung).to_numpy(dtype=bool)]
        for fold in folds:
            part = mine.loc[(mine["fold"].astype(int) == fold).to_numpy(dtype=bool)]
            if part.empty:
                continue
            table = key_table(part, level=level)
            assigned = table[_ASSIGNMENT]
            persons = table[schema.CV_GROUP_KEY].astype(str)
            for cluster in sorted({int(c) for c in assigned.dropna().tolist()}):
                hit = (assigned == cluster).to_numpy(dtype=bool)
                out.append({"rung": rung, "fold": fold, "cluster": cluster, "n_keys": int(hit.sum()),
                            "n_participants": int(persons[hit].nunique())})
            lost = assigned.isna().to_numpy(dtype=bool)
            if lost.any():
                out.append({"rung": rung, "fold": fold, "cluster": pd.NA, "n_keys": int(lost.sum()),
                            "n_participants": int(persons[lost].nunique())})
    return pd.DataFrame(out, columns=CLUSTER_SIZE_COLUMNS).astype(
        {"rung": "string", "fold": "int64", "cluster": "Int64", "n_keys": "int64", "n_participants": "int64"})


@dataclasses.dataclass(frozen=True)
class GroupingReading:
    """One grouping read against every rung's assignments on one scored side (:func:`grouping_readings`).

    Attributes
    ----------
    labelling : str
        The grouping: a state label file's name.
    overlaps : dict
        ``(rung, fold) -> Overlap``: each fit's contingency table, class mix,
        counts and note (:func:`overlap`).
    scores : pandas.DataFrame
        :data:`GROUPING_SCORE_COLUMNS`: each rung's AMI and ARI per fold
        (``fold`` as text) and over the folds (:data:`models.schema.FOLD_ALL`),
        with their people-resampling intervals. They are the rows an
        experiment's results table holds for a grouping it names (stratum
        ``grouping:<labelling>``), by the same computation; empty where AMI and
        ARI are not read (the note of each overlap says why).
    """

    labelling: str
    overlaps: dict[tuple[str, int], Overlap]
    scores: pd.DataFrame


def grouping_readings(
    rows: pd.DataFrame,
    states: pd.DataFrame,
    *,
    labelling: str,
    level: str,
    representative: t.Any,
    target_kind: str,
    bootstrap_n: int = 0,
    seed: int = 0,
    alpha: float = ALPHA,
    reference_category: str | None = None,
) -> GroupingReading:
    """How every rung's clusters on one scored side agree with one grouping, refitting nothing. **Pure.**

    The computation :func:`evaluate` makes for each grouping an experiment
    names, made here for any label file: per rung and fold, :func:`overlap` of
    the rung's assignments (through :func:`key_table`) with ``states``, and the
    AMI and ARI rows with their intervals, per fold and over the folds. With
    the experiment's ``bootstrap_n``, ``seed`` and ``alpha`` the scores of a
    grouping it named equal its results table's.

    Parameters
    ----------
    rows : pandas.DataFrame
        Clustering scored rows of one scored side, every rung's (no permutation
        control: it permutes the task's classes alone, so its grouping would
        read its fit again).
    states : pandas.DataFrame
        One row per unit: the scoring key's columns of ``level`` and ``state``
        (``riseup.experiments.pipeline.grouping_frame``).
    labelling : str
        The grouping's name, for its stratum.
    level, representative, target_kind
        The task's (``representative`` as its spec holds it: ``None``,
        ``"all"`` or the column form; :func:`representative_flag`).
    bootstrap_n, seed, alpha
        The people-resampling interval.
    reference_category : str, optional
        Under case-control, the reference of every reading's odds ratios
        (:func:`overlap`).

    Returns
    -------
    GroupingReading
    """
    rungs, folds = _rungs_and_folds(rows)
    flag = representative_flag(representative)
    overlaps: dict[tuple[str, int], Overlap] = {}
    scored: list[dict[str, t.Any]] = []
    for rung in rungs:
        mine = rows.loc[(rows["rung"].astype(str) == rung).to_numpy(dtype=bool)]
        tables = {(rung, f): key_table(mine.loc[(mine["fold"].astype(int) == f).to_numpy(dtype=bool)], level=level)
                  for f in folds}
        readings = _grouping_overlaps(tables, rung, folds, states, level=level, representative=flag,
                                      bootstrap_n=bootstrap_n, seed=seed, alpha=alpha,
                                      reference_category=reference_category)
        overlaps.update({(rung, fold): reading for fold, reading in readings.items()})
        scored += _grouping_score_rows(readings, rung, labelling, bootstrap_n=bootstrap_n, alpha=alpha,
                                       target_kind=target_kind)
    scores = pd.DataFrame(scored, columns=GROUPING_SCORE_COLUMNS)
    return GroupingReading(labelling=str(labelling), overlaps=overlaps, scores=scores.astype(
        {"rung": "string", "fold": "string", "metric": "string", "value": "float64", "ci_low": "float64",
         "ci_high": "float64", "n_participants": "int64"}))


def contingency_table(reading: Overlap | t.Mapping[str, t.Any]) -> pd.DataFrame:
    """An overlap's contingency table laid out to be read: a row per cluster, a column per state. **Pure.**

    ``reading`` is an :class:`Overlap` or a recorded one (:meth:`Overlap.record`,
    as a cluster comparison's ``readings`` hold it); only its ``contingency``
    is read. The clusters in order, then a :data:`SPLIT` row where any person is split
    across clusters; the states in sorted order, then :data:`MIXED` and
    :data:`UNLABELLED` where anyone is counted there; each cell the exact
    number of people (no floor), zero where none. The index holds the cluster
    indices (and the :data:`SPLIT` row's name): :func:`row_label` words them.
    """
    cells = reading.contingency if isinstance(reading, Overlap) else reading["contingency"]
    frame = pd.DataFrame(list(cells), columns=["cluster", "state", "n"])
    if frame.empty:
        return pd.DataFrame(index=pd.Index([], name="cluster", dtype="int64"))
    frame["row"] = frame["cluster"].map(row_label)
    table = frame.pivot_table(index="row", columns="state", values="n", aggfunc="sum", fill_value=0)
    named = sorted(str(s) for s in table.columns if s not in (MIXED, UNLABELLED))
    table = table[[*named, *(s for s in (MIXED, UNLABELLED) if s in table.columns)]].astype("int64")
    clusters = sorted(int(c) for c in frame["cluster"] if not isinstance(c, str))
    rows = list(dict.fromkeys(clusters)) + ([SPLIT] if (frame["cluster"] == SPLIT).any() else [])
    table = table.loc[[row_label(r) for r in rows]]
    table.index = pd.Index(rows, name="cluster", dtype="int64" if SPLIT not in rows else object)
    table.columns.name = None
    return table


# --- a cluster comparison's readings (riseup.experiments.cluster_comparisons) ---------------------------------

#: A cluster comparison's note on a rung it does not read: a permutation control (``{rung}``).
_CONTROL_LEFT_OUT: str = ("{rung} is a permutation control: it permutes the task's classes alone, so its clusters are "
                          "its rung's fit read again, and it is not compared")


def comparison_funnel(rows: pd.DataFrame, states: pd.DataFrame, file_people: t.Iterable[str], *,
                      level: str) -> tuple[dict[str, int], pd.Series]:
    """A cluster comparison's record-level funnel, and each person's category on the side read. **Pure.**

    Parameters
    ----------
    rows : pandas.DataFrame
        Clustering scored rows of the side read, every rung's (their
        ``assignment`` rows read: the scoring key's columns, ``value``).
    states : pandas.DataFrame
        The label file placed on the clustering's units (:func:`overlap`'s
        ``states``).
    file_people : iterable of str
        The people holding a category in at least one row or span of the file.
    level : str
        The task's level.

    Returns
    -------
    (funnel, held) : tuple
        ``funnel``: ``{"in_file", "clustered", "on_side"}``, people (exact, no
        floor): in the file; assigned by some rung on the side read; both.
        ``held``: for each person ``on_side``, sorted, their category over
        every unit of their keys on the side (:func:`key_states`' rule): the
        category, :data:`MIXED` or :data:`UNLABELLED`.
    """
    key = schema.scoring_key(level)
    pid = schema.CV_GROUP_KEY
    given = rows.loc[((rows["output"].astype(str) == _ASSIGNMENT) & rows["value"].notna()).to_numpy(dtype=bool)]
    clustered = set(given[pid].astype(str))
    in_file = {str(p) for p in file_people}
    on_side = clustered & in_file
    keys = given.loc[given[pid].astype(str).isin(on_side).to_numpy(dtype=bool), key].copy()
    units = states[[*key, "state"]].copy()
    for c in key:
        keys[c] = keys[c].astype("string")
        units[c] = units[c].astype("string")
    held = key_states(keys.drop_duplicates().merge(units, on=key, how="left"), level=AGREEMENT_LEVEL)
    held = held.set_index(held[pid].astype(str))["state"].sort_index()
    held.index.name = pid
    return {"in_file": len(in_file), "clustered": len(clustered), "on_side": len(on_side)}, held


def comparison_record(reading: GroupingReading, *, models: t.Mapping[str, str | None],
                      left_out: t.Sequence[str] = ()) -> dict[str, list]:
    """A cluster comparison's ``readings``, ``scores`` and ``notes``, as its record holds them. **Pure.**

    Plain data, in the order :func:`grouping_readings` gives:

    - ``readings``: one per rung and fold, ``{"rung", "model", "fold" (int),
      "overlap": Overlap.record()}`` (its interval keys absent where no
      interval was drawn);
    - ``scores``: :attr:`GroupingReading.scores` as rows
      (:data:`GROUPING_SCORE_COLUMNS`, ``fold`` as text, the mean over folds
      :data:`models.schema.FOLD_ALL`; a missing interval ``None``);
    - ``notes``: what no other key says, only: each rung ``left_out`` (a
      permutation control).

    Parameters
    ----------
    reading : GroupingReading
        Every rung's reading of the label file on the side read.
    models : mapping
        A rung's name as its spec names it (before any ``@seed<k>``) -> its model.
    left_out : sequence of str
        The rungs not read (the permutation controls).
    """
    readings = [{"rung": str(rung), "model": models.get(str(rung).split("@", 1)[0]), "fold": int(fold),
                 "overlap": found.record()} for (rung, fold), found in reading.overlaps.items()]
    scores = []
    for row in reading.scores.to_dict(orient="records"):
        scores.append({column: (None if isinstance(row[column], float) and not math.isfinite(row[column])
                                else row[column]) for column in GROUPING_SCORE_COLUMNS})
    for row in scores:
        row.update(rung=str(row["rung"]), fold=str(row["fold"]), metric=str(row["metric"]),
                   n_participants=int(row["n_participants"]))
        for column in ("value", "ci_low", "ci_high"):
            row[column] = None if row[column] is None else float(row[column])
    notes = [_CONTROL_LEFT_OUT.format(rung=rung) for rung in left_out]
    return {"readings": readings, "scores": scores, "notes": notes}
