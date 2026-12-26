"""THE CONTRACT between ``riseup.models`` and ``riseup.analysis``.

``models`` produces a fitted artifact and a table of outputs; ``analysis``
consumes outputs plus labels and produces claims. They
are siblings that talk through a store on disk, never through imports -- with
one exemption, and this module is it: **``analysis`` imports
``models.schema`` and nothing else from ``models``.** The producer owns the
contract, exactly as ``models`` imports ``preprocessing.schema``.

The one decision that shapes the column specifications here:

🛑 **The tables are narrow and total, not wide and mostly null.** A predictions
table carrying ``prediction``, ``probability`` and ``score`` as three nullable
columns would leave two of the three null on every row of every run, and a
reader could not tell a null meaning *this task does not produce one* from a
null meaning *this one failed*. *Absence must not
look like data*, here as in preprocessing. So every column is populated on
every row, and what the number **means** is declared once per run, in the
manifest, as :data:`OUTPUT_KINDS`.

One rule both sides compare scores by lives here too, since ``analysis`` may
import nothing else from ``models``: when two scores are one score
(:data:`SCORE_TIE_TOLERANCE`, :func:`scores_tie`), read by a search's tie and
the overall choice in ``models`` and by a permutation p-value in ``analysis``.

What is deliberately absent
---------------------------

- **No ``target`` column, and no label.** Labels are joined, never stored.
  A predictions table carrying its own truth would freeze one labelling into an
  artifact that ``analysis`` is supposed to be able to re-score under three.
- **No ``session_id``.** A window may span two sessions; upstream resolves that
  with ``tables/reduce`` where it matters, and a window's provenance is
  recoverable by joining back on the key.
- **No evaluation metric.** A training-time metric is a model-selection
  device, an evaluation metric is a scientific claim, and the second never lives
  in ``models/``. This module describes the *shape* of an output, never its
  quality.
"""

from __future__ import annotations

import re
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing.schema import DISCLOSURE_FLOOR
from riseup.preprocessing.schema import ID_PATTERN
from riseup.preprocessing.schema import OCCASION_COLUMN
from riseup.preprocessing.schema import SchemaError
from riseup.preprocessing.schema import exceeds_floor
from riseup.preprocessing.outcomes import splits as split_rules

__all__ = [
    "DISCLOSURE_FLOOR",
    "SCORE_TIE_TOLERANCE",
    "ID_PATTERN",
    "OCCASION_COLUMN",
    "SchemaError",
    "UndefinedOnData",
    "OUTPUT_KINDS",
    "PREDICTION_COLUMNS",
    "PREDICTION_DTYPES",
    "PREDICTION_KEY",
    "EMBEDDING_DTYPE",
    "EMBEDDING_KEY",
    "EMBEDDING_KEY_DTYPES",
    "EMBEDDING_PREFIX",
    "SCORE_COLUMNS",
    "SCORE_DTYPES",
    "SCORE_KEY",
    "SCORE_OUTPUTS",
    "TOP_M",
    "BURN_IN_OUTPUT",
    "FEATURE_PREFIX",
    "DOMAIN_PREFIX",
    "MEMBER_PREFIX",
    "daily_output",
    "z_output",
    "feature_output",
    "domain_output",
    "member_output",
    "RESULT_COLUMNS",
    "RESULT_DTYPES",
    "ROUND_ID_PATTERN",
    "ROUND_ROLES",
    "RUN_ID_PATTERN",
    "VERBS",
    "is_run_id",
    "assert_embeddings",
    "assert_standardisation",
    "STANDARDISATION_COLUMNS",
    "STANDARDISATION_DTYPES",
    "assert_predictions",
    "assert_scores",
    "assert_results",
    "embedding_columns",
    "empty_embeddings",
    "metrics_apply_to",
    "scores_tie",
    "BINARY",
    "MULTICLASS",
    "REGRESSION",
    "REGRESSION_OUTPUT",
    "TASK_KINDS",
    "TARGET_COLUMNS",
    "RESERVED_TARGET_COLUMNS",
    "LABEL_KIND_OF_TARGET",
    "METRIC_FAMILIES",
    "CV_GROUP_KEY",
    "LEVELS",
    "EPISODE",
    "START_KEY",
    "FEATURE_DIRECTIONS",
    "STATE_COLD",
    "STATE_HOT",
    "PERSON_YEAR_DAYS",
    "direction_kinds",
    "unusualness",
    "UNIT_KEY",
    "scoring_key",
    "SCORED_ANALYSES",
    "MATCHED_ANALYSES",
    "NOT_APPLICABLE",
    "ROUND_OUTPUT_KINDS",
    "SCORED_OUTPUT_KINDS",
    "SCORED_ROLES",
    "SCORED_ROW_COLUMNS",
    "SCORED_ROW_DTYPES",
    "scored_row_columns",
    "scored_row_dtypes",
    "FOLD_ALL",
    "EXPERIMENT_RESULT_COLUMNS",
    "EXPERIMENT_RESULT_DTYPES",
    "RESULT_ROLES",
    "RESULT_CHOICES",
    "EXPERIMENT_TRIALS_COLUMNS",
    "EXPERIMENT_TRIALS_DTYPES",
    "EXPERIMENT_TRIALS_KEY",
    "TRIAL_STATUSES",
    "SCORED_SETS",
    "ASSIGNMENT_OUTPUT",
    "CLUSTERING",
    "NOVELTY",
    "CLUSTER_OUTPUT_PREFIX",
    "cluster_of_output",
    "clustering_outputs",
    "output_kind_of",
    "EXPERIMENT_RESULT_KEY",
    "result_count_columns",
    "experiment_result_columns",
    "experiment_result_dtypes",
    "PAIRED_COLUMNS",
    "PAIRED_DTYPES",
    "PAIRED_KEY",
    "paired_columns",
    "paired_dtypes",
    "THRESHOLD_COLUMNS",
    "THRESHOLD_DTYPES",
    "THRESHOLD_POLICIES",
    "SEED_RUNG",
    "SEED_SEPARATOR",
    "seed_rung",
    "TABLE_POLICIES",
    "BALANCE_COLUMNS",
    "BALANCE_DTYPES",
    "BALANCE_KEY",
    "assert_balance",
    "assert_count_columns",
    "assert_scored_rows",
    "assert_experiment_results",
    "assert_experiment_trials",
    "assert_paired",
    "assert_thresholds",
]


class UndefinedOnData(SchemaError):
    """A value that cannot be computed on these rows: a fact about the data, never a configuration.

    A selection score on rows holding one class only (``analysis.selection``), a model-reported criterion
    undefined on its keys, a target that is not finite, a ``ValueError`` from scoring the target (by convention its
    metric's function finding the value undefined; any ``ValueError`` on that path is read so, ``models.fit``).
    A :class:`SchemaError`, so every caller that refused on one refuses on it as before;
    a fit's round scoring catches it alone (a round of a model that cannot be scored is recorded failed), so any
    other refusal or error in scoring stops the run.
    """

#: The run verbs: ``pretrain``, ``fit`` and ``predict``, ``apply`` (a kept model scoring a root,
#: ``models.apply``) and ``explain`` (a kept model explained on some people,
#: ``models.explain.explanations``). A flat run id (:data:`RUN_ID_PATTERN`: a
#: pre-training, prediction, application or explanation run, an embedding
#: run being a prediction) is prefixed with its verb, so a directory listing
#: says what each run was without opening a manifest. A ``fit`` round carries
#: no verb prefix: it is named by its path in the run tree
#: (:data:`ROUND_ID_PATTERN`, ``task-…/learner-…/setting-…/round-…``).
VERBS: tuple[str, ...] = ("pretrain", "fit", "predict", "apply", "explain")

#: A run id: ``<verb>-<16 hex characters>`` (``models.io.runs.RunSpec`` says what is
#: hashed). Held to a path-safe alphabet for the same reason
#: ``ID_PATTERN`` holds participant ids to one -- it becomes a directory name.
RUN_ID_PATTERN: re.Pattern[str] = re.compile(rf"^(?:{'|'.join(VERBS)})-[0-9a-f]{{16}}$")

#: A fit round's id: its path below ``runs/`` through the run tree's four
#: levels, each directory a readable label and 16 hex characters
#: (``models/io/runs.py``). A ``fit`` run is addressed by this path where the
#: other verbs keep the flat id above; both are path-safe by construction.
#: ``stream`` is a novelty detector's round: one setting scoring every ``pretrain_held_out``
#: person on their own past, fitted on no one across people.
ROUND_ROLES: tuple[str, ...] = ("select", "inner", "refit", "final", "describe", "stream")
_LABEL = r"[A-Za-z0-9._-]+"
ROUND_ID_PATTERN: re.Pattern[str] = re.compile(
    rf"^task-{_LABEL}-[0-9a-f]{{16}}/learner-{_LABEL}-[0-9a-f]{{16}}/setting-[0-9a-f]{{16}}/"
    rf"round-(?:o\d+-)?(?:{'|'.join(ROUND_ROLES)})-[0-9a-f]{{16}}$"
)


def is_run_id(text: str) -> bool:
    """Whether ``text`` addresses a run: a flat ``<verb>-<hash>`` id, or a round's path in the run tree."""
    return bool(RUN_ID_PATTERN.fullmatch(text) or ROUND_ID_PATTERN.fullmatch(text))

#: What a ``value`` means, declared once per run rather than implied by which of
#: several nullable columns is populated.
#:
#: 🛑 This is what ``analysis`` reads to decide **which metrics are even
#: askable**. A calibration curve is meaningful for a probability and not for a
#: score; AUROC is meaningful for both and not for a regression. A metric asked
#: for on the wrong kind is *refused*, not coerced -- the same shape as
#: ``cosinor.check_transform_applies`` refusing a transform bound to another
#: column's unit.
OUTPUT_KINDS: dict[str, str] = {
    "regression": "a point prediction, in the target's own units",
    "probability": "a calibrated probability in [0, 1]",
    "score": "an uncalibrated ordinal score; higher means more",
    "error": "a forecast residual used as a surprise signal (the online task)",
    "nll": "a negative log-likelihood in nats per scored hour; lower is better, and it may be negative",
    "embedding": "a frozen model's vector for a window, in the embeddings table, not in predictions",
    "assignment": "the index of the cluster a scoring key is put in, 0 .. k-1; it means nothing across fits",
    "novelty": "a day's unusualness against the person's own past, in the scores table, read by an alarm policy",
}

#: The metric families (``analysis.metrics.registry.Metric.family``): the words
#: :data:`_METRIC_FAMILIES` draws from, so a metric's family is checked against one list.
METRIC_FAMILIES: tuple[str, ...] = ("discrimination", "calibration", "regression", "clustering", "novelty")

#: How close two scores must be to be one score (:func:`scores_tie`): a search's tie and the overall choice
#: (``models.search.choose``), and a permutation draw reaching the real model's score
#: (``analysis.permutation.permutation_p_value``). The same exact score can be stored as two floats a unit in the
#: last place apart, by the order its sums were taken in (an AUROC of 21/36 as both 0.5833333333333333 and
#: 0.5833333333333334), so exact equality misses a tie. 1e-12 is far above that rounding, about 1e-16 of the score,
#: and far below a difference that means anything (an AUROC over a thousand units of each group moves in steps of
#: 5e-7, a tied pair counting half). It is absolute for a score near 0 and relative for a large one, since a search may rank by a loss with no bound, as ``math.isclose``
#: takes both.
SCORE_TIE_TOLERANCE: float = 1e-12


def scores_tie(a: t.Any, b: t.Any) -> t.Any:
    """Whether two scores are one score: equal, or within :data:`SCORE_TIE_TOLERANCE` of each other, absolutely or
    relative to the larger (``math.isclose(a, b, rel_tol=..., abs_tol=...)``, elementwise over arrays).

    Examples
    --------
    >>> bool(scores_tie(0.5833333333333333, 0.5833333333333334)), bool(scores_tie(0.58, 0.59))
    (True, False)
    >>> bool(scores_tie(float("inf"), 1.0)), bool(scores_tie(float("inf"), float("inf")))
    (False, True)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        close = np.abs(a - b) <= np.maximum(SCORE_TIE_TOLERANCE * np.maximum(np.abs(a), np.abs(b)),
                                            SCORE_TIE_TOLERANCE)
    # An infinity ties only itself (inf <= 1e-12 * inf would tie it with anything), as math.isclose has it.
    return (a == b) | (close & np.isfinite(a) & np.isfinite(b))


#: Which metric families each output kind admits. Consulted by
#: :func:`metrics_apply_to`; ``analysis`` owns the metrics themselves.
_METRIC_FAMILIES: dict[str, frozenset[str]] = {
    "regression": frozenset({"regression"}),
    "probability": frozenset({"discrimination", "calibration"}),
    "score": frozenset({"discrimination"}),
    "error": frozenset({"discrimination", "regression"}),
    # A day's reconstruction NLL ranks days by how unusual they are; it estimates no value of a target.
    "nll": frozenset({"discrimination"}),
    # An embedding is an input to a model (a probe), never a claim about a
    # person: no metric scores it directly.
    "embedding": frozenset(),
    # A cluster index: read against classes or groupings by the clustering metrics (AMI, ARI), never ranked.
    "assignment": frozenset({"clustering"}),
    # A daily novelty score: read by the episode metrics through an alarm policy (analysis.metrics.episodes).
    "novelty": frozenset({"novelty"}),
}

# --- predictions -------------------------------------------------------------

#: One row per (window, output). Long over ``output`` so that multi-class,
#: multi-channel and multi-horizon runs share one schema and every row stays
#: total. The cost: a run with
#: ``k`` outputs writes ``k`` rows per window, so a run **prices its predictions
#: table before writing it**, as every cohort-scale read is priced.
PREDICTION_COLUMNS: list[str] = [
    # Provenance on the row. Redundant with the directory name on purpose:
    # a concatenation of several runs' predictions stays self-describing, which
    # is what `analysis/compare.py` reads.
    "run_id",
    "participant_id",
    # Inclusive start, exclusive end -- the windowing layer's convention.
    "window_start",
    "window_end",
    # WHICH number this row carries, from the run's declared vocabulary.
    "output",
    # The number. What it means is `output_kind` in the manifest.
    "value",
]

PREDICTION_DTYPES: dict[str, str] = {
    "run_id": "string",
    "participant_id": "string",
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    "output": "string",
    "value": "float64",
}

#: What must be unique in a predictions table.
PREDICTION_KEY: tuple[str, ...] = (
    "run_id",
    "participant_id",
    "window_start",
    "window_end",
    "output",
)

# --- scores ------------------------------------------------------------------

#: The online task's per-day score, keyed on the
#: calendar date rather than on a window -- so it can exist without assuming a
#: window-level prediction, and so it joins ``daily``, labels and an externally
#: produced day embedding with no new machinery (*calendar
#: date is the universal join key*).
SCORE_COLUMNS: list[str] = [
    "run_id",
    "participant_id",
    "date",
    "output",
    "value",
]

SCORE_DTYPES: dict[str, str] = {
    "run_id": "string",
    "participant_id": "string",
    "date": "datetime64[ns]",
    "output": "string",
    "value": "float64",
}

SCORE_KEY: tuple[str, ...] = ("run_id", "participant_id", "date", "output")

#: The values *M* of a stream round's daily score takes, the mean of the top *M* domain scores: the one
#: definition, read by the scorer (``models.novelty.scorer.TOP_M``), the spec loader and an alarm grid's parser
#: (``analysis.novelty.calibrate.parse_grid``), and named by the score outputs ``daily.m<M>`` and ``z.m<M>`` below.
TOP_M: tuple[int, ...] = (1, 2)

#: A stream round's score tables' output names, their contract beside the rows':
#: the outputs of its ``scores`` table, beside nothing else, and its ``feature_scores`` table's prefixes (a
#: feature's *q*, a domain's directional re-ranked score, an ensemble member's *q*). ``models.novelty.scorer`` writes
#: them; ``analysis.novelty`` reads them by these names.
SCORE_OUTPUTS: tuple[str, ...] = ("daily.m1", "daily.m2", "z.m1", "z.m2", "joined", "frozen", "burn_in")
#: **The ``burn_in`` guarantee.** A stream round writes its ``burn_in`` output on **every eligible window of a scored
#: person, and only on those** (``windowing.stream.StreamDays.scored``: a noon valid day, at least the task's
#: ``min_worn_hours`` worn hours), the per-person scorer and the population comparator alike: 1 while the detector is
#: in burn-in, 0 after (the comparator, which has no burn-in, writes 0 throughout). So the days a round's ``burn_in``
#: rows cover are the person's noon valid days, the same for every detector of one task, and no window holds a score
#: without one: ``analysis.novelty.alarms.DaySeries.valid`` reads them as the valid days, and
#: ``analysis.novelty.layout.build`` refuses rows that break it. Under a task of one worn hour they are the days with a
#: worn hour.
BURN_IN_OUTPUT: str = "burn_in"
FEATURE_PREFIX: str = "feature."
DOMAIN_PREFIX: str = "domain."
MEMBER_PREFIX: str = "member."


def daily_output(m: int) -> str:
    """``daily.m<m>``: the daily score for *M* = ``m``."""
    return f"daily.m{int(m)}"


def z_output(m: int) -> str:
    """``z.m<m>``: Φ⁻¹ of the daily score for *M* = ``m``, re-ranked within its own history."""
    return f"z.m{int(m)}"


def feature_output(name: str) -> str:
    """``feature.<name>``: a feature's *q*."""
    return f"{FEATURE_PREFIX}{name}"


def domain_output(name: str) -> str:
    """``domain.<name>``: a domain's directional re-ranked score."""
    return f"{DOMAIN_PREFIX}{name}"


def member_output(model: str, name: str) -> str:
    """``member.<model>.feature.<name>``: an ensemble member's *q* of a feature."""
    return f"{MEMBER_PREFIX}{model}.{FEATURE_PREFIX}{name}"

# --- embeddings --------------------------------------------------------------

#: The embeddings table (``models/foundation/``): one row per window, the key
#: plus ``emb_0 ... emb_{d-1}``. A run with ``output_kind = "embedding"`` writes
#: it instead of a predictions table.
#:
#: 🛑 **Wide, unlike every other table here, and why that does not break the
#: narrow-and-total rule.** The rule exists so that no column is null on some
#: rows and meaningful on others. Every ``emb_`` column is populated on every
#: row: a window the embedder could not embed has **no row**, and is counted in
#: the run's manifest. Long over the vector (one row per window per dimension)
#: would be ``d`` times the rows -- 1,536 per window for Chronos-2 on two
#: channels -- for a table whose only reader pivots it straight back.
#:
#: No ``run_id`` column: the table is read as one source of a probe, keyed on
#: the window exactly as the units table is; the run is its directory, and its
#: manifest says which embedder, weights revision and settings made it.
EMBEDDING_KEY: tuple[str, ...] = ("participant_id", "window_start", "window_end")

#: Prefix of the vector's columns, numbered from 0 without a gap.
EMBEDDING_PREFIX: str = "emb_"

#: The vector's dtype. Single precision: the models compute in it, and double
#: would double a table that is already the largest a run writes.
EMBEDDING_DTYPE: str = "float32"

EMBEDDING_KEY_DTYPES: dict[str, str] = {
    "participant_id": "string",
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
}


def embedding_columns(d: int) -> list[str]:
    """``["emb_0", ..., "emb_{d-1}"]``, the vector's columns in order."""
    if d < 1:
        raise SchemaError(f"an embedding has at least one dimension, got d={d}")
    return [f"{EMBEDDING_PREFIX}{i}" for i in range(d)]


def empty_embeddings(d: int) -> pd.DataFrame:
    """A conformant embeddings table with no rows, ``d`` wide."""
    dtypes = {**EMBEDDING_KEY_DTYPES, **{c: EMBEDDING_DTYPE for c in embedding_columns(d)}}
    return pd.DataFrame({c: pd.Series(dtype=dtype) for c, dtype in dtypes.items()})


# --- results (written by analysis, described here) ---------------------------

#: ``analysis`` writes these; the shape lives here because ``models.schema`` is
#: the one module both packages share, and a results table that named its runs
#: differently from the way they name themselves would be unjoinable.
#:
#: 🛑 ``n_participants`` is required, not optional. It is what an export step
#: will hold to the floor the dataset declares (the step is decided, not
#: built), and a stratum that cannot say how many people it covers cannot be
#: checked against a floor at all. The check is :func:`assert_results` with
#: ``floor=`` given, which that step is to call and the in-perimeter results
#: store deliberately does not.
RESULT_COLUMNS: list[str] = [
    "analysis_id",
    "run_id",
    # Which labelling produced this number. A metric is reported PER labelling,
    # so this is part of what makes a row meaningful.
    "labelling_id",
    # A named subgroup, or "all". Kept as a column rather than as separate
    # tables so subgroup reporting (a funder requirement) is one groupby.
    "stratum",
    "metric",
    "value",
    # No result without its uncertainty. Nullable, because a point estimate
    # with no interval is a legitimate intermediate -- but it is visibly absent
    # rather than silently equal to the estimate.
    "ci_low",
    "ci_high",
    "n_participants",
]

RESULT_DTYPES: dict[str, str] = {
    "analysis_id": "string",
    "run_id": "string",
    "labelling_id": "string",
    "stratum": "string",
    "metric": "string",
    "value": "float64",
    "ci_low": "float64",
    "ci_high": "float64",
    "n_participants": "int64",
}

# --- task kinds ----------------------------------------------------------------

#: The supervised task kinds: two classes
#: make a binary task, more a multiclass one, and a number (a ``value`` target,
#: :data:`TARGET_COLUMNS`) a regression task.
#: Decided by the task spec (``models.tasks.targets.task_kind``) and read by
#: ``analysis``, whose metrics and aggregators declare the kinds they apply to --
#: so the names are defined here, once. A metric or aggregator written for the
#: classes names :data:`BINARY` and :data:`MULTICLASS` itself rather than this
#: tuple, so it does not widen when a kind is added.
BINARY: str = "binary"
MULTICLASS: str = "multiclass"
REGRESSION: str = "regression"
#: The task kind of a clustering task, whatever its classes: a task whose
#: question is ``clustering`` (``tasks.spec.QUESTIONS``).
CLUSTERING: str = "clustering"
#: The task kind of the ``state`` task, online novelty detection: its question is
#: ``novelty``, its scores are per person and day, and its results are about episodes.
NOVELTY: str = "novelty"
TASK_KINDS: tuple[str, ...] = (BINARY, MULTICLASS, REGRESSION, CLUSTERING, NOVELTY)

#: The ``output`` of a regression model's one prediction row (``fit.output_names`` for a
#: value task): a regressor predicts one number per unit, where a classifier writes one
#: row per class.
REGRESSION_OUTPUT: str = "prediction"

#: A clustering rung's outputs: one ``assignment`` (the cluster index as a number,
#: output kind ``assignment``) and one score per cluster, ``cluster_<j>`` (output kind ``score``: higher means
#: more in cluster *j*; never a calibrated probability), named from the number of clusters, never from the
#: classes. Cluster indices are arbitrary per fit: nothing compares an index across rounds, seeds or settings.
ASSIGNMENT_OUTPUT: str = "assignment"
CLUSTER_OUTPUT_PREFIX: str = "cluster_"


def clustering_outputs(n_clusters: int) -> list[str]:
    """A clustering fit's outputs: ``assignment``, then ``cluster_0`` .. ``cluster_<k-1>``.

    Raises
    ------
    ValueError
        Fewer than two clusters.
    """
    if isinstance(n_clusters, bool) or int(n_clusters) != n_clusters or int(n_clusters) < 2:
        raise ValueError(f"a clustering has at least two clusters, got {n_clusters!r}")
    return [ASSIGNMENT_OUTPUT] + [f"{CLUSTER_OUTPUT_PREFIX}{j}" for j in range(int(n_clusters))]


def cluster_of_output(output: str) -> int | None:
    """The cluster index of a ``cluster_<j>`` output, ``None`` for any other output."""
    text = str(output)
    if not text.startswith(CLUSTER_OUTPUT_PREFIX):
        return None
    tail = text[len(CLUSTER_OUTPUT_PREFIX):]
    return int(tail) if tail.isdigit() else None


def output_kind_of(output: str, *, task_kind: str | None, declared: str) -> str:
    """What one output's values are: the rung's declared kind, or under a clustering task one of its two kinds.

    A clustering rung writes two kinds: its
    ``assignment`` output is of kind ``assignment``, every ``cluster_<j>``
    output of kind ``score``. Any other task's rung writes one kind per rung,
    its declared one.

    Raises
    ------
    SchemaError
        Under a clustering task, an output that is neither.
    """
    if task_kind != CLUSTERING:
        return declared
    if str(output) == ASSIGNMENT_OUTPUT:
        return "assignment"
    if cluster_of_output(output) is not None:
        return "score"
    raise SchemaError(f"a clustering rung's outputs are {ASSIGNMENT_OUTPUT!r} and "
                      f"'{CLUSTER_OUTPUT_PREFIX}<j>', got {output!r}")

# --- target columns: what a unit and a scored row are compared with ----------

#: The target columns of each built target kind, in order:
#: ``classes`` -- ``label_state`` (the state every day of the unit carries) and
#: ``target`` (the class name); ``value`` -- ``target_value``, a number in the
#: target's own units, ``float64`` and total on every unit a value task keeps;
#: ``none`` -- no column: a clustering task with no labelling (``labelling: null``)
#: has no target, so its units and scored rows carry none.
#: The units table (``models.tasks.units``, which re-exports this object) and
#: the scored rows (:func:`scored_row_columns`) both carry them, so they are
#: defined here, once. 🛑 A kind's list never grows without an identity move:
#: every task of the kind hashes it (``units.units_hash``).
TARGET_COLUMNS: dict[str, list[str]] = {"classes": ["label_state", "target"], "value": ["target_value"], "none": []}

#: The target columns' names for the kinds not built: fixed now, so a task that
#: needs one adds no improvised name.
RESERVED_TARGET_COLUMNS: dict[str, list[str]] = {"order": ["target_rank"]}

#: The label-file kind each built target kind reads (``labeling.LABEL_KINDS``): a class
#: is made from a state file, a number from a value file. ``tasks.support`` refuses a
#: labelling of the other kind, naming both words.
LABEL_KIND_OF_TARGET: dict[str, str] = {"classes": "state", "value": "value"}

# --- the scoring key: whose score is one row -----------------------------------

#: The task levels built: the value of a task spec's ``level``, naming the
#: **scoring key** -- the rows reduced to one score, whose target must be
#: constant.
#: ``participant`` scores each person once; ``session`` scores each recording
#: session once (a person recorded twice is scored twice); ``occasion`` scores
#: each occasion once -- a study's grouping of sessions into one assessment (a
#: visit), named by a session-mode label file's ``occasion_id``,
#: so a visit recorded as two sessions is scored once. Not
#: ``RunSpec.level``, which is an array model's *input* level, and not an
#: experiment's ``selection.level``. ``episode`` is the state task's:
#: each scored start of an episode once, keyed within its person by ``start_key``; ``unit`` is reserved.
LEVELS: tuple[str, ...] = ("participant", "session", "occasion", "episode")

#: The state task's level (:data:`LEVELS`), and the column naming a start within its person.
EPISODE: str = "episode"
START_KEY: str = "start_key"

#: A feature score's one-sided directions: an experiment's ``direction`` maps a
#: feature to one of them, and a feature it names in none is two-sided.
FEATURE_DIRECTIONS: tuple[str, ...] = ("low", "high")


def direction_kinds(names: t.Sequence[str], direction: t.Mapping[str, str]) -> np.ndarray:
    """Each feature's direction as a code :func:`unusualness` reads: 0 two-sided, 1 ``low``, 2 ``high``."""
    return np.array([{"low": 1, "high": 2}.get(direction.get(f, ""), 0) for f in names], dtype="int64")


def unusualness(q: np.ndarray, kinds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided and directional unusualness of feature scores ``q``: ``|2q − 1|`` two-sided,
    ``max(0, 1 − 2q)`` low, ``max(0, 2q − 1)`` high, ``kinds`` from :func:`direction_kinds`.

    The one definition the scorer (``models.novelty.scorer``) and the evaluation's per-feature readings
    (``analysis.novelty``) read; NaN where ``q`` is NaN.
    """
    two = np.abs(2.0 * q - 1.0)
    low = np.maximum(0.0, 1.0 - 2.0 * q)
    high = np.maximum(0.0, 2.0 * q - 1.0)
    directional = np.where(kinds == 1, low, np.where(kinds == 2, high, two))
    return two, directional


#: The ``kind`` of a state task's unit (``tasks.units.state_units``): a scored start's hot span, or a run of
#: days cold for the participant. Defined here, the contract, since ``analysis.novelty`` reads the units too.
STATE_HOT: str = "hot"
STATE_COLD: str = "cold"

#: Days in a person-year: the unit a state task's cold days are counted in, the plan's ``core_cold_years``
#: (``models.novelty.experiment.counts``) and the false-alarm rate's denominator (``analysis.metrics.episodes``).
#: Defined here, the contract, since both packages divide by it.
PERSON_YEAR_DAYS: float = 365.25

#: A unit's key: one participant's span of whole days, half-open, at midnight.
#: The one definition every table keyed by unit joins on (the units table, a
#: table model's inputs, an array model's windows, scored rows).
UNIT_KEY: tuple[str, ...] = ("participant_id", "window_start", "window_end")

#: The cross-validation grouping key and the bootstrap's resampling key, at
#: **every** level: a person is never on both sides of a
#: population fit, however many sessions of theirs are scored.
CV_GROUP_KEY: str = "participant_id"


def scoring_key(level: str) -> list[str]:
    """The columns whose distinct values are scored once at ``level``: the one definition.

    ``"participant"`` -> ``["participant_id"]``; ``"session"`` ->
    ``["participant_id", "session_id"]``; ``"occasion"`` ->
    ``["participant_id", "occasion_id"]`` (an occasion is keyed within its
    person, as a session is); ``"episode"`` -> ``["participant_id", "start_key"]``
    (a scored start, the state task's). Every reduction that groups "one per person"
    reads this, and none spells the key again.

    Raises
    ------
    ValueError
        A level not in :data:`LEVELS`.
    """
    keys = {"participant": [CV_GROUP_KEY], "session": [CV_GROUP_KEY, "session_id"],
            "occasion": [CV_GROUP_KEY, OCCASION_COLUMN], EPISODE: [CV_GROUP_KEY, START_KEY]}
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; the levels built are {list(LEVELS)}")
    return list(keys[level])

# --- scored rows: the hand-over from the experiment runner to analysis --------

#: The readings of a task with matched sets,
#: each **named by its
#: rule**. ``unmatched`` scores every case against every control in its fold.
#: ``matched`` scores the members of the frozen matched sets, one score per
#: (set, member), each member over the case's period (the
#: ``case_period`` dates). ``matched_common`` scores the same sets trimmed to the
#: range of dates every member covers (``tasks.units.common_dates``, the
#: ``common`` dates). Which matched reading is the primary one is the
#: experiment's choice, recorded as ``primary_matched``; a reading's name never
#: changes with it. A task without matched sets has the ``unmatched`` reading
#: only.
SCORED_ANALYSES: tuple[str, ...] = ("unmatched", "matched", "matched_common")

#: The readings scored by matched set: every reading but ``unmatched``. Code that
#: treats a reading by its sets asks ``reading in MATCHED_ANALYSES``, never
#: ``reading == "matched"``.
MATCHED_ANALYSES: tuple[str, ...] = ("matched", "matched_common")

#: What a scored row's ``value`` is. A subset of :data:`OUTPUT_KINDS`: a
#: classification task's rung produces a probability (a classifier's
#: ``predict_proba``) or an uncalibrated score (a ``decision_function``); a
#: regression task's rung a point prediction in the target's own units
#: (``regression``). The kind decides which metrics are askable: a Brier score or
#: a log loss of a ``score`` is refused (``analysis.metrics``).
SCORED_OUTPUT_KINDS: tuple[str, ...] = ("probability", "score", "regression", "assignment")

#: What a fitted round's model returns (``fit.fit_round``): a scored output kind, whose values reach the
#: predictions tables, or ``novelty``, a stream round's, whose values reach its score tables.
ROUND_OUTPUT_KINDS: tuple[str, ...] = (*SCORED_OUTPUT_KINDS, "novelty")

#: The output kinds a scored row of each target kind may carry: a class's rows a
#: probability or a score, a value's rows a point prediction. Read by
#: :func:`assert_scored_rows`, so a regressor's numbers are never read as
#: probabilities of a class, nor the reverse.
_OUTPUT_KINDS_OF_TARGET: dict[str, tuple[str, ...]] = {
    "classes": ("probability", "score"),
    "value": ("regression",),
    "none": (),
}

#: The output kinds a scored row of a task kind may carry where they are the task kind's rather than the target
#: kind's: a clustering task's rung writes the pair ``assignment`` (its one
#: ``assignment`` output) and ``score`` (its ``cluster_<j>`` outputs), whatever its target kind -- classes, or none.
#: Beside :data:`_OUTPUT_KINDS_OF_TARGET`, which is untouched.
_OUTPUT_KINDS_OF_TASK: dict[str, tuple[str, ...]] = {
    CLUSTERING: ("assignment", "score"),
}

#: A member's role in its matched set.
SCORED_ROLES: tuple[str, ...] = ("case", "control")

#: 🛑 **The one contract between the experiment runner (layer 3) and
#: ``analysis`` (layer 2)**. The runner joins
#: each fit run's predictions to the units table and hands ``analysis`` one long
#: table of these rows. One row per (rung, reading, prediction row, set
#: membership) -- or one per (rung, reading, fold, set membership, scoring key)
#: when the runner has already aggregated a round to the task's level
#: (:func:`scoring_key`) to bound its memory, which the aggregation then leaves
#: unchanged.
#:
#: **The unit key travels on the row**: ``window_start`` and
#: ``window_end`` are the unit's (at an array model's sequence input level, the
#: sequence's span: its first unit's start to its last unit's end), and
#: ``session_id`` is its session. A row already reduced over units carries the
#: scoring key and **null** unit dates, so a null date always means *reduced*,
#: never *lost*. ``session_id`` is null where the store records no sessions
#: (AoU), and may be null only at ``level`` ``participant``
#: (:func:`assert_scored_rows`). ``occasion_id`` is the unit's occasion, from
#: the task's label file's session -> occasion map, whenever that file carries
#: one (``labeling.LABEL_FILE_OCCASION_COLUMNS``); null otherwise, and never
#: null at ``level`` ``occasion``.
#:
#: ``set_id`` and ``role`` belong to the matched readings only
#: (:data:`MATCHED_ANALYSES`): they are populated on every matched row and null
#: on every ``unmatched`` row, by
#: construction, and :func:`assert_scored_rows` gates each reading on that --
#: the same shape ``tasks.units.assert_units`` gives the units table. A null
#: there therefore always means *this reading has no sets*, never *a set was
#: lost*. ``value`` is the other nullable column: ``NaN`` is a unit the
#: rung could not score, which ``analysis`` counts rather than drops in
#: silence. Scored rows are not hashed: changing their columns moves no id.
SCORED_ROW_COLUMNS: list[str] = [
    # The rung name from the experiment spec. Several seeds of one model arrive
    # as separate rungs named `<rung>@seed<k>`.
    "rung",
    # Which reading the row belongs to (SCORED_ANALYSES).
    "analysis",
    # The outer fold the row was scored in.
    "fold",
    "participant_id",
    # The unit's recording session; null where the store records none, and on a
    # row reduced past the session (level "participant").
    "session_id",
    # The occasion (a study visit) the unit's session belongs to, when the task's
    # label file groups sessions into occasions; null otherwise, and on a row
    # reduced past it.
    "occasion_id",
    # The unit's span (a sequence's, at the sequence input level), midnight,
    # half-open; both null on a row already reduced over units.
    "window_start",
    "window_end",
    # The matched set and the member's role in it; null on unmatched rows.
    "set_id",
    "role",
    # In the representative subsample. In the matched reading every member
    # carries its case's flag: the representative subsample of a matched
    # analysis is the sets of its representative cases.
    "representative",
    # The target columns of the `classes` kind (TARGET_COLUMNS), replaced in place by
    # another kind's (scored_row_columns). The state of the labelled period the unit
    # lies in, for report groups:
    "label_state",
    # the class name; one per scoring key (layer 1 guarantees it).
    "target",
    # The class this number is for. A binary task writes its positive class only.
    "output",
    # What `value` is (SCORED_OUTPUT_KINDS); one per rung.
    "output_kind",
    "value",
]

SCORED_ROW_DTYPES: dict[str, str] = {
    "rung": "string",
    "analysis": "string",
    "fold": "Int64",
    "participant_id": "string",
    "session_id": "string",
    "occasion_id": "string",
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    "set_id": "Int64",
    "role": "string",
    "representative": "boolean",
    "label_state": "string",
    "target": "string",
    "output": "string",
    "output_kind": "string",
    "value": "float64",
}


def _check_target_kind(target_kind: str) -> None:
    """Refuse a target kind not built (:data:`TARGET_COLUMNS`); a reserved one says so."""
    if target_kind not in TARGET_COLUMNS:
        reserved = " (reserved, not built)" if target_kind in RESERVED_TARGET_COLUMNS else ""
        raise ValueError(f"unknown target kind {target_kind!r}{reserved}; built: {list(TARGET_COLUMNS)}")


def scored_row_columns(target_kind: str) -> list[str]:
    """The scored-row columns of a task of ``target_kind``: the one definition per kind.

    :data:`SCORED_ROW_COLUMNS` (the ``classes`` form) with ``label_state`` and
    ``target`` replaced, **in place**, by the kind's :data:`TARGET_COLUMNS`. So
    ``scored_row_columns("classes") == SCORED_ROW_COLUMNS`` and no classification
    table changes shape; a ``value`` task's rows carry ``target_value`` where a
    class task's carry the class. The rest -- the unit key, the readings, the
    output and its value -- is the same for every kind, so ``analysis`` reads
    every kind's rows by one key.

    Raises
    ------
    ValueError
        A kind not built (a reserved one says so).
    """
    _check_target_kind(target_kind)
    at = SCORED_ROW_COLUMNS.index("label_state")
    classes = TARGET_COLUMNS["classes"]
    return SCORED_ROW_COLUMNS[:at] + TARGET_COLUMNS[target_kind] + SCORED_ROW_COLUMNS[at + len(classes):]


def scored_row_dtypes(target_kind: str) -> dict[str, str]:
    """The dtypes of :func:`scored_row_columns` (``target_kind``), in that order.

    :data:`SCORED_ROW_DTYPES` (the ``classes`` form, unchanged) with ``label_state``
    and ``target`` replaced by the kind's columns: ``target_value`` is ``float64``.
    :data:`SCORED_ROW_DTYPES` stays the classes form because every classification
    caller casts with it, and ``DataFrame.astype`` refuses a column a frame does
    not carry.
    """
    columns = scored_row_columns(target_kind)
    return {c: SCORED_ROW_DTYPES.get(c, _TARGET_DTYPES.get(c)) for c in columns}


#: The dtype of each target column of a kind other than ``classes`` (whose own are in
#: :data:`SCORED_ROW_DTYPES`).
_TARGET_DTYPES: dict[str, str] = {"target_value": "float64"}


#: The scored-row columns that may be null (the contract above): everything
#: else is total on every row.
_SCORED_NULLABLE: tuple[str, ...] = (
    "session_id", "occasion_id", "window_start", "window_end", "set_id", "role", "value")

# --- experiment results (written by analysis, described here) -----------------

#: The value of ``fold`` on a row summarising every fold: the mean of the
#: per-fold values. A literal, so the
#: column is total.
FOLD_ALL: str = "all"

#: The task sets a ``single_split`` experiment scores, each its own leaderboard (b):
#: ``task_select`` by the chosen model before its
#: refit (optimistic: the chosen setting is the best of the trials there),
#: ``task_evaluate`` by the refit model. ``descriptive`` is the descriptive mode's one subset:
#: everyone it fitted, read on the same people, nothing held out.
#: The ``task_set`` of a result, paired or balance row; null on an experiment scored over outer folds.
#: ``task_fit+task_select`` is the union a per-person detector chooses on: its
#: readings on the selection data carry it.
SCORED_SETS: tuple[str, ...] = (split_rules.TASK_SELECT, split_rules.TASK_EVALUATE, "descriptive",
                                 f"{split_rules.TASK_FIT}+{split_rules.TASK_SELECT}")

#: The experiment results table: one row per
#: (rung, fold, task set, stratum, reading, metric) -- leaderboard (b) of an
#: experiment, each rung at its chosen setting, marked by its ``role`` and ``choice``
#: (:data:`RESULT_ROLES`, :data:`RESULT_CHOICES`). It sits beside :data:`RESULT_COLUMNS`,
#: which stays for ``analysis.evaluate.evaluate_run``. ``fold`` is
#: :data:`FOLD_ALL` or the fold number as a string.
#:
#: This list is the ``classes`` form; :func:`experiment_result_columns` gives each
#: target kind's.
#:
#: 🛑 The people counts are required on every row: they are what an export step
#: holds to the disclosure floor, on the smallest of them. Which counts a
#: row carries is its task's target kind's (:func:`result_count_columns`). A
#: ``classes`` row carries ``n_participants``, ``n_positive`` and ``n_negative``:
#: for a binary task the positive class is the task's ``positive_class``; for a
#: one-vs-rest metric it is that class; for a macro-averaged multiclass metric
#: ``n_positive`` is the smallest class, so the floor is held on the smallest
#: group the number describes. A ``value`` (regression) row has no class to
#: count, so it carries ``n_participants`` alone, and the floor reads it: a
#: class count there could only repeat the people, absence looking like data.
#: A metric undefined in some fold (a regression's R² on a
#: constant target, precision with nobody decided positive) gives a count row
#: ``<metric>:n_folds_undefined`` instead of its values
#: (``analysis.experiment.undefined_metric``).
EXPERIMENT_RESULT_COLUMNS: list[str] = [
    "analysis_id",
    "rung",
    # What the rung is (RESULT_ROLES) and where it stands in the overall choice (RESULT_CHOICES): (b)'s marks.
    "role",
    "choice",
    "fold",
    # The task set the row was scored on (SCORED_SETS) under the holdout; null over outer folds.
    "task_set",
    "stratum",
    "analysis",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n_participants",
    "n_positive",
    "n_negative",
]

EXPERIMENT_RESULT_DTYPES: dict[str, str] = {
    "analysis_id": "string",
    "rung": "string",
    "role": "string",
    "choice": "string",
    "fold": "string",
    "task_set": "string",
    "stratum": "string",
    "analysis": "string",
    "metric": "string",
    "value": "float64",
    "ci_low": "float64",
    "ci_high": "float64",
    "n_participants": "int64",
    "n_positive": "int64",
    "n_negative": "int64",
}

EXPERIMENT_RESULT_KEY: tuple[str, ...] = (
    "analysis_id", "rung", "fold", "task_set", "stratum", "analysis", "metric")

#: The people counts each built target kind's results and paired rows carry, in table order
#: (:func:`result_count_columns`).
_RESULT_COUNTS: dict[str, tuple[str, ...]] = {
    "classes": ("n_participants", "n_positive", "n_negative"),
    "value": ("n_participants",),
    "none": ("n_participants",),
}

#: Every count any kind's rows carry: the ones a table of another kind must not.
_EVERY_RESULT_COUNT: tuple[str, ...] = tuple(dict.fromkeys(c for counts in _RESULT_COUNTS.values() for c in counts))


def result_count_columns(target_kind: str) -> tuple[str, ...]:
    """The people counts a ``target_kind`` task's results and paired rows carry: the one definition per kind.

    ``classes``: ``n_participants``, ``n_positive`` and ``n_negative`` (the
    people, those of the class a number describes, and the rest;
    :data:`EXPERIMENT_RESULT_COLUMNS`).
    ``value``: ``n_participants`` alone, since a number has no class to count.
    An export step's floor is held on the smallest of a
    row's counts, so on a value row it reads the people.

    Raises
    ------
    ValueError
        A kind not built (a reserved one says so).
    """
    _check_target_kind(target_kind)
    return _RESULT_COUNTS[target_kind]


def _of_kind(columns: list[str], target_kind: str) -> list[str]:
    """A table's ``classes`` form (``columns``) without the counts a ``target_kind`` row does not carry."""
    kept = result_count_columns(target_kind)
    return [c for c in columns if c not in _EVERY_RESULT_COUNT or c in kept]


def experiment_result_columns(target_kind: str) -> list[str]:
    """The results table's columns for a task of ``target_kind``, in order.

    :data:`EXPERIMENT_RESULT_COLUMNS` (the ``classes`` form, returned unchanged
    for ``classes``) with only the kind's counts (:func:`result_count_columns`):
    a ``value`` task's table has no ``n_positive`` and no ``n_negative``. The
    rest -- the key, the marks, the estimate and its interval -- is the same for
    every kind.

    Raises
    ------
    ValueError
        A kind not built (a reserved one says so).
    """
    return _of_kind(EXPERIMENT_RESULT_COLUMNS, target_kind)


def experiment_result_dtypes(target_kind: str) -> dict[str, str]:
    """The dtypes of :func:`experiment_result_columns` (``target_kind``), in that order.

    :data:`EXPERIMENT_RESULT_DTYPES` stays the ``classes`` form, because every
    classification caller casts with it.
    """
    return {c: EXPERIMENT_RESULT_DTYPES[c] for c in experiment_result_columns(target_kind)}


#: What a results row's rung is, its ``role`` -- leaderboard (b) marks it so:
#: ``learner`` (a model reading inputs, on the real targets); ``reference`` (a model
#: reading no input, a chance floor: one of ``models.registry.NO_INPUT_MODELS``); ``control`` (a permutation
#: control, its targets permuted on purpose: it models nothing); ``overall_choice`` (under ``nested_cv``,
#: the procedure's row: each outer round's evaluate part scored by the learner chosen in that round);
#: ``unmarked`` (scored outside an experiment's choice, ``analysis.experiment.evaluate``
#: called on its own). One role per rung.
RESULT_ROLES: tuple[str, ...] = ("learner", "reference", "control", "overall_choice", "unmarked")

#: Where a results row's rung stands in the experiment's overall choice, its ``choice``:
#: ``chosen`` (in every record but a novelty one, the overall choice's row -- under ``single_split`` the chosen
#: learner's own, under ``nested_cv`` the ``overall_choice`` row; in a novelty record, the detector's choice's row,
#: the rung chosen within its detector, ``record["novelty"]["detector_choices"]``, the detector derived by
#: ``models.novelty.experiment.detectors``: a record of several detectors has one ``chosen`` rung each, and
#: ``chosen`` never means its ``overall_choice``, the choice across detectors, never a novelty record's headline);
#: ``chosen_on_its_evaluation_parts`` (under ``nested_cv``, the learner the mean over the outer rounds picks, on its
#: own pooled row: chosen on parts that are also its evaluation parts, so optimistic); ``not_chosen`` (it competed,
#: and another was chosen); ``not_competing`` (a control, or a rung left out by ``choose_among``); ``no_choice``
#: (nothing was chosen: the ``apply`` and ``descriptive`` protocols, or no competing rung could be scored on the
#: selection data); ``unmarked`` (as the role). One choice per rung.
RESULT_CHOICES: tuple[str, ...] = ("chosen", "chosen_on_its_evaluation_parts", "not_chosen", "not_competing",
                                   "no_choice", "unmarked")

#: The ``metric`` of a result row saying a stratum is **not applicable** to a
#: rung: the rung reads covariates made of the
#: records the stratum's controls are chosen on. One row per (rung, stratum,
#: reading), at ``fold`` :data:`FOLD_ALL`, with ``value`` NaN, no interval and
#: every count 0 -- the one result row whose value may be null, since it
#: describes nobody. Its reason is in the experiment record's ``not_applicable``.
NOT_APPLICABLE: str = "not_applicable"

#: The paired differences between two rungs: ``value`` is rung ``b``'s metric
#: minus rung ``a``'s (second minus first, as ``analysis.compare.compare``), computed on the people both score, with an interval that
#: resamples the same people for both (``analysis.experiment``). Two row kinds are counts, not
#: differences, each at fold ``all`` with no interval, its counts the people both rungs score: metric
#: ``n_folds_one_class`` (``analysis.experiment.N_FOLDS_ONE_CLASS``), ``value`` the number of folds in
#: which those people hold one class, so the pair's differences are not reported in that stratum; and
#: ``<metric>:n_folds_undefined``, the folds in which that metric is undefined for the pair.
#: This list is the ``classes`` form; :func:`paired_columns` gives each target kind's, with its counts
#: (:func:`result_count_columns`): a regression row carries ``n_participants`` alone.
PAIRED_COLUMNS: list[str] = [
    "analysis_id",
    "rung_a",
    "rung_b",
    "fold",
    "task_set",
    "stratum",
    "analysis",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n_participants",
    "n_positive",
    "n_negative",
]

PAIRED_DTYPES: dict[str, str] = {
    "analysis_id": "string",
    "rung_a": "string",
    "rung_b": "string",
    "fold": "string",
    "task_set": "string",
    "stratum": "string",
    "analysis": "string",
    "metric": "string",
    "value": "float64",
    "ci_low": "float64",
    "ci_high": "float64",
    "n_participants": "int64",
    "n_positive": "int64",
    "n_negative": "int64",
}

PAIRED_KEY: tuple[str, ...] = (
    "analysis_id", "rung_a", "rung_b", "fold", "task_set", "stratum", "analysis", "metric")


def paired_columns(target_kind: str) -> list[str]:
    """The paired table's columns for a task of ``target_kind``, in order.

    :data:`PAIRED_COLUMNS` (the ``classes`` form, returned unchanged for
    ``classes``) with only the kind's counts (:func:`result_count_columns`), as
    :func:`experiment_result_columns` gives the results table's.

    Raises
    ------
    ValueError
        A kind not built (a reserved one says so).
    """
    return _of_kind(PAIRED_COLUMNS, target_kind)


def paired_dtypes(target_kind: str) -> dict[str, str]:
    """The dtypes of :func:`paired_columns` (``target_kind``), in that order.

    :data:`PAIRED_DTYPES` stays the ``classes`` form, as :data:`EXPERIMENT_RESULT_DTYPES` does.
    """
    return {c: PAIRED_DTYPES[c] for c in paired_columns(target_kind)}


#: A rung that is one seed of several is named ``<rung>@seed<k>``: composed by the experiment planner
#: (:func:`seed_rung`), read back by the scorer, the leaderboards and a kept reference (:data:`SEED_RUNG`).
SEED_SEPARATOR: str = "@seed"
SEED_RUNG: re.Pattern[str] = re.compile(rf"^(?P<base>.+){re.escape(SEED_SEPARATOR)}(?P<seed>\d+)$")


def seed_rung(rung: str, seed: int) -> str:
    """The name of ``rung``'s replicate under ``seed``, ``<rung>@seed<k>`` (:data:`SEED_RUNG` reads it back)."""
    return f"{rung}{SEED_SEPARATOR}{int(seed)}"


def recorded_inputs(entry: t.Any) -> t.Any:
    """One round's inputs of a rung, as an experiment's record keeps them (``record["inputs"][rung]``).

    The entry itself or, where the inputs are recorded by round (a rung reading an embedding set fitted on people),
    the first round's. Every round reads the same sources and sets; only the run each job read differs.
    """
    if isinstance(entry, t.Mapping) and entry and all(isinstance(v, list) for v in entry.values()):
        return next(iter(entry.values()))
    return entry


#: The threshold policies: where a threshold metric's cut-off comes from (``analysis.thresholds``). Defined here,
#: the contract, since the planner checks a spec's ``metrics.threshold_policy`` against them
#: (``models.experiment``) and the scorer resolves it (``analysis.thresholds``).
THRESHOLD_POLICIES: tuple[str, ...] = ("fixed", "train_prevalence", "tuned")

#: The policies whose value the runner computes per round and hands the scorer in the side table below.
TABLE_POLICIES: tuple[str, ...] = ("train_prevalence", "tuned")

#: The per-round threshold side table the experiment runner hands
#: ``analysis.experiment.evaluate`` for the ``tuned`` and ``train_prevalence``
#: policies, whose value needs information from outside the scored fold (the
#: tuning fold's scores, the fitted folds' people). One row per (rung, fold,
#: output): the threshold the round's scored fold is classified at.
THRESHOLD_COLUMNS: list[str] = ["rung", "fold", "output", "threshold", "policy"]

THRESHOLD_DTYPES: dict[str, str] = {
    "rung": "string",
    "fold": "Int64",
    "output": "string",
    "threshold": "float64",
    "policy": "string",
}


#: The **balance report**: for each
#: reading, outer fold and stratum, how far apart cases and controls sit on each
#: input a model could separate them by without the wearable data (the
#: calendar inputs, ``models.data.tabular.CALENDAR_COLUMNS``, and the covariates
#: the rungs read, as ``covariate__<name>``), measured on the units each reading
#: scores. Built by ``analysis.balance.balance``, written
#: beside the results as ``balance.parquet``.
#:
#: In a matched reading a **member's value** is the mean of the input over the
#: member's units in its set; a **set's difference** is the case's value minus
#: the mean of its controls' values; ``mean_difference``, ``sd_difference`` and
#: ``mean_abs_difference`` summarise the sets' differences, and ``smd`` is the
#: standardised mean difference of the cases' against the controls' member
#: values (``preprocessing.tables.balance.standardised_differences``). In the
#: ``unmatched`` reading there are no sets: only ``smd`` (between every case and
#: every control of the fold, one value per person), the three set columns and
#: ``n_sets`` null. ``fold == "all"`` is the mean of the per-fold values, the
#: counts summed. 🛑 No quantile is ever a column: a quantile of per-set
#: differences is one set's value. The counts are what an export step's floor
#: holds every row to, ``n_sets`` included. The table has one form, the ``classes``
#: one, and no per-kind columns: a regression task never writes one (the report
#: compares a positive class with the rest; ``experiments.pipeline.NO_BALANCE_REPORT_VALUE``),
#: and the experiment store refuses a balance table beside a value task's record.
BALANCE_COLUMNS: list[str] = [
    "analysis_id",
    "analysis",
    "fold",
    "task_set",
    "stratum",
    "input",
    "mean_difference",
    "sd_difference",
    "mean_abs_difference",
    "smd",
    "n_sets",
    "n_participants",
    "n_positive",
    "n_negative",
]

BALANCE_DTYPES: dict[str, str] = {
    "analysis_id": "string",
    "analysis": "string",
    "fold": "string",
    "task_set": "string",
    "stratum": "string",
    "input": "string",
    "mean_difference": "float64",
    "sd_difference": "float64",
    "mean_abs_difference": "float64",
    "smd": "float64",
    "n_sets": "Int64",
    "n_participants": "Int64",
    "n_positive": "Int64",
    "n_negative": "Int64",
}

BALANCE_KEY: tuple[str, ...] = ("analysis_id", "analysis", "fold", "task_set", "stratum", "input")

#: A trial's outcome in a search record and in leaderboard (a): scored, or failed with its reason.
TRIAL_STATUSES: tuple[str, ...] = ("ok", "failed")

#: Leaderboard (a) of an experiment: the long trials
#: table, read from the rungs' search records (``runs/.../searches/search-<h16>.json``,
#: ``analysis.leaderboard.trials_table``). One row per (rung, outer round, trial, inner round,
#: metric): each visit's scalars (the target and every tracked metric on the selection data,
#: means over the inner rounds) with ``inner_round`` null, and under ``inner: "cv"`` the target
#: on each inner round with ``inner_round`` 0, 1, .... ``outer_round`` is the round's number as
#: text, or ``"final"``; ``setting`` the trial's setting hash (its ``setting-<h16>``);
#: ``is_target`` marks the experiment's target; ``chosen`` every row of the chosen trial;
#: ``tied`` every row of the trials tied at the best score when two or more tie (one
#: drawn with the rung's seed, and flagged). A failed trial keeps its rows (its target's at
#: least), ``status`` ``"failed"`` and no value. ``chosen_iteration`` is the iteration count
#: early stopping kept in the round that fitted the row's trial (its select round; on an inner
#: round's row, that inner round's), null where none was kept, on a mean row under
#: ``inner: "cv"``, and where the record names no round; ``seconds`` the trial's fitting time.
#: Written as ``analysis/<analysis_id>/trials.parquet``; a rung with no search record has no row.
EXPERIMENT_TRIALS_COLUMNS: list[str] = [
    "analysis_id",
    "rung",
    "outer_round",
    "trial",
    "setting",
    "inner_round",
    "status",
    "metric",
    "value",
    "is_target",
    "chosen",
    "tied",
    "chosen_iteration",
    "seconds",
]

EXPERIMENT_TRIALS_DTYPES: dict[str, str] = {
    "analysis_id": "string",
    "rung": "string",
    "outer_round": "string",
    "trial": "int64",
    "setting": "string",
    "inner_round": "Int64",
    "status": "string",
    "metric": "string",
    "value": "float64",
    "is_target": "bool",
    "chosen": "bool",
    "tied": "bool",
    "chosen_iteration": "Int64",
    "seconds": "float64",
}

EXPERIMENT_TRIALS_KEY: tuple[str, ...] = ("analysis_id", "rung", "outer_round", "trial", "inner_round", "metric")


# --- helpers -----------------------------------------------------------------


def metrics_apply_to(output_kind: str) -> frozenset[str]:
    """Which metric families an output kind admits.

    Parameters
    ----------
    output_kind : str
        A key of :data:`OUTPUT_KINDS`.

    Returns
    -------
    frozenset of str
        Family names ``analysis`` may compute for this kind.

    Raises
    ------
    SchemaError
        If the kind is not declared. An unrecognised kind raises rather than
        defaulting to "everything applies", because the point of the field is to
        stop a calibration curve being drawn for an uncalibrated score.
    """
    if output_kind not in OUTPUT_KINDS:
        raise SchemaError(
            f"unknown output_kind {output_kind!r}; declared kinds are "
            f"{sorted(OUTPUT_KINDS)}"
        )
    return _METRIC_FAMILIES[output_kind]


def _assert_frame(
    df: pd.DataFrame,
    columns: list[str],
    dtypes: dict[str, str],
    table: str,
) -> None:
    """Columns present, in order, with the declared dtypes, and no nulls."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{table}: missing column(s) {missing}")
    extra = [c for c in df.columns if c not in columns]
    if extra:
        raise SchemaError(
            f"{table}: unexpected column(s) {extra}. The tables are declared and "
            "specific; a new output belongs in a row, not in a new column."
        )
    if list(df.columns) != columns:
        raise SchemaError(
            f"{table}: columns are out of order. Expected {columns}, got "
            f"{list(df.columns)}"
        )
    for column in columns:
        dtype = dtypes.get(column)
        if dtype is None:
            continue
        actual = str(df[column].dtype)
        if actual != dtype:
            raise SchemaError(
                f"{table}: {column!r} has dtype {actual!r}, expected {dtype!r}"
            )


def _assert_no_nulls(df: pd.DataFrame, columns: t.Sequence[str], table: str) -> None:
    """🛑 Every column is total. This is the whole point of the narrow shape."""
    for column in columns:
        n_null = int(df[column].isna().sum())
        if n_null:
            raise SchemaError(
                f"{table}: {column!r} has {n_null} null value(s). These tables are "
                "narrow and total -- a null here cannot be told apart from a "
                "value that was never produced."
            )


def _assert_unique(df: pd.DataFrame, key: t.Sequence[str], table: str) -> None:
    n_duplicated = int(df.duplicated(subset=list(key)).sum())
    if n_duplicated:
        raise SchemaError(
            f"{table}: {n_duplicated} duplicate row(s) on {list(key)}. Two "
            "predictions for one window is two runs' output concatenated, or a "
            "loop that yielded a window twice."
        )


def _assert_subsets(df: pd.DataFrame, table: str) -> None:
    """``task_set`` null (scored over outer folds) or one of :data:`SCORED_SETS`, on every row or on none."""
    stray = sorted(set(df["task_set"].dropna()) - set(SCORED_SETS))
    if stray:
        raise SchemaError(f"{table}: task_set holds {stray}; a result is scored on {list(SCORED_SETS)}, or over "
                          "outer folds (null)")
    named = df["task_set"].notna()
    if named.any() and not named.all():
        raise SchemaError(f"{table}: task_set is set on {int(named.sum())} row(s) and null on "
                          f"{int((~named).sum())}; an experiment is scored on task sets or over outer folds, "
                          "never both")


def assert_experiment_trials(df: pd.DataFrame) -> None:
    """Assert a table conforms to :data:`EXPERIMENT_TRIALS_COLUMNS`, leaderboard (a).

    The declared columns and dtypes in order; every column total but
    ``inner_round``, ``value``, ``chosen_iteration`` and ``seconds``; unique on
    :data:`EXPERIMENT_TRIALS_KEY`; ``status`` one of :data:`TRIAL_STATUSES`;
    a trial's ``setting``, ``status``, ``chosen`` and ``tied`` one value over
    its rows; and in each (rung, outer round) at most one chosen trial --
    exactly one when any trial succeeded -- which is among the tied ones
    wherever any row is tied, a tie being of two trials or more.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    table = "experiment trials"
    _assert_frame(df, EXPERIMENT_TRIALS_COLUMNS, EXPERIMENT_TRIALS_DTYPES, table)
    _assert_no_nulls(df, [c for c in EXPERIMENT_TRIALS_COLUMNS
                          if c not in ("inner_round", "value", "chosen_iteration", "seconds")], table)
    _assert_unique(df, EXPERIMENT_TRIALS_KEY, table)
    stray = sorted(set(df["status"]) - set(TRIAL_STATUSES))
    if stray:
        raise SchemaError(f"{table}: status holds {stray}; a trial is {list(TRIAL_STATUSES)}")
    per_trial = df.groupby(["rung", "outer_round", "trial"], sort=False)[["setting", "status", "chosen", "tied"]]
    if (per_trial.nunique() > 1).any().any():
        raise SchemaError(f"{table}: a trial's setting, status, chosen and tied marks are one value over its rows")
    for (rung, outer), group in df.groupby(["rung", "outer_round"], sort=False):
        chosen = set(group.loc[group["chosen"], "trial"])
        succeeded = bool((group["status"] == "ok").any())
        if len(chosen) > 1 or (succeeded and len(chosen) != 1):
            raise SchemaError(f"{table}: rung {rung!r}, outer round {outer} marks {len(chosen)} chosen trial(s); "
                              "one is chosen wherever a trial succeeded")
        tied = set(group.loc[group["tied"], "trial"])
        if tied and (len(tied) < 2 or not chosen <= tied):
            raise SchemaError(f"{table}: rung {rung!r}, outer round {outer} marks a tie the chosen trial is not part "
                              "of, or a tie of one trial")


def _assert_ids(df: pd.DataFrame, table: str) -> None:
    if df.empty:
        return
    values = df["participant_id"].astype("string")
    # Each distinct id is matched once: a table holds few people over many rows (a stream round's part: tens of
    # people over millions of rows), and a missing id is a mismatch.
    distinct = values.dropna().unique()
    failing = [v for v in distinct if not ID_PATTERN.fullmatch(str(v))]
    n_missing = int(values.isna().sum())
    if failing or n_missing:
        n_bad = n_missing + (int(values.isin(failing).sum()) if failing else 0)
        # The offending values are not shown: an identifier is individual-level
        # data, and this text may be read outside the governed environment.
        raise SchemaError(
            f"{table}: {n_bad} participant_id(s) do not match "
            f"{ID_PATTERN.pattern}. They become path segments upstream."
        )
    if "run_id" in df.columns:
        runs = df["run_id"].astype("string").dropna().unique()
        for run in runs:
            if not is_run_id(str(run)):
                raise SchemaError(
                    f"{table}: run_id {run!r} is neither a run id matching {RUN_ID_PATTERN.pattern} "
                    f"nor a round's path in the run tree ({ROUND_ID_PATTERN.pattern})"
                )


def assert_predictions(df: pd.DataFrame) -> None:
    """Assert a table conforms to the predictions schema.

    Checks the declared columns and dtypes in order, that every column is
    populated, that ``(run_id, participant_id, window_start, window_end,
    output)`` is unique, that identifiers are path-safe, and that every window
    ends after it starts.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    _assert_frame(df, PREDICTION_COLUMNS, PREDICTION_DTYPES, "predictions")
    _assert_no_nulls(df, PREDICTION_COLUMNS, "predictions")
    _assert_unique(df, PREDICTION_KEY, "predictions")
    _assert_ids(df, "predictions")
    if not df.empty:
        bad = df["window_end"] <= df["window_start"]
        if bad.any():
            raise SchemaError(
                f"predictions: {int(bad.sum())} window(s) end at or before they "
                "start. `window_end` is exclusive."
            )


def assert_scores(df: pd.DataFrame) -> None:
    """Assert a table conforms to the per-day scores schema.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    _assert_frame(df, SCORE_COLUMNS, SCORE_DTYPES, "scores")
    _assert_no_nulls(df, SCORE_COLUMNS, "scores")
    _assert_unique(df, SCORE_KEY, "scores")
    _assert_ids(df, "scores")
    if not df.empty:
        normalised = df["date"].dt.normalize()
        if not normalised.equals(df["date"]):
            raise SchemaError(
                "scores: `date` must be normalised to midnight. A score carrying "
                "a time-of-day component would break the calendar-date join that "
                "links it to `daily` and to labels."
            )


def assert_embeddings(df: pd.DataFrame, *, d: int | None = None) -> None:
    """Assert a table conforms to the embeddings schema.

    The key columns first, then ``emb_0 ... emb_{d-1}`` in order, every one
    ``float32``, finite and populated; the key unique, identifiers path-safe,
    every window ending after it starts.

    Parameters
    ----------
    df : pd.DataFrame
    d : int, optional
        The width the run declared. ``None`` takes it from the columns, and
        still requires them to be numbered without a gap.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    key = list(EMBEDDING_KEY)
    vector = [c for c in df.columns if c not in key]
    width = len(vector) if d is None else d
    if width < 1:
        raise SchemaError("embeddings: no emb_ column; an embedding has at least one dimension")
    _assert_frame(
        df,
        key + embedding_columns(width),
        {**EMBEDDING_KEY_DTYPES, **{c: EMBEDDING_DTYPE for c in embedding_columns(width)}},
        "embeddings",
    )
    _assert_no_nulls(df, key, "embeddings")
    _assert_unique(df, key, "embeddings")
    _assert_ids(df, "embeddings")
    if df.empty:
        return
    values = df[vector].to_numpy()
    bad = ~np.isfinite(values).all(axis=1)
    if bad.any():
        raise SchemaError(
            f"embeddings: {int(bad.sum())} row(s) hold a non-finite value. A window the "
            "embedder could not embed has no row, and is counted in the manifest."
        )
    if (df["window_end"] <= df["window_start"]).any():
        raise SchemaError("embeddings: a window ends at or before it starts; `window_end` is exclusive.")


#: An embedding run's input statistics fitted on people (``models/foundation/standardise.py``), written beside its
#: embeddings by ``models/io/runs.write_standardisation``: one row per channel and position of the window, the mean
#: and standard deviation there, and how many people were observed there (each counted once).
STANDARDISATION_COLUMNS: tuple[str, ...] = ("channel", "position", "mean", "sd", "n_people")
STANDARDISATION_DTYPES: dict[str, str] = {
    "channel": "string", "position": "int64", "mean": "float64", "sd": "float64", "n_people": "int64",
}


def assert_standardisation(df: pd.DataFrame) -> None:
    """Assert a run's input statistics conform: the columns in order, one row per (channel, position), positions
    ``0 .. T-1`` for every channel, ``mean`` and ``sd`` finite with ``sd`` not negative, and at least one person at
    every position (a position nobody was observed at is refused when fitting, never stored).

    Raises
    ------
    SchemaError
        If any check fails.
    """
    _assert_frame(df, list(STANDARDISATION_COLUMNS), STANDARDISATION_DTYPES, "standardisation")
    _assert_no_nulls(df, list(STANDARDISATION_COLUMNS), "standardisation")
    _assert_unique(df, ["channel", "position"], "standardisation")
    if df.empty:
        raise SchemaError("standardisation: no row; the statistics cover every position of every channel")
    sizes = df.groupby("channel", observed=True)["position"].agg(["min", "max", "count"])
    if (sizes["min"] != 0).any() or (sizes["max"] + 1 != sizes["count"]).any() or sizes["count"].nunique() != 1:
        raise SchemaError("standardisation: every channel holds positions 0 .. T-1, the same T for each")
    values = df[["mean", "sd"]].to_numpy()
    if not np.isfinite(values).all() or (df["sd"] < 0).any():
        raise SchemaError("standardisation: a mean or standard deviation is non-finite, or a deviation negative")
    if (df["n_people"] < 1).any():
        raise SchemaError("standardisation: a position with no person observed at it")


def assert_results(df: pd.DataFrame, *, floor: int | None = None) -> None:
    """Assert a table conforms to the analysis results schema.

    ``ci_low`` and ``ci_high`` may be null -- a point estimate with no interval
    is a legitimate intermediate -- but where both are present the interval must
    contain the estimate.

    Parameters
    ----------
    df : pd.DataFrame
    floor : int, optional
        A disclosure floor to hold every row to: a row whose ``n_participants``
        does not exceed it (``schema.exceeds_floor``: the floor is the largest
        count withheld) is refused. 🛑 **Given only at an export step**, where
        a results table is about to leave the governed environment; inside it
        every count is legitimate and the store passes ``None``. The value is
        the floor the dataset declares (``canonical.dataset_disclosure_floor``:
        All of Us's 20) -- never a literal here.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    _assert_frame(df, RESULT_COLUMNS, RESULT_DTYPES, "results")
    required = [c for c in RESULT_COLUMNS if c not in ("ci_low", "ci_high")]
    _assert_no_nulls(df, required, "results")
    _assert_unique(
        df, ("analysis_id", "run_id", "labelling_id", "stratum", "metric"), "results"
    )
    if df.empty:
        return
    _assert_intervals(df, "results", ("n_participants",), floor=floor, containment=True)


def _assert_intervals(
    df: pd.DataFrame,
    table: str,
    count_columns: t.Sequence[str],
    *,
    floor: int | None,
    containment: bool,
) -> None:
    """Intervals not inverted (and, with ``containment``, holding their estimate); counts non-negative; the floor.

    The floor is held on the smallest of ``count_columns``: a row over 500
    people of whom 3 are cases describes the 3.
    """
    both = df["ci_low"].notna() & df["ci_high"].notna()
    if both.any():
        inverted = both & (df["ci_low"] > df["ci_high"])
        if inverted.any():
            raise SchemaError(
                f"{table}: {int(inverted.sum())} interval(s) have ci_low > ci_high"
            )
        if containment:
            outside = both & ((df["value"] < df["ci_low"]) | (df["value"] > df["ci_high"]))
            if outside.any():
                raise SchemaError(
                    f"{table}: {int(outside.sum())} estimate(s) fall outside their own "
                    "interval"
                )
    for column in count_columns:
        if (df[column] < 0).any():
            raise SchemaError(f"{table}: {column} cannot be negative")
    if floor is not None:
        below = ~exceeds_floor(df[list(count_columns)].min(axis=1), floor=floor)
        if below.any():
            # The rows are counted, not shown: a stratum name plus a small
            # count is the disclosure the floor exists to prevent.
            raise SchemaError(
                f"{table}: {int(below.sum())} row(s) are computed over {floor} "
                "participants or fewer and may not leave the governed environment"
            )


def assert_scored_rows(df: pd.DataFrame, *, level: str, target_kind: str = "classes",
                       task_kind: str | None = None) -> None:
    """Assert a table conforms to the scored-rows contract (:func:`scored_row_columns`) at task ``level``.

    The rule: the declared columns of ``target_kind`` and their dtypes in order; every column populated
    except the nullable ones (``session_id``, ``occasion_id``, the unit dates,
    ``set_id``/``role`` and ``value``); **every column of** :func:`scoring_key`
    **(level) populated on every row** -- so ``occasion_id`` is never null at
    ``occasion``, and ``session_id`` is null only at ``participant`` or on a
    reduced row (no unit dates) at ``occasion``: an occasion's unit row, which
    carries ``window_start``, carries its session too;
    ``window_start``/``window_end`` both null (a reduced row) or both set with
    ``window_end > window_start``; ``set_id``/``role`` populated on every row of
    a matched reading (:data:`MATCHED_ANALYSES`) and null on every
    ``unmatched`` one, each reading gated on its own; ``value`` ``NaN`` for a
    unit the rung could not score, never infinite; a known reading, output kind
    and role; a probability inside ``[0, 1]``; one ``output_kind`` per rung;
    per (rung, reading), one fold per participant (the cross-validation group,
    :data:`CV_GROUP_KEY`, at every level) and one target per scoring key (the
    class, ``target``; or the number, ``target_value``). The last is layer 1's
    guarantee, checked again here because a violation would make every number
    at the task's level wrong without failing anywhere else. A ``value`` task's
    rows carry a finite ``target_value`` and the output kind ``regression``; a
    ``classes`` task's carry a probability or a score
    (:data:`_OUTPUT_KINDS_OF_TARGET`), so a number is never read as a class's
    probability, nor the reverse. A **clustering** task's rows (``task_kind``
    :data:`CLUSTERING`) carry the pair of :data:`_OUTPUT_KINDS_OF_TASK` instead,
    each output the kind :func:`output_kind_of` gives it (``assignment`` its
    ``assignment`` output, ``score`` its ``cluster_<j>`` ones), so a rung's two
    kinds are allowed there and nowhere else; a task with no target (``none``)
    has no target to check.

    Parameters
    ----------
    df : pandas.DataFrame
    level : str
        The task's level (:data:`LEVELS`): what is scored once.
    target_kind : str
        The task's target kind (:data:`TARGET_COLUMNS`); ``"classes"`` by default,
        the kind every classification caller holds.
    task_kind : str, optional
        The task's kind (:data:`TASK_KINDS`): read only to admit a clustering
        task's pair of output kinds; ``None`` for every other caller.

    Raises
    ------
    SchemaError
        If any check fails. Counts are reported, never identifiers.
    ValueError
        An unknown level or target kind.
    """
    key = scoring_key(level)
    columns = scored_row_columns(target_kind)
    table = "scored rows"
    _assert_frame(df, columns, scored_row_dtypes(target_kind), table)
    always = [c for c in columns if c not in _SCORED_NULLABLE or c in key]
    _assert_no_nulls(df, always, table)
    _assert_ids(df, table)
    if df.empty:
        return
    kinds_allowed = _OUTPUT_KINDS_OF_TASK.get(task_kind, _OUTPUT_KINDS_OF_TARGET[target_kind])
    for column, allowed in (
        ("analysis", SCORED_ANALYSES),
        ("output_kind", kinds_allowed),
    ):
        stray = sorted(set(df[column].unique()) - set(allowed))
        if stray:
            raise SchemaError(f"{table}: {column} holds {stray}; allowed are {list(allowed)}")
    start, end = df["window_start"].isna().to_numpy(), df["window_end"].isna().to_numpy()
    n_half = int((start != end).sum())
    if n_half:
        raise SchemaError(
            f"{table}: {n_half} row(s) carry one unit date without the other. A unit row "
            "carries both; a row reduced over units carries neither.")
    dated = ~start
    n_inverted = int((df.loc[dated, "window_end"] <= df.loc[dated, "window_start"]).sum())
    if n_inverted:
        raise SchemaError(f"{table}: {n_inverted} row(s) end on or before they start")
    if level == "occasion":
        n_sessionless = int((dated & df["session_id"].isna().to_numpy()).sum())
        if n_sessionless:
            raise SchemaError(
                f"{table}: {n_sessionless} unit row(s) at level 'occasion' carry no session_id. "
                "A unit row (window_start set) carries its session; only a row reduced over "
                "units may leave it null.")
    matched = df["analysis"].isin(MATCHED_ANALYSES).to_numpy(dtype=bool)
    for column in ("set_id", "role"):
        present = df[column].notna().to_numpy()
        n_missing = int((matched & ~present).sum())
        if n_missing:
            raise SchemaError(
                f"{table}: {n_missing} matched row(s) have no {column}. Every member "
                "of a matched set carries its set and its role.")
        n_present = int((~matched & present).sum())
        if n_present:
            raise SchemaError(
                f"{table}: {n_present} unmatched row(s) carry a {column}. The "
                "unmatched reading has no sets; a set id there would be read as one.")
    roles = sorted(set(df.loc[matched, "role"].unique()) - set(SCORED_ROLES))
    if roles:
        raise SchemaError(f"{table}: role holds {roles}; allowed are {list(SCORED_ROLES)}")
    values = df["value"].to_numpy(dtype="float64")
    finite_or_nan = ~(values == float("inf")) & ~(values == float("-inf"))
    if not finite_or_nan.all():
        raise SchemaError(
            f"{table}: value holds an infinite number. A unit the rung could not "
            "score is NaN; an infinity is a bug upstream.")
    probability = (df["output_kind"] == "probability").to_numpy()
    with_value = ~pd.isna(values)
    bad = probability & with_value & ((values < 0.0) | (values > 1.0))
    if bad.any():
        raise SchemaError(
            f"{table}: {int(bad.sum())} probability value(s) fall outside [0, 1]")
    if task_kind == CLUSTERING:
        # The clustering pair: each output the kind its name gives it, so an assignment is never read as a
        # score, nor the reverse.
        expected = np.array([output_kind_of(o, task_kind=CLUSTERING, declared="assignment")
                             for o in df["output"].astype(str)], dtype=object)
        n_bad = int((df["output_kind"].astype(str).to_numpy(dtype=object) != expected).sum())
        if n_bad:
            raise SchemaError(
                f"{table}: {n_bad} clustering row(s) carry another output kind than their output's: "
                f"{ASSIGNMENT_OUTPUT!r} is an assignment, every '{CLUSTER_OUTPUT_PREFIX}<j>' a score")
    else:
        kinds = df.groupby("rung", observed=True)["output_kind"].nunique()
        if (kinds > 1).any():
            raise SchemaError(
                f"{table}: rung(s) {sorted(kinds.index[kinds > 1])} mix output kinds. What "
                "a value means is one fact per rung.")
    folds = df.groupby(["rung", "analysis", CV_GROUP_KEY], observed=True)["fold"].nunique()
    n_bad = int((folds > 1).sum())
    if n_bad:
        raise SchemaError(
            f"{table}: {n_bad} (rung, reading, participant) group(s) carry more than one fold. "
            "A person is in one outer fold, at every level.")
    if target_kind == "none":
        return  # no target to hold one per scoring key (a task with no labelling)
    target = "target" if target_kind == "classes" else "target_value"
    if target_kind == "value":
        observed = df["target_value"].to_numpy(dtype="float64")
        if not np.isfinite(observed).all():
            raise SchemaError(
                f"{table}: target_value holds {int((~np.isfinite(observed)).sum())} infinite number(s). "
                "A value task keeps a unit only where its value is a finite number.")
    targets = df.groupby(["rung", "analysis", *key], observed=True)[target].nunique()
    n_bad = int((targets > 1).sum())
    if n_bad:
        what = "one class" if target_kind == "classes" else "one value"
        raise SchemaError(
            f"{table}: {n_bad} (rung, reading, {', '.join(key)}) group(s) carry more than one target. "
            f"What is scored once at level {level!r} is compared with {what}.")


def assert_count_columns(df: pd.DataFrame, *, target_kind: str, table: str) -> None:
    """Assert a results or paired table carries exactly its target kind's counts (:func:`result_count_columns`).

    A ``value`` table carrying ``n_positive`` or ``n_negative``, and a
    ``classes`` table lacking either, are refused with the reason: the kind is
    the task's, read from where it is recorded (the experiment record), and a
    table's columns are checked against it, never taken as evidence of it -- a
    classification table that lost a column is refused, not read as a
    regression's. Run first by :func:`assert_experiment_results` and
    :func:`assert_paired`, and by ``analysis.io.results.read_experiment``
    before it casts a table.

    Raises
    ------
    SchemaError
        Another kind's count present, or the kind's own missing.
    ValueError
        A kind not built.
    """
    wanted = result_count_columns(target_kind)
    stray = [c for c in _EVERY_RESULT_COUNT if c in df.columns and c not in wanted]
    if stray:
        raise SchemaError(
            f"{table}: a {target_kind!r} task's table carries {stray}, which its rows do not count; they count "
            f"{list(wanted)} only{' (a number has no class)' if target_kind == 'value' else ''}. The table is "
            "another target kind's: the task's target kind is read from its record, never from the columns")
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise SchemaError(
            f"{table}: a {target_kind!r} task's table lacks {missing}; its rows count {list(wanted)}. The table is "
            "another target kind's, or lost a column: the task's target kind is read from its record, never from "
            "the columns")


def assert_experiment_results(df: pd.DataFrame, *, floor: int | None = None, target_kind: str = "classes") -> None:
    """Assert a table conforms to :func:`experiment_result_columns` (``target_kind``).

    The kind's counts and no other's (:func:`assert_count_columns`); every
    column total except the interval bounds (a point estimate with no
    interval is visibly absent, never equal to its estimate); unique on
    :data:`EXPERIMENT_RESULT_KEY`; no inverted interval; no negative count;
    ``role`` in :data:`RESULT_ROLES` and ``choice`` in :data:`RESULT_CHOICES`,
    one (role, choice) per rung.
    ``floor`` is given only at an export step and is held on the smallest
    of the row's counts (:func:`result_count_columns`): ``n_participants``,
    ``n_positive`` and ``n_negative`` on a ``classes`` row, ``n_participants``
    on a ``value`` row.

    Unlike :func:`assert_results`, the estimate is **not** required to lie
    inside its interval: the estimate is a mean of per-fold values and the
    interval a percentile of the bootstrap's means, and for a skewed statistic
    near a bound (an AUROC near 1) the one can fall just outside the other. Both
    are reported as computed.

    Parameters
    ----------
    df : pandas.DataFrame
    floor : int, optional
        The disclosure floor, at an export step only.
    target_kind : str
        The task's target kind (:data:`TARGET_COLUMNS`); ``"classes"`` by default,
        the kind every classification caller holds.

    Raises
    ------
    SchemaError
        If any check fails.
    ValueError
        An unknown target kind.
    """
    table = "experiment results"
    columns = experiment_result_columns(target_kind)
    counts = result_count_columns(target_kind)
    assert_count_columns(df, target_kind=target_kind, table=table)
    _assert_frame(df, columns, experiment_result_dtypes(target_kind), table)
    na = (df["metric"] == NOT_APPLICABLE).to_numpy(dtype=bool)
    required = [c for c in columns if c not in ("ci_low", "ci_high", "task_set")]
    _assert_subsets(df, table)
    _assert_no_nulls(df.loc[~na], required, table)
    _assert_no_nulls(df.loc[na], [c for c in required if c != "value"], table)
    _assert_unique(df, EXPERIMENT_RESULT_KEY, table)
    if df.empty:
        return
    for column, vocabulary in (("role", RESULT_ROLES), ("choice", RESULT_CHOICES)):
        stray = sorted(set(df[column].dropna()) - set(vocabulary))
        if stray:
            raise SchemaError(f"{table}: {column} holds {stray}; it is one of {list(vocabulary)}")
    marks = df[["rung", "role", "choice"]].drop_duplicates()
    several = sorted(marks.loc[marks["rung"].duplicated(keep=False), "rung"].unique())
    if several:
        raise SchemaError(f"{table}: rung(s) {several} carry more than one (role, choice); a rung is marked once")
    if na.any():
        stated = df.loc[na]
        wrong = (stated["value"].notna() | stated["ci_low"].notna() | stated["ci_high"].notna()
                 | (stated["fold"] != FOLD_ALL)
                 | (stated[list(counts)] != 0).any(axis=1))
        if wrong.any():
            raise SchemaError(
                f"{table}: {int(wrong.sum())} {NOT_APPLICABLE!r} row(s) carry a value, an interval, a "
                f"count or a fold other than {FOLD_ALL!r}; such a row describes nobody")
    # A not-applicable row describes nobody, so the floor has nothing to hold.
    _assert_intervals(df.loc[~na], table, counts, floor=floor, containment=False)


def assert_paired(df: pd.DataFrame, *, floor: int | None = None, target_kind: str = "classes") -> None:
    """Assert a table conforms to :func:`paired_columns` (``target_kind``), on the rules of
    :func:`assert_experiment_results`: the kind's counts and no other's, ``floor`` held on the smallest of them.

    Raises
    ------
    SchemaError
        If any check fails, or a row pairs a rung with itself.
    ValueError
        An unknown target kind.
    """
    table = "paired differences"
    columns = paired_columns(target_kind)
    assert_count_columns(df, target_kind=target_kind, table=table)
    _assert_frame(df, columns, paired_dtypes(target_kind), table)
    required = [c for c in columns if c not in ("ci_low", "ci_high", "task_set")]
    _assert_subsets(df, table)
    _assert_no_nulls(df, required, table)
    _assert_unique(df, PAIRED_KEY, table)
    if df.empty:
        return
    if (df["rung_a"] == df["rung_b"]).any():
        raise SchemaError(f"{table}: a row pairs a rung with itself")
    _assert_intervals(df, table, result_count_columns(target_kind), floor=floor, containment=False)


def assert_thresholds(df: pd.DataFrame) -> None:
    """Assert a table conforms to :data:`THRESHOLD_COLUMNS`: total, unique on (rung, fold, output), finite.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    table = "thresholds"
    _assert_frame(df, THRESHOLD_COLUMNS, THRESHOLD_DTYPES, table)
    _assert_no_nulls(df, THRESHOLD_COLUMNS, table)
    _assert_unique(df, ("rung", "fold", "output"), table)
    if df.empty:
        return
    values = df["threshold"].to_numpy(dtype="float64")
    if not (abs(values) < float("inf")).all():
        raise SchemaError(f"{table}: a threshold is not finite")


def assert_balance(df: pd.DataFrame, *, floor: int | None = None) -> None:
    """Assert a table conforms to :data:`BALANCE_COLUMNS`.

    The declared columns and dtypes in order; the identifying columns and the
    three people counts total; a known reading; ``n_sets`` and the three set
    columns null on every ``unmatched`` row and ``n_sets`` present on every
    matched one; unique on :data:`BALANCE_KEY`; no negative count. ``floor``
    is given only at an export step, and is held on the smallest of
    ``n_participants``, ``n_positive``, ``n_negative`` and ``n_sets``. It takes
    no target kind: only a ``classes`` task with a positive class writes a
    balance table (:data:`BALANCE_COLUMNS`).

    Raises
    ------
    SchemaError
        If any check fails. Counts are reported, never values.
    """
    table = "balance"
    _assert_frame(df, BALANCE_COLUMNS, BALANCE_DTYPES, table)
    _assert_no_nulls(df, ["analysis_id", "analysis", "fold", "stratum", "input",
                          "n_participants", "n_positive", "n_negative"], table)
    _assert_subsets(df, table)
    _assert_unique(df, BALANCE_KEY, table)
    if df.empty:
        return
    stray = sorted(set(df["analysis"].unique()) - set(SCORED_ANALYSES))
    if stray:
        raise SchemaError(f"{table}: analysis holds {stray}; allowed are {list(SCORED_ANALYSES)}")
    matched = df["analysis"].isin(MATCHED_ANALYSES).to_numpy(dtype=bool)
    set_columns = ["n_sets", "mean_difference", "sd_difference", "mean_abs_difference"]
    carried = df.loc[~matched, set_columns].notna().any(axis=1)
    if carried.any():
        raise SchemaError(
            f"{table}: {int(carried.sum())} unmatched row(s) carry a set column; the unmatched reading has "
            "no sets, so only smd describes it")
    if df.loc[matched, "n_sets"].isna().any():
        raise SchemaError(f"{table}: a matched row has no n_sets; the floor is held on the sets too")
    counts = ["n_participants", "n_positive", "n_negative", "n_sets"]
    if (df[counts].fillna(0) < 0).to_numpy().any():
        raise SchemaError(f"{table}: a count cannot be negative")
    if floor is not None:
        smallest = df[counts].astype("float64").min(axis=1, skipna=True)
        below = ~exceeds_floor(smallest, floor=floor)
        if below.any():
            raise SchemaError(
                f"{table}: {int(below.sum())} row(s) describe {floor} participants or sets or fewer and "
                "may not leave the governed environment")
