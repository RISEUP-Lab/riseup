"""What the dashboard's Results tab needs said about a record that only ``models`` or ``analysis`` can say.

The Results tab (``riseup.dashboard.tabs.results``) reads an experiment's record and draws it.
Its words and layouts are ``riseup.viz.views.results``, which imports neither ``models``,
``analysis`` nor this package; a judgement that needs one of them lives here, and the tab
hands what it returns to ``viz`` as plain data:

- :func:`reported` -- every metric the experiment reports that reads scores (its spec's
  ``metrics.report``: ``analysis.metrics.registry.SCORES``), and those computed at a threshold
  where the spec states a threshold policy, each with
  leaderboard (b)'s headline rows (``analysis.leaderboard.headline``), whether they were read on
  everyone or on the representative people (``analysis.evaluate.STRATUM_ALL``), and which way is
  better. **Every** one is listed, never one picked for the reader: the selection metric first,
  since the choice was made on it, then the spec's report order; one undefined for a rung in
  some fold (``analysis.experiment.undefined_metric``: precision where nobody is placed in a
  group) is listed too, with each such rung's count, since no number stands in for it;
- :func:`calibration_applies` -- whether a rung's scored rows are probabilities a calibration
  curve may be drawn for (``models.schema.metrics_apply_to``, the one applicability list);
- :func:`agreement_rows` -- a clustering's agreement with a grouping, on the rows the page
  shows: the pooled reading only when the clusters were read on one side, every part's and the
  pooled one under ``nested_cv`` (``models.schema.FOLD_ALL`` marks the pooled one);
- :func:`application_scores` -- an applied model's scores
  (``riseup.experiments.readers.application_frames``' ``metrics``, ``analysis.experiment.evaluate``'s
  table), one row per metric as the page states them: the reading over every fold, on everyone or
  the representative people, which way is better; the count rows
  (``analysis.experiment.is_count_row``) are no metric;
- :func:`readouts` -- which rungs are a **readout**, a small model trained on the numbers a frozen
  foundation model gives each window (an embedding set, ``models.experiment.EmbeddingSet``),
  recognised from what the record says each rung read (its ``inputs``), never from a rung's name;
  each with its foundation models' names (``models.foundation.catalogue.card_for``), its learner
  and the people it gave no score (the results' own ``analysis.experiment.N_UNSCORED`` rows).

Nothing here reads a file, fits or scores: each function takes what a reader of
``riseup.experiments.readers`` or ``riseup.analysis.io.results`` already returned. Only the
runners and the dashboard import this package (``tests/experiments/test_layering.py``).
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.analysis import evaluate
from riseup.analysis import experiment as analysis_experiment
from riseup.analysis import leaderboard
from riseup.analysis.metrics import registry as metric_registry
from riseup.models import schema as model_schema

__all__ = [
    "APPLICATION_SCORE_COLUMNS",
    "Reported",
    "agreement_rows",
    "application_scores",
    "calibration_applies",
    "readouts",
    "reported",
    "reported_metrics",
]

#: The family a calibration curve reads (``analysis.metrics.registry``: the Brier score's and the log loss's).
_CALIBRATION_FAMILY: str = "calibration"


@dataclasses.dataclass(frozen=True)
class Reported:
    """One metric an experiment reports, as its results hold it.

    Attributes
    ----------
    metric : str
        The metric's name, as the record writes it.
    on_everyone : bool or None
        ``True`` when the rows are the result on everyone scored, ``False`` on the
        representative people only (a prevalence- or spread-dependent metric), ``None``
        when the results hold neither for it.
    rows : pandas.DataFrame
        ``analysis.leaderboard.headline``'s rows: ``rung``, ``role``, ``choice``,
        ``task_set``, ``value``, ``ci_low``, ``ci_high``, ``n_participants``.
    greater_is_better : bool or None
        Which way is better (``analysis.metrics.registry.Metric.greater_is_better``):
        ``None`` for a reading with an ideal value and no better direction (a regression's
        mean error, its calibration slope), and for a metric the registry does not hold.
    is_selection : bool
        Whether the experiment's choice was made on it (its ``selection.metric``).
    undefined : dict
        ``{rung: folds}`` for each rung whose value is undefined in some fold, so that it has no row
        (``analysis.experiment.undefined_metric``'s count, on everyone, unmatched; ``"<rung> on
        <task_set>"`` where the count is per scored subset); empty where every rung has its value.
    """

    metric: str
    on_everyone: bool | None
    rows: pd.DataFrame
    greater_is_better: bool | None
    is_selection: bool
    undefined: dict[str, int] = dataclasses.field(default_factory=dict)


def reported_metrics(record: t.Mapping[str, t.Any], results: pd.DataFrame) -> list[str]:
    """Every metric the experiment reports that the page shows, in the order the page shows them.

    The spec's ``metrics.report`` -- what the experiment was asked to report, and so what
    its results hold -- with the selection metric (``spec.selection.metric``) first, since the
    choice was made on it, then the rest in the spec's order; each only where the results hold
    rows for it, values or the count of folds in which it is undefined
    (``analysis.experiment.undefined_metric``). All of them, always: which metric reads best on
    ``task_evaluate`` is never anybody's choice. A metric computed at a threshold is shown where the spec states a
    threshold policy (``metrics.threshold_policy``: the Models tab asks where the cut-off
    comes from), and left out otherwise; one reading a decision
    without a threshold (a multiclass task's most probable class, which a composed
    experiment reports: ``compose.reported_metrics``) is shown; and
    the results' count rows (people not scored, ``analysis.evaluate``) are no metric.
    """
    spec = record.get("spec") or {}
    held = set(results["metric"].astype(str))
    selection = (spec.get("selection") or {}).get("metric")
    report = list((spec.get("metrics") or {}).get("report") or [])
    policy = (spec.get("metrics") or {}).get("threshold_policy")
    task_kind = (record.get("units") or {}).get("task_kind")
    return [m for m in dict.fromkeys([*([selection] if selection else []), *report])
            if (m in held or analysis_experiment.undefined_metric(m) in held)
            and not _left_out(m, task_kind, has_policy=bool(policy))]


def _left_out(name: str, task_kind: str | None, *, has_policy: bool) -> bool:
    """Whether a metric reading a decision made from the scores (``registry.DECISIONS``) is left off the page.

    The page shows the metrics that read the scores, those
    reading each unit's most probable class (a multiclass task's, needing no threshold), and
    those computed at a threshold (``needs_threshold``) where the spec states the threshold
    policy they were computed at. A metric the registry does not hold for the kind is kept,
    since nothing says it reads a decision.
    """
    if task_kind is None:
        return False
    try:
        metric = metric_registry.get_metric(name, task_kind)
    except metric_registry.MetricError:
        return False
    return metric.reads == metric_registry.DECISIONS and metric.needs_threshold and not has_policy


def _greater_is_better(name: str, task_kind: str | None) -> bool | None:
    """Which way ``name`` is better for ``task_kind``; for no kind given, the one direction every kind holding it
    agrees on. ``None`` where the registry holds no direction, or does not hold the metric: none is claimed."""
    kinds = [task_kind] if task_kind is not None else list(model_schema.TASK_KINDS)
    found = set()
    for kind in kinds:
        try:
            found.add(metric_registry.get_metric(name, kind).greater_is_better)
        except metric_registry.MetricError:
            continue
    return found.pop() if len(found) == 1 else None


def reported(record: t.Mapping[str, t.Any], results: pd.DataFrame) -> list[Reported]:
    """Each metric of :func:`reported_metrics`, with its headline rows and the facts the page states about it."""
    selection = ((record.get("spec") or {}).get("selection") or {}).get("metric")
    task_kind = (record.get("units") or {}).get("task_kind")
    out = []
    for metric in reported_metrics(record, results):
        stratum, rows = leaderboard.headline(results, metric=metric)
        counts = results.loc[((results["metric"] == analysis_experiment.undefined_metric(metric))
                              & (results["analysis"] == "unmatched")
                              & (results["stratum"] == evaluate.STRATUM_ALL)).to_numpy(dtype=bool)]
        undefined = {(str(r) if pd.isna(subset) else f"{r} on {subset}"): int(v)
                     for r, subset, v in zip(counts["rung"], counts["task_set"], counts["value"])
                     if pd.notna(v) and v > 0}
        out.append(Reported(metric=metric, on_everyone=None if stratum is None else stratum == evaluate.STRATUM_ALL,
                            rows=rows, greater_is_better=_greater_is_better(metric, task_kind),
                            is_selection=metric == selection, undefined=undefined))
    return out


def calibration_applies(rows: pd.DataFrame) -> bool:
    """Whether every scored row's output kind admits a calibration reading (a probability, not a score).

    ``models.schema.metrics_apply_to`` is the one list of what an output kind admits: an
    uncalibrated score has no calibration curve to draw.
    """
    kinds = set(rows["output_kind"].dropna().astype(str))
    return all(_CALIBRATION_FAMILY in model_schema.metrics_apply_to(kind) for kind in kinds)


def agreement_rows(scores: pd.DataFrame, *, per_part: bool) -> pd.DataFrame:
    """A clustering's agreement scores (``analysis.clustering.GroupingReading.scores``) on the rows a reader sees.

    Read on one side (``task_evaluate``, or everyone under ``descriptive``), only the pooled
    reading; read part by part (``nested_cv``), every part's and the pooled one. The rows keep
    their columns and gain ``pooled`` (bool): whether the row is the reading over every part
    (``models.schema.FOLD_ALL``), so the page can name it without knowing how it is written.
    """
    pooled = (scores["fold"].astype(str) == model_schema.FOLD_ALL).to_numpy(dtype=bool)
    shown = scores.assign(pooled=pooled)
    return shown if per_part else shown.loc[pooled].reset_index(drop=True)


#: :func:`application_scores`' columns: one row per metric.
APPLICATION_SCORE_COLUMNS: list[str] = ["metric", "on_everyone", "greater_is_better", "value", "ci_low", "ci_high",
                                        "n_participants"]


def application_scores(metrics: pd.DataFrame | None) -> pd.DataFrame:
    """An applied model's scores, one row per metric, as the page states them.

    ``metrics`` is ``riseup.experiments.readers.application_frames``' ``metrics``
    (``analysis.experiment.evaluate``'s results table, over the people the application may be
    scored on). Every metric it holds is listed, in its order, with leaderboard (b)'s reading
    (``analysis.leaderboard.headline``: over every fold, on everyone or on the representative
    people); its count rows (``analysis.experiment.is_count_row``) are no metric. Which way is
    better is the metric registry's, the one direction every task kind holding the metric
    agrees on (the application's kind is not in the table).
    """
    if metrics is None or not len(metrics):
        return pd.DataFrame(columns=APPLICATION_SCORE_COLUMNS)
    names = [m for m in dict.fromkeys(metrics["metric"].astype(str)) if not analysis_experiment.is_count_row(m)]
    rows = []
    for name in names:
        stratum, headline = leaderboard.headline(metrics, metric=name)
        for row in headline.itertuples(index=False):
            rows.append({"metric": name, "on_everyone": stratum == evaluate.STRATUM_ALL,
                         "greater_is_better": _greater_is_better(name, None), "value": row.value,
                         "ci_low": row.ci_low, "ci_high": row.ci_high, "n_participants": row.n_participants})
    return pd.DataFrame(rows, columns=APPLICATION_SCORE_COLUMNS)


#: The kind of an input source a readout reads (``models.data.tabular``'s grammar: ``embeddings:<set>``).
_EMBEDDINGS_PREFIX: str = "embeddings:"


def _sets_read(entries: t.Any) -> list[tuple[str, str]] | None:
    """``(set, embedder)`` for each embedding set a rung's recorded inputs read, or ``None`` unless every input is one.

    A rung's inputs as the record keeps them (``models.experiment._store_provenance``): a list of entries, one per
    source, an embedding set's carrying ``set`` (its ``embedder`` among them) beside its run. An ``embeddings:<run id>``
    source, pinned, carries no set and names no foundation model; a rung reading anything else beside a set is not a
    readout of it alone.
    """
    if not isinstance(entries, list) or not entries:
        return None
    found = []
    for entry in entries:
        source = str((entry or {}).get("source", "")) if isinstance(entry, t.Mapping) else ""
        body = entry.get("set") if isinstance(entry, t.Mapping) else None
        if not source.startswith(_EMBEDDINGS_PREFIX) or not isinstance(body, t.Mapping) or not body.get("embedder"):
            return None
        found.append((source[len(_EMBEDDINGS_PREFIX):], str(body["embedder"])))
    return found


def _model_name(embedder: str) -> str:
    """A foundation model's name as its makers write it (its card, ``catalogue.card_for``); the catalogue key where
    the catalogue no longer holds it, so a record outlives a model leaving the catalogue."""
    from riseup.models.foundation import catalogue  # imports no torch and no model package

    try:
        return catalogue.card_for(embedder).name
    except KeyError:
        return embedder


def _base(rung: str) -> str:
    """A seed replicate's rung (``<rung>@seed<k>``, ``models.schema.SEED_RUNG``), or the rung itself."""
    found = model_schema.SEED_RUNG.match(rung)
    return found["base"] if found else rung


def readouts(record: t.Mapping[str, t.Any], results: pd.DataFrame | None = None) -> dict[str, dict[str, t.Any]]:
    """The rungs of an experiment that are a readout of frozen foundation models, as plain data, by rung.

    A **readout** is a small model trained on the numbers a frozen foundation model gives each window: a rung every
    input of which is an embedding set (``embeddings:<set>``, ``models.experiment.EmbeddingSet``). It is recognised
    from what the record says the rung read (``record["inputs"]``, hashed in the experiment's id), never from the
    rung's name, which the reader chose. Its permutation control, which reads the same, is one too.

    Each entry holds ``sets`` and ``embedders`` (the sets it reads and their catalogue keys, in its sources' order),
    ``model_names`` (each foundation model's name: :func:`_model_name`), ``learner`` (the rung's model in the
    record's spec, ``logreg`` or ``ridge`` as the Models tab composes it; ``None`` where the spec does not say),
    ``control`` (whether the rung is a permutation control: its spec rung's ``permute_targets``, or ``"control"`` as
    its role in ``results``; one control is one rung per draw, and the page words the model, not each draw) and
    ``unscored``: the people the rung gave no score, by the set they were scored on (``task_select``,
    ``task_evaluate``; ``None`` for the held-out parts of ``nested_cv``), read from ``results``' own count rows
    (``analysis.experiment.N_UNSCORED`` over every fold, on everyone, unmatched: people, at every level), never
    counted again; empty without ``results`` or where it holds no count. A window a foundation model could not read
    has no vector, so a readout scores nobody whose windows are all such (``tabular.TableInputs.scorable``). The
    summary of a seeded readout's replicates (``<rung>@seeds``) is named as they are.
    """
    inputs = record.get("inputs") or {}
    spec_rungs = (record.get("spec") or {}).get("rungs") or {}
    found: dict[str, dict[str, t.Any]] = {}
    from riseup.models import experiment as model_experiment

    for rung, entries in (inputs.items() if isinstance(inputs, t.Mapping) else ()):
        # A rung reading a set fitted on people is recorded by round; every round reads the same sets.
        read = _sets_read(model_experiment.recorded_inputs(entries))
        if read is None:
            continue
        body = spec_rungs.get(_base(str(rung)))
        found[str(rung)] = {
            "sets": [name for name, _ in read],
            "embedders": [key for _, key in read],
            "model_names": [_model_name(key) for _, key in read],
            "learner": body.get("model") if isinstance(body, t.Mapping) else None,
            "control": bool(isinstance(body, t.Mapping) and body.get("permute_targets")),
            "unscored": {},
        }
    if results is None or not len(found):
        return found
    if "role" in results.columns:
        controls = set(results.loc[(results["role"].astype(str) == "control").to_numpy(dtype=bool), "rung"].astype(str))
        for rung in controls & set(found):
            found[rung]["control"] = True
    suffix = analysis_experiment.SEED_SUMMARY_SUFFIX
    for rung in dict.fromkeys(results["rung"].astype(str)):
        if rung not in found and rung.endswith(suffix):
            twin = next((name for name in found if _base(name) == rung[:-len(suffix)]), None)
            if twin is not None:
                found[rung] = {**found[twin], "unscored": {}}
    counts = results.loc[((results["metric"].astype(str) == analysis_experiment.N_UNSCORED)
                          & (results["analysis"].astype(str) == "unmatched")
                          & (results["fold"].astype(str) == model_schema.FOLD_ALL)
                          & (results["stratum"].astype(str) == evaluate.STRATUM_ALL)).to_numpy(dtype=bool)]
    for rung, subset, value in zip(counts["rung"].astype(str), counts["task_set"], counts["value"]):
        if rung in found and pd.notna(value):
            found[rung]["unscored"][None if pd.isna(subset) else str(subset)] = int(value)
    return found
