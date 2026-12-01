"""Two experiment records -> one comparison table, refusing what cannot be compared.

Two experiments share an axis only if they asked the **same question of the same
units**: the same cohort, split and fold
fingerprints, labelling, task spec (unit grid, target rule, classes), matched
sets, protocol and aggregation. What may differ is what an experiment varies on
purpose -- a model, its hyperparameters, the per-person weighting, the metrics.
:data:`COMPARABLE_FIELDS` is that list, as paths into the record
(``io.results.REQUIRED_RECORD_FIELDS``).

The units table is not stored, so the units two experiments share are
established by their **units hash**: equal hashes mean every unit is shared,
and a different hash is refused. The shared units' counts per fold and class are
returned on ``frame.attrs["shared_units"]``.

The comparison is **unpaired**: two experiments' results are put side by side
with the difference of their estimates. Within one experiment, the paired table
(``experiment.evaluate``) is the sharper instrument, because it resamples the
same people for both rungs.
"""

from __future__ import annotations

import typing as t

import pandas as pd

from riseup.analysis.io import results as results_io
from riseup.models.schema import NOT_APPLICABLE

__all__ = ["COMPARABLE_FIELDS", "IncomparableError", "compare"]

#: Paths into an experiment record whose values must be equal for a comparison.
COMPARABLE_FIELDS: tuple[str, ...] = (
    "cohort",
    "units.task_spec_hash",
    "units.labelling_id",
    "units.assignment_hash",
    "units.fold_assignment_hash",
    "units.units_hash",
    "matched_units.task_spec_hash",
    "matched_units.matching_hash",
    "spec.protocol",
    "spec.level_aggregation",
)

_KEY = ["rung", "fold", "task_set", "stratum", "analysis", "metric"]


class IncomparableError(ValueError):
    """Two experiments that do not share the axis a comparison would put them on."""


def _get(record: t.Mapping[str, t.Any], path: str) -> t.Any:
    # A null section (``matched_units`` of a task that reads no matched sets) has
    # every field null: two such records share it. A section that is absent says
    # nothing, and is refused.
    node: t.Any = record
    for part in path.split("."):
        if node is None:
            return None
        if not isinstance(node, t.Mapping) or part not in node:
            raise IncomparableError(
                f"the record has no {path!r}; a comparison cannot establish that it is shared")
        node = node[part]
    return node


def _as_experiment(value: t.Any) -> results_io.Experiment:
    if isinstance(value, results_io.Experiment):
        return value
    if isinstance(value, tuple) and len(value) == 3:
        return results_io.Experiment(*value)
    raise TypeError("compare takes experiments as io.results.read_experiment returns them")


def compare(record_a: t.Any, record_b: t.Any) -> pd.DataFrame:
    """Put two experiments' results side by side, refusing incomparable ones.

    Parameters
    ----------
    record_a, record_b : io.results.Experiment
        As ``io.results.read_experiment`` returns them (record, results,
        paired).

    Returns
    -------
    pandas.DataFrame
        One row per (rung, fold, task set, stratum, analysis, metric) in either
        experiment, a not-applicable row (``models.schema.NOT_APPLICABLE``)
        excepted: ``value``, ``ci_low``, ``ci_high`` and ``n_participants``
        suffixed ``_a`` and ``_b`` (null where one experiment lacks the row),
        and ``difference`` = ``value_b - value_a``. ``attrs`` carries both
        analysis ids and ``shared_units`` (the units' counts per fold and class).

    Raises
    ------
    IncomparableError
        A field of :data:`COMPARABLE_FIELDS` that differs or is missing; the
        message names every one.
    """
    a, b = _as_experiment(record_a), _as_experiment(record_b)
    differ = []
    for path in COMPARABLE_FIELDS:
        va, vb = _get(a.record, path), _get(b.record, path)
        if va != vb:
            differ.append(f"{path}: {va!r} vs {vb!r}")
    if differ:
        raise IncomparableError(
            "refusing to compare experiments that do not ask the same question of the same units: "
            + "; ".join(differ))
    columns = ["value", "ci_low", "ci_high", "n_participants"]
    # A not-applicable row holds no value to difference; it is skipped, and
    # stays in each experiment's own results table.
    a_rows = a.results.loc[a.results["metric"] != NOT_APPLICABLE]
    b_rows = b.results.loc[b.results["metric"] != NOT_APPLICABLE]
    left = a_rows[_KEY + columns].rename(columns={c: f"{c}_a" for c in columns})
    right = b_rows[_KEY + columns].rename(columns={c: f"{c}_b" for c in columns})
    frame = left.merge(right, on=_KEY, how="outer", validate="one_to_one")
    frame["difference"] = frame["value_b"] - frame["value_a"]
    frame = frame.sort_values(_KEY, kind="stable").reset_index(drop=True)
    frame.attrs["analysis_ids"] = (a.record.get("analysis_id"), b.record.get("analysis_id"))
    frame.attrs["shared_units"] = a.record["units"].get("counts")
    return frame
