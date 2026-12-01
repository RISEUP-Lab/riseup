"""The balance report: how far apart cases and controls sit on what a model could read besides the wearable data.

A matched set (a case and its controls, frozen with the split) exists
to compare people who share their calendar: a model that reads only the date
should score a set's case and its controls alike. Whether it can is a property
of the **units each reading scores**, not of any model, so it is measured on
the units, for every experiment whose task reads matched sets.
A calendar rung away from chance then
names its carrier without a refit.

The experiment runner (``models.experiment.run_experiment``) supplies the data:
every reading's units with the calendar inputs beside them
(``ExperimentOutcome.calendar``; the inputs are
``models.data.tabular.calendar_inputs``, the definition the calendar rung
reads). This module describes them; nothing here knows which columns are
calendar ones, so any input column handed in is described the same way.

What one row says, top down
---------------------------
For one reading, one outer fold, one stratum and one **input**:

1. **Each member's value** is the mean of the input over the member's units in
   its set -- the same aggregation a person's score uses (``mean_probability``
   is a mean over units, so is this). A control reused in two sets has two
   values, one per set, each over that set's units; it is one person in the
   counts.
2. **Each set's difference** is the case's value minus the mean of its
   controls' values (equal to the mean of case minus control over its pairs).
   A set without its case or without any control in the stratum is left out,
   and counted (``attrs["sets_left_out"]``).
3. **Over the fold's sets**: the mean difference, its standard deviation, the
   mean absolute difference, and the **standardised mean difference** (SMD) of
   the cases' member values against the controls'
   (``preprocessing.tables.balance.standardised_differences``, with
   :data:`SMD_MIN_N`), so it reads on the scale of the cohort's own balance
   tables.
4. **Over folds** (``fold == "all"``): the mean of the per-fold values, as every
   result is summarised (a fold with no value makes the mean NaN rather than a
   mean over fewer folds); the counts summed (each person is in one fold).

In the ``unmatched`` reading there are no sets: only the SMD, between every case
and every control of the fold (one value per person), which is the size of the
confound the matching is there to remove.

**The strata are the results table's**, from ``analysis.experiment._strata``:
``all``, ``representative`` and one per report group of the task spec, each a
mask over the units, so a balance row and a result row with the same stratum
describe the same people.

Nothing is decided from the table: no threshold turns an imbalance into a
warning. No quantile is reported (a quantile of per-set differences is one
set's value); the counts on each row are what an export step's disclosure
floor holds it to (``models.schema.assert_balance``).
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis import experiment as evaluation
from riseup.models import schema
from riseup.preprocessing.tables.balance import standardised_differences

__all__ = ["ID_COLUMNS", "SMD_MIN_N", "balance", "member_values"]

#: The fewest member values per group an SMD is computed over: a sample variance
#: needs two. Not a disclosure floor -- that is held on the counts, at export.
#: Recorded with the experiment (``record["balance"]["smd_min_n"]``).
SMD_MIN_N: int = 2

#: The identifying columns of the units handed in; every other column is an input.
ID_COLUMNS: tuple[str, ...] = (
    "analysis", "fold", "set_id", "role", "participant_id", "session_id", "occasion_id", "representative",
    "label_state", "target")


def member_values(units: pd.DataFrame, inputs: t.Sequence[str], *, matched: bool, level: str) -> pd.DataFrame:
    """Each member's mean of every input over its units: one row per (fold, set, scoring key), or per (fold, scoring key).

    The grouping is ``analysis.aggregate.aggregation_key(level)`` within one
    reading: the member is a person at ``participant``, a person's session at
    ``session``, a person's occasion at ``occasion`` -- what a score is
    computed over.

    Returns
    -------
    pandas.DataFrame
        ``fold``, ``set_id``, the scoring key (``participant_id``, and
        ``session_id`` at ``session``, ``occasion_id`` at ``occasion``), ``role``, ``target`` and one column per
        input.
    """
    frame = units.assign(participant_id=units["participant_id"].astype(str))
    scoring = [c for c in aggregate_mod.aggregation_key(level) if c not in ("rung", "analysis", "fold", "set_id")]
    key = ["fold", "set_id", *scoring] if matched else ["fold", *scoring]
    grouped = frame.groupby(key, observed=True, dropna=False, sort=True)
    out = pd.concat([grouped[["role", "target"]].first(), grouped[list(inputs)].mean()], axis=1).reset_index()
    if not matched:
        out.insert(1, "set_id", pd.array([pd.NA] * len(out), dtype="Int64"))
    return out[["fold", "set_id", *scoring, "role", "target", *inputs]]


def _summary(values: pd.DataFrame, inputs: list[str], *, matched: bool,
             positive_class: str) -> tuple[dict[str, dict], int]:
    """One fold's row per input, and how many sets were left out."""
    left_out = 0
    if matched:
        is_case = (values["role"].astype(str) == "case").to_numpy(dtype=bool)
        whole = values.assign(_case=is_case).groupby("set_id")["_case"].agg(["any", "all"])
        kept = whole.index[whole["any"] & ~whole["all"]]
        left_out = int(len(whole) - len(kept))
        values = values.loc[values["set_id"].isin(kept).to_numpy(dtype=bool)]
        is_case = (values["role"].astype(str) == "case").to_numpy(dtype=bool)
    else:
        is_case = (values["target"].astype(str) == positive_class).to_numpy(dtype=bool)
    people = values["participant_id"].astype(str)
    # Distinct people per side, each computed: at session level a person can sit on both.
    n_people, n_positive = int(people.nunique()), int(people[is_case].nunique())
    n_negative = int(people[~is_case].nunique())
    smd = standardised_differences(values[inputs], pd.Series(is_case), pd.Series(~is_case), min_n=SMD_MIN_N)
    n_sets = int(values["set_id"].nunique()) if matched else None
    out = {}
    for column in inputs:
        row = {"mean_difference": np.nan, "sd_difference": np.nan, "mean_abs_difference": np.nan,
               "smd": smd[column], "n_sets": n_sets, "n_participants": n_people, "n_positive": n_positive,
               "n_negative": n_negative}
        if matched and n_sets:
            case_value = values.loc[is_case].set_index("set_id")[column]
            control_mean = values.loc[~is_case].groupby("set_id")[column].mean()
            difference = (case_value - control_mean.reindex(case_value.index)).dropna()
            if len(difference):
                row["mean_difference"] = float(difference.mean())
                row["sd_difference"] = float(difference.std(ddof=1)) if len(difference) > 1 else np.nan
                row["mean_abs_difference"] = float(difference.abs().mean())
        out[column] = row
    return out, left_out


def balance(
    units: pd.DataFrame,
    *,
    positive_class: str,
    level: str,
    representative: t.Any,
    report_groups: t.Mapping[str, t.Sequence[str]] | t.Sequence[tuple[str, t.Sequence[str]]] = (),
    task_set: str | None = None,
) -> pd.DataFrame:
    """The balance table of every reading in ``units`` (module docstring), ``analysis_id`` ``"pending"``.

    Parameters
    ----------
    units : pandas.DataFrame
        One row per scored unit and reading: :data:`ID_COLUMNS` (``analysis``
        one of ``models.schema.SCORED_ANALYSES``; ``occasion_id`` required at
        ``level`` ``occasion`` only; ``set_id`` and ``role`` set
        on the matched readings' rows) and one numeric column per input
        (``ExperimentOutcome.calendar``).
    positive_class : str
        The case class: the unmatched reading's groups. A task without one (a
        multiclass task) has no balance report: the runner records why instead.
    level : str
        The task's level (``models.schema.LEVELS``): a member's value is over
        its scoring key's units (:func:`member_values`).
    representative : None, object or "all"
        The task spec's ``representative`` form, as ``evaluate`` takes it: under
        ``"all"`` there is no ``representative`` stratum.
    report_groups : mapping or sequence of pairs
        The task spec's report groups, as ``analysis.experiment.evaluate``
        takes them: each one stratum.
    task_set : str, optional
        Under ``single_split``, the scored task set the units are, stamped on
        every row (as ``analysis.experiment.evaluate`` stamps its results);
        ``None`` (null) over parts.

    Returns
    -------
    pandas.DataFrame
        ``models.schema.BALANCE_COLUMNS``, gated. ``attrs["sets_left_out"]``
        maps each matched reading to, per fold (and ``"all"``), the sets of the
        ``all`` stratum left out because their case or every control has no
        unit there.

    Raises
    ------
    ValueError
        A missing identifying column, no input column, an unknown reading, or a
        matched row without its set or role.
    """
    # occasion_id is required only where it is the scoring key; elsewhere it may be absent.
    scoring = schema.scoring_key(level)
    missing = [c for c in ID_COLUMNS if c not in units.columns and (c != schema.OCCASION_COLUMN or c in scoring)]
    if missing:
        raise ValueError(f"balance needs the columns {list(ID_COLUMNS)}; missing {missing}")
    inputs = [c for c in units.columns if c not in ID_COLUMNS]
    if not inputs:
        raise ValueError("balance was given no input column to describe")
    stray = sorted(set(units["analysis"].astype(str)) - set(schema.SCORED_ANALYSES))
    if stray:
        raise ValueError(f"analysis holds {stray}; the readings are {list(schema.SCORED_ANALYSES)}")
    on_sets = units["analysis"].isin(schema.MATCHED_ANALYSES).to_numpy(dtype=bool)
    if (units.loc[on_sets, ["set_id", "role"]].isna().any(axis=1)).any():
        raise ValueError("a matched reading's unit has no set or role; every member carries both")
    units = units.astype({c: "float64" for c in inputs}).reset_index(drop=True)
    groups = evaluation._report_groups(units, report_groups)
    class_of_state = dict(zip(units["label_state"], units["target"]))
    records: list[dict[str, t.Any]] = []
    left: dict[str, dict[str, int]] = {}
    for reading in [r for r in schema.SCORED_ANALYSES if (units["analysis"] == r).any()]:
        matched = reading in schema.MATCHED_ANALYSES
        part = units.loc[(units["analysis"] == reading).to_numpy(dtype=bool)].reset_index(drop=True)
        folds = sorted(int(f) for f in part["fold"].dropna().unique())
        strata = evaluation._strata(part, reading, groups, class_of_state,
                                    representative_stratum=evaluation._column_form(representative))
        for stratum, mask in strata:
            values = member_values(part.loc[mask], inputs, matched=matched, level=level)
            per_fold: dict[int, dict] = {}
            for fold in folds:
                here = values.loc[(values["fold"] == fold).to_numpy(dtype=bool)]
                per_fold[fold], n_left = _summary(here, inputs, matched=matched, positive_class=positive_class)
                if matched and stratum == evaluation.STRATUM_ALL:
                    left.setdefault(reading, {})[str(fold)] = n_left
            for column in inputs:
                rows = [per_fold[f][column] for f in folds]
                for fold, row in zip(folds, rows):
                    records.append({"analysis": reading, "fold": str(fold), "stratum": stratum, "input": column,
                                    **row})
                records.append({
                    "analysis": reading, "fold": schema.FOLD_ALL, "stratum": stratum, "input": column,
                    **{k: float(np.mean([r[k] for r in rows])) if rows else np.nan
                       for k in ("mean_difference", "sd_difference", "mean_abs_difference", "smd")},
                    "n_sets": int(sum(r["n_sets"] for r in rows)) if matched else None,
                    **{k: int(sum(r[k] for r in rows)) for k in ("n_participants", "n_positive", "n_negative")},
                })
        if matched:
            left[reading][schema.FOLD_ALL] = int(sum(left[reading].values()))
    frame = pd.DataFrame(records, columns=[c for c in schema.BALANCE_COLUMNS if c != "analysis_id"])
    frame.insert(0, "analysis_id", evaluation.PENDING_ANALYSIS_ID)
    unmatched = ~frame["analysis"].isin(schema.MATCHED_ANALYSES)
    frame.loc[unmatched, ["mean_difference", "sd_difference", "mean_abs_difference"]] = np.nan
    frame["n_sets"] = pd.array([None if pd.isna(v) else int(v) for v in frame["n_sets"]], dtype="Int64")
    frame["task_set"] = pd.array([task_set] * len(frame), dtype="string")
    frame = frame.astype(schema.BALANCE_DTYPES).reset_index(drop=True)
    schema.assert_balance(frame)
    frame.attrs["sets_left_out"] = left
    return frame
