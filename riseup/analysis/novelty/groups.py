"""Who is in which group, for the readings of a chosen detector given apart by group.

Two readings of ``analysis.novelty.measures`` split what a detector did by who it did it to, and neither chooses nor
concludes anything:

- **the starts by group** (``measures.by_start_group``): does the detector work alike for everyone? :func:`of_starts`
  places each scored start by its **case's** characteristics, and its matched control goes with it, whatever the
  control's own;
- **the controls by care** (``measures.by_control_group``): do the controls whose care was like the cases' alarm more
  than the others? :func:`of_pairs` places each **pseudo-episode** by its own row of a table of care, and each control,
  for the false alarms counted once over all their cold days, by the row of their earliest pseudo-episode.

**The starts' groups** are an experiment's own ``start_groups`` field (``models.experiment.START_GROUPS_FIELD``, its
form checked there): each *grouping* names one participants column and either the values that make each group
(``groups``, with ``others`` naming the group of everyone else, a missing value included; without ``others`` they are in
no group) or the ages that cut the people into bands (``ages``, the column a year of birth). **The age at a start** is
the start's calendar year less the year of birth, since a birthday may not be known. For example, with ``ages``
``[45, 65]``, a person born in 1978 is 45 at a start recorded on 2 January 2023, and in ``45 to 64``.

**The table of care** has one row per matched set and control: ``set_id``, ``participant_id``, and a column per
characteristic, measured over the baseline period of that set's start. An experiment reads it from the split's table of
its controls' care (``outcomes.control_care.ControlCare.of``), and names the characteristics in its ``control_groups``
field (``models.experiment.CONTROL_GROUPS_FIELD``), each with one of two rules (:data:`CARE_RULES`): ``yes_no`` (the
column is true or false: groups :data:`YES`, :data:`NO`), or ``thirds`` (a number: groups :data:`THIRDS`). **The thirds are cut on the pseudo-episodes placed on the set read**
(``preprocessing.tables.bands.cut_points``: a value equal to a cut point is in the upper third, and tied cut points
leave a third empty). For example, Person D serves two starts, with 2 visit days in the year before the first and 9 in
the year before the second: the two pseudo-episodes are each in their own third, and D's false alarms in the third of 2.

Pure: frames in, frames out; no I/O.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis.novelty.layout import Layout
from riseup.preprocessing.outcomes import control_care
from riseup.preprocessing.tables import bands

__all__ = [
    "CARE_RULES",
    "NO",
    "THIRDS",
    "YES",
    "ControlGroups",
    "age_names",
    "check_columns",
    "group_names",
    "of_pairs",
    "of_starts",
    "unheld_values",
]

_PID = "participant_id"
#: The table of care's rules: how a characteristic's column makes groups (module docstring;
#: ``outcomes.control_care.RULES`` names them, with the kind of characteristic each reads).
CARE_RULES: tuple[str, ...] = tuple(control_care.RULES)
#: The groups of a ``yes_no`` characteristic.
YES: str = "yes"
NO: str = "no"
#: The groups of a ``thirds`` characteristic, lowest first.
THIRDS: tuple[str, ...] = ("lowest third", "middle third", "highest third")


# --- the starts, by their case's characteristics ----------------------------------------------------------------

def age_names(ages: t.Sequence[int]) -> tuple[str, ...]:
    """The bands ``ages`` cut, youngest first: ``[45, 65]`` gives ``"under 45"``, ``"45 to 64"``, ``"65 and over"``."""
    ages = [int(a) for a in ages]
    return (f"under {ages[0]}", *(f"{a} to {b - 1}" for a, b in zip(ages, ages[1:])), f"{ages[-1]} and over")


def group_names(field: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """A grouping's groups, in the order they are given: the bands of ``ages``, or the names of ``groups`` and then
    ``others``."""
    if "ages" in field:
        return age_names(field["ages"])
    return (*field["groups"], *((field["others"],) if "others" in field else ()))


def _suits(value: t.Any, dtype) -> bool:
    if pd.api.types.is_bool_dtype(dtype):
        return isinstance(value, bool)
    if pd.api.types.is_numeric_dtype(dtype):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def check_columns(fields: t.Mapping[str, t.Mapping[str, t.Any]], columns: pd.DataFrame) -> None:
    """Refuse a grouping whose values are of another kind than its column's: such a value would match nobody.

    Parameters
    ----------
    fields : mapping
        The experiment's ``start_groups``: ``{grouping: {"column": ..., "groups": ..., "others": ...}}`` or
        ``{grouping: {"column": ..., "ages": ...}}``.
    columns : pandas.DataFrame
        The columns the groupings name, one row per person (``models.novelty.peers.covariates``).

    Raises
    ------
    ValueError
        A text value against a column of numbers, a number against one of true and false, and so on.
    """
    for name, field in fields.items():
        if "ages" in field:
            continue
        dtype = columns[field["column"]].dtype
        wrong = [v for values in field["groups"].values() for v in values if not _suits(v, dtype)]
        if wrong:
            raise ValueError(f"start_groups {name!r}: the values {wrong} are not of the kind of the participants column "
                             f"{field['column']!r} ({dtype}), so they would match nobody")


def unheld_values(fields: t.Mapping[str, t.Mapping[str, t.Any]], columns: pd.DataFrame) -> dict[str, list[t.Any]]:
    """Each grouping's named values that nobody of ``columns`` holds, the groupings without one left out: a value
    misspelt leaves its group empty, and this says so before the group is read."""
    out = {}
    for name, field in fields.items():
        if "ages" in field:
            continue
        held = columns[field["column"]].dropna()
        lost = [v for values in field["groups"].values() for v in values if not bool((held == v).any())]
        if lost:
            out[name] = lost
    return out


def of_starts(starts: pd.DataFrame, columns: pd.DataFrame,
              fields: t.Mapping[str, t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """Each start's group in every grouping, by its case (module docstring).

    Parameters
    ----------
    starts : pandas.DataFrame
        ``participant_id`` and ``anchor``, the day the start was recorded, one row per scored start
        (``Layout.starts``).
    columns : pandas.DataFrame
        ``participant_id`` and the columns the groupings name, one row per person, every case among them.
    fields : mapping
        The experiment's ``start_groups`` (:func:`check_columns`).

    Returns
    -------
    pandas.DataFrame
        One row per start, in ``starts``' order, and one categorical column per grouping, its categories
        :func:`group_names`; missing where the start is in no group.

    Raises
    ------
    ValueError
        A case without a row in ``columns``, or with more than one.
    """
    ids = columns[_PID].astype(str)
    if ids.duplicated().any():
        raise ValueError("the starts' groups read one row of characteristics per person, and some people have several")
    at = pd.Index(ids).get_indexer(starts[_PID].astype(str))
    if (at < 0).any():
        raise ValueError(f"{int(pd.Series(starts[_PID].astype(str))[at < 0].nunique())} cases have no row of "
                         "characteristics: their starts cannot be placed in a group")
    out = {}
    for name, field in fields.items():
        names = group_names(field)
        values = columns[field["column"]].iloc[at].reset_index(drop=True)
        if "ages" in field:
            year = pd.DatetimeIndex(starts["anchor"]).year.to_numpy(dtype="float64")
            code = bands.band_of(year - values.to_numpy(dtype="float64", na_value=np.nan),
                                 np.asarray(field["ages"], dtype="float64"))
        else:
            code = np.full(len(starts), names.index(field["others"]) if "others" in field else -1, dtype="int64")
            for k, wanted in enumerate(field["groups"].values()):
                code[values.isin(wanted).fillna(False).to_numpy(dtype=bool)] = k
        out[name] = pd.Categorical.from_codes(code, categories=list(names), ordered=True)
    return pd.DataFrame(out, index=pd.RangeIndex(len(starts)))


# --- the controls, by their care ----------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ControlGroups:
    """What :func:`of_pairs` gives, a categorical column per characteristic in both frames.

    Attributes
    ----------
    pairs : pandas.DataFrame
        One row per pair of the layout (``Layout.pairs``): the group of its pseudo-episode.
    people : pandas.DataFrame
        One row per person of the layout: a control's group, by their earliest pseudo-episode; missing for everyone
        with no pseudo-episode on the set read.
    says : dict
        Each ``thirds`` characteristic's cut points in words, by group.
    """

    pairs: pd.DataFrame
    people: pd.DataFrame
    says: dict[str, dict[str, str]]


def of_pairs(layout: Layout, care: pd.DataFrame, rules: t.Mapping[str, str]) -> ControlGroups:
    """Each pseudo-episode's group and each control's, by a table of care (module docstring).

    Parameters
    ----------
    layout : Layout
        The set read, its pairs placed (``Layout.with_pairs``).
    care : pandas.DataFrame
        The table of care: ``set_id``, ``participant_id`` (the control) and the characteristics' columns, one row per
        matched set and control. Rows of sets not placed on this layout are not read.
    rules : mapping
        ``{column: "yes_no" or "thirds"}``: the characteristics read, and by which rule.

    Raises
    ------
    ValueError
        No pair placed; a rule that is neither; a column the table lacks, or of another kind than its rule reads; two
        rows of one set and control; a pair without a row, or with a missing value: a control whose care is not known
        is never counted as one without it.
    """
    pairs = layout.pairs
    if pairs is None or not len(pairs):
        raise ValueError("no start holds a placed control on this set: there is no pseudo-episode to place by care")
    unknown = {c: r for c, r in rules.items() if r not in CARE_RULES}
    if not rules or unknown:
        raise ValueError(f"each characteristic is read by one of {list(CARE_RULES)}, got {dict(rules)}")
    lacking = [c for c in ("set_id", _PID, *rules) if c not in care.columns]
    if lacking:
        raise ValueError(f"the table of care lacks the column(s) {lacking}")
    key = pd.MultiIndex.from_arrays([care["set_id"].to_numpy(dtype="int64"), care[_PID].astype(str)])
    if key.has_duplicates:
        raise ValueError("the table of care holds two rows of one matched set and control")
    at = key.get_indexer(pd.MultiIndex.from_arrays(
        [pairs.set_id, np.asarray(layout.people.astype(str))[pairs.control]]))
    if (at < 0).any():
        raise ValueError(f"{int((at < 0).sum())} placed pairs have no row in the table of care")
    # A control's earliest pseudo-episode: the pair of the earliest recorded start among those they serve here.
    record = pd.DatetimeIndex(layout.starts["anchor"]).asi8[pairs.start]
    order = np.lexsort((pairs.set_id, record, pairs.control))
    served, first = np.unique(pairs.control[order], return_index=True)
    earliest = order[first]
    of_pair, of_person, says = {}, {}, {}
    for column, rule in rules.items():
        values = care[column].iloc[at].reset_index(drop=True)
        if values.isna().any():
            raise ValueError(f"the table of care has no {column!r} for {int(values.isna().sum())} placed pairs")
        if (rule == "yes_no") != pd.api.types.is_bool_dtype(values.dtype) or (
                rule == "thirds" and not pd.api.types.is_numeric_dtype(values.dtype)):
            raise ValueError(f"the table of care's {column!r} is {values.dtype}: yes_no reads true and false, thirds a "
                             "number")
        if rule == "yes_no":
            names, code = (YES, NO), np.where(values.to_numpy(dtype=bool), 0, 1)
        else:
            names = THIRDS
            cuts = bands.cut_points(values.to_numpy(dtype="float64"), len(THIRDS))
            code = bands.band_of(values.to_numpy(dtype="float64"), cuts)
            low, high = (f"{c:g}" for c in cuts)
            says[column] = dict(zip(THIRDS, (f"below {low}", f"{low} to below {high}", f"{high} or more")))
        person = np.full(layout.n_people, -1, dtype="int64")
        person[served] = code[earliest]
        of_pair[column] = pd.Categorical.from_codes(code, categories=list(names), ordered=True)
        of_person[column] = pd.Categorical.from_codes(person, categories=list(names), ordered=True)
    return ControlGroups(pairs=pd.DataFrame(of_pair), people=pd.DataFrame(of_person), says=says)
