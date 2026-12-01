"""The units table: every span a model is fitted and scored on, with its target.

A **unit** is a span of whole days, ``[window_start, window_end)``, of one
participant, inside one coverage block (a run of recorded days with no hole
wider than the gap budget). Building the table takes four steps, each pure:

1. **The grid** (:func:`unit_grid`): every place a unit can go, from the
   coverage table alone -- blocks for the gap budget, the stride restarting at
   each block's first day, units clipped to the block's complete days. It is
   ``classical.place_windows_from_coverage``, the definition the classical
   feature sweep places its windows by, so the units and a feature store at the
   same settings hold the same windows. No feature and no epoch is read, so any
   *L* works.
2. **Label facts** per unit: facts, never a class. A span-mode labelling is
   joined on the label timeline (``labeling.label_facts``); a session-mode one
   attaches each unit its own session's row (:func:`session_facts`).
3. **The target rule** (``targets``) turns facts into a class or excludes the
   unit. A state in no class of the spec is excluded, never a negative.
4. **The split**: the unit's outer fold, whether its participant is in the
   representative subsample, and -- when the spec reads matched sets -- the set
   and role, each unit restricted to the dates its set gives it.

The table is **never written** (labels are joined, never stored). It is a
cheap join rebuilt per experiment; its hash (:func:`units_hash`) and its counts
per class per fold (:func:`class_counts`) are what an experiment records.
**Every eligible unit is listed**: windows per person are sampled when fitting,
never here, since prediction uses every unit.

Columns, by role
----------------
A units table is **observation columns** -- the same for every task -- then the
**target columns** of the task's target kind:

- :data:`OBSERVATION_COLUMNS`: ``participant_id``; ``session_id`` (the session
  of the unit's coverage block, ``<NA>`` where the store records none, as on
  AoU; never part of a key); ``window_start``/``window_end`` (midnight,
  half-open); ``outer_fold`` (from the split's ``task_fold``);
  ``representative`` (``False`` throughout without a representative
  subsample); ``set_id`` and ``role`` (``case``/``control``) in the matched
  analysis, ``<NA>`` otherwise. When the split carries **task sets**,
  ``task_set`` (:data:`TASK_SET_COLUMN`; ``task_fit``, ``task_select`` or
  ``task_evaluate``) follows ``outer_fold`` (:func:`units_columns` with
  ``subsets=True``); without them the column is absent, never null, so no
  existing table or hash changes.
- :data:`TARGET_COLUMNS` per target kind (``models.schema.TARGET_COLUMNS``,
  re-exported). ``classes``: ``label_state`` (the state every day of the unit
  carries) and ``target`` (the class name). ``value``: ``target_value``, the
  number the unit is compared with. :data:`RESERVED_TARGET_COLUMNS` fixes the
  name of the kind not built: ``order`` (``target_rank``).

:func:`units_hash` hashes the observation columns and the task's own kind's
target columns, with their names, so adding a kind later never moves an
existing task's hash; **an existing kind's list never grows without an
identity move** (a test lists them). ``task_set`` is hashed when present,
so the units -- and every fit run and experiment over them -- move once, when
their split gains subsets, and only then. The split is also what lets a
prediction be handed the observation columns only.

Key: (``participant_id``, ``window_start``, ``window_end``), plus ``set_id`` when
matched: a control drawn into two sets gives its units once per set, each
restricted to that set's dates.

One class per scoring key
-------------------------
The task's ``level`` names the rows scored once (``models.schema.scoring_key``):
a person at ``participant``, a session at ``session``, an occasion at
``occasion``. Every unit of one such
group must carry one class, since its score is compared with one target
(:func:`build_units` refuses a spec that breaks it, :func:`assert_units` checks
it). The participant stays the cross-validation group at every level: one
outer fold per person (``models.schema.CV_GROUP_KEY``).

Session-mode labellings
-----------------------
A session-mode label file gives one state per recording session:
the study asserted it of the whole session, so every unit of that session
carries it, and no date is claimed. :func:`build_units` joins each unit's
``session_id`` (a unit never spans two sessions) to the file's rows on
``(participant_id, session_id)``; a unit whose session has no row gives no
unit. The attachment implies one state covering the whole unit
(:data:`SESSION_FACTS`), and the spec's target rule is applied to those facts
unchanged, so ``whole_unit_in_one_state`` keeps its meaning; a rule reading a
fact the attachment does not imply is refused. A label naming a session the
coverage table does not hold is counted in a warning, and refused when none
matches (a label names a canonical session, never a visit code). A store
whose coverage records no session cannot take session labels at all.

Occasions
---------
A session-mode file may also group its sessions into **occasions**
(``labeling.LABEL_FILE_OCCASION_COLUMNS``): a study's
assessment (a visit) recorded as one or more sessions, the rows of one occasion
carrying one state. The units table gains **no column** for it, so no
``units_hash`` moves: the occasion is reached through the unit's
``session_id``, by the file's session -> occasion map (:func:`occasion_map`).
At ``level`` ``occasion`` the one-class rule, the report-group rule, the gate
and the counts group units through that map (:func:`with_occasions`); the
scored rows carry the unit's ``occasion_id`` whenever the file holds one.

Matched sets
------------
A matched-sets file row gives a member and the period its set compares, both
days included (``splits.MATCHED_SET_COLUMNS``). A trait set compares the days of
that period on which the case holds a span of ``case_state`` and the control a
control state (the dataset-root contract). So a member's units lie wholly within
the period and, for the case, are units of ``case_state``; for a control, units
of the spec's other class lying wholly on its case's ``case_state`` days. The
days between two of a case's spans belong to neither side.
Only the sets whose ``case_state`` is one
of the positive class's states are read; a variant label file reads its primary
file's sets (``sets_labelling``). In a matched table every member takes its
case's ``representative`` flag: the representative subsample of a matched
analysis is the sets of its representative cases.
"""

from __future__ import annotations

import hashlib
import json
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema as models_schema
from riseup.models.tasks import presets
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import targets
from riseup.preprocessing import labeling, schema
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing import classical

__all__ = [
    "OBSERVATION_COLUMNS",
    "RESERVED_TARGET_COLUMNS",
    "RESPECT_SESSIONS",
    "SESSION_FACTS",
    "TASK_SET_COLUMN",
    "SUBSET_DTYPE",
    "TARGET_COLUMNS",
    "UNITS_COLUMNS",
    "UNITS_DTYPES",
    "UnitsRefused",
    "constant_value_parts",
    "observation_grid",
    "session_value_facts",
    "units_dtypes",
    "value_counts",
    "assert_units",
    "assert_state_units",
    "build_units",
    "COLD",
    "HOT",
    "STATE_PEOPLE_COLUMNS",
    "STATE_UNIT_COLUMNS",
    "STATE_UNIT_DTYPES",
    "cold_spans",
    "state_counts",
    "state_people",
    "state_runs",
    "state_starts",
    "state_units",
    "state_units_hash",
    "class_counts",
    "clip_labels_to_recordings",
    "common_dates",
    "mixed_participants",
    "matched_task_name",
    "held_words",
    "people_in_several_states",
    "several_states_warning",
    "SEVERAL_STATES_SHOWN",
    "observation_hash",
    "occasion_map",
    "representative_flags",
    "session_facts",
    "unit_grid",
    "unit_states",
    "unlabelled_units",
    "units_hash",
    "target_columns_in",
    "units_columns",
    "units_key",
    "with_occasions",
]

#: The observation columns, in order: the same for every task (module docstring).
OBSERVATION_COLUMNS: list[str] = [
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    "window_start",
    "window_end",
    "outer_fold",
    "representative",
    "set_id",
    "role",
]

#: The target columns of each built target kind, in order: ``models.schema.TARGET_COLUMNS``,
#: the same object (one definition, shared with the scored rows). A list never grows
#: without an identity move: every task of the kind hashes it.
TARGET_COLUMNS: dict[str, list[str]] = models_schema.TARGET_COLUMNS

#: The target columns' names for the kinds not built: ``models.schema.RESERVED_TARGET_COLUMNS``,
#: the same object.
RESERVED_TARGET_COLUMNS: dict[str, list[str]] = models_schema.RESERVED_TARGET_COLUMNS


def target_columns_in(frame: pd.DataFrame) -> list[str]:
    """The target columns, of any kind built or reserved, that ``frame`` carries, in its order.

    What a predicted unit must never carry: ``fit.fit``,
    ``data.tabular.assemble`` and the array path refuse a frame for which this
    is not empty.
    """
    every = {c for columns in (*TARGET_COLUMNS.values(), *RESERVED_TARGET_COLUMNS.values()) for c in columns}
    return [c for c in frame.columns if c in every]


#: The optional observation column: each unit's task set (``splits.TASK_SET_COLUMN``), present
#: exactly when the task's split carries task sets, right after ``outer_fold``.
TASK_SET_COLUMN: str = split_rules.TASK_SET_COLUMN


def units_columns(target_kind: str, *, subsets: bool = False) -> list[str]:
    """A units table's columns for ``target_kind``: :data:`OBSERVATION_COLUMNS`, then its target columns.

    With ``subsets``, :data:`TASK_SET_COLUMN` follows ``outer_fold``.

    Raises
    ------
    ValueError
        A kind not built (a reserved one says so).
    """
    if target_kind not in TARGET_COLUMNS:
        reserved = " (reserved, not built)" if target_kind in RESERVED_TARGET_COLUMNS else ""
        raise ValueError(f"unknown target kind {target_kind!r}{reserved}; built: {list(TARGET_COLUMNS)}")
    observation = list(OBSERVATION_COLUMNS)
    if subsets:
        observation.insert(observation.index("outer_fold") + 1, TASK_SET_COLUMN)
    return observation + TARGET_COLUMNS[target_kind]


#: The units table's columns for the ``classes`` kind, the one built.
UNITS_COLUMNS: list[str] = units_columns("classes")

#: Their dtypes.
UNITS_DTYPES: dict[str, str] = {
    schema.PARTICIPANT_ID_COLUMN: schema.ID_DTYPE,
    schema.SESSION_COLUMN: schema.ID_DTYPE,
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    "outer_fold": "Int64",
    "representative": "boolean",
    "set_id": "Int64",
    "role": "string",
    "label_state": "string",
    "target": "string",
}

#: The dtype of :data:`TASK_SET_COLUMN`, when a units table carries it.
SUBSET_DTYPE: str = "string"


def units_dtypes(target_kind: str, *, subsets: bool = False) -> dict[str, str]:
    """The dtypes of :func:`units_columns` (``target_kind``, ``subsets``), in that order.

    The observation columns' are :data:`UNITS_DTYPES`'; the target columns' are
    the scored rows' (``models.schema.scored_row_dtypes``), the one definition
    of each target column's dtype (``target_value`` is ``float64``).
    """
    targets_of = models_schema.scored_row_dtypes(target_kind)
    return {c: (SUBSET_DTYPE if c == TASK_SET_COLUMN else UNITS_DTYPES[c] if c in UNITS_DTYPES else targets_of[c])
            for c in units_columns(target_kind, subsets=subsets)}

#: The value column of a session-mode value label file (``labeling.LABEL_FILE_VALUE_SESSION_COLUMNS``):
#: ``preprocessing.schema.LABEL_VALUE_COLUMN``, the one definition.
_LABEL_VALUE: str = schema.LABEL_VALUE_COLUMN

_UNMATCHED_KEY = list(models_schema.UNIT_KEY)
_ONE_DAY = pd.Timedelta(1, "D")

#: A unit never spans two sessions (``unit_grid``): a rule, not a setting.
RESPECT_SESSIONS: bool = True

#: The label facts a session-mode row implies for every unit of its session, and
#: their values: one state (``n_states_in_window`` 1) covering every day
#: (``dominant_state_fraction`` 1.0), that state being the row's.
SESSION_FACTS: tuple[str, ...] = ("n_states_in_window", "dominant_state", "dominant_state_fraction")

#: The observation columns that are never null.
_REQUIRED_OBSERVATIONS = [schema.PARTICIPANT_ID_COLUMN, "window_start", "window_end", "outer_fold", "representative"]


class UnitsRefused(ValueError):
    """The units cannot be built as the spec asks; the message says why, with counts."""


def units_key(matched: bool) -> list[str]:
    """The units table's key: (``participant_id``, ``window_start``, ``window_end``), plus ``set_id`` when matched."""
    return _UNMATCHED_KEY + (["set_id"] if matched else [])


def occasion_map(label_rows: pd.DataFrame) -> pd.DataFrame | None:
    """A label file's session -> occasion map: ``participant_id``, ``session_id``, ``occasion_id``; ``None`` without one.

    One row per labelled session (the file's key), every column
    ``schema.ID_DTYPE``. ``None`` for a file without ``occasion_id``
    (``labeling.carries_occasions``), in either mode. Kept beside the units
    (``tasks.support.TaskUnits.occasions``), never in them.
    """
    if not labeling.carries_occasions(label_rows):
        return None
    columns = [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, schema.OCCASION_COLUMN]
    return (label_rows[columns].astype({c: schema.ID_DTYPE for c in columns})
            .drop_duplicates(columns[:2]).reset_index(drop=True))


def with_occasions(units: pd.DataFrame, occasions: pd.DataFrame | None) -> pd.DataFrame:
    """``units`` with ``occasion_id`` appended, joined through ``session_id`` (:func:`occasion_map`).

    ``<NA>`` for a unit whose session the map does not hold, and throughout when
    ``occasions`` is ``None``. A copy, never a units table (it fails
    :func:`assert_units`): the frame the scoring-key rules group and the scored
    rows are built from.
    """
    pid, session, occasion = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, schema.OCCASION_COLUMN
    out = units.drop(columns=[occasion], errors="ignore").copy()
    if occasions is None or out.empty:
        out[occasion] = pd.array([pd.NA] * len(out), dtype=schema.ID_DTYPE)
        return out
    keys = out[[pid, session]].astype(schema.ID_DTYPE).reset_index(drop=True)
    joined = keys.merge(occasions[[pid, session, occasion]], on=[pid, session], how="left", validate="many_to_one")
    out[occasion] = pd.array(joined[occasion].astype(schema.ID_DTYPE).to_numpy(), dtype=schema.ID_DTYPE)
    return out


def _scoring_frame(units: pd.DataFrame, level: str, occasions: pd.DataFrame | None) -> pd.DataFrame:
    """The frame :func:`models.schema.scoring_key` (``level``) can group: ``units``, with occasions at ``occasion``."""
    if level != "occasion":
        return units
    if occasions is None:
        raise ValueError("level 'occasion' groups units through the label file's session -> occasion map; "
                         "pass occasions (occasion_map of the label rows)")
    return with_occasions(units, occasions)


def matched_task_name(task: str) -> str:
    """The ``task`` value a matched-sets file gives this preset's sets (``presets.Preset.matched_sets_task``).

    Raises
    ------
    KeyError
        An unknown preset.
    ValueError
        A preset that reads no matched sets.
    """
    name = presets.get(task).matched_sets_task
    if name is None:
        raise ValueError(f"the {task!r} preset reads no matched sets")
    return name


def _torn_classes(units: pd.DataFrame, level: str) -> dict[tuple[str, ...], int]:
    """The scoring-key groups (``models.schema.scoring_key(level)``) holding units of two classes or more.

    The one definition of the one-class rule, read by :func:`build_units` and
    :func:`assert_units`: each colliding combination of classes, sorted, with
    how many groups hold it. A null ``session_id`` is one unnamed session, as it
    is for a coverage block.
    """
    if units.empty:
        return {}
    key = models_schema.scoring_key(level)
    # A unit kept without a target (a preset keeping every window) holds no class.
    frame = units.loc[units["target"].notna().to_numpy(dtype=bool), key + ["target"]].astype({c: "string" for c in key})
    frame[key] = frame[key].fillna("\x00none")
    held = frame.groupby(key, observed=True)["target"].agg(lambda t: tuple(sorted(set(t.astype(str)))))
    torn = held[held.map(len) > 1]
    return {combo: int(n) for combo, n in torn.value_counts().sort_index().items()}


def mixed_participants(units: pd.DataFrame) -> pd.Index:
    """The participants holding units of two classes or more: the one definition of a *mixed participant*.

    Read from the units' ``target``, so after the spec's class mapping: a unit
    whose state is in no class is no unit, and does not count.
    """
    if units.empty:
        return pd.Index([], dtype="string", name=schema.PARTICIPANT_ID_COLUMN)
    held = units.groupby(units[schema.PARTICIPANT_ID_COLUMN].astype(str), observed=True)["target"].nunique()
    return pd.Index(sorted(held.index[held > 1]), dtype="string", name=schema.PARTICIPANT_ID_COLUMN)


#: How many ids a console prints of the people in several states: a capped sample, since a
#: console prints summaries and capped samples, never every id; the experiment record and
#: the dashboard hold the full list.
SEVERAL_STATES_SHOWN: int = 10


def people_in_several_states(units: pd.DataFrame, *, level: str, target_kind: str) -> pd.DataFrame:
    """The people whose target varies across their scored units: one row each, sorted by id.

    A person may hold more than one class (a class task, a clustering's own
    labelling) or more than one value (a value task) across the units of a
    task scored per recording or visit. The split is by person, so nobody is ever fitted and
    scored in one round; such people are **kept, with a warning**
    (:func:`several_states_warning`), and RISE UP never chooses who goes in.
    A person's classes are read from ``target``, so after the class mapping
    (states in no class do not count), as :func:`mixed_participants` defines a
    mixed participant; a value from ``target_value``.

    ``units`` must carry ``level``'s key columns (``occasion_id`` at
    ``occasion``: :func:`with_occasions`).

    Returns
    -------
    pandas.DataFrame
        ``participant_id``, ``n_keys`` (how many recordings or visits of theirs
        are scored: their scoring keys at ``level``) and ``held`` (their
        classes, sorted, or their distinct values, ascending, as a tuple).
        Empty for a task with no target, and when nobody varies.
    """
    columns = [schema.PARTICIPANT_ID_COLUMN, "n_keys", "held"]
    target = {"classes": "target", "value": "target_value"}.get(target_kind)
    if target is None or units.empty or target not in units.columns:
        return pd.DataFrame(columns=columns)
    key = models_schema.scoring_key(level)
    frame = units.loc[units[target].notna().to_numpy(dtype=bool), key + [target]].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame[key] = frame[key].astype("string").fillna("\x00none")
    people = frame[schema.PARTICIPANT_ID_COLUMN].astype(str)
    held = frame.groupby(people.to_numpy(), observed=True)[target].agg(
        lambda v: tuple(sorted(set(v.astype(str)))) if target_kind == "classes"
        else tuple(sorted(set(v.astype("float64").tolist()))))
    varying = held[held.map(len) > 1]
    if varying.empty:
        return pd.DataFrame(columns=columns)
    n_keys = frame.drop_duplicates(key).groupby(people.to_numpy()[~frame.duplicated(key).to_numpy()],
                                                 observed=True).size()
    out = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: varying.index.astype(str),
                        "n_keys": n_keys.reindex(varying.index).astype(int).to_numpy(),
                        "held": list(varying.to_numpy())})
    return out.sort_values(schema.PARTICIPANT_ID_COLUMN, kind="stable").reset_index(drop=True)


def held_words(held: t.Sequence, target_kind: str) -> str:
    """One person's ``held`` (:func:`people_in_several_states`) in words: classes joined by "and", values by
    commas (``%g``). Shared by the warning and the console's list (``riseup.run.experiment``)."""
    if target_kind == "classes":
        return " and ".join(str(h) for h in held)
    return ", ".join(f"{float(v):g}" for v in held)


def several_states_warning(people: pd.DataFrame, *, n_people: int, labelling: str | None, target_kind: str,
                           level: str, listed: str = "below", count: t.Callable[[int], str] | None = None) -> str:
    """The warning about the people in several states (:func:`people_in_several_states`): the one wording.

    It speaks the dashboard's words (label, group, number, recording session,
    visit, split; a group is only ever what a classification tells apart). Used
    by the console at planning, the experiment record and the dashboard, each
    saying where the full list is (``listed``: ``"below"`` on a page; the
    record's place in a console). A person's classes are called their groups,
    and a value task's values their numbers; a scored unit is a visit at
    ``level`` ``"occasion"`` and a recording session otherwise; with no
    ``labelling`` the file is "the label file". ``n_people`` is how many people
    the analysis holds; ``count`` formats a count (exact by default).

    It says three things, in this order: the results are still valid, since
    the split is by person (:func:`people_in_several_states`), so no model is
    scored on someone it learnt from; what keeping them means, each unit a
    separate case; and how to have one per person instead. The record keeps the
    warning outside its identity, so rewording it moves no id.
    Empty when nobody is in several states.
    """
    if people is None or not len(people):
        return ""
    count = count or (lambda k: f"{int(k):,}")
    n = int(len(people))
    first = people.iloc[0]
    name = f"`{labelling}`" if labelling else "the label file"
    case, cases = ("visit", "visits") if level == "occasion" else ("recording session", "recording sessions")
    noun = "number" if target_kind == "value" else "group"
    if target_kind == "value":
        holds = f"have {cases} with different numbers in {name}"
    else:
        holds = f"have {cases} in more than one group of {name}"
    example = f"{first[schema.PARTICIPANT_ID_COLUMN]}: {held_words(first['held'], target_kind)}"
    return (
        f"{count(n)} of the {count(n_people)} people in this analysis {holds} (for example {example}). They are "
        f"kept, and the results are still valid: a person's {cases} always stay together in the split, so no model "
        "is evaluated on someone it learnt from.\n\n"
        f"Each {case} is treated as a separate case, so the results mix differences between people with changes "
        f"within a person over time, and a person with more {cases} counts for more.\n\n"
        f"To have one {noun} per person, keep one {case} each (the first, for example) by a rule of your own, and "
        f"make a label file without the others. All {count(n)} people and their {noun}s are listed {listed}."
    )


def _torn(units: pd.DataFrame, level: str) -> int:
    """How many scoring-key groups hold units of two classes (:func:`_torn_classes`)."""
    return int(sum(_torn_classes(units, level).values()))


def _split_by_report_groups(units: pd.DataFrame, level: str,
                            report_groups: tuple[tuple[str, tuple[str, ...]], ...]) -> dict[str, int]:
    """Per report group, how many scoring-key groups hold states both inside and outside it.

    A report group's stratum keeps a group's units of its states and drops the
    rest of that class, so a group whose states it splits would be scored on
    part of its units there -- and a reduced row carries one ``label_state``
    (``experiments.pipeline._row_reducer``, ``models.experiment.scored_rows_for_round``),
    which could put the whole group on the wrong side.
    """
    if units.empty or not report_groups:
        return {}
    key = models_schema.scoring_key(level)
    frame = units[key + ["label_state"]].astype({c: "string" for c in key})
    frame[key] = frame[key].fillna("\x00none")
    out = {}
    for name, states in report_groups:
        inside = frame["label_state"].astype(str).isin(set(states))
        share = inside.groupby([frame[c] for c in key], observed=True).agg(["any", "all"])
        n = int((share["any"] & ~share["all"]).sum())
        if n:
            out[name] = n
    return out


def unit_grid(coverage: pd.DataFrame, unit: task_spec.UnitSpec, *, deployment_regime: str | None) -> pd.DataFrame:
    """Every place a unit can go: ``participant_id``, ``session_id``, ``window_start``, ``window_end``.

    **A unit never spans two sessions**: a coverage block ends where a session
    does, whatever the gap budget. On a continuous root with one session per
    person (AoU) this changes nothing; on an episodic one it is the only reading
    the package allows. A feature store records the same setting in its
    ``config.json``, so a store swept otherwise is refused rather than mismatched.

    Parameters
    ----------
    coverage : pandas.DataFrame
        A canonical coverage table (``schema.COVERAGE_COLUMNS``) at the unit's
        resolution, any number of participants.
    unit : UnitSpec
        *L*, step and gap budget.
    deployment_regime : str or None
        The root's ``DeploymentRegime``.

    Returns
    -------
    pandas.DataFrame
        ``classical.PLACED_WINDOW_COLUMNS``: each unit with its coverage
        block's ``session_id`` (``<NA>`` where the store records none).

    Raises
    ------
    UnitsRefused
        A coverage table of another resolution, or of several.
    """
    if not coverage.empty:
        found = sorted(int(x) for x in coverage["epoch_length_s"].dropna().unique())
        if found != [unit.epoch_length_s]:
            raise UnitsRefused(
                f"the coverage table holds epoch_length_s {found}, and the unit asks for "
                f"{unit.epoch_length_s} s: one resolution per grid"
            )
    return classical.place_windows_from_coverage(
        coverage,
        length=unit.length,
        step_size=unit.step_size,
        max_gap_days=unit.max_gap_days,
        respect_sessions=RESPECT_SESSIONS,
        deployment_regime=deployment_regime,
    )


def observation_grid(
    coverage: pd.DataFrame, unit: task_spec.UnitSpec, *, participant_ids: t.Iterable[str] | None,
    deployment_regime: str | None,
) -> pd.DataFrame:
    """The observation grid: every unit of the given people, from coverage alone.

    The one function every units table starts from -- a task's
    (:func:`build_units`, ``pretrain_held_out`` people only) and an application's
    (``models.apply.application_units``, every person of a root) -- before any
    target is joined: :func:`unit_grid` over the coverage rows of
    ``participant_ids`` (every row when ``None``).

    Returns
    -------
    pandas.DataFrame
        ``classical.PLACED_WINDOW_COLUMNS`` (:func:`unit_grid`).
    """
    if participant_ids is not None:
        ids = pd.Index(pd.Index(list(participant_ids)).astype(str))
        mine = coverage[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(ids).to_numpy(dtype=bool)
        if not mine.all():  # a table read for these people already is placed as it is, not copied whole
            coverage = coverage.loc[mine]
    return unit_grid(coverage, unit, deployment_regime=deployment_regime)


def unlabelled_units(grid: pd.DataFrame, *, task_folds: pd.Series | None = None,
                     task_sets: pd.Series | None = None) -> pd.DataFrame:
    """Units with no target: the observation columns of every unit of ``grid`` (the label-free unit build).

    The one definition of a units table built **without a label file**:
    a kept model's application
    (``models.apply.application_units``, every person of the target root, no
    split) and a clustering task with no labelling (``labelling: null``;
    :func:`build_units`) both call it. ``outer_fold`` is each unit's
    participant's ``task_fold`` from ``task_folds`` (null without, or for a
    split without parts); ``representative`` is ``False`` (no representative
    sample is read without a label file); ``set_id`` and ``role`` are null;
    ``task_set`` follows ``outer_fold`` when ``task_sets`` is given
    (:data:`TASK_SET_COLUMN`). Rows are sorted by the unit key.

    Parameters
    ----------
    grid : pandas.DataFrame
        :func:`observation_grid` output: ``participant_id``, ``session_id``,
        ``window_start``, ``window_end``.
    task_folds : pandas.Series, optional
        ``task_fold`` per participant (``FrozenSplit.task_folds``).
    task_sets : pandas.Series, optional
        ``task_set`` per participant (``FrozenSplit.task_sets``).

    Returns
    -------
    pandas.DataFrame
        :data:`OBSERVATION_COLUMNS` (``units_columns("none")``), with
        :data:`TASK_SET_COLUMN` when ``task_sets`` is given.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    grid = grid.reset_index(drop=True)
    units = pd.DataFrame({
        pid: grid[pid].astype(schema.ID_DTYPE),
        schema.SESSION_COLUMN: grid[schema.SESSION_COLUMN].astype(schema.ID_DTYPE),
        "window_start": grid["window_start"].astype("datetime64[ns]"),
        "window_end": grid["window_end"].astype("datetime64[ns]"),
    })
    if task_folds is None:
        units["outer_fold"] = pd.array([pd.NA] * len(units), dtype="Int64")
    else:
        folds = task_folds.copy()
        folds.index = folds.index.astype(str)
        units["outer_fold"] = units[pid].astype(str).map(folds).astype("Int64")
    units["representative"] = pd.array([False] * len(units), dtype="boolean")
    units["set_id"] = pd.array([pd.NA] * len(units), dtype="Int64")
    units["role"] = pd.array([pd.NA] * len(units), dtype="string")
    units = units[OBSERVATION_COLUMNS].sort_values(_UNMATCHED_KEY, kind="stable").reset_index(drop=True)
    return _with_subsets(units, task_sets)


def unit_states(units: pd.DataFrame, label_rows: pd.DataFrame, *, mode: str) -> pd.Series:
    """Each unit's state in a label file read as a **grouping**, or ``<NA>``.

    A unit carries a state when every one of its days lies in that one state:
    the target rule ``targets.whole_unit_in_one_state`` with each state its own
    class, so a grouping reads its units as a task reads its classes. A
    session-mode file gives each unit its session's row (the study asserted
    it of the whole session); a span-mode one is joined on the label timeline,
    its spans cut to each person's units first (no day outside them can decide
    a unit). A unit carrying no state -- no row, a day unlabelled, two states
    -- is ``<NA>``. Pure.

    Parameters
    ----------
    units : pandas.DataFrame
        ``participant_id``, ``session_id``, ``window_start``, ``window_end``.
    label_rows : pandas.DataFrame
        A **state** label file's rows (``labels.Labelling.rows``).
    mode : {"span", "session"}
        The file's mode (``labels.Labelling.mode``).

    Returns
    -------
    pandas.Series
        ``string``, aligned to ``units``' rows.

    Raises
    ------
    ValueError
        A value file (a grouping partitions keys by state), or an unknown mode.
    """
    pid, session, state_col = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, schema.LABEL_STATE_COLUMN
    if state_col not in label_rows.columns:
        raise ValueError("a grouping is a state label file (label_state): a value file is no partition")
    grid = units[[pid, session, "window_start", "window_end"]].reset_index(drop=True)
    states = sorted(label_rows[state_col].dropna().astype(str).unique())
    identity = {name: name for name in states}
    empty = pd.Series(pd.array([pd.NA] * len(grid), dtype="string"), index=units.index)
    if grid.empty or label_rows.empty:
        return empty
    if mode == "session":
        rows = label_rows[[pid, session, state_col]].astype({pid: schema.ID_DTYPE, session: schema.ID_DTYPE,
                                                             state_col: "string"})
        keys = grid[[pid, session]].astype(schema.ID_DTYPE)
        state = keys.merge(rows.drop_duplicates([pid, session]), on=[pid, session], how="left")[state_col]
        held = state.notna().to_numpy(dtype=bool)
        facts = pd.DataFrame({
            "n_states_in_window": pd.array(np.where(held, 1, 0), dtype="Int64"),
            "dominant_state": state.astype("string").to_numpy(),
            "dominant_state_fraction": pd.array(np.where(held, 1.0, np.nan), dtype="Float64"),
        }, index=grid.index)
    elif mode == "span":
        extent = grid.assign(_pid=grid[pid].astype(str)).groupby("_pid").agg(
            date_min=("window_start", "min"), date_max=("window_end", "max"))
        cover = pd.DataFrame({pid: list(extent.index) * 2,
                              "date": list(extent["date_min"]) + list(extent["date_max"] - _ONE_DAY)})
        rows, _ = clip_labels_to_recordings(label_rows, cover)
        if rows.empty:
            return empty
        longest = int(((rows.groupby(pid, observed=True)["label_end"].max()
                        - rows.groupby(pid, observed=True)["label_start"].min()) / _ONE_DAY).max()) + 1
        timeline = labeling.build_label_timeline(rows, max_timeline_days=longest, mode="span")
        facts = labeling.label_facts(grid, timeline)
    else:
        raise ValueError(f"unknown label file mode {mode!r}; known: ['span', 'session']")
    out = targets.whole_unit_in_one_state(facts, identity)
    out.index = units.index
    return out.astype("string")


def session_value_facts(grid: pd.DataFrame, label_rows: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """Each unit's value facts under a session-mode value labelling: its own session's value, by join.

    The value form of :func:`session_facts` (``targets.VALUE_FACTS``): a unit of
    a labelled session lies in that session's one value (``n_values_in_window``
    1, ``value`` the row's ``label_value``); any other unit in none (0, ``NaN``).
    The refusals are :func:`session_facts`' (a store recording no session; no
    label row naming a recorded session, some unmatched counted in a warning).

    Parameters
    ----------
    grid, coverage
        As :func:`session_facts`.
    label_rows : pandas.DataFrame
        A session-mode value label file's rows (``participant_id``,
        ``session_id``, optionally ``occasion_id``, ``label_value``).
    """
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    if not coverage.empty and not coverage[session].notna().any():
        raise UnitsRefused(
            "this store records no recording sessions (its coverage table's session_id is empty), so a "
            "session-mode label file has nothing to attach to")
    if _LABEL_VALUE not in label_rows.columns:
        raise UnitsRefused(f"the label file carries no {_LABEL_VALUE!r} column: a value target reads a value file "
                           "(python -m riseup.run.labels --kind value)")
    matched = labeling.matched_session_labels(label_rows, coverage)
    try:
        labeling.report_unmatched_session_labels(label_rows, matched, what="the units",
                                                 stacklevel=4)
    except ValueError as error:
        raise UnitsRefused(str(error)) from None
    rows = label_rows.loc[matched, [pid, session, _LABEL_VALUE]].astype(
        {pid: schema.ID_DTYPE, session: schema.ID_DTYPE, _LABEL_VALUE: "float64"})
    keys = grid[[pid, session]].astype(schema.ID_DTYPE).reset_index(drop=True)
    value = keys.merge(rows, on=[pid, session], how="left", validate="many_to_one")[_LABEL_VALUE]
    held = value.notna().to_numpy(dtype=bool)
    return pd.DataFrame({
        "n_values_in_window": pd.array(np.where(held, 1, 0), dtype="Int64"),
        "value": value.to_numpy(dtype="float64"),
    }, index=grid.index)


def _empty_units(target_kind: str = "classes") -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in units_dtypes(target_kind).items()})


def _with_subsets(units: pd.DataFrame, task_sets: pd.Series | None) -> pd.DataFrame:
    """``units`` with each unit's task set after ``outer_fold``, read from its participant.

    Unchanged without subsets.
    """
    if task_sets is None:
        return units
    subsets = task_sets.copy()
    subsets.index = subsets.index.astype(str)
    out = units.copy()
    out[TASK_SET_COLUMN] = out[schema.PARTICIPANT_ID_COLUMN].astype(str).map(subsets).astype(SUBSET_DTYPE)
    columns = list(units.columns)
    columns.insert(columns.index("outer_fold") + 1, TASK_SET_COLUMN)
    return out[columns]


def _case_state_days(units: pd.DataFrame, cases: pd.DataFrame, label_rows: pd.DataFrame) -> np.ndarray:
    """For each unit of a set's control, whether every one of its days is a day of its case's ``case_state`` spans.

    ``units`` carries ``set_id``; ``cases`` maps ``set_id`` to the case's
    ``participant_id`` and ``case_state``. Spans of one participant never overlap
    (``labeling.assert_label_file``), so the days a unit shares with them add up.
    """
    spans = label_rows.rename(columns={schema.PARTICIPANT_ID_COLUMN: "case_id",
                                       schema.LABEL_STATE_COLUMN: "span_state"})
    spans = spans.assign(case_id=spans["case_id"].astype(str), span_state=spans["span_state"].astype(str))
    on_case = cases.merge(spans, left_on=["case_id", "case_state"], right_on=["case_id", "span_state"], how="inner")
    keyed = units[["set_id", "window_start", "window_end"]].reset_index(names="_row")
    joined = keyed.merge(on_case[["set_id", "label_start", "label_end"]], on="set_id", how="inner")
    start = joined[["window_start", "label_start"]].max(axis=1)
    end = pd.concat([joined["window_end"], joined["label_end"] + _ONE_DAY], axis=1).min(axis=1)
    joined["shared"] = ((end - start) / _ONE_DAY).clip(lower=0)
    shared = joined.groupby("_row")["shared"].sum().reindex(keyed["_row"], fill_value=0).to_numpy()
    length = ((units["window_end"] - units["window_start"]) / _ONE_DAY).to_numpy()
    return shared >= length


def _matched(units: pd.DataFrame, spec: task_spec.TaskSpec, matched_sets: pd.DataFrame,
             label_rows: pd.DataFrame, sets_labelling: str, chosen: pd.Series | None) -> pd.DataFrame:
    """Each member's units within its set's dates, on the days the set compares.

    A trait set compares the days of its period on which the case holds a span
    of ``case_state`` and the control a control state (the dataset-root
    contract). So a case keeps its units of ``case_state``, and a control its units
    of the other class lying wholly on its case's ``case_state`` days: the days
    between two of the case's spans belong to neither side.
    """
    task = matched_task_name(spec.task)
    sets = matched_sets.loc[
        (matched_sets["labelling"].astype(str) == sets_labelling).to_numpy(dtype=bool)
        & (matched_sets["task"].astype(str) == task).to_numpy(dtype=bool)
        & matched_sets["case_state"].astype(str).isin(spec.positive_states).to_numpy(dtype=bool)
    ]
    if sets.empty:
        raise UnitsRefused(
            f"the split's matched sets hold none for labelling {sets_labelling!r} and case state(s) "
            f"{list(spec.positive_states)}; drop 'matched' to run the unmatched analysis"
        )
    members = sets[["set_id", "role", "case_state", schema.PARTICIPANT_ID_COLUMN, "window_start", "window_end"]].rename(
        columns={"window_start": "set_start", "window_end": "set_last"})
    joined = units.drop(columns=["set_id", "role"]).merge(members, on=schema.PARTICIPANT_ID_COLUMN, how="inner")
    joined = joined.reset_index(drop=True)
    within = ((joined["window_start"] >= joined["set_start"])
              & (joined["window_end"] <= joined["set_last"] + _ONE_DAY)).to_numpy(dtype=bool)
    is_case = (joined["role"].astype(str) == "case").to_numpy(dtype=bool)
    case_side = (joined["label_state"].astype(str) == joined["case_state"].astype(str)).to_numpy(dtype=bool)
    cases = sets.loc[(sets["role"].astype(str) == "case").to_numpy(dtype=bool),
                     ["set_id", schema.PARTICIPANT_ID_COLUMN, "case_state"]]
    cases = cases.rename(columns={schema.PARTICIPANT_ID_COLUMN: "case_id"})
    cases = cases.assign(case_id=cases["case_id"].astype(str), case_state=cases["case_state"].astype(str))
    control_side = (joined["target"].astype(str) != spec.positive_class).to_numpy(dtype=bool)
    if (~is_case).any():
        on_case_days = np.zeros(len(joined), dtype=bool)
        controls = ~is_case & within & control_side
        on_case_days[controls] = _case_state_days(joined.loc[controls], cases, label_rows)
        control_side &= on_case_days
    own_side = np.where(is_case, case_side, control_side)
    kept = joined.loc[within & own_side].copy()
    kept["set_id"] = kept["set_id"].astype("Int64")
    kept["role"] = kept["role"].astype("string")
    # The representative subsample of a matched analysis is the sets of its cases,
    # so every member takes its case's flag.
    case_flag = cases.set_index("set_id")["case_id"].map(chosen).fillna(False) if chosen is not None else None
    kept["representative"] = (kept["set_id"].map(case_flag).fillna(False) if case_flag is not None
                              else False)
    return kept[UNITS_COLUMNS]


def common_dates(matched_units: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Each matched set trimmed to the range of dates every one of its members has units in.

    The **common-range rule**:
    a member's range runs from the start of its first unit in the set to
    the end of its last; a set's common range from the latest of its members'
    starts to the earliest of their ends. A unit is kept when it lies wholly
    inside its set's common range. So one short control trims every member of
    its set, the case included, and the case can no longer be scored on dates
    its controls lack.

    It is a **range**, not every common date: a hole inside a member's range
    (the days between a case's two spans, a control's days off its case's
    state) is not cut from the others, so a small residue of calendar
    difference remains. The trim reads coverage, never a score; it may cut a
    case's tail more often than its head. A member left with no unit drops from the set; the range is not
    recomputed without it (one pass, so the rule is one sentence).

    Pure; the scoring of the trimmed sets is the experiment's
    (``models.experiment``, the ``matched_common`` reading).

    Parameters
    ----------
    matched_units : pandas.DataFrame
        A matched units table (:data:`UNITS_COLUMNS`, ``set_id`` and ``role``
        set): a member once per set, each restricted to that set's dates.

    Returns
    -------
    (kept, counts) : tuple
        The kept units, in their order. ``counts``: ``units_dropped``,
        ``members_dropped`` ((set, member) pairs left with no unit),
        ``sets_dropped`` (sets that held their case and a control before and do
        not after), the same three before the trim (``units``, ``members``,
        ``sets``: sets with a case and a control), and ``n_participants`` (the
        distinct people of the table before the trim, the group every count
        describes: what an export step's floor is held to).
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    units = matched_units.reset_index(drop=True)
    if units.empty:
        zero = dict.fromkeys(("units_dropped", "members_dropped", "sets_dropped", "units", "members", "sets",
                              "n_participants"), 0)
        return units.copy(), zero
    member = units.groupby(["set_id", pid], observed=True)
    ranges = pd.DataFrame({"start": member["window_start"].min(), "end": member["window_end"].max()})
    by_set = ranges.groupby(level="set_id").agg(start=("start", "max"), end=("end", "min"))
    start = units["set_id"].map(by_set["start"])
    end = units["set_id"].map(by_set["end"])
    keep = ((units["window_start"] >= start) & (units["window_end"] <= end)).to_numpy(dtype=bool)
    kept = units.loc[keep].reset_index(drop=True)

    def scorable_sets(frame: pd.DataFrame) -> set:
        role = frame.groupby("set_id", observed=True)["role"]
        has_case = role.agg(lambda r: (r.astype(str) == "case").any())
        has_control = role.agg(lambda r: (r.astype(str) == "control").any())
        return set(has_case.index[has_case & has_control].tolist())

    members_before = units[["set_id", pid]].drop_duplicates()
    members_after = kept[["set_id", pid]].drop_duplicates()
    sets_before, sets_after = scorable_sets(units), scorable_sets(kept)
    counts = {
        "units_dropped": int((~keep).sum()),
        "members_dropped": int(len(members_before) - len(members_after)),
        "sets_dropped": int(len(sets_before - sets_after)),
        "units": int(len(units)),
        "members": int(len(members_before)),
        "sets": int(len(sets_before)),
        "n_participants": int(units[pid].astype(str).nunique()),
    }
    return kept, counts


def clip_labels_to_recordings(label_rows: pd.DataFrame, coverage: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Each participant's label spans cut to their own recording, first to last recorded day.

    Every unit lies inside a recording, and a target reads only the unit's own
    days, so a label day outside the recording can decide nothing. Cutting the
    spans there bounds the label timeline (one slot per participant-day) by the
    recording rather than by the label history: a mistyped year in a label date
    costs nothing, where uncut it would ask for decades of slots. Catching that
    typo is the label file's own check, when it is made.

    Returns
    -------
    tuple
        The cut rows (a span wholly outside the recording dropped, a participant
        with no recording dropped), and how many spans touched no recorded day.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    extent = coverage.assign(**{pid: coverage[pid].astype(str)}).groupby(pid)["date"].agg(["min", "max"])
    rows = label_rows.assign(_pid=label_rows[pid].astype(str))
    first = rows["_pid"].map(extent["min"])
    last = rows["_pid"].map(extent["max"])
    start = rows["label_start"].where(rows["label_start"] >= first, first)
    end = rows["label_end"].where(rows["label_end"] <= last, last)
    touches = (first.notna() & (start <= end)).to_numpy(dtype=bool)
    cut = rows.loc[touches].assign(label_start=start[touches], label_end=end[touches]).drop(columns="_pid")
    return cut.reset_index(drop=True), int((~touches).sum())


def session_facts(
    grid: pd.DataFrame, label_rows: pd.DataFrame, coverage: pd.DataFrame, *, target_rule: str,
) -> pd.DataFrame:
    """Each unit's label facts under a session-mode labelling: its own session's row, by join.

    Parameters
    ----------
    grid : pandas.DataFrame
        :func:`unit_grid` output (``participant_id``, ``session_id``,
        ``window_start``, ``window_end``).
    label_rows : pandas.DataFrame
        A session-mode label file's rows (``labeling.LABEL_FILE_SESSION_COLUMNS``,
        or the occasion form; ``occasion_id`` is not read here).
    coverage : pandas.DataFrame
        The coverage table the grid was placed on: which sessions are recorded.
    target_rule : str
        The spec's rule; refused when it reads a fact outside :data:`SESSION_FACTS`.

    Returns
    -------
    pandas.DataFrame
        :data:`SESSION_FACTS`, aligned to ``grid``'s index: a unit whose
        session has no row has ``n_states_in_window`` 0 and a null state.

    Raises
    ------
    UnitsRefused
        The coverage table records no session; no label row names a recorded
        session (some unmatched are counted in a warning); the rule reads a
        fact the attachment does not imply.
    """
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    if not coverage.empty and not coverage[session].notna().any():
        raise UnitsRefused(
            "this store records no recording sessions (its coverage table's session_id is empty), so a "
            "session-mode label file has nothing to attach to: label by span (labelling_mode 'span')")
    rule = targets.TARGET_RULES.get(target_rule)
    unread = sorted(set(rule.facts) - set(SESSION_FACTS)) if rule is not None else []
    if unread:
        raise UnitsRefused(
            f"target rule {target_rule!r} reads {unread}, which a session label does not imply: it states one "
            f"state for the whole session ({list(SESSION_FACTS)})")
    matched = labeling.matched_session_labels(label_rows, coverage)
    try:
        labeling.report_unmatched_session_labels(label_rows, matched, what="the units",
                                                 stacklevel=3)
    except ValueError as error:
        raise UnitsRefused(str(error)) from None
    rows = label_rows.loc[matched, [pid, session, schema.LABEL_STATE_COLUMN]].astype(
        {pid: schema.ID_DTYPE, session: schema.ID_DTYPE, schema.LABEL_STATE_COLUMN: "string"})
    keys = grid[[pid, session]].astype(schema.ID_DTYPE).reset_index(drop=True)
    state = keys.merge(rows, on=[pid, session], how="left")[schema.LABEL_STATE_COLUMN]
    held = state.notna().to_numpy(dtype=bool)
    return pd.DataFrame({
        "n_states_in_window": pd.array(np.where(held, 1, 0), dtype="Int64"),
        "dominant_state": state.astype("string").to_numpy(),
        "dominant_state_fraction": pd.array(np.where(held, 1.0, np.nan), dtype="Float64"),
    }, index=grid.index)


def build_units(
    spec: task_spec.TaskSpec,
    *,
    coverage: pd.DataFrame,
    label_rows: pd.DataFrame | None,
    task_folds: pd.Series,
    split_frame: pd.DataFrame,
    deployment_regime: str | None,
    matched_sets: pd.DataFrame | None = None,
    sets_labelling: str | None = None,
    task_sets: pd.Series | None = None,
    grid: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The units table of one task spec, from data already in memory.

    Parameters
    ----------
    spec : TaskSpec
    coverage : pandas.DataFrame
        The coverage table at ``spec.unit.epoch_length_s``. Participants outside
        ``pretrain_held_out`` are ignored.
    label_rows : pandas.DataFrame or None
        The label file's rows, every state: ``labeling.LABEL_FILE_COLUMNS``
        under ``labelling_mode`` ``span``, ``labeling.LABEL_FILE_SESSION_COLUMNS``
        or ``labeling.LABEL_FILE_OCCASION_COLUMNS`` under ``session`` (module
        docstring, "Session-mode labellings", "Occasions"). ``None`` for a task
        with no labelling (``spec.target_kind`` ``"none"``, a clustering task):
        its units are :func:`unlabelled_units` of
        the ``pretrain_held_out`` people's grid, every unit kept, since none has a target.
    task_folds : pandas.Series
        ``task_fold`` per ``pretrain_held_out`` participant, indexed by ``participant_id``
        (``FrozenSplit.task_folds``).
    split_frame : pandas.DataFrame
        The split file, for the representative column.
    deployment_regime : str or None
        The root's ``DeploymentRegime``.
    matched_sets : pandas.DataFrame, optional
        ``split_files.read_matched_sets`` output; required when ``spec.matched``.
    sets_labelling : str, optional
        Whose sets to read: ``spec.labelling`` when ``None``. A variant label
        file (a variant of a primary labelling) has no sets of its own and
        reads its primary file's (its catalogue entry's ``variant_of``),
        restricted to its own cases: a set whose case holds no ``case_state``
        span in this file gives no unit, since its controls are compared on the
        case's ``case_state`` days.
    task_sets : pandas.Series, optional
        ``task_set`` per ``pretrain_held_out`` participant, indexed by ``participant_id``
        (``FrozenSplit.task_sets``), when the split carries them: every unit
        then carries its participant's (:data:`TASK_SET_COLUMN`).
    grid : pandas.DataFrame, optional
        The ``pretrain_held_out`` participants' observation grid (:func:`observation_grid` over
        ``coverage``), when the caller placed it already:
        ``tasks.support.build_task`` places it once for a task's unmatched and
        matched builds. ``None`` places it here.

    Returns
    -------
    pandas.DataFrame
        :data:`UNITS_COLUMNS` (with :data:`TASK_SET_COLUMN` after ``outer_fold``
        when ``task_sets`` is given), sorted by its key; it passes
        :func:`assert_units`.

    Raises
    ------
    UnitsRefused
        A scoring-key group (a person at ``level`` ``participant``, a session at
        ``session``, an occasion at ``occasion``) holds units of two classes:
        its one score is compared with one target. At ``occasion``, a label
        file without ``occasion_id``. So a participant-level spec pointed at a labelling
        whose people change state over time is refused here, from the data;
        under ``mixed_participants: "refuse"`` a participant
        holding two classes is refused at any level, with a count. Also a matched spec with no sets for its labelling
        and case states, or a coverage table of another resolution; under a
        session-mode labelling, what :func:`session_facts` refuses.
    """
    if spec.matched and matched_sets is None:
        raise ValueError("spec.matched is set: pass the split's matched sets")
    held_out_ids = pd.Index(task_folds.index.astype(str))

    in_held_out = coverage[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(held_out_ids).to_numpy(dtype=bool)
    # The observation grid of the pretrain_held_out people, then the target joined per kind.
    if grid is None:
        grid = observation_grid(coverage, spec.unit, participant_ids=held_out_ids, deployment_regime=deployment_regime)
    keep_untargeted = presets.get(spec.task).keep_untargeted
    if spec.target_kind == "none":
        # No labelling: every unit of the pretrain_held_out people's grid, no target joined.
        return unlabelled_units(grid, task_folds=task_folds, task_sets=task_sets)
    if spec.target_kind == "value":
        return _value_units(spec, grid=grid, coverage=coverage.loc[in_held_out], label_rows=label_rows,
                            held_out_ids=held_out_ids, task_folds=task_folds, split_frame=split_frame,
                            task_sets=task_sets, keep_untargeted=keep_untargeted)

    held_out_rows = label_rows.loc[
        label_rows[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(held_out_ids).to_numpy(dtype=bool)]
    occasions = occasion_map(label_rows)
    if spec.level == "occasion" and occasions is None:
        raise UnitsRefused(
            f"level 'occasion' scores each occasion once, and the label file names none: write it with an "
            f"{schema.OCCASION_COLUMN!r} column grouping its sessions into occasions "
            f"({list(labeling.LABEL_FILE_OCCASION_COLUMNS)}), or score at level 'session'")
    if spec.labelling_mode == "session":
        if held_out_rows.empty:
            return _with_subsets(_empty_units(), task_sets)
        facts = session_facts(grid, held_out_rows, coverage.loc[in_held_out], target_rule=spec.target_rule)
        if grid.empty:
            return _with_subsets(_empty_units(), task_sets)
    else:
        rows, _ = clip_labels_to_recordings(held_out_rows, coverage.loc[in_held_out])
        if grid.empty or rows.empty:
            return _with_subsets(_empty_units(), task_sets)
        # Cut to the recordings, no participant's timeline is longer than their recording.
        longest = int(((rows.groupby(schema.PARTICIPANT_ID_COLUMN, observed=True)["label_end"].max()
                        - rows.groupby(schema.PARTICIPANT_ID_COLUMN, observed=True)["label_start"].min())
                       / _ONE_DAY).max()) + 1
        timeline = labeling.build_label_timeline(rows, max_timeline_days=longest, mode="span")
        facts = labeling.label_facts(grid, timeline)
    target = targets.apply_rule(spec.target_rule, facts, spec.class_of_state)

    targeted = target.notna().to_numpy(dtype=bool)
    # A window the rule gives no target stays a unit only where the preset keeps it, its target null.
    keep = targeted | keep_untargeted
    units = grid.loc[keep].reset_index(drop=True)
    units["label_state"] = (facts.loc[keep, "dominant_state"].astype("string")
                            .where(targeted[keep], pd.NA).to_numpy())
    units["target"] = target[keep].to_numpy()
    units, chosen = _observations(units, spec, task_folds=task_folds, split_frame=split_frame)
    everyone = spec.representative == task_spec.REPRESENTATIVE_ALL
    units = units[UNITS_COLUMNS].astype(UNITS_DTYPES)

    mixed = mixed_participants(units)
    if len(mixed) and spec.mixed_participants == "refuse":
        # The task's own opt-in constraint, never the label file's.
        raise UnitsRefused(
            f"the task spec is refused: mixed_participants is 'refuse', and "
            f"{len(mixed):,} participant(s) hold units of two classes or more "
            f"(after the class mapping; first {min(len(mixed), SEVERAL_STATES_SHOWN)}: "
            f"{', '.join(list(mixed)[:SEVERAL_STATES_SHOWN])}). Merge the colliding states into one class, make "
            "a label file with one state per person by a rule of your own, or remove the field to keep them, "
            "with a warning, at level 'session' or 'occasion'")
    if len(mixed) and spec.matched:
        # A matched set compares one person with their controls: a person in two classes breaks it.
        raise UnitsRefused(
            f"the task spec is refused: it reads matched sets, which compare one person with their matched "
            f"controls, and {len(mixed):,} participant(s) hold units of two "
            "classes or more. Merge the colliding states into one class, or make a label file with one state per "
            "person by a rule of your own")

    if spec.matched:
        # The case's own label spans, uncut: a set compares the days its case holds
        # a span of case_state, which is a fact of the label file, not of a recording.
        units = _matched(units, spec, matched_sets, held_out_rows, sets_labelling or spec.labelling, chosen)
        if everyone:
            units["representative"] = True
        units = units.astype(UNITS_DTYPES)

    keyed = _scoring_frame(units, spec.level, occasions)
    torn = _torn_classes(keyed, spec.level)
    if torn and spec.level == "participant":
        # One result per person is compared with one class: a person in two has none (the level stays
        # the user's explicit choice, so the refusal names the people and the ways out).
        collisions = "; ".join(f"{n:,} hold {list(combo)}" for combo, n in torn.items())
        shown = list(mixed)[:SEVERAL_STATES_SHOWN]
        raise UnitsRefused(
            f"the task spec is refused: {sum(torn.values()):,} participant(s) hold units of "
            f"two classes or more, and one result per person (level 'participant') is compared with one class "
            f"(first {len(shown)}: {', '.join(shown)}; {collisions}). Ways out: score each recording or visit, "
            "\"level\": \"session\" or \"level\": \"occasion\" (each scored once, where they are kept with a "
            "warning; \"occasion\" reads a label file whose sessions are grouped into occasions); make a label "
            "file with one state per person by a rule of your own (drop one side's spans from the label file); or "
            "merge the colliding states into one class")
    if torn:
        who = f"{spec.level}(s)"
        collisions = "; ".join(f"{n:,} {who} hold {list(combo)}" for combo, n in torn.items())
        # A finer level scores a person's states in turn; only a person-level spec has one.
        finer = ([lv for lv in models_schema.LEVELS if lv not in (spec.level, models_schema.EPISODE)]
                 if spec.level == "participant" else [])
        remedies = ["merge the colliding states into one class", "drop one side's spans from the label file"]
        if finer:
            remedies.append(" or ".join(f'"level": "{lv}"' for lv in finer) + " (each scored once, a person's "
                            "states in turn; both read a session-mode label file, \"occasion\" one whose "
                            "sessions are grouped into occasions)")
        raise UnitsRefused(
            f"the task spec is refused: {sum(torn.values()):,} {who} hold units of two classes "
            f"or more, and a score at level {spec.level!r} is compared with one target ({collisions}). "
            f"Remedies: {'; '.join(remedies)}"
        )
    split = _split_by_report_groups(keyed, spec.level, spec.report_groups)
    if split:
        who = "participant(s)" if spec.level == "participant" else f"{spec.level}(s)"
        detail = "; ".join(f"report group {name!r} splits {n:,} {who}" for name, n in split.items())
        raise UnitsRefused(
            f"the task spec is refused: a report group must keep or drop each scoring key's units whole, and "
            f"{detail} (states both inside and outside the group). Name every state such a {spec.level} holds "
            "in the group, or none of them"
        )
    key = units_key(spec.matched)
    return _with_subsets(units.sort_values(key, kind="stable").reset_index(drop=True), task_sets)


def _observations(units: pd.DataFrame, spec: task_spec.TaskSpec, *, task_folds: pd.Series,
                  split_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """``units`` with the observation columns the split decides: ``outer_fold``, ``representative``, and
    ``set_id``/``role`` null (the unmatched form). The same for every target kind.

    Returns the frame and the representative flag per participant of the column
    form (``None`` otherwise), which the matched units read too.
    """
    folds = task_folds.copy()
    folds.index = folds.index.astype(str)
    ids = units[schema.PARTICIPANT_ID_COLUMN].astype(str)
    units["outer_fold"] = ids.map(folds).astype("Int64")
    column_form = spec.representative is not None and spec.representative != task_spec.REPRESENTATIVE_ALL
    # The column form's flags cover the split file's people (the matched units read a case's flag from them).
    people = split_frame[schema.PARTICIPANT_ID_COLUMN].astype(str) if column_form else ids.unique()
    flags = representative_flags(people, spec.representative, split_frame)
    units["representative"] = ids.map(flags).fillna(False)
    units["set_id"] = pd.NA
    units["role"] = pd.NA
    return units, (flags if column_form else None)


def representative_flags(people: t.Iterable[t.Any], representative: t.Any,
                         split_frame: pd.DataFrame | None) -> pd.Series:
    """Whether each person is in the representative subsample ⑥ names: the one definition. **Pure.**

    ⑥ is a task's ``representative`` field (or a cluster comparison's answer
    for its own label file, ``riseup.experiments.cluster_comparisons``): how
    the people were drawn, which says on whom a metric depending on the mix of
    classes may be read.

    Parameters
    ----------
    people : iterable
        The participant ids to flag (read as text).
    representative : None, str, mapping or ``tasks.spec.Representative``
        ``None`` (case-control: nobody is representative), ``"all"``
        (``tasks.spec.REPRESENTATIVE_ALL``: everyone is), or the column form
        (``column`` and ``values``, as a ``Representative`` or a mapping): the
        people whose split-file ``column`` holds one of ``values``
        (``Series.isin``); a person absent from the split file is not.
    split_frame : pandas.DataFrame or None
        The split file; read for the column form only.

    Returns
    -------
    pandas.Series
        ``bool``, indexed by ``participant_id`` (text) in the order given.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    ids = pd.Index([str(p) for p in people], name=pid)
    if representative is None:
        return pd.Series(False, index=ids, dtype=bool)
    if representative == task_spec.REPRESENTATIVE_ALL:
        return pd.Series(True, index=ids, dtype=bool)
    if isinstance(representative, t.Mapping):
        column, values = representative["column"], representative["values"]
    else:
        column, values = representative.column, representative.values
    frame = split_frame.set_index(split_frame[pid].astype(str))
    chosen = frame[column].isin(list(values))
    return chosen.reindex(ids).fillna(False).astype(bool)


def _value_units(spec: task_spec.TaskSpec, *, grid: pd.DataFrame, coverage: pd.DataFrame,
                 label_rows: pd.DataFrame, held_out_ids: pd.Index, task_folds: pd.Series, split_frame: pd.DataFrame,
                 task_sets: pd.Series | None, keep_untargeted: bool) -> pd.DataFrame:
    """A ``value`` spec's units (:func:`build_units`): the grid, each unit's session value, the split's columns.

    Session mode only (``spec.load`` refuses span mode): every unit of a
    labelled session takes the session's value (``targets.value_of_unit``).
    A unit whose session carries no value is no unit (unless the preset
    keeps it, with a null ``target_value``). One value per scoring key is
    the label file's own form (one row per session; an occasion's rows one
    value), checked again here.
    """
    held_out_rows = label_rows.loc[
        label_rows[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(held_out_ids).to_numpy(dtype=bool)]
    occasions = occasion_map(label_rows)
    if spec.level == "occasion" and occasions is None:
        raise UnitsRefused(
            f"level 'occasion' scores each occasion once, and the label file names none: write it with an "
            f"{schema.OCCASION_COLUMN!r} column grouping its sessions into occasions, or score at level 'session'")
    if held_out_rows.empty or grid.empty:
        return _with_subsets(_empty_units("value"), task_sets)
    facts = session_value_facts(grid, held_out_rows, coverage)
    target = targets.apply_rule(spec.target_rule, facts, {})
    targeted = target.notna().to_numpy(dtype=bool)
    keep = targeted | keep_untargeted
    units = grid.loc[keep].reset_index(drop=True)
    units["target_value"] = target[keep].to_numpy(dtype="float64")
    units, _ = _observations(units, spec, task_folds=task_folds, split_frame=split_frame)
    units = units[units_columns("value")].astype(units_dtypes("value"))
    keyed = _scoring_frame(units, spec.level, occasions)
    torn = _torn_values(keyed, spec.level)
    if torn:
        raise UnitsRefused(
            f"the task spec is refused: {torn:,} {spec.level}(s) hold units of two values or more, "
            f"and a score at level {spec.level!r} is compared with one value: give each {spec.level} one value in "
            "the label file")
    return _with_subsets(units.sort_values(units_key(False), kind="stable").reset_index(drop=True), task_sets)


def _torn_values(units: pd.DataFrame, level: str) -> int:
    """How many scoring-key groups hold units of two values or more: the one-value rule of a value task."""
    if units.empty:
        return 0
    key = models_schema.scoring_key(level)
    frame = units[key + ["target_value"]].astype({c: "string" for c in key})
    frame[key] = frame[key].fillna("\x00none")
    held = frame.groupby(key, observed=True)["target_value"].nunique()
    return int((held > 1).sum())


def constant_value_parts(units: pd.DataFrame, *, level: str, by: str,
                         occasions: pd.DataFrame | None = None) -> list[t.Any]:
    """The parts (``by``: ``outer_fold`` or ``task_set``) whose scoring keys all hold one value.

    A value task counts, never refuses, a part
    whose values do not vary, since R² is undefined there; the experiment
    prints the count. A part with no unit is not listed (it is refused
    elsewhere: a role with no units).
    """
    if units.empty or by not in units.columns:
        return []
    keyed = _scoring_frame(units, level, occasions)
    key = models_schema.scoring_key(level)
    per_key = keyed.drop_duplicates([by, *key])
    spread = per_key.groupby(by, observed=True, dropna=True)["target_value"].nunique()
    return sorted(spread.index[spread <= 1].tolist(), key=str)


def value_counts(units: pd.DataFrame, *, level: str, occasions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Units and participants per outer fold (no class) for a ``value`` task: :func:`class_counts`' value form.

    Also a task with no target's (``none``, a clustering task with no labelling): its units have no class.

    At ``session`` also ``n_sessions``, at ``occasion`` ``n_occasions``, as
    :func:`class_counts` counts them. Individual-level counts, recorded with
    the experiment.
    """
    models_schema.scoring_key(level)  # refuses an unknown level
    grouped = units.groupby(["outer_fold"], observed=True, dropna=False)
    out = grouped.agg(n_units=(schema.PARTICIPANT_ID_COLUMN, "size"),
                      n_participants=(schema.PARTICIPANT_ID_COLUMN, "nunique"))
    if level == "session":
        sessions = units.assign(_session=units[schema.SESSION_COLUMN].astype("string").fillna("\x00none"))
        out["n_sessions"] = sessions.groupby(["outer_fold"], observed=True, dropna=False)[
            [schema.PARTICIPANT_ID_COLUMN, "_session"]].apply(lambda g: len(g.drop_duplicates()))
    if level == "occasion":
        keyed = _scoring_frame(units, level, occasions)
        keyed = keyed.assign(_occasion=keyed[schema.OCCASION_COLUMN].astype("string").fillna("\x00none"))
        out["n_occasions"] = keyed.groupby(["outer_fold"], observed=True, dropna=False)[
            [schema.PARTICIPANT_ID_COLUMN, "_occasion"]].apply(lambda g: len(g.drop_duplicates()))
    return out.reset_index()


def assert_units(units: pd.DataFrame, *, matched: bool, level: str, task_folds: pd.Series | None = None,
                 occasions: pd.DataFrame | None = None, task_sets: pd.Series | None = None,
                 target_kind: str = "classes", untargeted: bool = False) -> None:
    """The units table's gate.

    Checks the columns and dtypes; no null where a value is required (only
    ``session_id`` may be null outside the matched columns); ``set_id`` and
    ``role`` set exactly when matched; units at midnight with a positive
    length; the key unique; one fold per participant (the cross-validation
    group, ``models.schema.CV_GROUP_KEY``); one class per scoring key at
    ``level``; and, with ``task_folds``, every unit's fold equal to the split's.
    A table carrying :data:`TASK_SET_COLUMN` has it total, among
    ``splits.TASK_SETS`` and one per participant; with ``task_sets`` (the
    split's), the column is required and equal to the split's.
    At ``level`` ``occasion`` the groups are read through ``occasions``
    (:func:`occasion_map`), required there, and every unit must belong to one.
    ``target_kind`` names the target columns (:func:`units_columns`); a
    ``value`` table has ``target_value`` finite and one value per scoring key;
    a ``none`` table (no labelling) has no target column to check.
    ``untargeted`` (a preset keeping windows without a target) lets the
    target columns be null.

    Raises
    ------
    schema.SchemaError
    ValueError
        ``level`` ``occasion`` without ``occasions``.
    """
    has_subsets = TASK_SET_COLUMN in units.columns
    expected = units_columns(target_kind, subsets=has_subsets)
    if list(units.columns) != expected:
        raise schema.SchemaError(f"units columns {list(units.columns)}, expected {expected}")
    if task_sets is not None and not has_subsets:
        raise schema.SchemaError(f"the split carries task sets and the units have no {TASK_SET_COLUMN} column")
    dtypes = units_dtypes(target_kind, subsets=has_subsets)
    wrong = {c: str(units[c].dtype) for c, d in dtypes.items() if str(units[c].dtype) != d}
    if wrong:
        raise schema.SchemaError(f"units dtypes {wrong}, expected {dtypes}")
    required = (_REQUIRED_OBSERVATIONS + ([TASK_SET_COLUMN] if has_subsets else [])
                + ([] if untargeted else TARGET_COLUMNS[target_kind])
                + (["set_id", "role"] if matched else []))
    if units["outer_fold"].isna().all():
        # A split without parts (drawn from fractions alone): outer_fold is
        # null on every unit, never on some. Such a table carries its task sets instead.
        required = [c for c in required if c != "outer_fold"]
    nulls = [c for c in required if units[c].isna().any()]
    if nulls:
        raise schema.SchemaError(f"units hold nulls in {nulls}")
    if not matched and (units["set_id"].notna().any() or units["role"].notna().any()):
        raise schema.SchemaError("an unmatched units table carries set_id or role")
    if matched and not units["role"].isin(["case", "control"]).all():
        raise schema.SchemaError("role must be 'case' or 'control'")
    for column in ("window_start", "window_end"):
        if (units[column] != units[column].dt.normalize()).any():
            raise schema.SchemaError(f"units {column} must be at midnight")
    if (units["window_end"] <= units["window_start"]).any():
        raise schema.SchemaError("every unit must end after it starts")
    key = units_key(matched)
    if units.duplicated(key).any():
        raise schema.SchemaError(f"units are not unique on {key}")
    by_person = units.groupby(models_schema.CV_GROUP_KEY, observed=True)
    if (by_person["outer_fold"].nunique() > 1).any():
        raise schema.SchemaError("a participant's units sit in two outer folds")
    if has_subsets:
        unknown = sorted(set(units[TASK_SET_COLUMN].dropna()) - set(split_rules.TASK_SETS))
        if unknown:
            raise schema.SchemaError(f"units {TASK_SET_COLUMN} values {unknown} are not among "
                                     f"{list(split_rules.TASK_SETS)}")
        if (by_person[TASK_SET_COLUMN].nunique() > 1).any():
            raise schema.SchemaError("a participant's units sit in two task sets")
    keyed = _scoring_frame(units, level, occasions)
    if level == "occasion" and keyed[schema.OCCASION_COLUMN].isna().any():
        raise schema.SchemaError(
            f"{int(keyed[schema.OCCASION_COLUMN].isna().sum())} unit(s) belong to no occasion at level 'occasion'")
    if target_kind == "value":
        values = units["target_value"].to_numpy(dtype="float64")
        if np.isinf(values).any():
            raise schema.SchemaError("units target_value holds an infinite number")
        if _torn_values(keyed, level):
            raise schema.SchemaError(f"a scoring-key group at level {level!r} holds units of two values")
    elif target_kind == "classes" and _torn(keyed, level):
        raise schema.SchemaError(f"a scoring-key group at level {level!r} holds units of two classes")
    if task_folds is not None and not units.empty:
        folds = task_folds.copy()
        folds.index = folds.index.astype(str)
        expected = units[schema.PARTICIPANT_ID_COLUMN].astype(str).map(folds).astype("Int64")
        agree = expected.eq(units["outer_fold"]).fillna(False) | (expected.isna() & units["outer_fold"].isna())
        if not agree.all():
            raise schema.SchemaError("a unit's outer_fold disagrees with the split's task_fold")
    if task_sets is not None and not units.empty:
        subsets = task_sets.copy()
        subsets.index = subsets.index.astype(str)
        expected = units[schema.PARTICIPANT_ID_COLUMN].astype(str).map(subsets).astype(SUBSET_DTYPE)
        if not expected.eq(units[TASK_SET_COLUMN]).fillna(False).all():
            raise schema.SchemaError(f"a unit's {TASK_SET_COLUMN} disagrees with the split's")


def units_hash(units: pd.DataFrame, *, target_kind: str) -> str:
    """A content hash of a units table, independent of its row order: 16 hex characters.

    Hashes :func:`units_columns` of ``target_kind`` in that order, rows sorted by
    the key, then the column names: the observation columns (``task_set``
    among them when the table carries it) and the task's own kind's target
    columns, never another kind's.
    """
    columns = units_columns(target_kind, subsets=TASK_SET_COLUMN in units.columns)
    ordered = units[columns].sort_values(
        units_key(units["set_id"].notna().any()), kind="stable").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy()
    digest = hashlib.sha256(hashed.tobytes())
    digest.update(",".join(columns).encode())
    return digest.hexdigest()[:16]


def observation_hash(units: pd.DataFrame) -> str:
    """A content hash of a units table's observation columns only (with ``task_set`` when present): 16 hex.

    What a fit that reads no labels is identified by in place of :func:`units_hash`
    (``fit.task_content``): changing every label leaves it, and so
    that fit's round ids, unchanged.
    """
    columns = [c for c in units_columns("classes", subsets=TASK_SET_COLUMN in units.columns)
               if c in OBSERVATION_COLUMNS or c == TASK_SET_COLUMN]
    ordered = units[columns].sort_values(
        units_key(units["set_id"].notna().any()), kind="stable").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy()
    digest = hashlib.sha256(hashed.tobytes())
    digest.update(",".join(columns).encode())
    return digest.hexdigest()[:16]


def class_counts(units: pd.DataFrame, *, level: str, occasions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Units and participants per outer fold and class (and matched sets, when matched).

    At ``level`` ``session`` also ``n_sessions``, the distinct
    (``participant_id``, ``session_id``) per fold and class; at ``occasion``
    also ``n_occasions``, the distinct (``participant_id``, ``occasion_id``),
    read through ``occasions`` (:func:`occasion_map`, required there). The
    columns at ``participant`` are frozen (they are inside an experiment's
    identity): a level adds its own column, never one at another level.
    Individual-level counts: a record kept with the experiment, exact; a
    floor applies only at an export step.
    """
    models_schema.scoring_key(level)  # refuses an unknown level
    # dropna=False: a split without parts has outer_fold null throughout, and its classes are still counted.
    grouped = units.groupby(["outer_fold", "target"], observed=True, dropna=False)
    out = grouped.agg(
        n_units=(schema.PARTICIPANT_ID_COLUMN, "size"),
        n_participants=(schema.PARTICIPANT_ID_COLUMN, "nunique"),
    )
    if level == "session":
        sessions = units.assign(_session=units[schema.SESSION_COLUMN].astype("string").fillna("\x00none"))
        out["n_sessions"] = sessions.groupby(["outer_fold", "target"], observed=True, dropna=False)[
            [schema.PARTICIPANT_ID_COLUMN, "_session"]].apply(lambda g: len(g.drop_duplicates()))
    if level == "occasion":
        keyed = _scoring_frame(units, level, occasions)
        keyed = keyed.assign(_occasion=keyed[schema.OCCASION_COLUMN].astype("string").fillna("\x00none"))
        out["n_occasions"] = keyed.groupby(["outer_fold", "target"], observed=True, dropna=False)[
            [schema.PARTICIPANT_ID_COLUMN, "_occasion"]].apply(lambda g: len(g.drop_duplicates()))
    if units["set_id"].notna().any():
        out["n_sets"] = grouped["set_id"].nunique()
    return out.reset_index()


# --- the state task's units: spans, not windows ----------------------------------------------------------------------------

#: The ``kind`` of a state unit: a scored start's hot span, or a run of days cold for the participant.
HOT: str = models_schema.STATE_HOT
COLD: str = models_schema.STATE_COLD

#: A state task's units: one row per span the evaluation reads,
#: keyed ``(participant_id, kind, start)``, ``start`` and ``end`` both in, at midnight. A ``hot`` span is one scored
#: start: its ``start_key`` (the anchor's date), ``anchor`` (``start`` + ``hot_pre``), ``hot_pre`` and ``hot_post``;
#: under a task reading hot runs (``spec.hot_runs``, :func:`state_runs`) a ``hot`` row is one run of a start's hot
#: days instead, every run of one start sharing its ``start_key`` and ``anchor``, so a start's hot days are the union
#: over its rows (grouped by ``participant_id`` and ``start_key``) of ``[start, min(end, anchor - 1)]``, a reading
#: that holds for whole windows too. A ``cold`` span is a run of days cold for the participant, those columns null.
#: ``label_state`` is the task labelling's state over the span. ``task_set``, ``outer_fold`` and ``representative``
#: are the person's.
STATE_UNIT_COLUMNS: list[str] = [schema.PARTICIPANT_ID_COLUMN, "kind", "start", "end", "label_state",
                                 models_schema.START_KEY, "anchor", "hot_pre", "hot_post", TASK_SET_COLUMN,
                                 "outer_fold", "representative"]
STATE_UNIT_DTYPES: dict[str, str] = {
    schema.PARTICIPANT_ID_COLUMN: schema.ID_DTYPE, "kind": "string", "start": "datetime64[ns]",
    "end": "datetime64[ns]", "label_state": "string", models_schema.START_KEY: "string",
    "anchor": "datetime64[ns]", "hot_pre": "Int64", "hot_post": "Int64", TASK_SET_COLUMN: SUBSET_DTYPE,
    "outer_fold": "Int64", "representative": "boolean",
}
_STATE_KEY = [schema.PARTICIPANT_ID_COLUMN, "kind", "start"]


def state_starts(rows: pd.DataFrame, hot_states: t.Collection[str], *, hot_pre: int, hot_post: int) -> pd.DataFrame:
    """The scored starts of a state labelling: its spans of the hot states, each with its anchor.

    A hot span is ``[anchor − hot_pre, anchor + hot_post]``, so its anchor is ``label_start + hot_pre``;
    ``hot_pre`` and ``hot_post`` are the labelling's own (its catalogue entry's ``parameters.hot.default``,
    a variant's scaled). Pure.

    Returns
    -------
    pandas.DataFrame
        ``participant_id``, ``start``, ``end``, ``label_state``, ``start_key``, ``anchor``, ``hot_pre``,
        ``hot_post``.

    Raises
    ------
    UnitsRefused
        A hot span whose length is not ``hot_pre + 1 + hot_post`` (its anchor would be misread).
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    hot = rows.loc[rows[schema.LABEL_STATE_COLUMN].astype(str).isin(set(hot_states)).to_numpy(dtype=bool)]
    length = ((hot["label_end"] - hot["label_start"]) / _ONE_DAY).astype("int64") + 1
    wrong = int((length != int(hot_pre) + 1 + int(hot_post)).sum())
    if wrong:
        raise UnitsRefused(f"{wrong} hot span(s) are not hot_pre + 1 + hot_post = {int(hot_pre) + 1 + int(hot_post)} "
                           "days long, so their anchors (label_start + hot_pre) would be misread: the labelling's "
                           "catalogue entry's parameters.hot.default must give its own [hot_pre, hot_post]")
    anchor = hot["label_start"] + pd.Timedelta(int(hot_pre), "D")
    return pd.DataFrame({
        pid: hot[pid].astype(schema.ID_DTYPE).to_numpy(),
        "start": hot["label_start"].to_numpy(dtype="datetime64[ns]"),
        "end": hot["label_end"].to_numpy(dtype="datetime64[ns]"),
        "label_state": hot[schema.LABEL_STATE_COLUMN].astype("string").to_numpy(),
        models_schema.START_KEY: pd.array(anchor.dt.strftime("%Y-%m-%d").to_numpy(), dtype="string"),
        "anchor": anchor.to_numpy(dtype="datetime64[ns]"),
        "hot_pre": pd.array([int(hot_pre)] * len(hot), dtype="Int64"),
        "hot_post": pd.array([int(hot_post)] * len(hot), dtype="Int64"),
    }).reset_index(drop=True)


#: How many refused runs a :func:`state_runs` refusal names (its count is always whole).
_RUNS_SHOWN: int = 3


def _named_runs(frame: pd.DataFrame, mask: np.ndarray) -> str:
    """The first :data:`_RUNS_SHOWN` runs ``mask`` marks, as ``participant_id start..end``, for a refusal."""
    pid = schema.PARTICIPANT_ID_COLUMN
    shown = frame.loc[mask].head(_RUNS_SHOWN)
    return ", ".join(f"{row[pid]} {row['start']:%Y-%m-%d}..{row['end']:%Y-%m-%d}" for _, row in shown.iterrows())


def state_runs(rows: pd.DataFrame, hot_states: t.Collection[str], *, hot_pre: int, hot_post: int,
               anchors: pd.DataFrame) -> pd.DataFrame:
    """The scored starts of a state labelling whose hot spans are **runs** of hot days, each run with its anchor.

    The reading a task asks for with ``hot_runs`` (``spec.TaskSpec.hot_runs``). A scored start's hot days are the
    ready days of its window ``[anchor − H, anchor − 1]`` (``H`` the labelling's ``hot_pre``), so a window may hold
    one run or, when long, two with a silence between; the record day (the anchor) is not hot. Each run's anchor
    is the first event of the task's ``anchors`` file **after** the run's last day. Every run of one start becomes
    one row, all sharing its ``start_key`` and ``anchor``, each with its own ``start``/``end`` (the run's first and
    last day). Every event of the anchors file is read, whatever its state, as ``outcomes.labels.read_events``
    reads an events labelling. Pure.

    For example, ``H`` 180, an event on 1 June 2023 and the runs 3 December 2022 to 31 January 2023 and 3 March to
    31 May 2023 (February silent): two rows, both anchored on 1 June 2023, start key ``2023-06-01``.

    Parameters
    ----------
    rows : pandas.DataFrame
        The labelling's span rows (``participant_id``, ``label_start``, ``label_end``, ``label_state``).
    hot_states : collection of str
        The hot class's states: their spans are the runs.
    hot_pre, hot_post : int
        The labelling's hot window (its catalogue entry's ``parameters.hot.default``): ``[H, 0]``.
    anchors : pandas.DataFrame
        The ``anchors`` events labelling's rows (``participant_id``, ``label_start``).

    Returns
    -------
    pandas.DataFrame
        As :func:`state_starts`: ``participant_id``, ``start``, ``end``, ``label_state``, ``start_key``,
        ``anchor``, ``hot_pre``, ``hot_post``; one row per run.

    Raises
    ------
    UnitsRefused
        A hot window whose ``hot_post`` is not 0; a run holding an anchors event (the anchor day is not hot); a
        run with no anchors event after it; a run starting before ``anchor − H``; the runs of one start in two
        hot states. Each with its count and the first runs named.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    if int(hot_post) != 0:
        raise UnitsRefused(f"a task reading hot runs (hot_runs) reads a hot window [H, 0], and the labelling's "
                           f"catalogue entry's parameters.hot.default is [{int(hot_pre)}, {int(hot_post)}]: a run's "
                           "anchor is the record day after it, and no day after the anchor is hot")
    hot = rows.loc[rows[schema.LABEL_STATE_COLUMN].astype(str).isin(set(hot_states)).to_numpy(dtype=bool)]
    runs = pd.DataFrame({
        pid: hot[pid].astype(str).to_numpy(dtype=object),
        "start": hot["label_start"].to_numpy(dtype="datetime64[ns]"),
        "end": hot["label_end"].to_numpy(dtype="datetime64[ns]"),
        "label_state": hot[schema.LABEL_STATE_COLUMN].astype("string").to_numpy(),
    }).reset_index(drop=True)
    runs["_order"] = np.arange(len(runs))
    known = pd.DataFrame({pid: anchors[pid].astype(str).to_numpy(dtype=object),
                          "_known": anchors["label_start"].to_numpy(dtype="datetime64[ns]")})
    known = known.drop_duplicates().sort_values("_known", kind="stable").reset_index(drop=True)
    if len(runs) and len(known):
        # The first event on or after the run's first day: inside the run when it is not after its last day.
        inside = pd.merge_asof(runs.sort_values("start", kind="stable"), known, left_on="start", right_on="_known",
                               by=pid, direction="forward").sort_values("_order")["_known"].to_numpy()
        # The first event strictly after the run's last day: the run's anchor.
        after = pd.merge_asof(runs.sort_values("end", kind="stable"), known, left_on="end", right_on="_known",
                              by=pid, direction="forward", allow_exact_matches=False
                              ).sort_values("_order")["_known"].to_numpy()
    else:
        inside = np.full(len(runs), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        after = inside.copy()
    holds = ~np.isnat(inside) & (inside <= runs["end"].to_numpy())
    if holds.any():
        raise UnitsRefused(f"{int(holds.sum())} hot run(s) hold a day of the anchors file ({_named_runs(runs, holds)}): "
                           "a run's anchor is the record day after it, and the anchor day is not hot")
    lonely = np.isnat(after)
    if lonely.any():
        raise UnitsRefused(f"{int(lonely.sum())} hot run(s) have no event of the anchors file after them "
                           f"({_named_runs(runs, lonely)}): a run's anchor is the first event after its last day")
    runs["anchor"] = after
    early = (runs["start"] < runs["anchor"] - pd.Timedelta(int(hot_pre), "D")).to_numpy(dtype=bool)
    if early.any():
        raise UnitsRefused(f"{int(early.sum())} hot run(s) start before their anchor − {int(hot_pre)} days "
                           f"({_named_runs(runs, early)}): a run lies in [anchor − H, anchor − 1], H the labelling's "
                           "hot window")
    torn = runs.groupby([pid, "anchor"], sort=False)["label_state"].transform("nunique").gt(1).to_numpy(dtype=bool)
    if torn.any():
        raise UnitsRefused(f"{int(torn.sum())} hot run(s) share an anchor with a run of another hot state "
                           f"({_named_runs(runs, torn)}): the runs of one start carry its one hot state")
    return pd.DataFrame({
        pid: pd.array(runs[pid].to_numpy(), dtype=schema.ID_DTYPE),
        "start": runs["start"].to_numpy(dtype="datetime64[ns]"),
        "end": runs["end"].to_numpy(dtype="datetime64[ns]"),
        "label_state": runs["label_state"].astype("string").to_numpy(),
        models_schema.START_KEY: pd.array(runs["anchor"].dt.strftime("%Y-%m-%d").to_numpy(), dtype="string"),
        "anchor": runs["anchor"].to_numpy(dtype="datetime64[ns]"),
        "hot_pre": pd.array([int(hot_pre)] * len(runs), dtype="Int64"),
        "hot_post": pd.array([int(hot_post)] * len(runs), dtype="Int64"),
    }).reset_index(drop=True)


def _intersect(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """The day-wise intersection of two span frames (``participant_id``, ``start``, ``end``, both in), ``a``'s other
    columns kept. Spans of one person within a frame never overlap, so the pairs' overlaps never do either."""
    pid = schema.PARTICIPANT_ID_COLUMN
    if a.empty or b.empty:
        return a.iloc[:0].copy()
    pairs = a.reset_index(drop=True).merge(b[[pid, "start", "end"]].rename(columns={"start": "_s", "end": "_e"}),
                                           on=pid, how="inner")
    start = pairs[["start", "_s"]].max(axis=1)
    end = pairs[["end", "_e"]].min(axis=1)
    keep = (start <= end).to_numpy(dtype=bool)
    out = pairs.loc[keep].drop(columns=["_s", "_e"]).assign(start=start[keep], end=end[keep])
    return out.sort_values([pid, "start"], kind="stable").reset_index(drop=True)


def cold_spans(task_rows: pd.DataFrame, cold_rows: t.Mapping[str, pd.DataFrame],
               cold_states: t.Collection[str]) -> pd.DataFrame:
    """The runs of days cold for the participant: cold in the task's labelling and in every ``cold_in`` labelling.

    "Cold" is one of the task's cold states in each file. Each span keeps the task labelling's state.
    Pure.

    Parameters
    ----------
    task_rows : pandas.DataFrame
        The task labelling's span rows.
    cold_rows : mapping
        Each other ``cold_in`` labelling's span rows, by name.
    cold_states : collection of str
        The task's cold class's states.

    Returns
    -------
    pandas.DataFrame
        ``participant_id``, ``start``, ``end``, ``label_state``.
    """
    pid, state = schema.PARTICIPANT_ID_COLUMN, schema.LABEL_STATE_COLUMN
    wanted = set(cold_states)

    def cold_of(rows: pd.DataFrame) -> pd.DataFrame:
        kept = rows.loc[rows[state].astype(str).isin(wanted).to_numpy(dtype=bool)]
        return pd.DataFrame({pid: kept[pid].astype(schema.ID_DTYPE).to_numpy(),
                             "start": kept["label_start"].to_numpy(dtype="datetime64[ns]"),
                             "end": kept["label_end"].to_numpy(dtype="datetime64[ns]"),
                             "label_state": kept[state].astype("string").to_numpy()})

    out = cold_of(task_rows)
    for rows in cold_rows.values():
        out = _intersect(out, cold_of(rows))
    return out.reset_index(drop=True)


def state_units(
    spec: task_spec.TaskSpec,
    *,
    task_rows: pd.DataFrame,
    cold_rows: t.Mapping[str, pd.DataFrame],
    hot_pre: int,
    hot_post: int,
    task_folds: pd.Series,
    task_sets: pd.Series | None,
    split_frame: pd.DataFrame,
    anchors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A state task's units (:data:`STATE_UNIT_COLUMNS`), ``pretrain_held_out`` people
    only, sorted by the key, passing :func:`assert_state_units`. Pure.

    A task reading hot runs (``spec.hot_runs``) places its starts by :func:`state_runs`, from ``anchors``;
    any other by :func:`state_starts`, as whole windows.

    Parameters
    ----------
    spec : TaskSpec
        A state task (``spec.novelty``).
    task_rows : pandas.DataFrame
        The task labelling's rows, every state.
    cold_rows : mapping
        The other ``cold_in`` labellings' rows, by name.
    hot_pre, hot_post : int
        The task labelling's hot window (:func:`state_starts`).
    task_folds, task_sets : pandas.Series
        The split's ``task_fold`` and ``task_set`` per ``pretrain_held_out`` participant (folds may be null).
    split_frame : pandas.DataFrame
        The split file, for the representative column.
    anchors : pandas.DataFrame, optional
        The task's ``anchors`` events labelling's rows: given exactly when ``spec.hot_runs``, whose runs are
        anchored on them (:func:`state_runs`).

    Raises
    ------
    ValueError
        ``anchors`` missing under ``spec.hot_runs``, or given without it (it would be read by nothing).
    UnitsRefused
        From :func:`state_starts` or :func:`state_runs`.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    if spec.hot_runs and anchors is None:
        raise ValueError("a task reading hot runs (hot_runs) anchors each run on its anchors file: pass anchors=")
    if not spec.hot_runs and anchors is not None:
        raise ValueError("anchors= is read only by a task reading hot runs (hot_runs); this task reads whole windows")
    ids = pd.Index(task_folds.index.astype(str))

    def mine(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.loc[rows[pid].astype(str).isin(ids).to_numpy(dtype=bool)]

    hot_states = dict(spec.classes)[spec.positive_class]
    cold_states = dict(spec.classes)[spec.cold_class]
    if spec.hot_runs:
        hot = state_runs(mine(task_rows), hot_states, hot_pre=hot_pre, hot_post=hot_post,
                         anchors=mine(anchors)).assign(kind=HOT)
    else:
        hot = state_starts(mine(task_rows), hot_states, hot_pre=hot_pre, hot_post=hot_post).assign(kind=HOT)
    cold = cold_spans(mine(task_rows), {k: mine(v) for k, v in cold_rows.items()}, cold_states).assign(kind=COLD)
    for column in (models_schema.START_KEY, "anchor", "hot_pre", "hot_post"):
        cold[column] = pd.array([pd.NA] * len(cold), dtype=STATE_UNIT_DTYPES[column]) \
            if column != "anchor" else pd.Series(pd.NaT, index=cold.index, dtype="datetime64[ns]")
    units = pd.concat([hot, cold], ignore_index=True)
    people = state_people(spec, task_folds=task_folds, task_sets=task_sets,
                          split_frame=split_frame).set_index(pid)
    for column in ("outer_fold", TASK_SET_COLUMN, "representative"):
        units[column] = units[pid].astype(str).map(people[column])
    units = units[STATE_UNIT_COLUMNS].astype(STATE_UNIT_DTYPES)
    return units.sort_values(_STATE_KEY, kind="stable").reset_index(drop=True)


#: :func:`state_people`'s columns: what a state task knows of each ``pretrain_held_out`` person beside their spans.
STATE_PEOPLE_COLUMNS: list[str] = [schema.PARTICIPANT_ID_COLUMN, "outer_fold", TASK_SET_COLUMN, "representative"]


def state_people(spec: task_spec.TaskSpec, *, task_folds: pd.Series, task_sets: pd.Series | None,
                 split_frame: pd.DataFrame) -> pd.DataFrame:
    """Every ``pretrain_held_out`` person of a state task's split, with their part, task set and whether they are
    representative (:data:`STATE_PEOPLE_COLUMNS`): what :func:`state_units` marks each span with, and what a
    reading's starts (``support.reading_starts``) are marked with. Pure."""
    pid = schema.PARTICIPANT_ID_COLUMN
    ids = pd.Index(sorted(task_folds.index.astype(str)))
    folds = task_folds.copy()
    folds.index = folds.index.astype(str)
    out = pd.DataFrame({pid: pd.array(list(ids), dtype=schema.ID_DTYPE)})
    out["outer_fold"] = pd.array(folds.reindex(ids).to_numpy(), dtype="Int64")
    if task_sets is not None:
        subsets = task_sets.copy()
        subsets.index = subsets.index.astype(str)
        out[TASK_SET_COLUMN] = pd.array(subsets.reindex(ids).to_numpy(), dtype=SUBSET_DTYPE)
    else:
        out[TASK_SET_COLUMN] = pd.array([pd.NA] * len(out), dtype=SUBSET_DTYPE)
    out["representative"] = pd.array(
        representative_flags(ids, spec.representative, split_frame).to_numpy(dtype=bool), dtype="boolean")
    return out


def assert_state_units(units: pd.DataFrame, *, hot_runs: bool = False) -> None:
    """A state task's units' gate (:func:`state_units`; beside :func:`assert_units`).

    Exactly :data:`STATE_UNIT_COLUMNS` and their dtypes; the key unique; ``kind`` ``hot`` or ``cold``; spans at
    midnight with ``start <= end``; a hot span's start key, anchor and window total, and its anchor at
    ``start + hot_pre``; a cold span's null; one task set per participant; no two spans of one kind of one
    person overlapping. With ``hot_runs`` (the task's ``spec.hot_runs``, :func:`state_runs`) a hot row is a run
    instead: ``hot_post`` 0, the run inside ``[anchor − hot_pre, anchor − 1]``, its start key the anchor's date,
    and the runs of one start sharing its anchor, ``hot_pre`` and hot state. The default reads whole windows, as
    every task without ``hot_runs`` does; either reading refuses the other's rows, so the wrong one never passes.

    Parameters
    ----------
    units : pandas.DataFrame
    hot_runs : bool
        Whether the task reads hot runs.

    Raises
    ------
    schema.SchemaError
    """
    table = "state units"
    if list(units.columns) != STATE_UNIT_COLUMNS:
        raise schema.SchemaError(f"{table}: columns must be exactly {STATE_UNIT_COLUMNS}, got {list(units.columns)}")
    for column, dtype in STATE_UNIT_DTYPES.items():
        if str(units[column].dtype) != dtype:
            raise schema.SchemaError(f"{table}: {column!r} has dtype {units[column].dtype}, expected {dtype}")
    if units.empty:
        return
    if units.duplicated(_STATE_KEY).any():
        raise schema.SchemaError(f"{table}: the key {_STATE_KEY} is not unique")
    stray = sorted(set(units["kind"].dropna()) - {HOT, COLD})
    if stray or units["kind"].isna().any():
        raise schema.SchemaError(f"{table}: kind is {HOT!r} or {COLD!r}, got {stray}")
    for column in ("start", "end"):
        if (units[column] != units[column].dt.normalize()).any() or units[column].isna().any():
            raise schema.SchemaError(f"{table}: {column} is a day at midnight on every row")
    if (units["start"] > units["end"]).any():
        raise schema.SchemaError(f"{table}: a span ends before it starts")
    hot = units["kind"] == HOT
    hot_cols = [models_schema.START_KEY, "anchor", "hot_pre", "hot_post"]
    if units.loc[hot, hot_cols].isna().any().any() or units.loc[~hot, hot_cols].notna().any().any():
        raise schema.SchemaError(f"{table}: {hot_cols} are set on every hot span and on no cold one")
    if hot_runs:
        _assert_hot_runs(units.loc[hot], table)
    else:
        expected = units.loc[hot, "start"] + pd.to_timedelta(units.loc[hot, "hot_pre"].astype("int64"), unit="D")
        if (expected != units.loc[hot, "anchor"]).any():
            raise schema.SchemaError(f"{table}: a hot span's anchor is its start + hot_pre")
    if units.groupby(schema.PARTICIPANT_ID_COLUMN, observed=True)[TASK_SET_COLUMN].nunique(dropna=False).gt(1).any():
        raise schema.SchemaError(f"{table}: a participant's spans carry more than one task set")
    ordered = units.sort_values([schema.PARTICIPANT_ID_COLUMN, "kind", "start"], kind="stable")
    same = (ordered[schema.PARTICIPANT_ID_COLUMN].shift() == ordered[schema.PARTICIPANT_ID_COLUMN]) \
        & (ordered["kind"].shift() == ordered["kind"])
    if (same & (ordered["start"] <= ordered["end"].shift())).any():
        raise schema.SchemaError(f"{table}: two spans of one kind of one participant overlap")


def _assert_hot_runs(hot: pd.DataFrame, table: str) -> None:
    """:func:`assert_state_units`' checks of hot rows that are runs (:func:`state_runs`)."""
    if (hot["hot_post"] != 0).any():
        raise schema.SchemaError(f"{table}: a hot run's hot_post is 0 (a hot window [H, 0])")
    first = hot["anchor"] - pd.to_timedelta(hot["hot_pre"].astype("int64"), unit="D")
    if (hot["start"] < first).any() or (hot["end"] >= hot["anchor"]).any():
        raise schema.SchemaError(f"{table}: a hot run lies in [anchor - hot_pre, anchor - 1]; the anchor day is not hot")
    if (hot[models_schema.START_KEY] != hot["anchor"].dt.strftime("%Y-%m-%d")).any():
        raise schema.SchemaError(f"{table}: a hot run's start_key is its anchor's date")
    shared = hot.groupby([schema.PARTICIPANT_ID_COLUMN, models_schema.START_KEY], observed=True)[
        ["anchor", "hot_pre", "label_state"]].nunique(dropna=False)
    if shared.gt(1).any().any():
        raise schema.SchemaError(f"{table}: the runs of one start share its anchor, hot_pre and hot state")


def state_units_hash(units: pd.DataFrame, *, versions: t.Mapping[str, str]) -> str:
    """A state task's units' hash: their content, independent of row order, and the ``label_source_version`` of the
    task labelling and every ``cold_in`` labelling, so a moved cold day moves the record."""
    ordered = units.sort_values(_STATE_KEY, kind="stable").reset_index(drop=True)
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(sorted(versions.items())), sort_keys=True).encode())
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def state_counts(units: pd.DataFrame) -> pd.DataFrame:
    """A state task's counts per task set and representative flag: scored starts, the people holding one, the
    cold-for-participant days and the people holding one. Individual-level aggregates, recorded with the
    experiment. A start is counted once however many runs it holds (``participant_id``, ``start_key``)."""
    pid = schema.PARTICIPANT_ID_COLUMN
    frame = units.assign(_days=((units["end"] - units["start"]) / _ONE_DAY).astype("int64") + 1,
                         _subset=units[TASK_SET_COLUMN].fillna("none").astype(str),
                         _rep=units["representative"].fillna(False).astype(bool))
    rows = []
    for (subset, rep), part in frame.groupby(["_subset", "_rep"], sort=True):
        hot, cold = part.loc[part["kind"] == HOT], part.loc[part["kind"] == COLD]
        n_starts = int(len(hot[[pid, models_schema.START_KEY]].drop_duplicates()))
        rows.append({"task_set": subset, "representative": bool(rep), "n_starts": n_starts,
                     "n_participants_with_start": int(hot[pid].nunique()), "n_cold_days": int(cold["_days"].sum()),
                     "n_participants_with_cold": int(cold[pid].nunique()),
                     "n_participants": int(part[pid].nunique())})
    return pd.DataFrame(rows, columns=["task_set", "representative", "n_starts", "n_participants_with_start",
                                       "n_cold_days", "n_participants_with_cold", "n_participants"])

