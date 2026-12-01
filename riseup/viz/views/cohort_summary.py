"""One row per person, measured from the canonical tables: the cohort's recordings in numbers.

The store half of Explore ▸ Cohort. The
participants-file half -- who a filter keeps -- is :mod:`riseup.viz.views.cohort`
and reads nothing but that file; this module reads the store, so it follows
the rules for a cohort-scale read:

- **Priced before it runs** (:func:`plan_summary`, through ``io/budget``), and
  the page shows the price before anything is read.
- **Sampled by default when the read is not small.** Under
  :data:`READ_WHOLE_BELOW` the whole selection is read (every local root is far
  under it); above it, :data:`SAMPLE_SHARDS` shards spread across the store,
  and the page names the sample. Reading everything is offered only while it
  stays within the byte budget, and **the read that runs is held to the budget
  however it was chosen** -- whole, sampled or everyone.
- **Recorded days come from the epochs** (``segments.recorded_days_from_epochs``),
  never from ``daily``, which also carries the days between deployments.
  The coarsest resolution the store holds is read: recorded days are the same
  at every resolution, and the coarsest is the cheapest.

Counts are exact.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.tables import reduce
from riseup.preprocessing.tables import sessions as sessions_table
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing import segments
from riseup.viz.views import cohort as cohort_view
from riseup.viz.views import cohort_labels
from riseup.viz.views import recording as recording_view
from riseup.viz.words import plural
from riseup.viz.words import size_words

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: A read estimated below this is done whole without asking. A display choice
#: about how long a page may take, far below the byte budget; every local root
#: is under a megabyte.
READ_WHOLE_BELOW: int = 64 * 1024**2

#: Shards read when the whole selection is not read. Spread across the store
#: (``budget.select_shards``), because shard order can track enrolment date.
SAMPLE_SHARDS: int = 8

#: The per-person measures, in the order offered, with their words.
MEASURES: dict[str, str] = {
    "recorded_days": "Recorded days",
    "span_days": "Days from first to last",
    "valid_days": "Valid days",
    "nights": "Nights with a sleep window",
    "nights_flagged": "Nights flagged",
    "worn_percent": "Worn, of the time the device could tell (%)",
    "wear_known_percent": "Time the device could tell wear (%)",
}

#: The signals a person may have, in the order a cell lists them: the
#: channels a model could take as input (``recording.CHANNEL_ORDER``'s
#: signals, not its quality columns).
SIGNAL_CHANNELS: tuple[str, ...] = ("enmo", "steps", "hr_avg", "temp_avg", "eda_scl_mean")


def signal_words(channel: str) -> str:
    """A channel as a cell names it: its label without the unit, ``"Pulse rate (bpm)"`` -> ``"pulse rate"``."""
    label = recording_view.CHANNEL_LABELS.get(channel, channel).split(" (")[0]
    return label[:1].lower() + label[1:]


#: The summary table's columns, in words.
COLUMN_WORDS: dict[str, str] = {
    schema.PARTICIPANT_ID_COLUMN: "Participant",
    "n_sessions": "Sessions",
    "signals": "Signals",
    "first_day": "First day",
    "last_day": "Last day",
    **MEASURES,
}


@dataclasses.dataclass(frozen=True)
class SummaryPlan:
    """What measuring would read, and whether it may.

    Attributes
    ----------
    people : tuple of str
        The people the read covers: the requested ones held in the chosen
        shards.
    n_requested : int
        People asked for who have a recording.
    shards, n_shards : tuple of int, int
        The shards to read, out of the shards holding the requested people.
    epoch_length_s : int
        The resolution read.
    estimated_bytes : int or None
    full_bytes : int or None
        What reading every requested person would cost.
    sampled : bool
    full_allowed : bool
        Whether reading everyone stays within the byte budget.
    refusal : str or None
        Why this read may not run.
    """

    people: tuple[str, ...]
    n_requested: int
    shards: tuple[int, ...]
    n_shards: int
    epoch_length_s: int
    estimated_bytes: int | None
    full_bytes: int | None
    sampled: bool
    full_allowed: bool
    refusal: str | None


def _relative(root, path) -> str:
    """``path`` relative to ``root``, with forward slashes, as the tree listings write it."""
    return str(path)[len(str(root)):].lstrip("/\\").replace("\\", "/")


def _epochs_bytes(root, epoch_length_s: int, filesystem) -> int | None:
    """On-disk bytes of the one epochs table read, not every resolution beside it.

    A sharded table is a directory (``tree.store_sizes``), a single-file one a
    file (``tree.file_sizes``). Unlisted, it falls back to the whole ``epochs``
    directory: an overstatement, never an understatement.
    """
    from riseup.preprocessing.io import tree

    where = (
        (tree.store_sizes, canonical.canonical_shard_dir(
            root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)),
        (tree.file_sizes, canonical.canonical_path(
            root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)),
    )
    for listing, path in where:
        try:
            sizes = listing(root, filesystem=filesystem)
        except (FileNotFoundError, OSError):
            continue
        hit = sizes.loc[sizes["path"] == _relative(root, path), "n_bytes"]
        if len(hit):
            return int(hit.iloc[0])
    return budget.table_bytes(root, table="epochs", filesystem=filesystem)


def _estimate(root, epoch_length_s: int, fraction_shards: tuple[int, int], filesystem) -> int | None:
    n_selected, n_total = fraction_shards
    epochs = _epochs_bytes(root, epoch_length_s, filesystem)
    if epochs is None:
        return None
    total = budget.prorate(epochs, n_selected, n_total)
    for table in ("daily", "intervals"):
        measured = budget.estimate_read_bytes(root, n_selected=n_selected, n_total=n_total,
                                              table=table, filesystem=filesystem)
        total += measured or 0
    return total


def plan_summary(
    root: paths.StorePath,
    people: t.Sequence[str],
    *,
    read_all: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> SummaryPlan:
    """Price measuring ``people``, and choose whole or sampled.

    Parameters
    ----------
    root : Path or str
    people : sequence of str
        Whom to measure; those without a recording are left out.
    read_all : bool, optional
        Read every requested person even above :data:`READ_WHOLE_BELOW` --
        refused past the byte budget.
    """
    root = paths.location(root, filesystem)
    lengths = sorted(canonical.available_epoch_lengths(root, filesystem=filesystem))
    if not lengths:
        raise recording_view.StoreNotReadable("This dataset has no epochs table yet.")
    epoch_length_s = int(lengths[-1])
    listed = canonical.cohort_participants(root, "epochs", epoch_length_s=epoch_length_s,
                                           filesystem=filesystem)
    all_shards = sorted(int(i) for i in listed["shard_idx"].unique())
    wanted = listed[listed[schema.PARTICIPANT_ID_COLUMN].astype(str).isin({str(p) for p in people})]
    held = sorted(int(i) for i in wanted["shard_idx"].unique())
    n_total = max(len(all_shards), 1)
    full = _estimate(root, epoch_length_s, (len(held), n_total), filesystem) if held else 0
    full_allowed = full is not None and full <= budget.BYTE_BUDGET_WARN
    sampled = bool(held) and not read_all and (full is None or full >= READ_WHOLE_BELOW) \
        and len(held) > SAMPLE_SHARDS
    shards = tuple(budget.select_shards(held, SAMPLE_SHARDS)) if sampled else tuple(held)
    estimated = _estimate(root, epoch_length_s, (len(shards), n_total), filesystem) if shards else 0
    refusal = None
    if estimated is None:
        refusal = ("The size of this read could not be worked out, so it is not run. "
                   "Reading an unpriced store could move far more data than expected.")
    elif read_all and not full_allowed:
        refusal = (f"Reading everyone would move {size_words(full)}, over the "
                   f"{size_words(budget.BYTE_BUDGET_WARN)} limit for one read.")
    elif estimated > budget.BYTE_BUDGET_WARN:
        # The budget is on the read that runs, whichever way it was chosen: a
        # selection held in a few large parts is read whole without sampling,
        # and a sample of large parts is still a large read.
        refusal = (f"This read would move {size_words(estimated)}, over the "
                   f"{size_words(budget.BYTE_BUDGET_WARN)} limit for one read. Filter to "
                   "fewer people first.")
    covered = wanted[wanted["shard_idx"].astype(int).isin(set(shards))]
    return SummaryPlan(
        people=tuple(sorted(covered[schema.PARTICIPANT_ID_COLUMN].astype(str))),
        n_requested=int(len(wanted)),
        shards=shards,
        n_shards=len(held),
        epoch_length_s=epoch_length_s,
        estimated_bytes=estimated,
        full_bytes=full,
        sampled=sampled,
        full_allowed=bool(full_allowed),
        refusal=refusal,
    )


def plan_words(plan: SummaryPlan) -> str:
    """What the read is, in one sentence, before it runs."""
    size = size_words(plan.estimated_bytes, about=True)
    res = recording_view.resolution_label(plan.epoch_length_s)
    people = plural(plan.n_requested, "person", "people")
    if plan.sampled:
        return (f"Reads a sample: {len(plan.shards)} of the {plan.n_shards} batches of the canonical tables "
                f"holding these people ({len(plan.people):,} of {people}, {size}), from the {res} tables.")
    return f"Reads each person's days, nights and recorded time ({people}, {size}), from the {res} tables."


#: The columns a per-session summary carries (:func:`summarise` with ``by_session``):
#: the session's key, then the measures, without the person's session count.
SESSION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN,
    *(c for c in COLUMN_WORDS if c not in (schema.PARTICIPANT_ID_COLUMN, "n_sessions")),
)

#: Joins a person and a session into one grouping key; no identifier holds it
#: (identifiers are ``[A-Za-z0-9._-]``).
_KEY_SEPARATOR: str = "\x1f"


def _keys(frame: pd.DataFrame, by_session: bool) -> pd.Series:
    """Each row's grouping key: its person, or its person and session."""
    key = frame[schema.PARTICIPANT_ID_COLUMN].astype(str)
    if by_session:
        key = key + _KEY_SEPARATOR + frame[schema.SESSION_COLUMN].astype("string").fillna("").astype(str)
    return key.reset_index(drop=True)


def summarise(
    root: paths.StorePath,
    plan: SummaryPlan,
    *,
    by_session: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame:
    """One row per person of ``plan.people`` (:data:`COLUMN_WORDS`' columns), or per session.

    ``by_session`` measures each recording session on its own
    (:data:`SESSION_COLUMNS`), for a split by a column that changes between
    visits: every table's rows carry their ``session_id``, so a session's days,
    nights and wear are its own. A day between two sessions belongs to neither.

    Raises
    ------
    ValueError
        The plan carries a refusal.
    """
    if plan.refusal:
        raise ValueError(plan.refusal)
    columns = list(SESSION_COLUMNS if by_session else COLUMN_WORDS)
    if not plan.people:
        return pd.DataFrame(columns=columns)
    root = paths.location(root, filesystem)
    tables = ["epochs"]
    for table in ("daily", "intervals"):
        if canonical.canonical_table_state(root, table, filesystem=filesystem) == canonical.STATE_COMPLETE:
            tables.append(table)
    frames = canonical.read_canonical_tables(
        root, tables=tables, epoch_length_s=plan.epoch_length_s,
        participant_ids=list(plan.people), require_complete=True, filesystem=filesystem,
        progress=False,
    )
    epochs = frames["epochs"].reset_index(drop=True)
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    keys = _keys(epochs, by_session)
    days = segments.recorded_days_from_epochs(epochs)
    by_key = days["date"].groupby(_keys(days, by_session).to_numpy())
    wear = epochs["wear_flag"]
    known = wear.notna()
    grouped = pd.DataFrame({"_key": keys, "known": known.to_numpy(),
                            "worn": (wear.fillna(False).astype(bool) & known).to_numpy()})
    wear_sums = grouped.groupby("_key")[["known", "worn"]].sum()
    n_epochs = grouped.groupby("_key").size()

    named = pd.DataFrame({"_key": keys, pid: epochs[pid].astype(str).to_numpy(),
                          session: epochs[session].astype("string").to_numpy()}).drop_duplicates("_key")
    out = named.set_index("_key").sort_index()
    if not by_session:
        out = out.drop(columns=session)
        sessions = (epochs.assign(_key=keys.to_numpy(), _s=epochs[session].astype("string"))
                    .groupby("_key")["_s"].nunique())
        out["n_sessions"] = sessions.reindex(out.index).fillna(0).astype(int)
    present = [c for c in SIGNAL_CHANNELS if c in epochs.columns]
    held = epochs[present].notna().groupby(keys.to_numpy()).any() if present else None
    out["signals"] = ("" if held is None else
                      held.reindex(out.index).fillna(False).apply(
                          lambda row: ", ".join(signal_words(c) for c in present if row[c]), axis=1))
    out["first_day"] = pd.to_datetime(by_key.min()).reindex(out.index)
    out["last_day"] = pd.to_datetime(by_key.max()).reindex(out.index)
    out["recorded_days"] = by_key.nunique().reindex(out.index).fillna(0).astype(int)
    # First to last, both counted: a de-identifying date shift per person moves
    # both ends together, so this compares people where their dates cannot.
    out["span_days"] = ((out["last_day"] - out["first_day"]).dt.days + 1).astype("Int64")
    daily = frames.get("daily")
    if daily is not None and len(daily):
        daily = daily.reset_index(drop=True)
        valid = daily["is_valid_day"].groupby(_keys(daily, by_session).to_numpy()).sum()
        out["valid_days"] = valid.reindex(out.index).fillna(0).astype(int)
    else:
        out["valid_days"] = pd.NA
    intervals = frames.get("intervals")
    if intervals is not None and len(intervals):
        intervals = intervals.reset_index(drop=True)
        flagged = ~intervals["night_qc_pass"].astype("boolean").fillna(True)
        night_keys = _keys(intervals, by_session).to_numpy()
        out["nights"] = flagged.groupby(night_keys).size().reindex(out.index).fillna(0).astype(int)
        out["nights_flagged"] = flagged.groupby(night_keys).sum().reindex(out.index).fillna(0).astype(int)
    else:
        out["nights"] = pd.NA
        out["nights_flagged"] = pd.NA
    with np.errstate(invalid="ignore", divide="ignore"):
        k = wear_sums["known"].reindex(out.index).astype(float)
        out["worn_percent"] = (wear_sums["worn"].reindex(out.index) / k.where(k > 0) * 100).round(1)
        out["wear_known_percent"] = (k / n_epochs.reindex(out.index) * 100).round(1)
    return out.reset_index(drop=True)[columns]


#: The longest stretch's column, by its key, once a gap choice is made (:func:`longest_stretches`).
STRETCH_COLUMN: str = "longest_stretch_days"


#: The gap choice that adds the longest stretch, in the Coverage pane's words.
STRETCH_CHOICE_PLACEHOLDER: str = "none: choose one to add each person's longest stretch of whole days"
STRETCH_CHOICE_HELP: str = (
    "Each person's longest run of whole days (midnight to midnight), as feature windows are placed: "
    "a recording from Monday noon to Wednesday noon holds one. A stretch stops at each session and "
    "bridges up to this many empty days, as on Recording ▸ Coverage. It says who can enter a "
    "window or model needing that many days in a row."
)


def stretch_choice_label() -> str:
    """The gap choice's label: the Coverage pane's gap words, for the longest stretch."""
    from riseup.viz.views import coverage as coverage_view

    return f"Longest stretch · {coverage_view.GAP_LABEL[:1].lower()}{coverage_view.GAP_LABEL[1:]}"


def stretch_words(max_gap_days: int) -> str:
    """The longest stretch's column and measure name, with the gap it bridges."""
    from riseup.viz.views import coverage as coverage_view

    bridged = ("no empty day bridged" if int(max_gap_days) == 0
               else f"gaps up to {coverage_view.gap_words(max_gap_days)} bridged")
    return f"Longest stretch, whole days ({bridged})"


def longest_stretches(
    root: paths.StorePath,
    plan: SummaryPlan,
    *,
    max_gap_days: int,
    by_session: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.Series:
    """Each person's longest stretch in whole days, under a gap choice, indexed by ``participant_id``.

    With ``by_session``, each session's instead, indexed by ``participant_id``
    and ``session_id``: a stretch never crosses a session, so it is the
    session's own.

    Whole days as the feature sweep places windows (``classical.block_whole_days``,
    as Recording ▸ Features and Preprocess count them): a session from Monday
    noon to Wednesday noon holds one. Stretches stop at each session, as the
    Coverage pane draws them, and bridge empty days up to ``max_gap_days``,
    which has no default: it decides the answer. Read from the store's coverage
    table (one row per session-day), at the plan's resolution, for the plan's
    people only.
    """
    if plan.refusal:
        raise ValueError(plan.refusal)
    pid = schema.PARTICIPANT_ID_COLUMN
    if not plan.people:
        return pd.Series(dtype="int64", name=STRETCH_COLUMN)
    root = paths.location(root, filesystem)
    coverage = canonical.read_canonical_tables(
        root, tables=["coverage"], epoch_length_s=plan.epoch_length_s, participant_ids=list(plan.people),
        require_complete=True, filesystem=filesystem, progress=False)["coverage"]
    blocks = classical.block_whole_days(
        coverage, max_gap_days=int(max_gap_days), respect_sessions=True,
        deployment_regime=canonical.dataset_deployment_regime(root, filesystem=filesystem))
    if by_session:
        keys = [blocks[pid].astype(str), blocks[schema.SESSION_COLUMN].astype("string").fillna("").astype(str)]
        return blocks.groupby(keys)["whole_days"].max().astype("int64").rename(STRETCH_COLUMN)
    longest = blocks.groupby(blocks[pid].astype(str))["whole_days"].max()
    return longest.reindex(list(plan.people)).fillna(0).astype("int64").rename(STRETCH_COLUMN)


# --------------------------------------------------------------------------
# The distribution figure's model
# --------------------------------------------------------------------------

MISSING_GROUP = "Missing"
CONFLICT_GROUP = "Differs between visits"

#: A group is drawn as a box from this many people; below it, its people are
#: drawn as points alone. A display threshold: four values make no
#: distribution, and a box over one person is a line that looks like a result.
MIN_BOX_PEOPLE: int = 5


def draws_box(values: t.Sized) -> bool:
    """Whether a group of this many values is drawn as a box (:data:`MIN_BOX_PEOPLE`)."""
    return len(values) >= MIN_BOX_PEOPLE


def _number(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"


def group_words(values: t.Sequence[float] | np.ndarray) -> str:
    """A group's size, median and interquartile range, as its label beneath the figure says them.

    The quartiles are the ones a box draws (NumPy's linear percentiles), so the
    words and the box agree. One value has no range: its median is the value.
    """
    values = np.asarray(values, dtype=float)
    words = f"n = {len(values):,}"
    if not len(values):
        return words
    median = _number(float(np.median(values)))
    if len(values) < 2:
        return f"{words}\nmedian {median}"
    q1, q3 = np.percentile(values, [25, 75])
    return f"{words}\nmedian {median} (IQR {_number(float(q1))}–{_number(float(q3))})"


@dataclasses.dataclass(frozen=True)
class Distribution:
    """One measure over people, optionally split by a column or a label file.

    ``groups`` is ``[(label, values), ...]`` in display order; people with no
    value in the grouping column, or whose rows disagree, form their own
    groups rather than vanishing, and are named in ``grey``: the groups that
    are no value of the split, drawn apart from those that are.
    """

    measure: str
    label: str
    group_column: str | None
    groups: list[tuple[str, np.ndarray]]
    n_people: int
    sampled: bool
    grey: tuple[str, ...] = (MISSING_GROUP, CONFLICT_GROUP)
    n_sessions: int | None = None

    @property
    def subtitle(self) -> str:
        """Who the figure covers: people, or each session in its own visit's group."""
        words = (f"{self.n_people:,} people" if self.n_sessions is None else
                 f"{self.n_sessions:,} sessions of {self.n_people:,} people, each in the group of its own visit")
        return words + (" · a sample of the cohort" if self.sampled else "")


def measure_words(measure: str, *, max_gap_days: int | None = None) -> str:
    """A measure's words: one of :data:`MEASURES`, or the longest stretch under the gap it was counted with."""
    if measure in MEASURES:
        return MEASURES[measure]
    if measure == STRETCH_COLUMN and max_gap_days is not None:
        return stretch_words(max_gap_days)
    raise ValueError(f"measure must be one of {list(MEASURES)}, or {STRETCH_COLUMN!r} with its "
                     f"max_gap_days; got {measure!r}.")


#: A group's value as text (one definition, in the participants file's view).
level_words = cohort_view.level_words


def splits_by_session(spec: cohort_view.FilterColumn | None) -> bool:
    """Whether a split by this column measures each session: when the column changes between visits.

    A column about the person splits people, its few people whose visits
    differ kept apart; one that changes between visits (a treatment setting, say)
    describes a visit, so each session is measured on its own and falls in its
    own visit's group, rather than everyone with two settings in one lump.
    """
    return spec is not None and spec.level == cohort_view.LEVEL_VISIT


def split_columns(profile: cohort_view.Profile, specs: t.Sequence[cohort_view.FilterColumn]) -> list[str]:
    """The participants columns a measure can be split by, in the profile's order. **Pure.**

    A column about the person splits people when its agreed values group them
    (``Profile.groupable``). A column of a few values that changes between
    visits splits sessions (:func:`splits_by_session`), so it is offered even
    when few people hold one value throughout: per visit, its values do group.
    """
    by_visit = {s.column for s in specs
                if splits_by_session(s) and s.column_class in cohort_view.GROUPABLE_CLASSES}
    return [c for c in profile.columns["column"] if c in set(profile.groupable) | by_visit]


def read_sessions_table(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame | None:
    """The store's sessions table (``tables/sessions.read_sessions``), or ``None`` when it holds none."""
    return sessions_table.read_sessions(root, filesystem=filesystem)


def session_values(
    participants: pd.DataFrame,
    column: str,
    *,
    sessions: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Each store session's value of a participants column, from the visit row describing it. **Pure.**

    A session finds its row as the label command places a visit on sessions:
    through the store's sessions table where it has one
    (``tables/sessions.place_rows``), else by the participants file's
    ``session_id``, which then *is* the store's session.

    Returns
    -------
    pandas.DataFrame or None
        ``participant_id``, ``session_id``, ``value`` and ``status``
        (``reduce.AGREED``, ``reduce.DISAGREED`` when the rows describing a
        session hold different values, ``reduce.ABSENT`` when they hold none),
        one row per placed session. ``None`` when no row can be placed: no
        sessions table and no ``session_id`` in the file.
    """
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    if sessions is not None:
        placed = sessions_table.place_rows(sessions, participants)
        rows = pd.DataFrame({pid: placed[pid].astype(str).to_numpy(),
                             session: placed[session].astype(str).to_numpy(),
                             "value": participants[column].to_numpy()[placed["row"].to_numpy()]})
    elif session in participants.columns:
        named = participants[participants[session].notna()]
        rows = pd.DataFrame({pid: named[pid].astype(str).to_numpy(),
                             session: named[session].astype(str).to_numpy(),
                             "value": named[column].to_numpy()})
    else:
        return None
    grouped = rows.groupby([pid, session], sort=True)["value"]
    distinct = grouped.nunique(dropna=True)
    out = pd.DataFrame({"value": grouped.first().where(distinct == 1),
                        "status": np.select([distinct == 1, distinct == 0], [reduce.AGREED, reduce.ABSENT],
                                            default=reduce.DISAGREED)}, index=distinct.index)
    return out.reset_index()


def session_distribution(
    sessions_summary: pd.DataFrame,
    measure: str,
    *,
    placed: pd.DataFrame,
    group_column: str,
    sampled: bool = False,
    words: t.Mapping[str, cohort_view.ColumnWords] | None = None,
    max_gap_days: int | None = None,
) -> Distribution:
    """One measure over sessions, each in the group of its own visit's value (:func:`session_values`).

    A session no visit row describes, or whose row holds no value, is
    "Missing"; one described by rows that disagree, "Differs between visits".
    Groups are named and ordered as :func:`distribution` names them.
    """
    label = measure_words(measure, max_gap_days=max_gap_days)
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    column_words = cohort_view.words_for(words, group_column)
    measured = pd.DataFrame({pid: sessions_summary[pid].astype(str).to_numpy(),
                             session: sessions_summary[session].astype("string").fillna("").astype(str).to_numpy(),
                             "measure": pd.to_numeric(sessions_summary[measure], errors="coerce").to_numpy()})
    frame = measured.merge(placed, on=[pid, session], how="left")
    status = frame["status"].fillna(reduce.ABSENT).to_numpy()
    written = [level_words(v) for v in frame["value"].to_numpy()]
    frame["group"] = np.where(status == reduce.DISAGREED, CONFLICT_GROUP,
                              np.where(status == reduce.AGREED, written, MISSING_GROUP))
    frame = frame[frame["measure"].notna()]
    order = column_words.ordered(sorted(
        g for g in frame["group"].unique() if g not in (MISSING_GROUP, CONFLICT_GROUP)))
    order += [g for g in (CONFLICT_GROUP, MISSING_GROUP) if g in set(frame["group"])]
    groups = [(g if g in (MISSING_GROUP, CONFLICT_GROUP) else column_words.value(g),
               frame.loc[frame["group"] == g, "measure"].to_numpy()) for g in order]
    return Distribution(measure, label, group_column, groups, int(frame[pid].nunique()),
                        sampled, n_sessions=int(len(frame)))


def unplaced_words(column: str) -> str:
    """Why a column that changes between visits is split by person: no session can be matched to a visit."""
    return (f"{column} changes between visits, but no recording session can be matched to a visit: the "
            "participants file names no session_id and the store has no sessions table. Each person is "
            "shown once, and those whose visits differ are kept apart.")


def distribution(
    summary: pd.DataFrame,
    measure: str,
    *,
    participants: pd.DataFrame | None = None,
    group_column: str | None = None,
    sampled: bool = False,
    words: t.Mapping[str, cohort_view.ColumnWords] | None = None,
    label_split: cohort_labels.LabelSplit | None = None,
    max_gap_days: int | None = None,
) -> Distribution:
    """The values of one measure across people, split by ``group_column`` or ``label_split`` if given.

    Groups are named in the dictionary's words (``words``,
    :func:`riseup.viz.views.cohort.dictionary_words`) and come in its
    ``Levels`` order; without them, as the file writes them, in sorted order.
    Split by a label file (``label_split``), each person falls in their one
    state, in the file's order, or in a group of people it gives more than
    one state or none. ``max_gap_days`` names the gap a longest-stretch
    measure (:data:`STRETCH_COLUMN`) was counted under.
    """
    label = measure_words(measure, max_gap_days=max_gap_days)
    if label_split is not None and group_column is not None:
        raise ValueError("split by a participants column or by a label file, not both")
    values = pd.to_numeric(summary[measure], errors="coerce")
    ids = summary[schema.PARTICIPANT_ID_COLUMN].astype(str)
    if label_split is not None:
        grey = (cohort_labels.SEVERAL_GROUP, cohort_labels.UNLABELLED_GROUP)
        held = label_split.per_person.reindex(ids.to_numpy()).fillna(cohort_labels.UNLABELLED_GROUP)
        frame = pd.DataFrame({"group": held.to_numpy(), "value": values.to_numpy()}).dropna()
        present = set(frame["group"])
        order = [s.state for s in label_split.file.states if s.state in present]
        order += [g for g in grey if g in present]
        groups = [(g if g in grey else cohort_labels.state_name_words(label_split.file, g),
                   frame.loc[frame["group"] == g, "value"].to_numpy()) for g in order]
        return Distribution(measure, label, label_split.file.name, groups,
                            int(values.notna().sum()), sampled, grey=grey)
    if group_column is None or participants is None:
        groups = [("Everyone", values.dropna().to_numpy())]
    else:
        column_words = cohort_view.words_for(words, group_column)
        reduced = cohort_view.reduce_participants(participants)
        status = reduced.status[group_column].reindex(ids)
        agreed = reduced.values[group_column].reindex(ids)
        written = [level_words(v) for v in agreed.to_numpy()]
        group_of_person = np.where(status.to_numpy() == reduce.DISAGREED, CONFLICT_GROUP,
                                   np.where(status.to_numpy() == reduce.AGREED, written, MISSING_GROUP))
        frame = pd.DataFrame({"group": group_of_person, "value": values.to_numpy()}).dropna()
        order = column_words.ordered(sorted(
            g for g in frame["group"].unique() if g not in (MISSING_GROUP, CONFLICT_GROUP)))
        order += [g for g in (CONFLICT_GROUP, MISSING_GROUP) if g in set(frame["group"])]
        groups = [(g if g in (MISSING_GROUP, CONFLICT_GROUP) else column_words.value(g),
                   frame.loc[frame["group"] == g, "value"].to_numpy()) for g in order]
    return Distribution(measure, label, group_column, groups,
                        int(values.notna().sum()), sampled)


def with_stretch(summary: pd.DataFrame, longest: pd.Series) -> pd.DataFrame:
    """A summary with its longest stretch (:func:`longest_stretches`) as a column. **Pure.**

    Per person, or per session when ``summary`` and ``longest`` both are
    (:data:`SESSION_COLUMNS`, ``by_session``); a session with no whole day
    holds 0.
    """
    out = summary.copy()
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    if isinstance(longest.index, pd.MultiIndex):
        key = pd.MultiIndex.from_arrays([out[pid].astype(str).to_numpy(),
                                         out[session].astype("string").fillna("").astype(str).to_numpy()])
    else:
        key = out[pid].astype(str).to_numpy()
    out[STRETCH_COLUMN] = longest.reindex(key).fillna(0).astype("Int64").to_numpy()
    return out


def summary_table(summary: pd.DataFrame, *, max_gap_days: int | None = None) -> pd.DataFrame:
    """The summary in words, for display. A sessions column that is empty throughout is left out."""
    out = summary.copy()
    if "n_sessions" in out.columns and not (out["n_sessions"] > 0).any():
        out = out.drop(columns="n_sessions")
    for column in ("first_day", "last_day"):
        out[column] = pd.to_datetime(out[column]).dt.strftime("%d %b %Y")
    words = dict(COLUMN_WORDS)
    if STRETCH_COLUMN in out.columns:
        words[STRETCH_COLUMN] = measure_words(STRETCH_COLUMN, max_gap_days=max_gap_days)
    return out.rename(columns=words)


# --------------------------------------------------------------------------
# Who is in the dataset, and the people a filter keeps
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Membership:
    """The participants file against the store.

    ``n_file_only`` are people in the file with no recording (left out of
    processing, or not processed yet); ``n_store_only`` are recordings with no
    row in the file, which no condition on the file can match.
    """

    n_file: int
    n_store: int
    n_both: int
    n_file_only: int
    n_store_only: int
    #: The ids in the file with no recording, sorted: the ``n_file_only`` people, by name.
    not_recorded: tuple[str, ...] = ()


def membership(participants: pd.DataFrame | None, store_people: t.Sequence[str]) -> Membership:
    """Count the people in the file, in the store, and in each but not the other."""
    store = {str(p) for p in store_people}
    file = (set(participants[schema.PARTICIPANT_ID_COLUMN].astype(str))
            if participants is not None else set())
    return Membership(len(file), len(store), len(file & store), len(file - store),
                      len(store - file), tuple(sorted(file - store)))


def membership_words(m: Membership) -> str:
    """The membership in one line, each count in the singular where it is 1."""
    if not m.n_file:
        return (f"{plural(m.n_store, 'person', 'people')} {'has' if m.n_store == 1 else 'have'} a recording. "
                "There is no participants file, so there is nothing to filter by.")
    words = (f"{plural(m.n_file, 'person', 'people')} in the participants file · {m.n_both:,} "
             f"{'has' if m.n_both == 1 else 'have'} a recording"
             + (f" · {m.n_file_only:,} {'does' if m.n_file_only == 1 else 'do'} not (left out of processing, "
                "or not processed yet)" if m.n_file_only else ""))
    if m.n_store_only:
        words += (f" · {m.n_store_only:,} recording{'s have' if m.n_store_only != 1 else ' has'} "
                  "no row in the participants file")
    return words


NO_RECORDING = "no recording"


def matches_table(
    participants: pd.DataFrame | None,
    people: t.Sequence[str],
    store_people: t.Sequence[str],
    *,
    columns: t.Sequence[str] = (),
    summary: pd.DataFrame | None = None,
    words: t.Mapping[str, cohort_view.ColumnWords] | None = None,
    labels: t.Mapping[str, pd.Series] | None = None,
    max_gap_days: int | None = None,
) -> pd.DataFrame:
    """One row per person: whether they have a recording, the filter's columns and label files, the summary.

    The recording column is shown only when someone listed has none: when
    everyone has one it says nothing. A filter column shows the person's
    agreed value, in the dictionary's words where ``words`` gives them,
    "differs between visits" where their rows disagree, and nothing where no
    row has one. ``labels`` maps a column's header to each person's states in
    a label file (``viz.views.cohort_labels.states_cell``); a person the file
    never names has an empty cell.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    store = {str(p) for p in store_people}
    out = pd.DataFrame({COLUMN_WORDS[pid]: [str(p) for p in people]})
    if not out[COLUMN_WORDS[pid]].isin(store).all():
        out["Recording"] = ["yes" if p in store else NO_RECORDING for p in out[COLUMN_WORDS[pid]]]
    if participants is not None and columns:
        reduced = cohort_view.reduce_participants(participants)
        for column in columns:
            column_words = cohort_view.words_for(words, column)
            status = reduced.status[column].reindex(out[COLUMN_WORDS[pid]])
            agreed = reduced.values[column].reindex(out[COLUMN_WORDS[pid]])
            out[column] = [
                "differs between visits" if s == reduce.DISAGREED
                else (column_words.value(v) if s == reduce.AGREED else "")
                for s, v in zip(status.to_numpy(), agreed.to_numpy())
            ]
    for header, cells in (labels or {}).items():
        out[header] = cells.reindex(out[COLUMN_WORDS[pid]].to_numpy()).fillna("").to_numpy()
    if summary is not None and len(summary):
        shown = summary_table(summary, max_gap_days=max_gap_days)
        out = out.merge(shown, on=COLUMN_WORDS[pid], how="left")
    return out


__all__ = [
    "COLUMN_WORDS",
    "Membership",
    "NO_RECORDING",
    "matches_table",
    "membership",
    "membership_words",
    "CONFLICT_GROUP",
    "Distribution",
    "MEASURES",
    "MIN_BOX_PEOPLE",
    "MISSING_GROUP",
    "READ_WHOLE_BELOW",
    "SAMPLE_SHARDS",
    "SESSION_COLUMNS",
    "SIGNAL_CHANNELS",
    "STRETCH_CHOICE_HELP",
    "STRETCH_CHOICE_PLACEHOLDER",
    "STRETCH_COLUMN",
    "SummaryPlan",
    "distribution",
    "draws_box",
    "group_words",
    "longest_stretches",
    "measure_words",
    "level_words",
    "plan_summary",
    "plan_words",
    "read_sessions_table",
    "session_distribution",
    "session_values",
    "signal_words",
    "split_columns",
    "stretch_choice_label",
    "stretch_words",
    "splits_by_session",
    "unplaced_words",
    "with_stretch",
    "summarise",
    "summary_table",
]
