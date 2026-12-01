"""One participant's canonical record, read once for every view of it.

The Signal, Actigram and Coverage views all look at the same person, so they
share one bundle: :func:`load_recording` reads that participant's ``epochs``
at one resolution, their ``intervals`` and ``daily`` rows, and their label
spans from the supplied participants file once that file has passed its check
(``tables/participants.check_participants``), and says which channels actually
carry values. One participant's tables are a few MB at most, so this read
needs no budget; the cohort-scale reads a budget guards are listing who is in the store
(:func:`list_participants`, listings only) and anything aggregated over
people. Choosing whom to open on (:func:`opening_participant`) reads one
column of ``daily``, a batch of people at a time, and stops at the first
person with a valid day (:func:`valid_day_lookup`).

**Only a finished store is read.** A ``stale`` table returns the previous
build and a ``partial`` one may be missing this person, so both are refused
with the reason, the same rule the Dataset tab applies. ``intervals`` and
``daily`` are optional -- a stranger may bring only ``epochs`` -- and come back
empty when absent, never invented.

**The files read are recorded**, so a saved figure's sidecar can fingerprint
exactly what it was drawn from: the one table file on a single-file store, or
the one shard that holds this person on a sharded one, and nothing for a
sharded table that holds nothing of them.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing import labeling
from riseup.preprocessing import provenance
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.windowing import segments

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: Epoch channels, in the order a view offers them and picks a default from.
#: These are this package's own schema columns (``schema.EPOCH_COLUMNS``), not
#: any cohort's: a stranger's root offers whichever of them it populates.
CHANNEL_ORDER: tuple[str, ...] = (
    "enmo",
    "steps",
    "hr_avg",
    "temp_avg",
    "eda_scl_mean",
    "eda_scr_amplitude_sum",
    "eda_scr_count",
    "eda_valid_fraction",
    "bvp_quality_mean",
    "mad",
    "n_valid_minutes",
)

#: Each channel in words, with its unit. ``temp_avg`` deliberately names no
#: body site: it is skin temperature on some devices and the device's own on
#: others (``source`` says which), so a view appends the row's device
#: (:func:`device_words`) rather than claiming either.
CHANNEL_LABELS: dict[str, str] = {
    "enmo": "Movement (ENMO, g)",
    "steps": "Steps",
    "hr_avg": "Pulse rate (bpm)",
    "temp_avg": "Temperature (°C)",
    "eda_scl_mean": "Skin conductance level (µS)",
    "eda_scr_amplitude_sum": "Skin conductance responses, summed amplitude (µS)",
    "eda_scr_count": "Skin conductance responses (count)",
    "eda_valid_fraction": "Skin-contact quality (share of valid EDA)",
    "bvp_quality_mean": "Pulse signal quality (relative)",
    "mad": "Movement (MAD, g)",
    "n_valid_minutes": "Valid minutes",
}

#: Each channel's unit, for a label that names a quantity *of* the channel (a
#: window's mean, a daily-rhythm fit). Each appears in its channel's label; a
#: test holds the two together.
CHANNEL_UNITS: dict[str, str] = {
    "enmo": "g",
    "steps": "steps",
    "hr_avg": "bpm",
    "temp_avg": "°C",
    "eda_scl_mean": "µS",
    "eda_scr_amplitude_sum": "µS",
    "eda_scr_count": "count",
    "eda_valid_fraction": "share of valid EDA",
    "bvp_quality_mean": "relative",
    "mad": "g",
    "n_valid_minutes": "valid minutes",
}

#: Channels whose meaning depends on which device made the row, so their label
#: carries the device (:func:`device_words`).
SOURCE_DEPENDENT_CHANNELS: frozenset[str] = frozenset({"temp_avg", "hr_avg"})

#: What a row's device is called when ``provenance.device_model`` has no model
#: to give: no device record existed, or the records named more than one (an
#: All of Us participant who changed tracker, a sidecar that disagreed).
DEVICE_WORDS: dict[str, str] = {
    provenance.MODEL_UNKNOWN: "device not recorded",
    provenance.MODEL_CONTESTED: "more than one device",
}

#: The longest label timeline read for one person, in days. A guard against a
#: mistyped century in a label date (``build_label_timeline``'s own reason),
#: not a statement about any cohort: ten years is past every study here.
LABEL_TIMELINE_GUARD_DAYS: int = 3_660

#: The code each epoch slot's wear is given, on the Signal view's wear strip and
#: the actigram's wear grid alike, so the two views and what draws them agree.
#: ``NO_EPOCH`` is not a wear state: it is the absence of a row (the padding of
#: a partial day), which the other three must never be confused with.
WORN, NOT_WORN, WEAR_UNKNOWN, NO_EPOCH = 1, 0, -1, -2


class StoreNotReadable(RuntimeError):
    """The store cannot be read for this view, and the message says why."""


@dataclasses.dataclass(frozen=True)
class Recording:
    """Everything the recording views draw, for one participant at one resolution.

    Attributes
    ----------
    participant_id : str
    epoch_length_s : int
    epochs : pandas.DataFrame
        This participant's canonical epoch rows, sorted by ``timestamp``.
    intervals, daily : pandas.DataFrame
        Their rows of those tables; empty when the table is absent.
    labels : pandas.DataFrame
        ``start``, ``end`` (inclusive calendar days) and ``state``, one row per
        run of one state. Empty when the participants file has no labels for
        this person, and when their labels could not be read or placed
        (:attr:`labels_problem` then says why).
    label_states : tuple of str
        The cohort's label vocabulary in the order colours are assigned, so a
        state keeps its colour whichever states this person happens to have.
    labels_problem : str or None
        Why this person's labels are not shown although the participants file
        may hold some: the file failed its check, or the labels could not be
        placed on a timeline (``labeling.build_label_timeline``'s reason).
        ``None`` when the labels were read, or when there are none to read.
    deployment_regime : str or None
        The root's declared ``DeploymentRegime``.
    acronym : str or None
        The root's declared ``Acronym``, which :func:`device_words` needs to
        read a device model back out of ``source``.
    channels : tuple of str
        Channels of :data:`CHANNEL_ORDER` with at least one value for this
        person, in that order.
    sources : tuple of str
        Distinct ``source`` values on this person's epochs.
    files : tuple of (str, path)
        ``(table, path)`` for every file read, for a figure's sidecar; a
        sharded table that does not list this person opens no file and has no
        entry.
    """

    participant_id: str
    epoch_length_s: int
    epochs: pd.DataFrame
    intervals: pd.DataFrame
    daily: pd.DataFrame
    labels: pd.DataFrame
    label_states: tuple[str, ...]
    labels_problem: str | None
    deployment_regime: str | None
    acronym: str | None
    channels: tuple[str, ...]
    sources: tuple[str, ...]
    files: tuple[tuple[str, paths.StorePath], ...]

    @property
    def devices(self) -> tuple[str, ...]:
        """The devices behind :attr:`sources`, in words (:func:`device_words`)."""
        return device_words(self.sources, self.acronym)

    @property
    def first_date(self) -> pd.Timestamp:
        return self.epochs["timestamp"].min().normalize()

    @property
    def last_date(self) -> pd.Timestamp:
        return self.epochs["timestamp"].max().normalize()


def session_spans(rec: Recording) -> pd.DataFrame:
    """Each session's extent, in the order the sessions were recorded.

    Returns
    -------
    pandas.DataFrame
        ``session_id`` (``""`` for rows that carry none), ``start`` (first
        epoch), ``end`` (the end of the last epoch), ``first_date`` and
        ``last_date`` (the calendar days of those two epochs).
    """
    epochs = rec.epochs
    step = pd.Timedelta(rec.epoch_length_s, unit="s")
    spans = (
        pd.DataFrame(
            {"session_id": epochs["session_id"].astype("string").fillna(""),
             "timestamp": epochs["timestamp"]}
        )
        .groupby("session_id", sort=False)["timestamp"]
        .agg(start="min", last="max")
        .reset_index()
        .sort_values("start", kind="stable")
        .reset_index(drop=True)
    )
    return pd.DataFrame(
        {
            "session_id": spans["session_id"].astype(str),
            "start": spans["start"],
            "end": spans["last"] + step,
            "first_date": spans["start"].dt.normalize(),
            "last_date": spans["last"].dt.normalize(),
        }
    )


def session_choice_words(rec: Recording) -> dict[str, str]:
    """Each named session as a session picker offers it, its id and its dates. **Pure.**

    ``"ses-02 · 2026-03-01 to 2026-03-28"``: Recording's own picker and each
    slot of a comparison say a session alike.
    """
    spans = session_spans(rec)
    return {row.session_id: f"{row.session_id} · {row.first_date:%Y-%m-%d} to {row.last_date:%Y-%m-%d}"
            for row in spans.itertuples() if row.session_id}


def named_sessions(rec: Recording) -> tuple[str, ...]:
    """The recording's ``session_id`` values in recorded order; empty if it carries none."""
    return tuple(s for s in session_spans(rec)["session_id"] if s)


def resolution_label(epoch_length_s: int) -> str:
    """``60`` -> ``"1 min"``, ``3600`` -> ``"1 h"``: an epoch length in words."""
    seconds = int(epoch_length_s)
    if seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds % 60 == 0:
        return f"{seconds // 60} min"
    return f"{seconds} s"


def only_session(rec: Recording, session: str) -> Recording:
    """The same recording confined to one session: its epochs, its nights, its days.

    For showing one session of a person, or setting two side by side.
    ``daily`` rows carry no session for padded days, so they are kept by date,
    within the session's first and last day.

    Raises
    ------
    ValueError
        ``session`` is not one of :func:`named_sessions`.
    """
    if session not in named_sessions(rec):
        raise ValueError(f"{rec.participant_id} has no session {session!r}.")
    epochs = rec.epochs[rec.epochs["session_id"].astype("string") == session].reset_index(drop=True)
    first, last = epochs["timestamp"].min().normalize(), epochs["timestamp"].max().normalize()
    intervals = rec.intervals
    if len(intervals) and "session_id" in intervals.columns:
        intervals = intervals[intervals["session_id"].astype("string") == session]
    return _confine(rec, epochs, intervals, first, last)


#: The most recorded days the whole-record views (Actigram, Sleep, Features)
#: draw legibly at once. A row per day or night stays readable to about 8 weeks
#: in the sleep diary and 12 in the actigram (``render.mpl``'s row heights under
#: its height ceiling), so past this a recording opens on its first
#: :data:`DEFAULT_SPAN_DAYS` and the reader chooses the dates. E4 and EmbracePlus
#: recordings, days long, never reach it; a year of All of Us always does.
LEGIBLE_DAYS: int = 56

#: The lengths a long recording can be shown in, in calendar days; ``None`` is
#: all of it. Fixed lengths put two periods, or two people, on the same rows.
SPAN_LENGTHS: tuple[int | None, ...] = (14, 28, 56, 84, 365, None)

#: The length a long recording opens on: the longest every whole-record view
#: draws legibly.
DEFAULT_SPAN_DAYS: int = LEGIBLE_DAYS


def recorded_days(rec: Recording) -> int:
    """How many calendar days hold at least one epoch."""
    return int(rec.epochs["timestamp"].dt.normalize().nunique())


def needs_dates(rec: Recording) -> bool:
    """Whether the recording is too long to draw legibly whole (:data:`LEGIBLE_DAYS`).

    Counted in recorded days, not calendar days: sessions months apart are drawn
    with the gap between them folded, so they stay short.
    """
    return recorded_days(rec) > LEGIBLE_DAYS


def span_lengths(*recs: Recording) -> tuple[int | None, ...]:
    """The lengths worth offering: each of :data:`SPAN_LENGTHS` shorter than the longest recording, and all of it."""
    calendar = max((r.last_date - r.first_date).days + 1 for r in recs)
    return tuple(n for n in SPAN_LENGTHS if n is None or n < calendar)


def span_words(n_days: int | None) -> str:
    """``14`` -> ``"2 weeks"``, ``365`` -> ``"1 year"``, ``None`` -> ``"Whole recording"``."""
    if n_days is None:
        return "Whole recording"
    if n_days % 365 == 0:
        years = n_days // 365
        return f"{years} year{'s' if years != 1 else ''}"
    if n_days % 7 == 0:
        weeks = n_days // 7
        return f"{weeks} week{'s' if weeks != 1 else ''}"
    return f"{n_days} days"


def only_dates(rec: Recording, start: pd.Timestamp, n_days: int) -> Recording:
    """The same recording confined to ``n_days`` calendar days from ``start``: epochs, nights, days.

    A night belongs to the dates when its ``night_date`` does.

    Raises
    ------
    ValueError
        No epoch falls in those days (they sit in a hole in the recording).
    """
    first = pd.Timestamp(start).normalize()
    end = first + pd.Timedelta(days=int(n_days))
    stamps = rec.epochs["timestamp"]
    epochs = rec.epochs[(stamps >= first) & (stamps < end)].reset_index(drop=True)
    last = end - pd.Timedelta(days=1)
    if epochs.empty:
        raise ValueError(f"{rec.participant_id} has no recording from {first:%Y-%m-%d} "
                         f"to {last:%Y-%m-%d}.")
    intervals = rec.intervals
    if len(intervals) and "night_date" in intervals.columns:
        nights = pd.to_datetime(intervals["night_date"]).dt.normalize()
        intervals = intervals[(nights >= first) & (nights <= last)]
    return _confine(rec, epochs, intervals, first, last)


def _confine(
    rec: Recording, epochs: pd.DataFrame, intervals: pd.DataFrame,
    first: pd.Timestamp, last: pd.Timestamp,
) -> Recording:
    daily = rec.daily
    if len(daily):
        dates = pd.to_datetime(daily["date"])
        daily = daily[(dates >= first) & (dates <= last)]
    channels = tuple(c for c in CHANNEL_ORDER if c in epochs.columns and epochs[c].notna().any())
    sources = tuple(sorted(str(s) for s in epochs["source"].dropna().unique()))
    return dataclasses.replace(
        rec, epochs=epochs, intervals=intervals.reset_index(drop=True),
        daily=daily.reset_index(drop=True), channels=channels, sources=sources,
    )


def device_words(sources: t.Iterable[str], acronym: str | None) -> tuple[str, ...]:
    """The devices behind rows' ``source`` values, as a reader names them: ``("E4",)``.

    ``source`` is ``<acronym>_<model>`` (``provenance.compose_source``), so the
    model is read back with the root's ``Acronym`` (``provenance.device_model``):
    ``mystudy_E4`` is ``E4``, All of Us's ``aou_Charge-5`` is ``Charge-5``.
    A row with no device record, or whose records disagreed, is said in words
    (:data:`DEVICE_WORDS`); a source the acronym does not read (a root that
    declares none) is shown as it is. Sorted, each device once.
    """
    out = set()
    for source in sources:
        model = provenance.device_model(source, acronym)
        out.add(DEVICE_WORDS.get(model, model) if model is not None else str(source))
    return tuple(sorted(out))


def channel_label(channel: str, devices: t.Sequence[str] = ()) -> str:
    """A channel's axis label, with the device where the channel depends on it.

    ``devices`` are :func:`device_words` (a recording's :attr:`Recording.devices`).
    """
    label = CHANNEL_LABELS.get(channel, channel)
    if channel in SOURCE_DEPENDENT_CHANNELS and devices:
        label += " · " + ", ".join(sorted(devices))
    return label


def _require_complete(
    root, table: str, epoch_length_s: int | None, filesystem, *, optional: bool
) -> bool:
    """Whether ``table`` is readable; raise when a required one is not."""
    state = canonical.canonical_table_state(
        root, table, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    if state == canonical.STATE_COMPLETE:
        return True
    if state == canonical.STATE_ABSENT and optional:
        return False
    what = f"the {table} table" + (f" at {epoch_length_s} s" if epoch_length_s else "")
    reason = {
        canonical.STATE_ABSENT: "does not exist yet",
        canonical.STATE_PARTIAL: "was never marked finished, so this person may be missing from it",
        canonical.STATE_STALE: "is being rebuilt, and reading it now would show the previous build",
    }[state]
    raise StoreNotReadable(f"{what[0].upper()}{what[1:]} {reason}.")


def list_participants(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> tuple[str, ...]:
    """Who has epochs at this resolution, from listings and the shard index only.

    Raises
    ------
    StoreNotReadable
        The epoch table at this resolution is not finished.
    """
    _require_complete(root, "epochs", epoch_length_s, filesystem, optional=False)
    listed = canonical.cohort_participants(
        root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    return tuple(str(p) for p in listed["participant_id"])


#: How many people, in the picker's order, one read of ``daily`` asks about while
#: :func:`valid_day_lookup` looks for the person Recording opens on. It bounds
#: what one read holds (a row per person-day, two columns), and the first batch
#: nearly always answers.
VALID_DAY_BATCH: int = 64


def opening_participant(
    participants: t.Sequence[str],
    has_valid_day: t.Callable[[str], bool] | None,
) -> str | None:
    """Whom Recording opens on: the first of ``participants``, in their order, with a valid day.

    A first look at a dataset should land on a recording with something to
    see. The first people of a dataset in id order can be the ones with the
    least (the longitudinal demo's first person has no pulse sensor, so no day
    of theirs is valid), and opening on them reads as a dataset with nothing in
    it. Only the opening choice moves: the order is the picker's, and nobody
    is left out of it.

    People are asked about in order and the first match ends the search, so a
    lookup that reads the store (:func:`valid_day_lookup`) reads no further
    than it needs.

    Parameters
    ----------
    participants : sequence of str
        The picker's options, in its order.
    has_valid_day : callable or None
        Whether a person has at least one valid day; ``None`` when there is
        no evidence to ask (:func:`valid_day_lookup`).

    Returns
    -------
    str or None
        That person; the first person when nobody has a valid day or there is
        no evidence; ``None`` when there is nobody.
    """
    if not participants:
        return None
    if has_valid_day is not None:
        for participant_id in participants:
            if has_valid_day(participant_id):
                return participant_id
    return participants[0]


def valid_day_lookup(
    root: paths.StorePath,
    participants: t.Sequence[str],
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    batch: int = VALID_DAY_BATCH,
) -> t.Callable[[str], bool] | None:
    """Whether a person has at least one valid day, read from ``daily`` a batch of people at a time.

    The evidence is the store's own ``daily.is_valid_day``, the one definition
    of a valid day (``tables/daily.compute_daily_validity``). Asked about a
    person not yet read, the lookup reads that one column for them and the
    ``batch - 1`` people after them in ``participants``' order (for a sharded
    table, only the shards holding them), and answers later questions about
    any of them from what it read. So a cohort of thousands whose first person
    has a valid day costs one read of ``batch`` people's daily rows, and no
    other table is opened. A person ``daily`` holds no row of has no valid day.

    Parameters
    ----------
    root : Path or str
    participants : sequence of str
        The order the people will be asked about in (the picker's).
    filesystem : pyarrow.fs.FileSystem, optional
    batch : int, optional
        How many people one read asks about. Default :data:`VALID_DAY_BATCH`.

    Returns
    -------
    callable or None
        ``None`` when the store has no finished ``daily`` table (absent,
        partial or stale): there is no evidence, and nothing is read.
    """
    root = paths.location(root, filesystem)
    state = canonical.canonical_table_state(root, "daily", filesystem=filesystem)
    if state != canonical.STATE_COMPLETE:
        return None
    order = {participant_id: i for i, participant_id in enumerate(participants)}
    known: dict[str, bool] = {}

    def has_valid_day(participant_id: str) -> bool:
        if participant_id not in known:
            start = order.get(participant_id)
            asked = ([participant_id] if start is None
                     else list(participants[start:start + max(1, int(batch))]))
            daily = canonical.read_canonical_tables(
                root, tables=["daily"], participant_ids=asked, columns=["is_valid_day"],
                require_complete=True, filesystem=filesystem, progress=False,
            )["daily"]
            valid = set(daily.loc[daily["is_valid_day"].astype(bool), "participant_id"].astype(str))
            known.update((p, p in valid) for p in asked)
        return known[participant_id]

    return has_valid_day


def _file_of(root, table, participant_id, epoch_length_s, filesystem) -> paths.StorePath | None:
    """The one file a read of ``participant_id`` in ``table`` opens, or ``None``.

    A single file is read whole, so it is the file read whoever is in it. A
    sharded table opens only the shard its index lists the person in, and none
    when the index does not list them (a person with no nights in
    ``intervals``): naming a shard then would fingerprint a file holding
    nothing of theirs into a figure's sidecar.
    """
    single = canonical.canonical_path(
        root, table, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    if paths.exists(single, filesystem):
        return single
    listed = canonical.cohort_participants(
        root, table, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    match = listed.loc[listed["participant_id"] == participant_id, "shard_idx"]
    if not len(match):
        return None
    shard_dir = canonical.canonical_shard_dir(
        root, table, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    fmt = canonical.resolve_format(root, None, filesystem)
    idx = int(match.iloc[0])
    return paths.join(shard_dir, f"{canonical.SHARD_STEM.format(idx=idx)}.{fmt}")


def _read(root, table, participant_id, epoch_length_s, filesystem) -> pd.DataFrame:
    frames = canonical.read_canonical_tables(
        root,
        tables=[table],
        epoch_length_s=epoch_length_s,
        participant_ids=[participant_id],
        require_complete=True,
        filesystem=filesystem,
        progress=False,
    )
    return frames[table]


def labels_note(rec: Recording) -> str | None:
    """Why this person's labels are not drawn, as a sentence for the page; ``None`` if nothing stops them.

    Shown beside the recording, so a participants file that fails its check, or
    labels that cannot be placed, are seen rather than read as a person with no
    labels (:attr:`Recording.labels_problem`).
    """
    if rec.labels_problem is None:
        return None
    return f"Labels are not shown: {rec.labels_problem}."


def _no_labels() -> pd.DataFrame:
    """The labels of a person who has none: ``start``, ``end`` and ``state``, no rows."""
    return pd.DataFrame(
        {"start": pd.Series(dtype="datetime64[ns]"),
         "end": pd.Series(dtype="datetime64[ns]"),
         "state": pd.Series(dtype="string")}
    )


def label_spans(
    participants: pd.DataFrame | None,
    participant_id: str,
    epochs: pd.DataFrame,
    *,
    deployment_regime: str | None,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """One person's labels as runs of one state, and the cohort's vocabulary.

    Built through ``labeling.build_label_timeline`` -- the package's one
    reading of the label columns -- so span mode and session mode (a label per
    session, dated by that session's recorded days) come out the same shape.
    ``participants`` is a frame that passed
    ``tables/participants.check_participants``, as ``build_label_timeline``
    requires.

    Raises
    ------
    ValueError
        When this person's labels cannot be placed on a timeline, with
        ``build_label_timeline``'s reason (a span longer than
        :data:`LABEL_TIMELINE_GUARD_DAYS`, say). A refusal is raised rather than
        returned as an empty frame, which would draw the person as unlabelled.
    """
    empty = _no_labels()
    if participants is None or participants.empty:
        return empty, ()
    mode = labeling.detect_label_mode(participants)
    if mode == "none":
        return empty, ()
    vocabulary = tuple(
        sorted(participants[schema.LABEL_STATE_COLUMN].dropna().astype(str).unique())
    )
    mine = participants[participants[schema.PARTICIPANT_ID_COLUMN] == participant_id]
    blocks = None
    if mode == "session":
        days = segments.recorded_days_from_epochs(epochs)
        blocks = segments.find_coverage_blocks(
            days, max_gap_days=0, deployment_regime=deployment_regime
        )
    timeline = labeling.build_label_timeline(
        mine, max_timeline_days=LABEL_TIMELINE_GUARD_DAYS, mode=mode, blocks=blocks
    )
    if timeline.index.empty:
        return empty, vocabulary

    row = timeline.index.iloc[0]
    codes = timeline.codes[int(row["row_start"]):int(row["row_stop"])]
    names = {code: state for state, code in timeline.vocabulary.items()}
    # Run-length encode the day codes: one row per run of one labelled state.
    runs: list[tuple[int, int, str]] = []
    start = 0
    for offset in range(1, len(codes) + 1):
        if offset == len(codes) or codes[offset] != codes[start]:
            if codes[start] != labeling.LABEL_UNLABELLED:
                runs.append((start, offset - 1, names[int(codes[start])]))
            start = offset
    origin = pd.Timestamp(row["origin_date"])
    out = pd.DataFrame(
        {
            "start": [origin + pd.Timedelta(days=a) for a, _, _ in runs],
            "end": [origin + pd.Timedelta(days=b) for _, b, _ in runs],
            "state": pd.array([s for _, _, s in runs], dtype="string"),
        }
    )
    return (out if len(out) else empty), vocabulary


def _checked_participants(root, filesystem) -> tuple[pd.DataFrame | None, str | None]:
    """The supplied participants file once it has passed its check, or why it cannot be used.

    ``read_participants`` runs no check (its problems surface in
    ``check_participants``), and a label timeline is built only from a file
    that passed it: a file its check refuses gives no labels and its first
    problem, never a traceback for every participant. A root with no
    participants file is not a problem; it simply supplies no labels there.
    """
    try:
        supplied = participants_table.read_participants(root, filesystem=filesystem)
    except FileNotFoundError:
        return None, None
    except (ValueError, OSError) as exc:
        return None, f"the participants file cannot be read: {exc}"
    problems = participants_table.check_participants(supplied)
    if problems:
        return None, f"the participants file cannot be used: {problems[0]}"
    return supplied, None


def load_recording(
    root: paths.StorePath,
    participant_id: str,
    *,
    epoch_length_s: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> Recording:
    """Read one participant's record for the recording views.

    Parameters
    ----------
    root : Path or str
    participant_id : str
    epoch_length_s : int
        Which ``epochs`` table. Required: a store may hold several, and two
        resolutions are two tables.
    filesystem : pyarrow.fs.FileSystem, optional

    Raises
    ------
    StoreNotReadable
        A table this needs is not finished, or the person has no epochs.
    """
    root = paths.location(root, filesystem)
    _require_complete(root, "epochs", epoch_length_s, filesystem, optional=False)
    epochs = _read(root, "epochs", participant_id, epoch_length_s, filesystem)
    if epochs.empty:
        raise StoreNotReadable(f"{participant_id} has no epochs at {epoch_length_s} s.")
    epochs = epochs.sort_values("timestamp").reset_index(drop=True)
    files: list[tuple[str, paths.StorePath]] = [
        ("epochs", _file_of(root, "epochs", participant_id, epoch_length_s, filesystem))
    ]

    others: dict[str, pd.DataFrame] = {}
    for table in ("intervals", "daily"):
        if _require_complete(root, table, None, filesystem, optional=True):
            others[table] = _read(root, table, participant_id, None, filesystem)
            read = _file_of(root, table, participant_id, None, filesystem)
            if read is not None:
                files.append((table, read))
        else:
            others[table] = pd.DataFrame(
                columns=schema.SLEEP_EPISODE_COLUMNS if table == "intervals" else schema.DAILY_COLUMNS
            )

    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
    acronym = canonical.dataset_acronym(root, filesystem=filesystem)
    supplied, labels_problem = _checked_participants(root, filesystem)
    labels, states = _no_labels(), ()
    try:
        labels, states = label_spans(supplied, participant_id, epochs, deployment_regime=regime)
    except ValueError as exc:
        labels_problem = f"this person's labels could not be placed on their recording: {exc}"

    channels = tuple(
        c for c in CHANNEL_ORDER if c in epochs.columns and epochs[c].notna().any()
    )
    sources = tuple(sorted(str(s) for s in epochs["source"].dropna().unique()))
    return Recording(
        participant_id=participant_id,
        epoch_length_s=int(epoch_length_s),
        epochs=epochs,
        intervals=others["intervals"],
        daily=others["daily"],
        labels=labels,
        label_states=states,
        labels_problem=labels_problem,
        deployment_regime=regime,
        acronym=acronym,
        channels=channels,
        sources=sources,
        files=tuple(files),
    )


__all__ = [
    "CHANNEL_LABELS",
    "CHANNEL_ORDER",
    "CHANNEL_UNITS",
    "DEFAULT_SPAN_DAYS",
    "DEVICE_WORDS",
    "LEGIBLE_DAYS",
    "SPAN_LENGTHS",
    "LABEL_TIMELINE_GUARD_DAYS",
    "NOT_WORN",
    "NO_EPOCH",
    "Recording",
    "SOURCE_DEPENDENT_CHANNELS",
    "StoreNotReadable",
    "WEAR_UNKNOWN",
    "WORN",
    "channel_label",
    "device_words",
    "label_spans",
    "labels_note",
    "list_participants",
    "load_recording",
    "named_sessions",
    "needs_dates",
    "only_dates",
    "only_session",
    "recorded_days",
    "resolution_label",
    "session_choice_words",
    "session_spans",
    "span_lengths",
    "span_words",
]
