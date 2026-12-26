"""The other-events table: recorded events outside the condition studied, each with the window it may reach.

An analysis of a novelty detector's false alarms asks how many gather around events other than the condition it
watches (a short illness or a clinic visit, say), and a sensitivity labelling sets aside the days near them.
The **other-events table** holds those events for one labelling family, one row per event:

==================  ====================================================================================
``participant_id``  text, an identifier (``schema.ID_PATTERN``)
``kind``            the event's kind, one of the windows the table was written with
``event_start``     the event's first day (a date at midnight)
``event_end``       its last day: a visit's last day, a record's own day
``window_start``    ``event_start`` less the kind's ``days_before``
``window_end``      ``event_end`` plus one of the kind's ``days_after`` (both window ends included)
==================  ====================================================================================

It is named ``<labelling>__other_events`` (``labels.OTHER_EVENTS_SUFFIX``) and lives beside the label files, in
``labels/<name>.parquet``, a stem :func:`labels.list_labellings` skips: it is not a label file, and it is read by the
evaluation only, never by a detector. "Other" keeps it apart from the ``anchors``/``resumes`` events labellings
(``labels.EVENTS_ROLES``), which are the condition's own records.

The gate (:func:`assert_other_events`) holds no study's values: which kinds exist and how far each reaches are the
study's, passed in as :class:`EventWindow` values, and the writer records them in the file, so a reader checks the
rows against the windows they were written with. :func:`write_other_events` is the table's one writer.

**It is catalogued like every file of** ``labels/``: the writer seals it in ``labels/_CATALOGUE.json`` through
``labels.write_catalogue``, with an entry marking it as an other-events table (``labels.OTHER_EVENTS_KEY``, naming
the labelling it accompanies), the windows it was written with, its version (:func:`other_events_version`) under
``label_source_version``, and the study's own description. :func:`read_other_events` refuses a table whose entry is
missing, marks another kind of file, or seals other rows. Its name stays reserved: no labelling may take it, and
``labels.read_labelling`` refuses it.

**The settings a table was built with.** A study may record, under :data:`SETTINGS_KEY` of a catalogue entry (an
other-events table's, through :func:`write_other_events`' ``entry``, or a labelling's built from such a table), a
fingerprint of the settings it built them with: which kinds of event count and how far each reaches. The package
carries the value and never interprets it: :func:`read_other_events` returns it (``None`` where the entry has none),
and an analysis that reads the table records it, so a reading can say which settings its figures came from. Nothing
compares two such values.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io as _io
import json
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths
from riseup.preprocessing.outcomes import labels

__all__ = [
    "OTHER_EVENTS_COLUMNS",
    "SETTINGS_KEY",
    "WINDOWS_METADATA_KEY",
    "EventWindow",
    "OtherEventsTable",
    "assert_other_events",
    "other_events_version",
    "read_other_events",
    "table_version",
    "write_other_events",
]

#: The table's columns, in order.
OTHER_EVENTS_COLUMNS: tuple[str, ...] = ("participant_id", "kind", "event_start", "event_end", "window_start",
                                         "window_end")
_DATE_COLUMNS: tuple[str, ...] = OTHER_EVENTS_COLUMNS[2:]

#: The parquet metadata key under which the writer records the windows the rows were checked against.
WINDOWS_METADATA_KEY: bytes = b"riseup.other_events.windows"

#: The catalogue entry's key for a supplier's fingerprint of the settings a table or labelling was built with
#: (which kinds of event count, how far each reaches): carried, never interpreted.
SETTINGS_KEY: str = "settings"


@dataclasses.dataclass(frozen=True)
class EventWindow:
    """How far one kind of event reaches: ``[event_start − days_before, event_end + days_after]``, both included.

    Attributes
    ----------
    days_before : int
        Days before the event's first day, that day excluded (0: the window opens on the event).
    days_after : tuple of int
        The days after the event's last day the window may close on, that day excluded. More than one where the end
        depends on what the record says (``(30, 300, 500)``: 30, 300 or 500 days after it); ``(4,)`` for a window
        of 5 days from a one-day event.
    """

    days_before: int
    days_after: tuple[int, ...]

    def __post_init__(self) -> None:
        bad = [v for v in (self.days_before, *self.days_after)
               if isinstance(v, bool) or not isinstance(v, int) or v < 0]
        if bad or not self.days_after:
            raise ValueError(f"an event window holds whole numbers of days of at least 0, and at least one "
                             f"days_after; got days_before={self.days_before!r}, days_after={self.days_after!r}")

    def to_dict(self) -> dict[str, t.Any]:
        return {"days_before": self.days_before, "days_after": list(self.days_after)}


def _windows_json(windows: t.Mapping[str, EventWindow]) -> str:
    return json.dumps({k: windows[k].to_dict() for k in sorted(windows)}, sort_keys=True, separators=(",", ":"))


def _windows_from_json(text: str) -> dict[str, EventWindow]:
    return {k: EventWindow(int(v["days_before"]), tuple(int(a) for a in v["days_after"]))
            for k, v in json.loads(text).items()}


def assert_other_events(frame: pd.DataFrame, *, windows: t.Mapping[str, EventWindow],
                        name: str = "other-events table") -> None:
    """Assert a frame is an other-events table whose every window follows from its event's dates.

    Parameters
    ----------
    frame : pandas.DataFrame
        :data:`OTHER_EVENTS_COLUMNS`, in order.
    windows : mapping
        ``{kind: EventWindow}``: the kinds the table may hold and how far each reaches.
    name : str
        Used in every message.

    Raises
    ------
    ValueError
        Columns other than the table's; a missing value; an identifier that is not one; a kind the windows do not
        name; a date that is not a midnight date; an event that ends before it begins; a window that does not follow
        from its event's dates; a row twice.
    """
    if tuple(frame.columns) != OTHER_EVENTS_COLUMNS:
        raise ValueError(f"{name}: the columns are {list(frame.columns)}, and an other-events table holds exactly "
                         f"{list(OTHER_EVENTS_COLUMNS)}")
    if not windows:
        raise ValueError(f"{name}: no event windows were given, so no kind is known")
    nulls = [c for c in OTHER_EVENTS_COLUMNS if frame[c].isna().any()]
    if nulls:
        raise ValueError(f"{name}: missing values in {nulls}: every event has its kind, its dates and its window")
    pid = frame["participant_id"].astype("string")
    bad_id = ~pid.str.fullmatch(schema.ID_PATTERN.pattern).fillna(False)
    if bad_id.any():
        raise ValueError(f"{name}: {int(bad_id.sum())} participant_id values are not identifiers "
                         f"({schema.ID_PATTERN.pattern}), e.g. {pid[bad_id].iloc[0]!r}")
    kind = frame["kind"].astype("string")
    unknown = sorted(set(kind.unique()) - set(windows))
    if unknown:
        raise ValueError(f"{name}: kinds {unknown} are not among the event windows given ({sorted(windows)})")
    dates = {}
    for column in _DATE_COLUMNS:
        if not pd.api.types.is_datetime64_any_dtype(frame[column]):
            raise ValueError(f"{name}: {column} is {frame[column].dtype}, and the table's dates are datetimes")
        values = pd.to_datetime(frame[column])
        if (values != values.dt.normalize()).any():
            raise ValueError(f"{name}: {column} holds a time of day; the table's dates are days")
        dates[column] = values
    backwards = dates["event_end"] < dates["event_start"]
    if backwards.any():
        raise ValueError(f"{name}: {int(backwards.sum())} events end before they begin")
    before = kind.map({k: w.days_before for k, w in windows.items()}).astype("int64")
    wrong_start = dates["window_start"] != dates["event_start"] - pd.to_timedelta(before.to_numpy(), unit="D")
    after = (dates["window_end"] - dates["event_end"]).dt.days
    wrong_end = pd.Series([a not in windows[k].days_after for k, a in zip(kind, after)], index=frame.index)
    wrong = wrong_start.to_numpy() | wrong_end.to_numpy()
    if wrong.any():
        row = frame.loc[wrong].iloc[0]
        raise ValueError(f"{name}: {int(wrong.sum())} windows do not follow from their event's dates under the kind's "
                         f"window; first: {row['kind']} of {row['participant_id']} from "
                         f"{pd.Timestamp(row['event_start']).date()} to {pd.Timestamp(row['event_end']).date()}, "
                         f"window {pd.Timestamp(row['window_start']).date()} to "
                         f"{pd.Timestamp(row['window_end']).date()}, rule {windows[row['kind']].to_dict()}")
    twice = frame.duplicated()
    if twice.any():
        raise ValueError(f"{name}: {int(twice.sum())} rows appear twice: one row per event")


def _restore(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ("participant_id", "kind"):
        if column in out:
            out[column] = out[column].astype("string")
    for column in _DATE_COLUMNS:
        if column in out and not pd.api.types.is_datetime64_any_dtype(out[column]):
            try:
                out[column] = pd.to_datetime(out[column])
            except (TypeError, ValueError):
                pass
        if column in out and pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].astype("datetime64[ns]")
    return out


def other_events_version(frame: pd.DataFrame) -> str:
    """``"sha256:<16 hex>"`` of the rows, sorted, so a reordering keeps it and an edit changes it."""
    f = frame[list(OTHER_EVENTS_COLUMNS)].astype("string").sort_values(list(OTHER_EVENTS_COLUMNS), kind="stable")
    text = f.to_csv(index=False, lineterminator="\n")
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not schema.ID_PATTERN.fullmatch(name) or not name.endswith(
            labels.OTHER_EVENTS_SUFFIX) or name == labels.OTHER_EVENTS_SUFFIX:
        raise ValueError(f"{name!r} is not an other-events table's name: '<labelling>{labels.OTHER_EVENTS_SUFFIX}', "
                         f"a file name ({schema.ID_PATTERN.pattern})")


def write_other_events(root: paths.StorePath, name: str, frame: pd.DataFrame, *,
                       windows: t.Mapping[str, EventWindow], entry: t.Mapping[str, t.Any] | None = None,
                       filesystem=None, overwrite: bool = False, dry_run: bool = False) -> str:
    """Write an other-events table to ``labels/<name>.parquet``, the windows recorded in it, and seal it in the
    catalogue. The one writer.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    name : str
        ``<labelling>__other_events`` (``labels.OTHER_EVENTS_SUFFIX``).
    frame : pandas.DataFrame
        The table (:data:`OTHER_EVENTS_COLUMNS`), gated by :func:`assert_other_events` before a byte is written.
    windows : mapping
        ``{kind: EventWindow}``, recorded in the file under :data:`WINDOWS_METADATA_KEY` and in its catalogue entry.
    entry : mapping, optional
        The study's description for the catalogue entry (``family``, a study's marker, its settings' fingerprint
        under :data:`SETTINGS_KEY`, ...); it may not carry ``label_source_version``, ``labels.OTHER_EVENTS_KEY`` or
        ``windows``, which the writer sets.
    filesystem : pyarrow.fs.FileSystem, optional
    overwrite : bool
        Replace an existing file.
    dry_run : bool
        Check, and write nothing.

    Returns
    -------
    str
        :func:`other_events_version` of the rows.

    Raises
    ------
    FileExistsError
        The file exists and ``overwrite`` is not set (raised last).
    ValueError
        A bad name; rows the gate refuses; an entry that is not JSON, sets a key the writer sets, or holds a
        :data:`SETTINGS_KEY` that is not a non-empty string; a cloud ``root`` without ``filesystem``.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = paths.location(root, filesystem)
    _check_name(name)
    description = dict(entry or {})
    reserved = sorted({"label_source_version", labels.OTHER_EVENTS_KEY, "windows"} & set(description))
    if reserved:
        raise ValueError(f"the catalogue entry of {name!r} may not carry {reserved}: the writer sets them")
    if SETTINGS_KEY in description:
        _check_settings(description[SETTINGS_KEY], f"the catalogue entry of {name!r}")
    try:
        json.dumps(description)
    except (TypeError, ValueError) as error:
        raise ValueError(f"the catalogue entry of {name!r} must be JSON-serialisable: {error}") from None
    rows = _restore(frame[list(OTHER_EVENTS_COLUMNS)] if set(OTHER_EVENTS_COLUMNS) <= set(frame.columns) else frame)
    assert_other_events(rows, windows=windows, name=f"{labels.LABELS_DIRNAME}/{name}.parquet")
    rows = rows.sort_values(["participant_id", "event_start", "kind"], kind="stable").reset_index(drop=True)
    path = paths.join(root, labels.LABELS_DIRNAME, f"{name}.parquet")
    version = other_events_version(rows)
    if paths.exists(path, filesystem) and not overwrite:
        raise FileExistsError(f"{labels.LABELS_DIRNAME}/{name}.parquet exists: pass overwrite=True to replace it")
    if dry_run:
        return version
    table = pa.Table.from_pandas(rows, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           WINDOWS_METADATA_KEY: _windows_json(windows).encode("utf-8")})
    buffer = _io.BytesIO()
    pq.write_table(table, buffer)
    # The file and its catalogue entry go together: where the entry cannot be written, the file is put back as it
    # was (the previous file's bytes, or no file), so the root never holds rows its catalogue does not describe.
    previous = paths.read_bytes(path, filesystem) if paths.exists(path, filesystem) else None
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    try:
        labels.write_catalogue(
            root, {name: {**description, labels.OTHER_EVENTS_KEY: name[: -len(labels.OTHER_EVENTS_SUFFIX)],
                          "windows": json.loads(_windows_json(windows)), "label_source_version": version}},
            filesystem=filesystem)
    except BaseException:
        if previous is None:
            paths.remove_file(path, filesystem)
        else:
            paths.write_bytes(path, previous, filesystem)
        raise
    return version


def _check_settings(value: t.Any, where: str) -> None:
    if not (isinstance(value, str) and value):
        raise ValueError(f"{where}: {SETTINGS_KEY!r} holds a fingerprint of the settings the table was built with, a "
                         f"non-empty string; got {value!r}")


@dataclasses.dataclass(frozen=True)
class OtherEventsTable:
    """An other-events table as read: its rows, the windows they were written with, its version, and the settings'
    fingerprint its catalogue entry records (:data:`SETTINGS_KEY`; ``None`` where it records none, or where the
    entry was not read)."""

    name: str
    rows: pd.DataFrame
    windows: dict[str, EventWindow]
    version: str
    settings: str | None


def read_other_events(root: paths.StorePath, name: str, *, windows: t.Mapping[str, EventWindow] | None,
                      filesystem=None, byte_budget: int | None = None,
                      force_full_read: bool = False) -> OtherEventsTable:
    """Read an other-events table through its gate, against the windows it was written with and its catalogue entry.

    The entry must mark the file as an other-events table (``labels.OTHER_EVENTS_KEY``, naming the labelling it
    accompanies), record the windows the file records, and seal its rows (``label_source_version``, the table's
    :func:`other_events_version`). The settings' fingerprint it records under :data:`SETTINGS_KEY` is returned as
    :attr:`OtherEventsTable.settings`, never compared with anything.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    name : str
        ``<labelling>__other_events``.
    windows : mapping or None
        The windows the reader expects; ``None`` accepts those recorded. Given, they must equal the recorded ones.
    filesystem, byte_budget, force_full_read
        As ``labels.read_labelling``.

    Raises
    ------
    FileNotFoundError
        No such table.
    ValueError
        A bad name; over the byte budget; a file without recorded windows (not written by :func:`write_other_events`);
        recorded windows that differ from ``windows``; rows the gate refuses; no catalogue entry, an entry marking
        another kind of file, one sealing other rows or windows, or one whose :data:`SETTINGS_KEY` is not a
        non-empty string; a cloud ``root`` without ``filesystem``.
    """
    table = _read_table(root, name, windows=windows, filesystem=filesystem, byte_budget=byte_budget,
                        force_full_read=force_full_read)
    where = f"{labels.LABELS_DIRNAME}/{name}.parquet"
    entry = labels.catalogue_entry(labels.read_catalogue(root, filesystem=filesystem), name)
    if entry is None:
        raise ValueError(f"{where} has no entry in {labels.LABELS_DIRNAME}/{labels.CATALOGUE_FILENAME}: write it with "
                         "outcomes.other_events.write_other_events, which seals it there")
    if entry.get(labels.OTHER_EVENTS_KEY) != name[: -len(labels.OTHER_EVENTS_SUFFIX)]:
        raise ValueError(f"{where}'s catalogue entry does not mark it as the other-events table of "
                         f"{name[: -len(labels.OTHER_EVENTS_SUFFIX)]!r} ({labels.OTHER_EVENTS_KEY!r})")
    if entry.get("label_source_version") != table.version:
        raise ValueError(f"{where} holds rows {table.version}, and its catalogue entry sealed "
                         f"{entry.get('label_source_version')}: the file changed after it was written")
    if json.dumps(entry.get("windows"), sort_keys=True) != json.dumps(json.loads(_windows_json(table.windows)),
                                                                      sort_keys=True):
        raise ValueError(f"{where} records other windows than its catalogue entry")
    settings = entry.get(SETTINGS_KEY)
    if settings is not None:
        _check_settings(settings, f"{where}'s catalogue entry")
    return dataclasses.replace(table, settings=settings)


def table_version(root: paths.StorePath, name: str, *, filesystem=None) -> str:
    """An other-events table's version as read through its gate, without its catalogue entry: what
    ``labels.write_catalogue`` seals the entry with."""
    return _read_table(root, name, windows=None, filesystem=filesystem, byte_budget=None,
                       force_full_read=False).version


def _read_table(root: paths.StorePath, name: str, *, windows, filesystem, byte_budget,
                force_full_read) -> OtherEventsTable:
    """The table through its gate and its recorded windows; the catalogue is :func:`read_other_events`' check."""
    import pyarrow.parquet as pq

    root = paths.location(root, filesystem)
    _check_name(name)
    path = paths.join(root, labels.LABELS_DIRNAME, f"{name}.parquet")
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no other-events table {name!r}: {labels.LABELS_DIRNAME}/{name}.parquet does not "
                                "exist (a table not yet written, e.g. while a kind of event has no source)")
    message = budget.refusal(paths.size(path, filesystem), force=force_full_read, budget=byte_budget,
                             hint="raise the budget for this one file", force_flag="force_full_read=True",
                             budget_flag="byte_budget", root=path)
    if message:
        raise budget.OverBudget(message)
    table = pq.read_table(_io.BytesIO(paths.read_bytes(path, filesystem)))
    recorded = (table.schema.metadata or {}).get(WINDOWS_METADATA_KEY)
    if recorded is None:
        raise ValueError(f"{labels.LABELS_DIRNAME}/{name}.parquet records no event windows: write it with "
                         "outcomes.other_events.write_other_events")
    written = _windows_from_json(recorded.decode("utf-8"))
    if windows is not None and _windows_json(windows) != _windows_json(written):
        raise ValueError(f"{labels.LABELS_DIRNAME}/{name}.parquet was written with the windows {_windows_json(written)}, "
                         f"and the reader expects {_windows_json(windows)}")
    rows = _restore(table.to_pandas())
    assert_other_events(rows, windows=written, name=f"{labels.LABELS_DIRNAME}/{name}.parquet")
    return OtherEventsTable(name=name, rows=rows, windows=written, version=other_events_version(rows),
                            settings=None)
