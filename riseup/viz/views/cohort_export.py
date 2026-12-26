"""Explore ▸ Cohort's tables as one zip of CSVs: the rows behind the page, for a researcher's own Table 1.

A paper's **Table 1** describes its cohort: counts, medians, proportions,
by group. Which statistics, which groups and how missing values are handled
are the researcher's choices, so the page hands over the rows rather than a
finished table: tidy tables joining on ``participant_id`` (and
``session_id``), with a dictionary saying what every column means, enough for
a person, or a language model, to compute what they choose.

What the zip holds (:func:`cohort_tables`, :func:`zip_bytes`):

``participants.csv``
    The participants file's rows for the people listed, as supplied: one row
    per visit where the file has visits. Free-text columns are left out unless
    asked for, by the preview's rule
    (:func:`riseup.viz.views.cohort.free_text_columns`).
``recordings_per_person.csv``
    Once the page has measured the recordings: one row per person measured
    (``cohort_summary.summarise``), with the longest stretch when a gap is
    chosen. A sampled read holds the sample (``about.json`` says so).
``recordings_per_session.csv``
    The same per recording session, where the store has sessions.
``labels/<name>.csv``
    Each label file the page uses, as a condition or a split: its rows for
    the people listed, every column, as the outcome gate reads them.
``columns.csv``
    What every column of every file means (:data:`DICTIONARY_COLUMNS`): the
    participants file's from its ``participants.json``, the measures' from
    :data:`MEASURE_DEFINITIONS`, the label files' from the outcome contract
    and their catalogue.
``about.json``
    What the page showed (:func:`about_record`): its filter, how the
    recordings were read, the gap, and which build of the store and which
    version of each file were read.

The rows are individual-level data, exact and unfloored, as the page shows
them. Where they go is the page's to offer and the
researcher's responsibility: a download on a local root, a file inside the
dataset folder on a governed one (:mod:`riseup.viz.extracts`).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import io
import json
import typing as t
import zipfile

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.preprocessing.tables import participants as participants_table
from riseup.viz import figures
from riseup.viz.views import cohort as cohort_view
from riseup.viz.views import cohort_summary as summary_view
from riseup.viz.views import model as model_view
from riseup.viz.words import plural

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: The files of the zip, by their path inside it.
PARTICIPANTS_FILE: str = "participants.csv"
PER_PERSON_FILE: str = "recordings_per_person.csv"
PER_SESSION_FILE: str = "recordings_per_session.csv"
LABELS_FOLDER: str = labels_io.LABELS_DIRNAME
COLUMNS_FILE: str = "columns.csv"
ABOUT_FILE: str = "about.json"

#: The version of ``about.json``'s shape, so a reader can tell old from new.
ABOUT_VERSION: int = 1

#: The columns of ``columns.csv``: one row per column of every file. ``levels``
#: is a JSON object, each value the file writes and what it means.
DICTIONARY_COLUMNS: tuple[str, ...] = ("file", "column", "title", "description", "units", "levels")

#: A zip entry's date: fixed, so the same tables give the same bytes (``about.json`` records when).
_ENTRY_DATE: tuple[int, int, int, int, int, int] = (1980, 1, 1, 0, 0, 0)

#: What each file holds, for ``about.json``.
FILE_WORDS: dict[str, str] = {
    PARTICIPANTS_FILE: "The participants file's rows for the people listed, as supplied (one row per visit "
                       "where the file has visits).",
    PER_PERSON_FILE: "The recordings in numbers, one row per person measured.",
    PER_SESSION_FILE: "The recordings in numbers, one row per recording session.",
    LABELS_FOLDER: "Each label file the page used, its rows for the people listed.",
    COLUMNS_FILE: "What every column of every file means.",
}

#: The reserved columns of the participants file and the label files, in
#: words, for a column its dictionary does not describe.
RESERVED_WORDS: dict[str, str] = {
    schema.PARTICIPANT_ID_COLUMN: "The participant's identifier.",
    schema.SESSION_COLUMN: "The visit or recording session the row describes.",
    "timestamp": "When this row's category became true.",
    schema.LABEL_SPAN_COLUMNS[0]: "The first day of the labelled period, in the participant's local calendar; "
                                  "included.",
    schema.LABEL_SPAN_COLUMNS[1]: "The last day of the labelled period; included.",
    schema.LABEL_STATE_COLUMN: "The category the row's period or visit is labelled with.",
    schema.OCCASION_COLUMN: "The study visit the session belongs to, where one visit was recorded as several "
                            "sessions.",
}

#: What each measure of the recordings counts (``cohort_summary.summarise``),
#: and its unit. A *time bin* is one row of the store's recordings, an epoch
#: at the resolution ``about.json`` names (``epoch_length_s``).
MEASURE_DEFINITIONS: dict[str, tuple[str, str]] = {
    schema.PARTICIPANT_ID_COLUMN: ("The participant, as the participants file and the recordings name them.", ""),
    schema.SESSION_COLUMN: ("The recording session (a visit or a deployment), as the recordings name it.", ""),
    "n_sessions": ("How many recording sessions the person has.", "sessions"),
    "signals": ("The signals with at least one value in the recordings, by name.", ""),
    "first_day": ("The first calendar day with a recorded time bin.", "date"),
    "last_day": ("The last calendar day with a recorded time bin.", "date"),
    "recorded_days": ("Calendar days with at least one recorded time bin; a day between two sessions is not "
                      "counted.", "days"),
    "span_days": ("Days from the first recorded day to the last, both counted.", "days"),
    "valid_days": ("Days the canonical `daily` table marks valid (is_valid_day). Empty when the dataset has no "
                   "`daily` table.", "days"),
    "nights": ("Nights with a sleep window in the canonical `intervals` table. Empty when it has none.", "nights"),
    "nights_flagged": ("Of those nights, the ones that failed the night's quality check (night_qc_pass is "
                       "false).", "nights"),
    "worn_percent": ("Time bins marked worn, as a percentage of those whose wear the device could tell "
                     "(wear_flag known).", "%"),
    "wear_known_percent": ("Time bins whose wear the device could tell, as a percentage of all recorded time "
                           "bins.", "%"),
}


def stretch_definition(max_gap_days: int) -> str:
    """What the longest stretch counts, under the gap it was counted with."""
    from riseup.viz.views import coverage as coverage_view

    bridged = ("bridging no empty day" if int(max_gap_days) == 0
               else f"bridging empty days up to {coverage_view.gap_words(max_gap_days)}")
    return ("The longest run of whole days (midnight to midnight) within one session, "
            f"{bridged}, as feature windows are placed.")


# --------------------------------------------------------------------------
# What the page's filter was, for about.json
# --------------------------------------------------------------------------


def _plain(value: t.Any) -> t.Any:
    """A filter's value as JSON holds it: a number stays one, anything else is written as the page writes it."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (_dt.date, pd.Timestamp)):
        return pd.Timestamp(value).date().isoformat()
    return cohort_view.level_words(value)


def filter_record(
    conditions: t.Sequence[cohort_view.Condition],
    *,
    label_state: str | None = None,
    label_files: t.Mapping[str, t.Sequence[str]] | None = None,
) -> list[dict[str, t.Any]]:
    """The page's filter as plain JSON, one entry per condition. **Pure.**

    ``label_files`` maps each label file used as a condition to the states
    it keeps; ``label_state`` is the participants file's own "Has a period
    labelled". Recorded so a reader can say who the rows are.
    """
    out: list[dict[str, t.Any]] = []
    for c in conditions:
        entry: dict[str, t.Any] = {"column": c.column}
        if c.values:
            entry["values"] = [_plain(v) for v in c.values]
        if c.low is not None or c.high is not None:
            entry["between"] = [None if c.low is None else _plain(c.low),
                                None if c.high is None else _plain(c.high)]
        entry["visits_that_differ"] = c.conflicts
        out.append(entry)
    for name, states in (label_files or {}).items():
        out.append({"label_file": name, "states": sorted(str(s) for s in states)})
    if label_state is not None:
        out.append({"column": schema.LABEL_STATE_COLUMN, "has_a_period_labelled": str(label_state)})
    return out


# --------------------------------------------------------------------------
# The tables
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CohortTables:
    """The zip's tables and their dictionary.

    Attributes
    ----------
    files : dict
        Each table by its path inside the zip, in the order written.
    columns : pandas.DataFrame
        ``columns.csv``: :data:`DICTIONARY_COLUMNS`, one row per column of
        every file.
    withheld : tuple of str
        Free-text columns of the participants file left out. Empty when they
        were asked for, or there are none.
    """

    files: dict[str, pd.DataFrame]
    columns: pd.DataFrame
    withheld: tuple[str, ...]


def has_sessions(per_person: pd.DataFrame | None) -> bool:
    """Whether anyone measured has a recording session: else there is no per-session table to write."""
    return (per_person is not None and "n_sessions" in per_person.columns
            and bool((pd.to_numeric(per_person["n_sessions"], errors="coerce") > 0).any()))


def _people(frame: pd.DataFrame, people: set[str]) -> pd.DataFrame:
    return frame[frame[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(people)].reset_index(drop=True)


def _levels(levels: t.Iterable[tuple[str, str]]) -> str:
    pairs = dict(levels)
    return json.dumps(pairs, ensure_ascii=False) if pairs else ""


def _row(file: str, column: str, title: str | None = None, description: str | None = None,
         units: str | None = None, levels: str = "") -> dict[str, str]:
    return {"file": file, "column": column, "title": title or "", "description": description or "",
            "units": units or "", "levels": levels}


def _participant_rows(frame: pd.DataFrame, words: t.Mapping[str, cohort_view.ColumnWords] | None) -> list[dict]:
    rows = []
    for column in frame.columns:
        w = cohort_view.words_for(words, str(column))
        # The title is the whole description where that fits in one (``ColumnWords``).
        described = w.description or w.title
        rows.append(_row(PARTICIPANTS_FILE, str(column), w.title,
                         described or (None if w.units or w.levels else RESERVED_WORDS.get(str(column))),
                         w.units, _levels(w.levels)))
    return rows


def _measure_rows(file: str, frame: pd.DataFrame, max_gap_days: int | None) -> list[dict]:
    rows = []
    for column in frame.columns:
        if column == summary_view.STRETCH_COLUMN:
            if max_gap_days is None:
                raise ValueError(f"{summary_view.STRETCH_COLUMN} needs the gap it was counted with (max_gap_days).")
            rows.append(_row(file, column, summary_view.stretch_words(max_gap_days),
                             stretch_definition(max_gap_days), "days"))
            continue
        description, units = MEASURE_DEFINITIONS.get(column, ("", ""))
        title = summary_view.COLUMN_WORDS.get(column, "Session" if column == schema.SESSION_COLUMN else column)
        rows.append(_row(file, column, title, description, units))
    return rows


def _label_rows(file: str, frame: pd.DataFrame, f: model_view.LabelFile) -> list[dict]:
    rows = []
    for column in frame.columns:
        description = RESERVED_WORDS.get(str(column), "")
        levels = ""
        if column == schema.LABEL_STATE_COLUMN:
            description = " ".join(part for part in (
                f"The state {f.name} gives the row.", f.description or "") if part)
            levels = _levels((s.state, s.description or s.state) for s in f.states)
        rows.append(_row(file, str(column), None, description, None, levels))
    return rows


def cohort_tables(
    *,
    participants: pd.DataFrame | None,
    people: t.Sequence[str],
    words: t.Mapping[str, cohort_view.ColumnWords] | None = None,
    per_person: pd.DataFrame | None = None,
    per_session: pd.DataFrame | None = None,
    max_gap_days: int | None = None,
    labels: t.Sequence[tuple[model_view.LabelFile, pd.DataFrame]] = (),
    include_free_text: bool = False,
    settings: cohort_view.ProfileSettings = cohort_view.ProfileSettings(),
) -> CohortTables:
    """The tables of the page's zip, each restricted to the people listed. **Pure.**

    Parameters
    ----------
    participants : pandas.DataFrame or None
        The participants file as supplied (``tables.participants.read_participants``);
        ``None`` when the root has none.
    people : sequence of str
        The people the page lists: who the filter keeps.
    words : mapping, optional
        The dictionary's words (``cohort.dictionary_words``).
    per_person, per_session : pandas.DataFrame, optional
        The measured summaries (``cohort_summary.summarise``, per person and
        with ``by_session``), with the longest stretch where one was added
        (``cohort_summary.with_stretch``). ``None`` until the page measures.
    max_gap_days : int, optional
        The gap the longest stretch was counted with; required when a summary
        carries it.
    labels : sequence of (LabelFile, DataFrame)
        Each label file used and its rows (``cohort_labels.read_rows``).
    include_free_text : bool, default False
        Keep the participants file's free-text columns, which are otherwise
        left out, measured over the whole file as the preview measures them.
    settings : ProfileSettings, optional
        What "free text" means (``cohort.ProfileSettings``).
    """
    kept = {str(p) for p in people}
    files: dict[str, pd.DataFrame] = {}
    dictionary: list[dict] = []
    withheld: tuple[str, ...] = ()
    if participants is not None:
        withheld = () if include_free_text else cohort_view.free_text_columns(participants, settings)
        rows = _people(participants.drop(columns=list(withheld)), kept)
        files[PARTICIPANTS_FILE] = rows
        dictionary += _participant_rows(rows, words)
    if per_person is not None:
        person = per_person.reset_index(drop=True)
        if "n_sessions" in person.columns and not has_sessions(person):
            person = person.drop(columns="n_sessions")
        files[PER_PERSON_FILE] = person
        dictionary += _measure_rows(PER_PERSON_FILE, person, max_gap_days)
    if per_session is not None and has_sessions(per_person):
        files[PER_SESSION_FILE] = per_session.reset_index(drop=True)
        dictionary += _measure_rows(PER_SESSION_FILE, files[PER_SESSION_FILE], max_gap_days)
    for f, label_rows in labels:
        path = f"{LABELS_FOLDER}/{f.name}.csv"
        files[path] = _people(label_rows, kept)
        dictionary += _label_rows(path, files[path], f)
    columns = pd.DataFrame(dictionary, columns=list(DICTIONARY_COLUMNS))
    return CohortTables(files=files, columns=columns, withheld=withheld)


# --------------------------------------------------------------------------
# What the page read, for about.json
# --------------------------------------------------------------------------


def measured_record(plan: summary_view.SummaryPlan) -> dict[str, t.Any]:
    """How the recordings were read: who, whether sampled, at which resolution."""
    return {"n_people": len(plan.people), "n_requested": plan.n_requested, "sampled": plan.sampled,
            "shards": [int(s) for s in plan.shards], "n_shards": plan.n_shards,
            "epoch_length_s": int(plan.epoch_length_s)}


def sources_record(
    root: paths.StorePath,
    label_files: t.Sequence[str] = (),
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> dict[str, t.Any]:
    """Which version of each file the tables came from, named relative to the root.

    The participants file and its dictionary by a content hash
    (``figures.fingerprint``), the store by its complete build
    (``canonical.complete_build_id``; ``None`` where the build is unknown: a
    store built before build records, or one whose last build has not
    finished, whose tables are no finished build's), each label file by the
    ``label_source_version`` its catalogue entry records (the outcome gate
    refuses a file that disagrees with it).
    """
    root = paths.location(root, filesystem)
    out: dict[str, t.Any] = {}
    try:
        source = participants_table.find_participants_file(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError):
        source = None
    if source is not None:
        out["participants"] = {"file": figures.relative_to_root(root, source),
                               "fingerprint": figures.fingerprint(source, filesystem)}
        dictionary = paths.join(root, participants_table.DICTIONARY_FILENAME)
        if paths.exists(dictionary, filesystem):
            out["participants_dictionary"] = {"file": figures.relative_to_root(root, dictionary),
                                              "fingerprint": figures.fingerprint(dictionary, filesystem)}
    out["store_build_id"] = canonical.complete_build_id(root, filesystem=filesystem)
    if label_files:
        catalogue = labels_io.read_catalogue(root, filesystem=filesystem)
        out["label_files"] = {
            name: {"file": f"{LABELS_FOLDER}/{name}.parquet",
                   "label_source_version": (labels_io.catalogue_entry(catalogue, name) or {}).get("label_source_version")}
            for name in label_files
        }
    return out


def about_record(
    tables: CohortTables,
    *,
    filter: t.Sequence[dict[str, t.Any]],
    n_listed: int,
    n_recorded: int,
    measured: summary_view.SummaryPlan | None,
    max_gap_days: int | None,
    sources: t.Mapping[str, t.Any],
) -> dict[str, t.Any]:
    """``about.json``: what the page showed and what the tables were read from. Parameters only, never rows."""
    held = {path: FILE_WORDS[LABELS_FOLDER if path.startswith(f"{LABELS_FOLDER}/") else path]
            for path in (*tables.files, COLUMNS_FILE)}
    return {
        "about_version": ABOUT_VERSION,
        "page": "Explore ▸ Cohort",
        "files": held,
        "joins_on": [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN],
        "people_listed": int(n_listed),
        "people_with_a_recording": int(n_recorded),
        "filter": list(filter),
        "recordings": None if measured is None else measured_record(measured),
        "longest_stretch_max_gap_days": None if max_gap_days is None else int(max_gap_days),
        "free_text_withheld": list(tables.withheld),
        "sources": dict(sources),
        "riseup_version": figures.riseup_version(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def zip_bytes(tables: CohortTables, about: t.Mapping[str, t.Any]) -> bytes:
    """The zip: every table as UTF-8 CSV, ``columns.csv`` and ``about.json``. **Pure.**

    Each entry carries a fixed date, so only ``about.json``'s own time tells
    two zips of the same tables apart. A missing value is an empty cell.
    """
    entries = {**{path: _csv(frame) for path, frame in tables.files.items()},
               COLUMNS_FILE: _csv(tables.columns),
               ABOUT_FILE: (json.dumps(about, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in entries.items():
            info = zipfile.ZipInfo(path, date_time=_ENTRY_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buffer.getvalue()


# --------------------------------------------------------------------------
# The page's words
# --------------------------------------------------------------------------


#: Why a governed root saves the tables rather than downloading them.
GOVERNED_WORDS: str = (
    "This dataset is in cloud storage, so the tables are saved into the dataset folder, where they "
    "stay, rather than downloaded to this computer. Taking a copy out is yours to decide, under your data "
    "use agreement."
)


def extract_words(*, n_people: int, has_participants: bool, measured: bool, per_session: bool,
                  label_files: t.Sequence[str]) -> str:
    """What the zip holds, in one paragraph, for the page."""
    parts = []
    if has_participants:
        parts.append(f"the participants file's rows for the {n_people:,} "
                     f"{'person' if n_people == 1 else 'people'} listed")
    if measured:
        parts.append("their recordings in numbers, per person" + (" and per session" if per_session else ""))
    if label_files:
        parts.append(f"the rows of {plural(len(label_files), 'label file')} used here ("
                     + ", ".join(label_files) + ")")
    parts.append("what every column means")
    words = ("A zip of CSV tables that join on participant_id: " + ", ".join(parts[:-1])
             + (", and " if len(parts) > 1 else "") + parts[-1] + ".")
    if not measured:
        words += " Measure the recordings above to add their summaries."
    return words


__all__ = [
    "ABOUT_FILE",
    "ABOUT_VERSION",
    "COLUMNS_FILE",
    "CohortTables",
    "DICTIONARY_COLUMNS",
    "FILE_WORDS",
    "GOVERNED_WORDS",
    "LABELS_FOLDER",
    "MEASURE_DEFINITIONS",
    "PARTICIPANTS_FILE",
    "PER_PERSON_FILE",
    "PER_SESSION_FILE",
    "RESERVED_WORDS",
    "about_record",
    "cohort_tables",
    "extract_words",
    "filter_record",
    "has_sessions",
    "measured_record",
    "sources_record",
    "stretch_definition",
    "zip_bytes",
]
