"""Read a labelling -- one label file -- for scoring or for a supervised fit.

A **labelling** is one complete answer to "which parts of whose record carry
which clinical state", in one of two **modes** (``labeling.LABEL_FILE_MODES``):

- ``span``: dated days (``participant_id``, ``label_start``, ``label_end``,
  ``label_state``; closed spans that never overlap within a participant). A
  day in no span is unlabelled, never a control.
- ``session``: a whole recording session (``participant_id``, ``session_id``,
  ``label_state``; one row per session), as a study's spreadsheet records a
  label per visit. ``session_id`` is the canonical session of the coverage
  table (where a store cuts its sessions from the data, a deployment), never the study's visit code. A
  session with no row is unlabelled.

and of two **kinds** (``labeling.LABEL_KINDS``), read from its columns
(``labeling.label_file_kind``): a **state** file holds ``label_state`` (text),
a **value** file ``label_value`` (a number, such as a rating total at the visit
a session records: ``participant_id``, ``session_id``, ``label_value``, one row
per session; with ``occasion_id`` before the value, the rows of an occasion
carry one value). Value files are session mode only for now:
a span-mode one is refused. A
value file has no states, so it has no selection: :func:`read_labelling`
returns it whole, with ``kind == "value"`` and no kept states.

This module finds one, checks it, optionally applies a **selection**, and
returns the rows. Joining them onto units is the task layer's job
(``riseup.models.tasks.units.build_units``): labels are joined, never stored.

Where a labelling lives
-----------------------
Two places, one reader (:func:`read_labelling`):

- ``<root>/labels/<name>.parquet`` -- **one labelling per file**, so a family of
  labellings (a main one and its variants) shares one set of demographics in
  ``participants``. ``name`` is the file's stem.
- the label columns of the root's own ``participants`` file -- ``name=None``.
  Simplest for a small cohort with one labelling. Span mode only: session-mode labels need
  coverage blocks to be placed in time, so build those with ``labeling``
  directly.

Both pass the same check (``labeling.assert_label_file``, which is the
participants gate plus the mode's own rules), and both report the same
``label_source_version`` ``labeling.build_label_timeline`` would. The
participants file's label columns are read in span mode only; to use them in
session mode, write them out as a label file (:func:`label_rows_from_participants`,
:func:`write_label_file`).

A file is read **leniently where nothing is lost**: dates stored as ``date32``
or ``timestamp[us]`` are restored to the declared type (a time of day is still
refused), and so are dates written as text where every one is a full calendar
date in ISO 8601 without a time zone (``2025-02-18`` or ``20250218``), by the
participants file's rule; text stored as ``object`` is restored to ``string``,
and the columns put in the mode's order when the set is the mode's. A date in
another form (``03/04/2025``, a time zone, a number) is never read as one: the
gate refuses it with the column and the rows named.

The catalogue (optional)
------------------------
``<root>/labels/_CATALOGUE.json`` describes the label files. Only its
``files`` mapping is read: ``{"<name>.parquet": entry}``. When the catalogue
exists, **every file read must have an entry**, and the entry's
``label_source_version`` must be there and equal the file's own -- so an
analysis cannot score a file edited after it was catalogued. Without a catalogue a file loads
as it is, and only an explicit ``states=`` can narrow it.

An entry may declare named **selections**, in either of two forms:

- ``selections``: ``{name: {"states": [...], ...}}``, naming the hot states an
  analysis counts, with ``control_states`` (e.g. ``["control"]``). The
  *selectable* states are every state of the file but the controls, so a hot
  state that no selection names is dropped under every selection; the controls
  are always kept. An entry without ``control_states`` (catalogues written
  before it) falls back to: the selectable states are those named in some
  selection, and a state named in none is kept.
- ``control_states`` (every control state of the file) with
  ``<name>_control_states`` lists (``my_selection_control_states`` names the
  controls the selection ``my_selection`` counts): the selectable states are
  ``control_states``, and every other state (the cases) is always kept.

**A selection drops rows, never relabels them.** The rows of a selectable state
the selection does not name are removed, so their days become unlabelled: a
hot state an analysis does not count is unscorable, never cold, and a control
state it does not count is no control. :func:`kept_states` is the one
definition of what a selection keeps.

Identity
--------
``labelling_id`` is a hash of the file's ``label_source_version`` and the
states kept, so one file under two selections has two ids, and the same rows
reached by two names have one. It is what ``RunSpec.labelling_id`` and
``analysis.evaluate.evaluate_run(labelling_id=)`` take.

Writing
-------
:func:`write_label_file` is the one writer of a label file and
:func:`write_catalogue` of the catalogue. The label writer
gates the rows (``labeling.assert_label_file``), writes ``labels/<name>.parquet``
and **always** writes or updates the file's catalogue entry with the
``label_source_version`` it computed: a written labelling is
always sealed. A participants file's label columns are an input format for it
(:func:`label_rows_from_participants`), never a task's source. A label
file the study wrote itself, as a csv, tsv or parquet file anywhere, is read by
:func:`read_label_table` and goes through the same writer, its entry recording the
file it was supplied as (``built_by``, :data:`SUPPLIED_FROM`): ``python -m
riseup.run.labels --from-file``, which also seals in place a file put in
``labels/`` by hand.
:func:`label_rows_from_columns` builds a label file from participants columns:
their values as states, qualified, a numeric column's values as a value file,
or a numeric column cut into **bands** (:func:`parse_bands`, the one definition
of banding: ``"remission=:11,severe=30:"``, each band ``[low, high)``).

A label file is individual-level data: read it where the data lives (on a
governed cohort, inside its platform). Every read is priced against the byte budget first.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import typing as t
import warnings

import numpy as np
import pandas as pd

from riseup.preprocessing import labeling, schema
from riseup.preprocessing.io import budget, paths
from riseup.preprocessing.tables import participants as participants_table

__all__ = [
    "BAND_END_SEPARATOR",
    "BAND_NAME_SEPARATOR",
    "BAND_SEPARATOR",
    "CATALOGUE_FILENAME",
    "DETECTOR_STATES",
    "EVENTS_ROLES",
    "EVENTS_ROLE_KEY",
    "LABELS_DIRNAME",
    "Band",
    "BuiltLabels",
    "Labelling",
    "OCCASION_PREFIX",
    "OTHER_EVENTS_SUFFIX",
    "PLACED_BY_SESSIONS_TABLE",
    "PLACED_BY_SESSION_ID",
    "PLACED_BY_SPAN",
    "OTHER_EVENTS_KEY",
    "RESERVED_SUFFIXES",
    "STATES_KEY",
    "STATES_ROLE",
    "STATE_SEPARATOR",
    "SUPPLIED_FORMATS",
    "SUPPLIED_FROM",
    "band_states",
    "built_from_columns",
    "assert_states_rows",
    "check_bands",
    "check_labelling_name",
    "format_bands",
    "kept_states",
    "label_rows_from_columns",
    "label_rows_from_participants",
    "labelling_id",
    "list_labellings",
    "parse_bands",
    "participants_fingerprint",
    "read_catalogue",
    "read_events",
    "read_label_table",
    "read_labelling",
    "read_states",
    "selections_of",
    "write_catalogue",
    "write_label_file",
    "write_states_file",
]

#: Directory under a dataset root holding one file per labelling.
LABELS_DIRNAME: str = "labels"

#: The optional catalogue of the label files, inside :data:`LABELS_DIRNAME`.
CATALOGUE_FILENAME: str = "_CATALOGUE.json"

#: Stem suffixes of files reserved beside a label file: the report of why a day has
#: no label (``labels/<stem>.reasons.parquet``) and a study's pairwise
#: preferences (``labels/<stem>.pairs.parquet``), neither built; and a
#: labelling family's table of other recorded events (``labels/<stem>__other_events.parquet``,
#: ``outcomes.other_events``), which is not a label file. None is a labelling, so
#: :func:`list_labellings` skips them. The one definition.
OTHER_EVENTS_SUFFIX: str = "__other_events"
RESERVED_SUFFIXES: tuple[str, ...] = (".reasons", ".pairs", OTHER_EVENTS_SUFFIX)

#: Suffix of an entry's named control-state lists (``<name>_control_states``).
_CONTROL_SUFFIX: str = "_control_states"

#: The roles a task reads an **events labelling** in: a
#: span-mode state file whose every span is one day, each row an event on its date. ``anchors``: the dates an
#: episode became known (the online detector stops learning there); ``resumes``: the first day learning may resume
#: after one. A task names the file in the role; :func:`read_events` reads it there.
EVENTS_ROLES: tuple[str, ...] = ("anchors", "resumes")

#: The catalogue key an events labelling's entry records its role under: a key of its own, since ``role`` already
#: carries another vocabulary in state and trait files' entries.
EVENTS_ROLE_KEY: str = "events_role"

#: The role of a **states labelling**, beside :data:`EVENTS_ROLES`: a span-mode state file holding, for each
#: participant, the state an online detector is in on every day of their record, as runs that cover the record without
#: a hole (:func:`assert_states_rows`), the same for every detector. The role, its gate, its writer
#: (:func:`write_states_file`) and its reader (:func:`read_states`) are offered to a study that writes one.
STATES_ROLE: str = "states"

#: The states of a states labelling, the one definition: in **burn-in** the detector learns and emits no score;
#: **ready**, it scores; **dormant after a record** of the condition, through its recovery period, and **dormant in a
#: silence** of too many days without a valid day, it neither learns nor scores. A detector restarts, with a new
#: burn-in, on the first day it is no longer dormant.
DETECTOR_STATES: tuple[str, ...] = ("burn_in", "ready", "dormant_record", "dormant_silence")

#: The catalogue key marking a states labelling's entry (its value :data:`STATES_ROLE`), so a file written as one is
#: never read in another role.
STATES_KEY: str = "states_role"

#: The catalogue key marking an **other-events table**'s entry (``labels/<labelling>__other_events.parquet``,
#: ``outcomes.other_events``): its value is the labelling the table accompanies. Such a file is not a label file and
#: no labelling may take its name (:func:`check_labelling_name`), but it is catalogued like every file of
#: ``labels/``, its entry written by ``outcomes.other_events.write_other_events`` through :func:`write_catalogue`,
#: with the windows it was written with and its version (``outcomes.other_events.other_events_version``).
OTHER_EVENTS_KEY: str = "other_events_of"

#: The states a run may follow (:func:`assert_states_rows`): ready only after its burn-in; a burn-in only after a
#: dormancy (a restart); a dormancy after anything. A record's first run is never ``ready``.
_STATE_FOLLOWS: dict[str, frozenset[str]] = {
    "burn_in": frozenset({"dormant_record", "dormant_silence"}),
    "ready": frozenset({"burn_in"}),
    "dormant_record": frozenset({"burn_in", "ready", "dormant_silence"}),
    "dormant_silence": frozenset({"burn_in", "ready", "dormant_record"}),
}


@dataclasses.dataclass(frozen=True)
class Labelling:
    """One labelling as read, after any selection.

    Attributes
    ----------
    name : str or None
        The file's stem under ``labels/``; ``None`` for the participants file's
        own label columns.
    mode : str
        ``"span"`` or ``"session"`` (``labeling.LABEL_FILE_MODES``), read from
        the file's columns.
    rows : pandas.DataFrame
        ``labeling.label_file_columns(mode, kind=kind)`` (with ``occasion_id``
        when the file carries it), only the rows of :attr:`kept_states`; a value
        file's rows whole.
    label_source_version : str
        Of the file **as read**, before the selection: the value its catalogue
        entry records.
    kept_states : tuple of str
        The states whose rows were kept, sorted; ``()`` for a value file.
    labelling_id : str
        :func:`labelling_id` of the two above.
    selection : str or None
        The named selection applied, if any; ``None`` for a value file.
    entry : dict or None
        The file's catalogue entry; ``None`` without a catalogue.
    kind : str
        ``"state"`` or ``"value"`` (``labeling.LABEL_KINDS``), read from the
        file's columns (``labeling.label_file_kind``). The last field, with the
        default ``"state"``, a compatibility default: it exists so that every
        ``Labelling`` built before value files keeps its meaning, an exemption
        from the rule that a value-deciding parameter has no default.
    """

    name: str | None
    mode: str
    rows: pd.DataFrame
    label_source_version: str
    kept_states: tuple[str, ...]
    labelling_id: str
    selection: str | None
    entry: dict | None
    kind: str = "state"

    @property
    def category_order(self) -> tuple[str, ...]:
        """The file's categories in the order its rows first hold them: the one definition of a label file's own
        order, which :attr:`kept_states` (sorted) and the catalogue's ``states`` (sorted) do not keep. The default
        reference of a case-control reading is the first of it that someone read holds
        (``analysis.clustering.default_reference``), and a page offers the categories in it. ``()`` for a value
        file."""
        if self.kind != "state":
            return ()
        return tuple(str(s) for s in pd.unique(self.rows[schema.LABEL_STATE_COLUMN].dropna()))


def labelling_id(label_source_version: str, kept: t.Iterable[str]) -> str:
    """``"sha256:<16 hex>"`` over a file's version and the states kept.

    Parameters
    ----------
    label_source_version : str
        ``labeling.label_source_version`` of the file as read.
    kept : iterable of str
        The states whose rows a reader kept; order does not matter.
    """
    payload = json.dumps({"label_source_version": label_source_version, "kept_states": sorted(kept)},
                         sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# --- the catalogue ----------------------------------------------------------


def read_catalogue(root: paths.StorePath, *, filesystem=None) -> dict | None:
    """``labels/_CATALOGUE.json`` as a dict, or ``None`` when the root has none.

    Raises
    ------
    ValueError
        On a catalogue that is not JSON, is not a JSON object, or has no ``files`` mapping; or a cloud ``root``
        without ``filesystem``. The files' entries are not checked here: :func:`catalogue_entry` and
        :func:`selections_of` check one file's, so that a malformed entry refuses its own file and no other.
    """
    root = paths.location(root, filesystem)
    path = paths.join(root, LABELS_DIRNAME, CATALOGUE_FILENAME)
    if not paths.exists(path, filesystem):
        return None
    where = f"{LABELS_DIRNAME}/{CATALOGUE_FILENAME}"
    try:
        catalogue = json.loads(paths.read_text(path, filesystem))
    except ValueError as error:  # json.JSONDecodeError, or bytes that are not UTF-8
        raise ValueError(f"{where} is not valid JSON: {error}") from None
    if not isinstance(catalogue, dict):
        raise ValueError(f"{where} is {_json_kind(catalogue)}, and a catalogue is a JSON object holding a 'files' "
                         "mapping, from each label file's name to its entry")
    if not isinstance(catalogue.get("files"), dict):
        raise ValueError(f"{where} has no 'files' mapping, from each label file's name to its entry")
    return catalogue


def _json_kind(value: t.Any) -> str:
    """What a JSON value is, in words, for a refusal."""
    if value is None:
        return "null"
    kinds = {bool: "true or false", str: "a text", int: "a number", float: "a number", list: "a list", dict: "an object"}
    return kinds.get(type(value), f"a {type(value).__name__}")


def catalogue_entry(catalogue: t.Mapping[str, t.Any] | None, name: str) -> dict | None:
    """The entry of ``labels/<name>.parquet`` in a catalogue as read; ``None`` when it has none.

    Raises
    ------
    ValueError
        An entry that is not an object of keys and values, so that nothing can be read from it.
    """
    entry = ((catalogue or {}).get("files") or {}).get(f"{name}.parquet")
    if entry is not None and not isinstance(entry, t.Mapping):
        raise ValueError(f"the {LABELS_DIRNAME}/{CATALOGUE_FILENAME} entry of {name}.parquet is {_json_kind(entry)}, and "
                         "an entry is an object of keys and values, 'label_source_version' among them")
    return entry


def built_from_columns(entry: t.Mapping | None) -> tuple[str, ...]:
    """The participants columns a label file was built from, as its catalogue entry records them.

    ``built_from``'s ``column`` and ``qualifiers`` (``riseup.run.labels``), or
    a study script's ``built_by`` ``column`` where it records one.
    Empty for a supplied file that
    records neither. Read by the experiment's refusal of a demographics rung
    naming its own target's column (``models.data.tabular.demographics_reading_target``).
    """
    out: list[str] = []
    for key in ("built_from", "built_by"):
        made = (entry or {}).get(key)
        if not isinstance(made, t.Mapping):
            continue
        for column in [made.get("column"), *(made.get("qualifiers") or [])]:
            if isinstance(column, str) and column not in out:
                out.append(column)
    return tuple(out)


def selections_of(
    entry: t.Mapping | None, states: t.Iterable[str] | None = None
) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """An entry's named selections: ``{name: (selectable states, states chosen)}``.

    The two forms of the module docstring. An entry with ``<name>_control_states``
    lists but no ``control_states`` declares controls without saying which of
    its states are controls, so its named selections cannot be resolved: they
    are left out, and :func:`read_labelling` says why when one is asked for.

    Parameters
    ----------
    entry : mapping or None
        A catalogue entry.
    states : iterable of str, optional
        The states the file holds; the entry's recorded ``states`` when None.
        Needed only by ``selections`` with ``control_states``, whose selectable
        states are every state but the controls.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        Keys that do not have the shape of a selection (``selections`` that is
        not a mapping, a selection with no list of ``states``, a control list
        that is not a list of states); a selection naming a state it cannot
        select (a control, or outside a trait entry's ``control_states``), or
        declared twice.
    """
    if not entry:
        return {}
    out: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    hot = entry.get("selections") or {}
    if not isinstance(hot, t.Mapping):
        raise ValueError(f"'selections' is {_json_kind(hot)}, and it maps each selection's name to an object holding "
                         "its 'states'")
    for name, sel in hot.items():
        if not isinstance(sel, t.Mapping) or sel.get("states") is None:
            raise ValueError(f"selection {name!r} has no 'states', the list of the states it chooses")
        _assert_state_list(sel["states"], f"the 'states' of selection {name!r}")
    for key in ("states", "control_states", *(k for k in entry if k.endswith(_CONTROL_SUFFIX))):
        if entry.get(key) is not None:
            _assert_state_list(entry[key], repr(key))
    controls = entry.get("control_states")
    if hot:
        named = frozenset(s for sel in hot.values() for s in sel["states"])
        if controls is None:
            selectable = named
        else:
            held = set(entry.get("states") or ()) if states is None else set(states)
            if named & set(controls):
                raise ValueError(f"selections name control states {sorted(named & set(controls))}")
            selectable = frozenset(held - set(controls)) | named
        for name, sel in hot.items():
            out[name] = (selectable, frozenset(sel["states"]))
    if controls is not None:
        selectable = frozenset(controls)
        for key, chosen in entry.items():
            if key.endswith(_CONTROL_SUFFIX) and key != "control_states" and chosen is not None:
                name = key[: -len(_CONTROL_SUFFIX)]
                if name in out:
                    raise ValueError(f"selection {name!r} is declared twice in one catalogue entry")
                if not set(chosen) <= selectable:
                    raise ValueError(f"{key} names states outside control_states: {sorted(set(chosen) - selectable)}")
                out[name] = (selectable, frozenset(chosen))
    return out


def _assert_state_list(value: t.Any, what: str) -> None:
    """Refuse a value that is not a list of states: a single text would be read letter by letter. A mapping whose
    keys are the states (each with its count, say) is read by its keys."""
    if not isinstance(value, (list, tuple, set, frozenset, t.Mapping)):
        raise ValueError(f"{what} is {_json_kind(value)}, not a list of states")
    other = [v for v in value if not isinstance(v, str)]
    if other:
        raise ValueError(f"{what} holds {other[:3]}, and a state is a text")


def kept_states(states: t.Iterable[str], selectable: t.Iterable[str], chosen: t.Iterable[str]) -> tuple[str, ...]:
    """The states a selection keeps: those chosen, and every state that is not selectable.

    Parameters
    ----------
    states : iterable of str
        The states the file holds.
    selectable, chosen : iterable of str
        From :func:`selections_of`.

    Returns
    -------
    tuple of str
        Sorted, and only states the file holds.
    """
    states, selectable, chosen = set(states), set(selectable), set(chosen)
    return tuple(sorted(s for s in states if s not in selectable or s in chosen))


def list_labellings(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """List the label files of a dataset folder, with what the catalogue says about each.

    A *label file* gives some of a study's participants a label: a category,
    such as ``case`` or ``episode`` (the file calls it a state), or a number,
    such as a questionnaire total. A study keeps each labelling in a file of
    its own, ``labels/<name>.parquet`` in its dataset folder, so that several
    labellings of the same people can sit side by side. Beside them, the
    *catalogue*, ``labels/_CATALOGUE.json``, describes each file and records
    its *fingerprint*: a short code computed from the file's identifiers and
    labels, so that a change to them changes it. A file changed after it was
    written is therefore refused when it is read.

    Use this function to see which labellings a folder holds, before reading
    one with ``riseup.preprocessing.read_labelling``. It reads the folder's
    list of files and the catalogue, and never opens a label file, so it
    checks nothing in the files themselves and takes the same time however
    large they are.

    Every file in ``labels/`` whose name ends in ``.parquet`` is listed, except
    one whose name ends in ``.reasons.parquet``, ``.pairs.parquet`` or
    ``__other_events.parquet``: those names are kept for files that sit beside
    a label file and are not labellings, and no labelling may take one. A file
    in another format, such as ``labels/mood.csv``, is not a label file until
    ``python -m riseup.run.labels --from-file`` writes it as one.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``labels/``. A cloud location
        such as ``"gs://bucket/study"`` is accepted when ``filesystem`` is
        given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    pandas.DataFrame
        One row per label file, sorted by name, with nine columns:

        - ``name``: the file's name without ``.parquet``, the name
          ``read_labelling`` takes;
        - ``in_catalogue``: ``True`` when the catalogue has an entry for the
          file. While the folder has a catalogue, ``read_labelling`` refuses
          a file it does not list;
        - ``family``, ``task``, ``role`` and ``variant_of``: descriptions a
          study may write into an entry, or ``None``: the family of
          labellings the file belongs to, the analysis it was made for, its
          role there (the main file or a variant, say), and the name of the
          label file it is a variant of. RISE UP's label command writes none
          of them;
        - ``label_source_version``: the fingerprint the entry records,
          ``"sha256:"`` followed by 16 hexadecimal digits, or ``None``;
        - ``selections``: the names of the selections the entry declares, as
          a sorted list, empty when it declares none. A selection names
          which of the file's categories an analysis counts (the
          ``selection`` of ``read_labelling``); one the entry declares only
          in part, so that it cannot be applied, is left out, and the list is
          empty when the entry's selections cannot be read (see Warns);
        - ``events_role``: for a file of events, each on a single day, the
          role in which an analysis reads it, as its entry records it;
          otherwise ``None``.

        A folder with no ``labels/`` directory gives an empty frame with the
        same columns.

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; or if
        ``labels/_CATALOGUE.json`` is not valid JSON, is not a JSON object,
        or has no ``files`` mapping.

    Warns
    -----
    UserWarning
        If one file's entry cannot be read, which hides none of the other
        files: the warning names the file and the reason, and its row has no
        selections. The entry is not an object of keys and values; its
        ``selections`` is not a mapping, or holds a selection with no list of
        ``states``; or its selections contradict its control categories: a
        selection under ``selections`` that names a category listed in
        ``control_states``, a selection declared both there and as a list
        ``<selection>_control_states``, or such a list naming a category
        outside ``control_states``.

    See Also
    --------
    - ``riseup.preprocessing.read_labelling``: read one of the label files
      listed, and check it.
    - ``riseup.preprocessing.write_label_file``: write a label file from
      Python and record it in the catalogue.

    Notes
    -----
    The function does not check that ``root`` is a dataset folder: a folder
    that does not exist, or a file, gives an empty listing, not an error.

    Examples
    --------
    The examples use the study demo, a demo dataset of twenty invented
    people with three label files. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
    python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state --mode session
    python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score --mode session --kind value
    ```

    Each label command wrote one file and its entry in the catalogue:

    >>> from riseup.preprocessing import list_labellings
    >>> listing = list_labellings("riseup-demo-study")
    >>> listing[["name", "in_catalogue", "selections"]]
                name  in_catalogue selections
    0          group          True         []
    1     mood_state          True         []
    2  symptom_score          True         []
    >>> listing.loc[0, "label_source_version"]
    'sha256:…'

    A folder with no label files gives an empty listing:

    >>> len(list_labellings("riseup-demo-episodic"))
    0
    """
    root = paths.location(root, filesystem)
    directory = paths.join(root, LABELS_DIRNAME)
    names: list[str] = []
    if paths.exists(directory, filesystem):
        names = sorted(n[: -len(".parquet")] for n, is_file in paths.list_dir(directory, filesystem)
                       if is_file and n.endswith(".parquet"))
        names = [n for n in names if not n.endswith(RESERVED_SUFFIXES)]
    catalogue = read_catalogue(root, filesystem=filesystem)
    files = catalogue["files"] if catalogue else {}
    rows = []
    for name in names:
        entry, selections = {}, []
        try:
            entry = catalogue_entry(catalogue, name) or {}
            selections = sorted(selections_of(entry))
        except ValueError as error:  # one bad entry hides no other file; reading that file says the reason again
            warnings.warn(f"{LABELS_DIRNAME}/{CATALOGUE_FILENAME}: the entry of {name}.parquet cannot be read as it "
                          f"stands, so no selection is listed for that file: {error}", UserWarning, stacklevel=2)
        rows.append({
            "name": name,
            "in_catalogue": files.get(f"{name}.parquet") is not None,
            **{k: entry.get(k) for k in ("family", "task", "role", "variant_of", "label_source_version")},
            "selections": selections,
            "events_role": entry.get(EVENTS_ROLE_KEY),
        })
    columns = ["name", "in_catalogue", "family", "task", "role", "variant_of", "label_source_version", "selections",
               "events_role"]
    return pd.DataFrame(rows, columns=columns)


# --- reading ----------------------------------------------------------------


#: The text columns a label file may carry, restored from ``object``: every
#: column of the label-file forms (``labeling.LABEL_FILE_COLUMNS``,
#: ``LABEL_FILE_SESSION_COLUMNS``, ``LABEL_FILE_OCCASION_COLUMNS``) that is not a
#: date -- ``participant_id``, ``label_state``, ``session_id``, ``occasion_id``.
#: Derived from the forms, so a form's new identifier is restored with it: a
#: file written without pandas metadata (pyarrow, polars, R) stores them as
#: plain strings, which pandas reads as ``object``.
_TEXT_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys(
    column
    for form in (labeling.LABEL_FILE_COLUMNS, labeling.LABEL_FILE_SESSION_COLUMNS,
                 labeling.LABEL_FILE_OCCASION_COLUMNS)
    for column in form
    if column not in schema.LABEL_SPAN_COLUMNS
))

#: The columns a supplied tsv or csv label file is read with as text (:func:`read_label_table`): the text columns,
#: and the span dates, so that a date is read from what is written (``tables/participants.dates_as_written``)
#: rather than from the number pandas would make of ``20250218``.
_READ_AS_TEXT: tuple[str, ...] = (*_TEXT_COLUMNS, *schema.LABEL_SPAN_COLUMNS)


def _restore_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Restore the declared types a file's format could not carry, as ``read_participants`` does.

    A text column comes back from parquet as ``object``; restoring its declared
    dtype is lossless. A numeric one is left for the gate to refuse: a state
    code ``2`` is the owner's to write as the text ``"2"``. A date written as
    ``date32`` or ``timestamp[us]`` (polars, R, arrow) is restored to the
    declared ``datetime64[ns]``, and dates written as text only where every
    one is a full calendar date in ISO 8601 (``2025-02-18`` or ``20250218``)
    with no time zone, by the participants file's rule
    (``tables/participants.dates_as_written``). A time of day survives the
    restoration and is refused by the gate's midnight check; a column holding
    a number, a time zone or text in another form (``03/04/2025``) is left as
    it is, and the gate names its rows. A value file's ``label_value`` stored as an
    integer (``int64``, or ``Int64`` with its nulls) or ``float32`` is restored
    to the declared ``float64``, and only where every value
    survives the round trip unchanged; anything else (text, a truth value) is
    left for the gate to refuse, never coerced.
    """
    for column in _TEXT_COLUMNS:
        if column in frame.columns and frame[column].dtype == object:
            frame[column] = frame[column].astype(schema.ID_DTYPE)
    value = schema.LABEL_VALUE_COLUMN
    if value in frame.columns:
        frame[value] = participants_table.numbers_as_float64(frame[value])
    for column in schema.LABEL_SPAN_COLUMNS:
        declared = schema.PARTICIPANT_DTYPES[column]
        if column not in frame.columns or str(frame[column].dtype) == declared:
            continue
        dates = participants_table.dates_as_written(frame[column])
        if dates is not None:
            frame[column] = dates.astype(declared)
    return frame


def _price(path: paths.StorePath, *, filesystem, byte_budget: int | None, force_full_read: bool) -> None:
    message = budget.refusal(
        paths.size(path, filesystem), force=force_full_read, budget=byte_budget,
        hint="read a smaller labelling, or raise the budget for this one file",
        force_flag="force_full_read=True", budget_flag="byte_budget",
        root=path,  # the file's own location says the root's kind (gs:// or local)
    )
    if message:
        raise budget.OverBudget(message)


def _read_file(root, name, *, filesystem, byte_budget, force_full_read) -> tuple[pd.DataFrame, str, str, str]:
    """A label file read, restored and gated: ``(rows, label_source_version, mode, kind)``."""
    check_labelling_name(name)
    path = paths.join(root, LABELS_DIRNAME, f"{name}.parquet")
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no labelling {name!r}: {LABELS_DIRNAME}/{name}.parquet does not exist")
    _price(path, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    if filesystem is None:
        frame = pd.read_parquet(path)
    else:
        import pyarrow.parquet as pq

        frame = pq.read_table(str(paths.fs_path(path, filesystem)), filesystem=filesystem).to_pandas()
    frame = _restore_types(frame)
    try:
        mode = labeling.label_file_mode(frame)
    except ValueError as error:
        raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet: {error}") from None
    kind = labeling.label_file_kind(frame)
    occasions = mode == "session" and labeling.carries_occasions(frame)
    frame = frame[list(labeling.label_file_columns(mode, occasions=occasions, kind=kind))]
    labeling.assert_label_file(frame, mode=mode, name=name)
    return frame, labeling.label_source_version(frame), mode, kind


#: The catalogue keys that select among a file's states, and ``states`` itself: none means anything for a value
#: file, which holds no states, so an entry naming one is refused (:func:`_value_entry_problem`).
_STATE_ENTRY_KEYS: tuple[str, ...] = ("selections", "control_states", "states", "state_descriptions")


def _value_entry_problem(name: str, entry: t.Mapping | None) -> str | None:
    """Why a value file's catalogue entry cannot describe it, or ``None``: a key about states (one definition,
    asked by :func:`write_catalogue` and :func:`read_labelling`)."""
    if not entry:
        return None
    keys = [k for k in entry if k in _STATE_ENTRY_KEYS or (k.endswith(_CONTROL_SUFFIX) and k != "control_states")]
    if not keys:
        return None
    return (f"{LABELS_DIRNAME}/{name}.parquet is a value label file ({schema.LABEL_VALUE_COLUMN!r}, a number per "
            f"session), and its {CATALOGUE_FILENAME} entry names {sorted(keys)}, which select among or list states: "
            "a value file holds none. Remove those keys from the entry")


def _read_participants_labels(root, *, filesystem, byte_budget, force_full_read) -> tuple[pd.DataFrame, str]:
    path = participants_table.find_participants_file(root, filesystem=filesystem)
    _price(path, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    frame = participants_table.read_participants(root, filesystem=filesystem)
    participants_table.assert_participants(frame)
    mode = labeling.detect_label_mode(frame)
    if mode != "span":
        raise ValueError(
            f"the participants file's labels are in mode {mode!r}; read_labelling reads span-mode labels. "
            + ("This root supplies no labels in participants: name a file under labels/."
               if mode == "none" else
               "To use session labels in a task, write them as a label file: "
               "python -m riseup.run.labels --data-root <root> --column label_state --mode session, or "
               "labels.label_rows_from_participants(participants, mode='session', dictionary=...), then "
               "labels.write_label_file(root, <name>, rows, mode='session').")
        )
    # The version over the whole table, as `build_label_timeline` reports it;
    # the rows returned are the label rows alone.
    version = labeling.label_source_version(frame)
    rows = frame.loc[frame[schema.LABEL_STATE_COLUMN].notna(), list(labeling.LABEL_FILE_COLUMNS)]
    return rows.reset_index(drop=True), version


def read_labelling(
    root: paths.StorePath,
    name: str | None = None,
    *,
    selection: str | None = None,
    states: t.Sequence[str] | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> Labelling:
    """Read one labelling of a dataset folder, check it, and keep the categories you ask for.

    A *labelling* gives some of a study's participants a label: a category,
    such as ``case`` or ``episode`` (the file calls it a state), or a number,
    such as a questionnaire total. It is kept as a label file,
    ``labels/<name>.parquet`` in the dataset folder, in one of two *modes*. In
    *span mode* a row gives a participant a category on every day from
    ``label_start`` to ``label_end``, both included. In *session mode* a row
    gives one recording session (one deployment of a device on a participant)
    a category, or a number. The file says nothing about a day or a session it
    has no row for: that day or session has no label.

    Use this function to load a labelling for an analysis, or to look at one.
    It checks the file every time it reads it, and refuses a file that fails
    rather than repairing it (Notes list the checks). When the folder has a
    catalogue, ``labels/_CATALOGUE.json``, the file must be listed there with
    the fingerprint it was written with, so a file changed after it was
    written is refused. You can keep only some of a file's categories, by
    naming them (``states``) or by a selection that the catalogue declares
    (``selection``): the rows of the others are dropped, and no row is
    relabelled.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``labels/``. A cloud location
        such as ``"gs://bucket/study"`` is accepted when ``filesystem`` is
        given.
    name : str, optional
        The labelling's name: the file's name without ``.parquet``, as
        ``riseup.preprocessing.list_labellings`` lists it (``"group"`` for
        ``labels/group.parquet``). By default (``None``), the label columns of
        the participants file itself are read: ``label_state``,
        ``label_start`` and ``label_end``, which give categories over dated
        days, so in span mode only.
    selection : str, optional
        The name of a selection that the file's catalogue entry declares. A
        selection names which of the file's categories an analysis counts:
        the entry says which categories it can choose from. Reading under it
        keeps the rows of the categories it chooses and of every category it
        cannot choose, and drops the rows of the categories it could have
        chosen and did not, so that their days or sessions have no label.
        For example, in a file of ``episode``, ``remission`` and ``well``, a
        selection that can choose between ``episode`` and ``remission``, and
        chooses ``episode``, keeps the rows of ``episode`` and ``well``. Not
        with ``states``. By default, no selection.
    states : list of str, optional
        Keep the rows of these categories only, such as ``["episode"]``.
        Each must be a category the file holds. Not with ``selection``. By
        default, every category is kept.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    byte_budget : int, optional
        The largest file, in bytes, that is read: a larger one is refused
        before it is opened, unless ``force_full_read`` is set. The file
        measured is the label file, or the participants file when ``name``
        is ``None``. By default, 3 GiB.
    force_full_read : bool, default False
        Read the file whatever its size.

    Returns
    -------
    Labelling
        The labelling as read, with these attributes:

        - ``name``: the name given, or ``None``;
        - ``mode``: ``"span"`` or ``"session"``, read from the file's
          columns;
        - ``kind``: ``"state"`` for a file of categories (``label_state``),
          ``"value"`` for a file of numbers (``label_value``);
        - ``rows``: a pandas DataFrame of the rows kept. In span mode its
          columns are ``participant_id``, ``label_start``, ``label_end`` and
          ``label_state``. In session mode they are ``participant_id`` and
          ``session_id``, then ``occasion_id`` where the file groups
          sessions into occasions (an occasion is one assessment of a
          person: the sessions of one person that one row of the
          participants file describes, through the sessions table
          ``wearables/sessions.parquet``, labelled together), then
          ``label_state``, or ``label_value`` for a file of numbers. The
          identifiers and
          ``label_state`` are pandas strings, the two dates
          ``datetime64[ns]`` at midnight, and ``label_value`` ``float64``.
          With ``name`` ``None``, the rows of the participants file that
          carry a label, in the four span-mode columns;
        - ``kept_states``: the categories whose rows were kept, sorted;
          ``()`` for a file of numbers;
        - ``category_order``: the same categories in the order the rows
          first hold them; ``()`` for a file of numbers;
        - ``selection``: the name of the selection applied, or ``None``;
        - ``label_source_version``: the fingerprint of the file as read,
          before any category was dropped: ``"sha256:"`` followed by 16
          hexadecimal digits, computed from the identifiers and label
          columns, with the rows sorted first, so that their order does not
          change it. It is the value the catalogue records. With ``name``
          ``None``, it is computed from the identifiers and label columns of
          the whole participants file;
        - ``labelling_id``: a fingerprint of the file and the categories
          kept, in the same form. Two selections of one file that keep
          different categories give two, and the same categories kept, by a
          selection or by ``states``, give one. An experiment records it, so
          that its results say which labelling, and which of its categories,
          they come from;
        - ``entry``: the file's catalogue entry, as a dict; ``None`` when
          the folder has no catalogue, and always with ``name`` ``None``.

    Raises
    ------
    FileNotFoundError
        If ``labels/<name>.parquet`` does not exist; with ``name`` ``None``,
        if the folder holds no participants file.
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``selection`` and ``states`` are both given; if ``name`` cannot be
        a labelling's (a character other than a letter, a digit, ``.``,
        ``_`` or ``-``, or a name ending in ``.reasons``, ``.pairs`` or
        ``__other_events``); if the file is larger than ``byte_budget``; if
        its columns are not exactly one mode's, a file of numbers in span
        mode included; if the folder has a catalogue that does not list the
        file, lists it without a fingerprint, or records another one; if
        ``labels/_CATALOGUE.json`` is not valid JSON, is not a JSON object or
        has no ``files`` mapping, or the file's entry in it is not an object
        of keys and values; if, with ``selection``, the entry's selections
        cannot be read or contradict its control categories
        (``list_labellings`` says how); if
        ``selection`` is not one the entry declares, or ``states`` names a
        category the file does not hold; if ``selection`` or ``states`` is
        given for a file of numbers, or a file of numbers has an entry that
        names categories; with ``name`` ``None``, if the participants file
        cannot be read (``riseup.preprocessing.read_participants``), has no
        label columns, or labels whole sessions (``label_state`` with
        ``session_id`` and no dates), which only a label file can do.
    riseup.preprocessing.SchemaError
        If the rows fail a check of a label file (Notes); with ``name``
        ``None``, if the participants file fails its own checks
        (``riseup.preprocessing.validate_participants_file`` says which). It
        is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.list_labellings``: the label files a folder
      holds.
    - ``riseup.preprocessing.write_label_file``: write a label file from
      Python.
    - ``riseup.preprocessing.read_participants``: read the participants
      file, whose ``participant_id`` the rows share.

    Notes
    -----
    A label file must pass these checks whenever it is read:

    - it has exactly the columns of one form, in any order: the four
      span-mode columns, or ``participant_id``, ``session_id`` and
      ``label_state`` or ``label_value``, with or without ``occasion_id``.
      A file of numbers is in session mode only;
    - every row carries its label, since a missing label is no row: a
      category, which is text and not empty, or a number, which is finite.
      In span mode a row fills its category and both dates;
    - in span mode, every date is a date (see below) at midnight, with no
      time of day; no range ends before it begins; and no two ranges of one
      participant overlap;
    - ``participant_id`` is filled on every row, and the identifiers hold
      only letters, digits, ``.``, ``_`` and ``-``, since they end up in
      file names. In session mode ``session_id`` is filled too, and no
      session has two rows;
    - where the file has ``occasion_id``, every row has one, and the rows of
      one occasion carry one label.

    The function does not check that the participants and sessions the rows
    name are in the dataset folder's canonical tables.

    The dates are read leniently where nothing is lost. Dates stored as
    calendar dates, or as times without a time zone, are converted to
    ``datetime64[ns]``, and so are dates stored as text when every one is a
    full calendar date in ISO 8601 without a time zone, such as
    ``2025-02-18`` or ``20250218``. A date in any other form, such as
    ``03/04/2025`` or ``2025``, a date with a time zone, or a number such as
    ``20250218`` stored as an integer, is never read as a date: the file is
    refused, and the message names the column and up to five rows with
    their values, counting the first row of values as row 1. A date with a
    time of day is read, and then refused. The same rule holds
    for the rows given to ``riseup.preprocessing.write_label_file``, and for
    a CSV or TSV file given to ``python -m riseup.run.labels --from-file``.

    Without a catalogue, a file is read as it is, and only ``states`` can
    narrow it. A file put into ``labels/`` by hand is refused while the
    folder has a catalogue that does not list it:
    ``python -m riseup.run.labels --from-file`` lists it, with its
    fingerprint.

    Examples
    --------
    The examples use the study demo, a demo dataset of twenty invented
    people with three label files. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
    python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state --mode session
    python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score --mode session --kind value
    ```

    The file ``group`` gives each recording session the participant's study
    group:

    >>> from riseup.preprocessing import read_labelling
    >>> group = read_labelling("riseup-demo-study", "group")
    >>> group.mode, group.kind, group.kept_states
    ('session', 'state', ('case', 'control'))
    >>> group.rows.head(3)
      participant_id session_id label_state
    0       demo-001     ses-01     control
    1       demo-001     ses-02     control
    2       demo-001     ses-03     control
    >>> group.entry["state_descriptions"]
    {'case': 'Case (synthetic)', 'control': 'Control (synthetic)'}

    A participant has several sessions, so count people on one row each:

    >>> group.rows.drop_duplicates("participant_id")["label_state"].value_counts().sort_index()
    label_state
    case       10
    control    10
    Name: count, dtype: Int64

    Keep only the sessions labelled ``episode`` in ``mood_state``. The file's
    fingerprint is the same, and the identity of what was read is not:

    >>> mood = read_labelling("riseup-demo-study", "mood_state")
    >>> episodes = read_labelling("riseup-demo-study", "mood_state", states=["episode"])
    >>> mood.kept_states, episodes.kept_states, len(mood.rows), len(episodes.rows)
    (('episode', 'well'), ('episode',), 112, 13)
    >>> episodes.label_source_version == mood.label_source_version
    True
    >>> episodes.labelling_id == mood.labelling_id
    False

    The file ``symptom_score`` holds a number per session, so it has no
    categories to keep:

    >>> score = read_labelling("riseup-demo-study", "symptom_score")
    >>> score.kind, score.kept_states
    ('value', ())
    >>> score.rows.head(3)
      participant_id session_id  label_value
    0       demo-001     ses-01          0.0
    1       demo-001     ses-02          0.0
    2       demo-001     ses-03          0.0
    >>> read_labelling("riseup-demo-study", "symptom_score", states=["high"])
    Traceback (most recent call last):
    ...
    ValueError: labels/symptom_score.parquet is a value label file ('label_value', a number per session), so it holds no states to keep: read it without states=
    """
    root = paths.location(root, filesystem)
    if selection is not None and states is not None:
        raise ValueError("pass a named selection or explicit states, not both")

    if name is None:
        rows, version = _read_participants_labels(
            root, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
        mode, kind = "span", "state"
        entry = None
    else:
        rows, version, mode, kind = _read_file(
            root, name, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
        catalogue = read_catalogue(root, filesystem=filesystem)
        entry = None
        if catalogue is not None:
            entry = catalogue_entry(catalogue, name)
            if entry is None:
                raise ValueError(
                    f"{LABELS_DIRNAME}/{name}.parquet is not in {CATALOGUE_FILENAME}: a file the catalogue does "
                    "not describe is refused rather than read without its selections"
                )
            if "label_source_version" not in entry:
                raise ValueError(
                    f"the {CATALOGUE_FILENAME} entry of {LABELS_DIRNAME}/{name}.parquet lacks the key "
                    "'label_source_version', which every entry must carry (it seals the file against later "
                    "edits); write the entry with labels.write_label_file or labels.write_catalogue"
                )
            recorded = entry.get("label_source_version")
            if recorded != version:
                raise ValueError(
                    f"{LABELS_DIRNAME}/{name}.parquet has label_source_version {version}, and the catalogue "
                    f"records {recorded}: the file changed after it was catalogued"
                )

    if kind == "value":
        if selection is not None or states is not None:
            given = "selection=" if selection is not None else "states="
            raise ValueError(
                f"{LABELS_DIRNAME}/{name}.parquet is a value label file ({schema.LABEL_VALUE_COLUMN!r}, a number per "
                f"session), so it holds no states to keep: read it without {given}")
        problem = _value_entry_problem(name, entry)
        if problem:
            raise ValueError(problem)
        return Labelling(name=name, mode=mode, rows=rows, label_source_version=version, kept_states=(),
                         labelling_id=labelling_id(version, ()), selection=None, entry=entry, kind="value")

    present = sorted(rows[schema.LABEL_STATE_COLUMN].unique().tolist())
    if selection is not None:
        try:
            declared = selections_of(entry, present)
        except ValueError as error:
            raise ValueError(f"selection {selection!r} cannot be applied: the {CATALOGUE_FILENAME} entry of "
                             f"{LABELS_DIRNAME}/{name}.parquet cannot be read as it stands: {error}") from None
        if selection not in declared:
            if entry is None:
                why = "this labelling has no catalogue entry, so no named selections"
            elif any(k.endswith(_CONTROL_SUFFIX) for k in entry) and "control_states" not in entry:
                why = ("its catalogue entry names control lists but not 'control_states' (every control state), "
                       "so which states are cases is unknown; pass states= instead")
            else:
                why = f"its catalogue entry declares {sorted(declared)}"
            raise ValueError(f"selection {selection!r} cannot be applied: {why}")
        kept = kept_states(present, *declared[selection])
    elif states is not None:
        unknown = sorted(set(states) - set(present))
        if unknown:
            raise ValueError(f"states {unknown} are not in this labelling, which holds {present}")
        kept = tuple(sorted(set(states)))
    else:
        kept = tuple(present)

    rows = rows.loc[rows[schema.LABEL_STATE_COLUMN].isin(kept)].reset_index(drop=True)
    return Labelling(
        name=name,
        mode=mode,
        rows=rows,
        label_source_version=version,
        kept_states=kept,
        labelling_id=labelling_id(version, kept),
        selection=selection,
        entry=entry,
    )


def _spans_longer_than_a_day(frame: pd.DataFrame) -> int:
    """How many spans of a span-mode label file are longer than one day (``label_start != label_end``): the one
    test of the events form, asked by :func:`write_label_file` and :func:`read_events`."""
    start, end = schema.LABEL_SPAN_COLUMNS
    return int((frame[start] != frame[end]).sum())


def read_events(
    root: paths.StorePath,
    name: str,
    *,
    role: str,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> Labelling:
    """Read an **events labelling** in one of :data:`EVENTS_ROLES`.

    An events labelling is a span-mode **state** file whose every span is one
    day: each row says an event happened to a participant on that date. Every
    row is read, whatever its state: the state names the event in the
    cohort's words (a study might write ``onset``), and a task reads
    the dates. It is read through :func:`read_labelling`, so the catalogue's
    version check holds as for any label file.

    Parameters
    ----------
    root : Path or str
    name : str
        The file's stem under ``labels/``.
    role : str
        The role the task names it in (:data:`EVENTS_ROLES`).
    filesystem, byte_budget, force_full_read
        As :func:`read_labelling`.

    Raises
    ------
    FileNotFoundError
        No such file.
    ValueError
        An unknown role; a session-mode or value file; a span longer than one
        day; a catalogue entry declaring another events role
        (:data:`EVENTS_ROLE_KEY`), which reads as a file named in the wrong
        role; whatever :func:`read_labelling` refuses.
    """
    if role not in EVENTS_ROLES:
        raise ValueError(f"an events labelling is read in one of the roles {list(EVENTS_ROLES)}, got {role!r}")
    read = read_labelling(root, name, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    if read.mode != "span" or read.kind != "state":
        raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is a {read.mode}-mode {read.kind} file, and an events "
                         f"labelling (the {role!r} role) is a span-mode state file whose every span is one day")
    longer = _spans_longer_than_a_day(read.rows)
    if longer:
        raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is named in the {role!r} role, and {longer} of its spans "
                         "are longer than one day: an events labelling's every span is one day, each "
                         "an event on its date")
    declared = (read.entry or {}).get(EVENTS_ROLE_KEY)
    if declared is not None and declared != role:
        raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is named in the {role!r} role, and its catalogue entry says "
                         f"it is an events labelling of the {declared!r} role: name it there, or name the other file")
    return read


def assert_states_rows(rows: pd.DataFrame, *, name: str = "states labelling") -> None:
    """Assert span-mode label rows are a states labelling: each participant's record as runs of detector states.

    Checked beyond the label file's own gate (``labeling.assert_label_file``, which a written or read file has
    passed): every state is one of :data:`DETECTOR_STATES`; a participant's spans follow one another with no day
    between them (the states cover the record exactly); two consecutive spans hold different states (runs); and each
    run may follow the one before (a ``ready`` run follows its ``burn_in``, a ``burn_in`` follows a dormancy, and a
    record never begins ``ready``).

    Raises
    ------
    ValueError
        Naming the first participant and day that break a rule, and how many rows do.
    """
    start, end = schema.LABEL_SPAN_COLUMNS
    state = rows[schema.LABEL_STATE_COLUMN].astype("string")
    unknown = sorted(set(state.dropna().unique()) - set(DETECTOR_STATES))
    if unknown or state.isna().any():
        raise ValueError(f"{name}: a states labelling holds only the states {list(DETECTOR_STATES)}; it holds "
                         f"{unknown or ['<NA>']}")
    f = pd.DataFrame({"participant_id": rows[schema.PARTICIPANT_ID_COLUMN].astype("string").to_numpy(),
                      "start": pd.to_datetime(rows[start]).to_numpy(), "end": pd.to_datetime(rows[end]).to_numpy(),
                      "state": state.to_numpy()})
    f = f.sort_values(["participant_id", "start"], kind="stable").reset_index(drop=True)
    same = f["participant_id"].eq(f["participant_id"].shift())
    previous_end = f["end"].shift()
    previous_state = f["state"].shift()
    problems = {
        "a day between two spans (the states cover the record without a hole)":
            same & (f["start"] != previous_end + pd.Timedelta(1, "D")),
        "two consecutive spans of one state (spans are runs)": same & (f["state"] == previous_state),
        "a run that cannot follow the one before (ready follows burn-in, burn-in follows a dormancy)":
            same & pd.Series([isinstance(before, str) and before not in _STATE_FOLLOWS[now]
                              for now, before in zip(f["state"], previous_state)], index=f.index),
        "a record that begins ready (a detector begins in burn-in or dormant)": ~same & (f["state"] == "ready"),
    }
    for why, bad in problems.items():
        bad = bad.fillna(False).to_numpy(dtype=bool)
        if bad.any():
            row = f.loc[bad].iloc[0]
            raise ValueError(f"{name}: {int(bad.sum())} span(s) break the states' rules: {why}; first at "
                             f"{row['participant_id']} on {pd.Timestamp(row['start']).date()}")


def read_states(
    root: paths.StorePath,
    name: str,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> Labelling:
    """Read a **states labelling** in its role (:data:`STATES_ROLE`), through :func:`read_labelling` and its gate.

    Every row is read. The rows pass :func:`assert_states_rows`; a catalogue entry that marks the file as another
    kind of labelling is refused.

    Parameters
    ----------
    root : Path or str
    name : str
        The file's stem under ``labels/``.
    filesystem, byte_budget, force_full_read
        As :func:`read_labelling`.

    Raises
    ------
    FileNotFoundError
        No such file.
    ValueError
        A session-mode or value file; rows that are not states (:func:`assert_states_rows`); a catalogue entry that
        names an events role (:data:`EVENTS_ROLE_KEY`) or lacks the states mark (:data:`STATES_KEY`); whatever
        :func:`read_labelling` refuses.
    """
    read = read_labelling(root, name, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    if read.mode != "span" or read.kind != "state":
        raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is a {read.mode}-mode {read.kind} file, and a states "
                         "labelling is a span-mode state file")
    entry = read.entry
    if entry is not None:
        if entry.get(EVENTS_ROLE_KEY) is not None:
            raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is named in the {STATES_ROLE!r} role, and its catalogue "
                             f"entry says it is an events labelling of the {entry[EVENTS_ROLE_KEY]!r} role")
        if entry.get(STATES_KEY) != STATES_ROLE:
            raise ValueError(f"{LABELS_DIRNAME}/{name}.parquet is named in the {STATES_ROLE!r} role, and its catalogue "
                             f"entry does not mark it as one ({STATES_KEY!r}: {STATES_ROLE!r}): write it with "
                             "labels.write_states_file")
    assert_states_rows(read.rows, name=f"{LABELS_DIRNAME}/{name}.parquet")
    return read


# --- writing ----------------------------------------------------------------


def check_labelling_name(name: str) -> None:
    """Refuse a name that cannot be a labelling's, the one check for writer, reader and runner.

    A name becomes a file name, so it is held to ``schema.ID_PATTERN``; and a
    stem ending in a :data:`RESERVED_SUFFIXES` entry names a file reserved
    beside a labelling, which :func:`list_labellings` skips, so a labelling
    written under it would be sealed in the catalogue and never listed.

    Raises
    ------
    ValueError
        Naming the pattern or the reserved suffix.
    """
    if not isinstance(name, str) or not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"{name!r} is not a labelling name: it becomes a file name ({schema.ID_PATTERN.pattern})")
    reserved = next((suffix for suffix in RESERVED_SUFFIXES if name.endswith(suffix)), None)
    if reserved is not None:
        raise ValueError(
            f"{name!r} is not a labelling name: '<stem>{reserved}.parquet' is a file reserved beside the labelling "
            f"<stem>, not a labelling (reserved suffixes: {', '.join(RESERVED_SUFFIXES)})"
        )


def _assert_entry(name: str, entry: t.Mapping[str, t.Any], *, kind: str) -> None:
    """Refuse a label file's catalogue entry that could not describe it: the checks both writers make, so
    :func:`write_label_file` can make them before a byte is written. ``kind`` is the file's (``labeling.LABEL_KINDS``).

    Raises
    ------
    ValueError
        An entry that is not JSON, that carries :data:`OTHER_EVENTS_KEY` (an other-events table's), that names states
        for a value file, or whose selections :func:`selections_of` cannot read.
    """
    try:
        json.dumps(dict(entry))
    except (TypeError, ValueError) as error:
        raise ValueError(f"the catalogue entry of {name!r} must be JSON-serialisable: {error}") from None
    if entry.get(OTHER_EVENTS_KEY) is not None:
        raise ValueError(f"{name!r} is a labelling: only an other-events table's entry carries {OTHER_EVENTS_KEY!r}")
    if kind == "value" and (problem := _value_entry_problem(name, entry)):
        raise ValueError(problem)
    try:
        selections_of(entry)
    except ValueError as error:
        raise ValueError(f"the catalogue entry of {name!r} declares selections that cannot be read: {error}") from None


def write_catalogue(root: paths.StorePath, entries: t.Mapping[str, t.Mapping[str, t.Any]], *, filesystem=None) -> None:
    """Write or update catalogue entries: ``{stem: entry}`` into ``labels/_CATALOGUE.json``.

    Each entry **replaces** ``files["<stem>.parquet"]``; every other file's entry
    and every other key of the catalogue is kept. A catalogue that does not
    exist is created as ``{"files": {}}`` first.

    An entry is checked before anything is written: its file must exist, and its
    ``label_source_version`` -- required in every entry -- must
    equal the file's own, which is read (priced) to compute it. A value file's
    entry may not carry a key about states (``selections``, ``control_states``,
    ``<name>_control_states``, ``states``, ``state_descriptions``): it holds none; and a state file's
    selections must be ones :func:`selections_of` can read. Every other key
    is the cohort's description, carried and never interpreted, except the read
    keys ``variant_of``, ``selections`` and ``control_states``
    (the dataset-root contract).

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    entries : mapping
        ``{stem: entry}``, each entry a JSON-serialisable mapping.
    filesystem : pyarrow.fs.FileSystem, optional

    Raises
    ------
    FileNotFoundError
        An entry whose ``labels/<stem>.parquet`` does not exist.
    ValueError
        A bad stem; an entry that is not JSON, declares selections that cannot be read, lacks
        ``label_source_version`` or
        disagrees with its file (the file changed, or the entry is another
        file's); a file over the byte budget or failing the gate; a cloud
        ``root`` without ``filesystem``.
    """
    root = paths.location(root, filesystem)
    checked: dict[str, dict] = {}
    for stem, entry in entries.items():
        other_events_table = isinstance(stem, str) and stem.endswith(OTHER_EVENTS_SUFFIX)
        if not other_events_table:
            check_labelling_name(stem)
        elif not schema.ID_PATTERN.fullmatch(stem) or stem == OTHER_EVENTS_SUFFIX:
            raise ValueError(f"{stem!r} is not an other-events table's name: '<labelling>{OTHER_EVENTS_SUFFIX}'")
        try:
            entry = json.loads(json.dumps(dict(entry)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"the catalogue entry of {stem!r} must be JSON-serialisable: {error}") from None
        if "label_source_version" not in entry:
            raise ValueError(
                f"the catalogue entry of {stem!r} lacks 'label_source_version', which every entry carries: "
                "write the file with labels.write_label_file, which computes it, or compute it with "
                "labeling.label_source_version of the file as read")
        if other_events_table:
            # Not a label file: its entry names the labelling it accompanies, and its version is the table's.
            if entry.get(OTHER_EVENTS_KEY) != stem[: -len(OTHER_EVENTS_SUFFIX)]:
                raise ValueError(f"the catalogue entry of the other-events table {stem!r} must carry "
                                 f"{OTHER_EVENTS_KEY!r}: {stem[: -len(OTHER_EVENTS_SUFFIX)]!r}, the labelling it "
                                 "accompanies (outcomes.other_events.write_other_events writes it)")
            if entry.get(STATES_KEY) is not None or entry.get(EVENTS_ROLE_KEY) is not None:
                raise ValueError(f"the other-events table {stem!r} is read in no labelling role")
            from riseup.preprocessing.outcomes import other_events as _other_events

            version = _other_events.table_version(root, stem, filesystem=filesystem)
            if entry["label_source_version"] != version:
                raise ValueError(
                    f"the catalogue entry of {stem!r} records version {entry['label_source_version']}, and "
                    f"{LABELS_DIRNAME}/{stem}.parquet is {version}: an entry seals the file as it is")
            checked[stem] = entry
            continue
        _, version, _, kind = _read_file(root, stem, filesystem=filesystem, byte_budget=None, force_full_read=False)
        _assert_entry(stem, entry, kind=kind)
        if entry["label_source_version"] != version:
            raise ValueError(
                f"the catalogue entry of {stem!r} records label_source_version {entry['label_source_version']}, "
                f"and {LABELS_DIRNAME}/{stem}.parquet is {version}: an entry seals the file as it is")
        checked[stem] = entry
    catalogue = read_catalogue(root, filesystem=filesystem) or {"files": {}}
    for stem, entry in checked.items():
        catalogue["files"][f"{stem}.parquet"] = entry
    path = paths.join(root, LABELS_DIRNAME, CATALOGUE_FILENAME)
    paths.write_bytes(path, (json.dumps(catalogue, indent=2) + "\n").encode(), filesystem)


#: The key of a catalogue entry's ``built_by`` naming the file a label file was supplied as, by its file name only
#: (``riseup.run.labels --from-file``): the study wrote the rows, and RISE UP checked and sealed them. Such an entry
#: has no ``built_from``, since no participants column made the file. The one definition, read where an entry is
#: put into words (``viz.views.model.made_words``).
SUPPLIED_FROM: str = "supplied_from"

#: The formats a label file is supplied in, by file suffix (:func:`read_label_table`).
SUPPLIED_FORMATS: dict[str, str] = {".csv": "csv", ".tsv": "tsv", ".parquet": "parquet"}


def read_label_table(path: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """A label file as a study supplies it, csv, tsv or parquet, read as :func:`read_labelling` reads one.

    The format is the file's suffix (:data:`SUPPLIED_FORMATS`). A csv or tsv is
    read as UTF-8 by the participants file's rule
    (``tables/participants.read_text_table``): only ``n/a`` and an empty cell
    are missing, and the identifiers, the state and the span dates
    (:data:`_READ_AS_TEXT`) are read as text, so a state ``2`` stays the text
    ``"2"`` rather than a number. The declared types are then restored as the
    reader restores a parquet file's (:func:`_restore_types`: dates from
    ``date32``, or from text where every date is a full calendar date in
    ISO 8601 without a time zone; an integer ``label_value`` to ``float64``).
    Nothing is checked here: the gate is the writer's (:func:`write_label_file`),
    so a supplied file passes exactly the checks a made one does, and a date in
    another form, such as ``03/04/2025``, is refused there with its rows named,
    counting the first row of values as row 1.

    Parameters
    ----------
    path : Path or str
        The file, anywhere: local, or ``gs://`` with ``filesystem``.
    filesystem : pyarrow.fs.FileSystem, optional

    Raises
    ------
    ValueError
        A suffix not in :data:`SUPPLIED_FORMATS`, or a cloud ``path`` without ``filesystem``.
    """
    path = paths.location(path, filesystem)
    file_name = paths.basename(path)
    fmt = SUPPLIED_FORMATS.get(file_name[file_name.rfind("."):].lower() if "." in file_name else "")
    if fmt is None:
        raise ValueError(f"{file_name}: a label file is supplied as a csv, tsv or parquet file "
                         f"({', '.join(SUPPLIED_FORMATS)})")
    if fmt == "parquet":
        if filesystem is None:
            frame = pd.read_parquet(path)
        else:
            import pyarrow.parquet as pq

            frame = pq.read_table(str(paths.fs_path(path, filesystem)), filesystem=filesystem).to_pandas()
    elif filesystem is None:
        with open(path, encoding="utf-8", newline="") as handle:
            frame = participants_table.read_text_table(handle, fmt, text_columns=_READ_AS_TEXT)
    else:
        with filesystem.open_input_stream(str(paths.fs_path(path, filesystem))) as handle:
            frame = participants_table.read_text_table(handle, fmt, text_columns=_READ_AS_TEXT)
    return _restore_types(frame)


def write_label_file(
    root: paths.StorePath,
    name: str,
    rows: pd.DataFrame,
    *,
    mode: str,
    entry: t.Mapping[str, t.Any] | None = None,
    one_day_spans: bool = False,
    filesystem=None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> str:
    """Write a label file into a dataset folder, and record it in the catalogue.

    A *label file* gives some of a study's participants a label: a category,
    such as ``case`` or ``episode`` (the file calls it a state), or a number,
    such as a questionnaire total. It labels dated days (*span mode*) or
    whole recording sessions (*session mode*), and a study keeps each
    labelling in a file of its own, ``labels/<name>.parquet`` in its dataset
    folder.

    This is how a labelling made in Python, by a study's own rules, reaches a
    dataset folder. The rows are checked before anything is written, by the
    same checks ``riseup.preprocessing.read_labelling`` makes on a file it
    reads, and are written as ``labels/<name>.parquet``. The file's entry in
    the catalogue, ``labels/_CATALOGUE.json``, is then written or updated
    with the file's fingerprint, which seals it: ``read_labelling`` refuses
    the file if it is changed afterwards. The command
    ``python -m riseup.run.labels`` writes label files through this function,
    from columns of the participants file or from a file the study wrote.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder. ``labels/`` is made in it if it does not exist. A
        cloud location such as ``"gs://bucket/study"`` is accepted when
        ``filesystem`` is given.
    name : str
        The labelling's name, which becomes the file's name:
        ``labels/<name>.parquet``. It holds only letters, digits, ``.``,
        ``_`` and ``-``, and may not end in ``.reasons``, ``.pairs`` or
        ``__other_events``, which are kept for files that sit beside a label
        file and are not labellings.
    rows : pandas.DataFrame
        The label rows, with exactly the columns of one form, in any order.
        In span mode, ``participant_id``, ``label_start``, ``label_end`` and
        ``label_state``: a row says that the participant carried the category
        on every day from ``label_start`` to ``label_end``, both included,
        and two ranges of one participant may not overlap. In session mode,
        ``participant_id``, ``session_id`` and ``label_state``, or
        ``label_value`` for a number (a file of numbers is in session mode
        only), with one row per session; an ``occasion_id`` column may group
        sessions into occasions, whose rows then carry one label (an
        occasion is one assessment of a person: the sessions of one person
        that one row of the participants file describes, through the
        sessions table ``wearables/sessions.parquet``). ``session_id`` names a
        recording session as the canonical tables name it. A day or session
        with no label has no row. The text columns may hold Python strings,
        and the dates may be ``datetime64`` values, Python dates, or text in
        ISO 8601 (Notes).
    mode : str
        What a row labels: ``"span"`` for dated days, ``"session"`` for a
        whole recording session. It has no default, because it decides what
        every row means, and it must be the mode of the columns given.
    entry : dict, optional
        The description kept in the file's catalogue entry, beside the
        fingerprint, which the function computes and ``entry`` may not
        carry. It must be convertible to JSON, and it replaces the file's
        existing entry whole. A key such as ``"description"`` describes the
        file in words. The keys RISE UP reads include ``selections`` and
        ``control_states``, with lists named ``<selection>_control_states``,
        which declare the named selections that ``read_labelling`` applies;
        ``variant_of``, which names another label file that this one is a
        variant of; ``events_role``, which marks a file of one-day events
        for the analysis that reads it in that role; and ``states_role``,
        which marks a file meant to give each participant a category on
        every day of their record. A file of numbers takes no key about
        categories (``states``, ``state_descriptions``, ``selections``,
        ``control_states`` or a list named ``<selection>_control_states``).
        No label file takes ``other_events_of``, a key kept for the entry of a
        file that sits beside a label file.
        By default (``None``), an existing entry's description is kept and
        only its fingerprint updated, and a new file's entry holds its
        fingerprint alone.
    one_day_spans : bool, default False
        Refuse any range longer than one day, so that every row's
        ``label_start`` equals its ``label_end``: for a file of events, each
        on a single day. Span mode only.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    overwrite : bool, default False
        Replace a label file of the same name. Without it, an existing file
        is refused.
    dry_run : bool, default False
        Make every check a write makes, and write nothing: neither the file
        nor its catalogue entry. What a dry run accepts, a write accepts.

    Returns
    -------
    str
        The file's fingerprint, ``label_source_version``: ``"sha256:"``
        followed by 16 hexadecimal digits, computed from the identifiers and
        label columns, with the rows sorted first, so that their order does
        not change it. On a dry run, the fingerprint the file would be
        sealed with.

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``name`` cannot be a labelling's; if ``rows`` has neither
        ``label_state`` nor ``label_value``, or both; if ``mode`` is neither
        ``"span"`` nor ``"session"``; if the columns are not exactly one
        form's, or not those of ``mode`` (a file of numbers in span mode
        included); if ``entry`` carries ``label_source_version`` or
        ``other_events_of``, cannot be converted to JSON, declares selections
        that cannot be read or that contradict its control categories
        (``riseup.preprocessing.list_labellings`` says how), or for a file of
        numbers names categories; if ``one_day_spans`` is set in session mode,
        or a range is longer than one day; or if the folder's catalogue cannot
        be read. Every refusal, of this type or another, comes before anything
        is written.
    riseup.preprocessing.SchemaError
        If the rows fail a check of a label file: a row with no label; a
        category that is not text, such as a number, or is empty; a date
        that is not one, or that has a time of day; a range that ends before
        it begins, or two ranges of one participant that overlap; an
        identifier that is missing or holds a character other than a letter,
        a digit, ``.``, ``_`` or ``-``; a session with two rows; a number
        that is not finite; an occasion whose rows carry two labels. It is a
        subclass of ``ValueError``.
    FileExistsError
        If ``labels/<name>.parquet`` exists and ``overwrite`` is not set.
        Raised after the checks of the name, the rows, ``entry`` and the
        catalogue, so that a dry run finds their problems first.
    riseup.preprocessing.OverBudget
        If the file would be larger than 3 GiB, the most RISE UP reads at once
        without being asked to. It is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.read_labelling``: read a label file back, and
      check it.
    - ``riseup.preprocessing.list_labellings``: the label files a folder
      holds.
    - ``riseup.preprocessing.read_participants``: read the participants
      file, from which label rows are often built.

    Notes
    -----
    The rows are prepared as ``read_labelling`` prepares a file it reads,
    and nothing else is changed: the columns are put in the form's order,
    text held as Python strings becomes pandas strings, a number given as an
    integer becomes a float where nothing is lost, and the dates are read
    leniently where nothing is lost. Dates given as ``datetime64``
    values or Python dates are kept, and so are dates given as text when
    every one is a full calendar date in ISO 8601 without a time zone, such
    as ``2025-02-18`` or ``20250218``. A date in any other form, such as
    ``03/04/2025`` or ``2025``, a date with a time zone, or a number, is
    never read as a date: the rows are refused, and the message names the
    column and up to five rows with their values, counting the first row of
    values as row 1.

    The function does not check that the participants and sessions the rows
    name are in the dataset folder's canonical tables.

    If ``labels/`` already holds label files that no catalogue lists (put
    there by hand), the first file written with this function creates the
    catalogue, and ``read_labelling`` then refuses those files until the
    catalogue lists them: ``python -m riseup.run.labels --from-file`` lists
    one.

    Examples
    --------
    The examples write into ``my-write_label_file``, a copy of the study
    demo, a demo dataset of twenty invented people. Make the study demo
    first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    Its participants file has one row per recording session, dated on the
    session's last day, with the participant's mood on that day. Label each
    of those days with it, one day per row:

    >>> import shutil
    >>> import pandas as pd
    >>> from riseup.preprocessing import read_labelling, read_participants, write_label_file
    >>> folder = shutil.copytree("riseup-demo-study", "my-write_label_file")
    >>> participants = read_participants(folder)
    >>> rows = pd.DataFrame({
    ...     "participant_id": participants["participant_id"],
    ...     "label_start": participants["timestamp"],
    ...     "label_end": participants["timestamp"],
    ...     "label_state": participants["mood_state"],
    ... })
    >>> write_label_file(folder, "mood_on_the_day", rows, mode="span",
    ...                  entry={"description": "Mood on the last day of each recording session"})
    'sha256:…'
    >>> mood = read_labelling(folder, "mood_on_the_day")
    >>> mood.rows.head(3)
      participant_id label_start  label_end label_state
    0       demo-001  2025-02-09 2025-02-09        well
    1       demo-001  2025-03-09 2025-03-09        well
    2       demo-001  2025-04-06 2025-04-06        well
    >>> mood.entry["description"]
    'Mood on the last day of each recording session'

    The name is taken now, so a second write is refused:

    >>> write_label_file(folder, "mood_on_the_day", rows, mode="span")
    Traceback (most recent call last):
    ...
    FileExistsError: labels/mood_on_the_day.parquet exists: pass overwrite=True to replace it

    Rows typed by hand may write their dates as text, in ISO 8601. A dry run
    checks them and writes nothing; a date with slashes is refused, and its
    row named:

    >>> by_hand = pd.DataFrame({
    ...     "participant_id": ["demo-001", "demo-001"],
    ...     "label_start": ["2025-02-03", "03/04/2025"],
    ...     "label_end": ["2025-02-09", "2025-04-06"],
    ...     "label_state": ["well", "well"],
    ... })
    >>> write_label_file(folder, "by_hand", by_hand, mode="span", dry_run=True)
    Traceback (most recent call last):
    ...
    riseup.preprocessing.schema.SchemaError: label file 'by_hand': 'label_start' holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): row 2 ('03/04/2025'), counting the first row of values as row 1. …
    >>> by_hand.loc[1, "label_start"] = "2025-03-04"
    >>> write_label_file(folder, "by_hand", by_hand, mode="span", dry_run=True)
    'sha256:…'

    The examples made the folder ``my-write_label_file``: delete it before
    you run them again, since ``shutil.copytree`` refuses a folder that
    exists.
    """
    # Every refusal is made before a byte is written, write_catalogue's own included, so a dry run and the write it
    # stands for agree, and no label file is left without its entry.
    import io as _io

    root = paths.location(root, filesystem)
    check_labelling_name(name)
    try:
        kind = labeling.label_file_kind(rows)
    except ValueError as error:
        raise ValueError(f"label file {name!r}: {error}") from None
    expected = labeling.label_file_columns(mode, occasions=mode == "session" and labeling.carries_occasions(rows),
                                           kind=kind)
    if entry is not None and "label_source_version" in entry:
        raise ValueError("the catalogue entry may not carry 'label_source_version': the writer computes it")
    frame = _restore_types(rows.copy())
    if set(frame.columns) == set(expected) and len(frame.columns) == len(expected):
        frame = frame[list(expected)]
    labeling.assert_label_file(frame, mode=mode, name=name)
    if one_day_spans:
        if mode != "span":
            raise ValueError("one_day_spans is a check on span-mode files (events are one-day spans)")
        longer = _spans_longer_than_a_day(frame)
        if longer:
            raise ValueError(
                f"label file {name!r}: {longer} span(s) are longer than one day, and one_day_spans asks that "
                "every span be one day (label_start == label_end), the form of an events labelling")
    path = paths.join(root, LABELS_DIRNAME, f"{name}.parquet")
    version = labeling.label_source_version(frame)
    catalogue = read_catalogue(root, filesystem=filesystem)  # refused here where the entry could not be added to it
    if entry is None:
        previous = catalogue_entry(catalogue, name) or {}
        description = {k: v for k, v in previous.items() if k != "label_source_version"}
    else:
        description = dict(entry)
    _assert_entry(name, description, kind=kind)
    if paths.exists(path, filesystem) and not overwrite:
        raise FileExistsError(f"{LABELS_DIRNAME}/{name}.parquet exists: pass overwrite=True to replace it")
    buffer = _io.BytesIO()
    frame.to_parquet(buffer, index=False)
    size = buffer.getbuffer().nbytes
    if size > budget.BYTE_BUDGET_WARN:  # write_catalogue reads the file back, within the default budget
        raise budget.OverBudget(
            f"label file {name!r} would be {budget.human(size)}, above the byte budget of "
            f"{budget.human(budget.BYTE_BUDGET_WARN)}, which a label file is read within: write it as several smaller "
            "labellings")
    if dry_run:
        return version
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    write_catalogue(root, {name: {**description, "label_source_version": version}}, filesystem=filesystem)
    return version


def write_states_file(
    root: paths.StorePath,
    name: str,
    rows: pd.DataFrame,
    *,
    entry: t.Mapping[str, t.Any] | None,
    filesystem=None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> str:
    """Write a states labelling: :func:`assert_states_rows`, then :func:`write_label_file`, its entry marked.

    Parameters
    ----------
    root, name, filesystem, overwrite, dry_run
        As :func:`write_label_file`.
    rows : pandas.DataFrame
        Span-mode label rows whose states are :data:`DETECTOR_STATES`.
    entry : mapping or None
        The catalogue entry's description; :data:`STATES_KEY` is set to :data:`STATES_ROLE` on it.

    Returns
    -------
    str
        The file's ``label_source_version``.

    Raises
    ------
    ValueError
        Rows that are not states; an entry naming an events role; whatever :func:`write_label_file` refuses.
    """
    description = dict(entry or {})
    if description.get(EVENTS_ROLE_KEY) is not None:
        raise ValueError(f"a states labelling's entry may not name an events role ({EVENTS_ROLE_KEY!r})")
    assert_states_rows(rows, name=f"states labelling {name!r}")
    description[STATES_KEY] = STATES_ROLE
    return write_label_file(root, name, rows, mode="span", entry=description, filesystem=filesystem,
                            overwrite=overwrite, dry_run=dry_run)


#: What joins a state and its qualifiers into one label state:
#: ``--column condition --qualifier phase`` writes ``depression/acute``. One
#: fixed constant; a value holding it is refused, so each part of a state is one
#: column's value. A missing qualifier adds no part, so a state does not say which
#: qualifier a part came from: two combinations of values that write one state
#: (``dep/yes`` from ``inpatient = yes`` with no ``medicated``, and from no
#: ``inpatient`` with ``medicated = yes``) are refused where a file holds them
#: (:func:`label_rows_from_columns`).
STATE_SEPARATOR: str = "/"

#: An occasion's id, written when a sessions table groups a person's store sessions
#: by the participants row they came from: the row's ordinal within
#: the person, in timestamp order, ``occasion-01``, ``occasion-02``, ... -- neither a
#: code nor a date.
OCCASION_PREFIX: str = "occasion-"

#: How a label file's rows were placed (recorded in its catalogue entry): on
#: the store sessions a sessions table maps each participants row to; on the
#: participants file's own ``session_id``; or on the reserved span columns.
PLACED_BY_SESSIONS_TABLE: str = "sessions_table"
PLACED_BY_SESSION_ID: str = "participants_session_id"
PLACED_BY_SPAN: str = "label_start_label_end"

#: The column kinds a state may be read from: a code or a word, never a number, a
#: truth value or a date (``tables/participants.COLUMN_KINDS``).
_STATE_KINDS: tuple[str, ...] = (participants_table.CATEGORICAL, participants_table.TEXT)

#: What separates the bands of ``--bands`` (``"remission=:11,severe=30:"``), each
#: band's name from its interval, and the interval's two ends (:func:`parse_bands`).
BAND_SEPARATOR: str = ","
BAND_NAME_SEPARATOR: str = "="
BAND_END_SEPARATOR: str = ":"


@dataclasses.dataclass(frozen=True)
class Band:
    """One band of a numeric column: the state ``name`` for values in ``[low, high)``.

    ``low`` is inclusive and ``high`` exclusive; ``None`` leaves that end open.
    A band is a user's input (a clinical threshold is a study's choice): the
    package holds no band of its own, and no default.

    Attributes
    ----------
    name : str
        The state written for a value inside the band (``schema.ID_PATTERN``).
    low, high : float or None
        The interval's ends.
    """

    name: str
    low: float | None
    high: float | None

    def holds(self, values: pd.Series) -> np.ndarray:
        """Which of ``values`` fall in the band (a missing value in none)."""
        numbers = values.astype("float64").to_numpy()
        inside = ~np.isnan(numbers)
        if self.low is not None:
            inside &= numbers >= self.low
        if self.high is not None:
            inside &= numbers < self.high
        return inside

    def describe(self, column: str) -> str:
        """The band as its interval in words: ``"hdrs_total < 7"``, ``"7 ≤ hdrs_total < 24"``, ``"hdrs_total ≥ 24"``."""
        if self.low is None and self.high is None:
            return f"any value of {column}"
        if self.low is None:
            return f"{column} < {_number_text(self.high)}"
        if self.high is None:
            return f"{column} ≥ {_number_text(self.low)}"
        return f"{_number_text(self.low)} ≤ {column} < {_number_text(self.high)}"

    def to_dict(self) -> dict[str, t.Any]:
        """The band as its catalogue entry records it (``built_from["bands"]``)."""
        return {"state": self.name, "low": None if self.low is None else float(self.low),
                "high": None if self.high is None else float(self.high)}


def _number_text(value: float) -> str:
    """A band end as written: ``11.0`` as ``11``, ``2.5`` as ``2.5``."""
    return f"{value:g}" if float(value) != int(value) else str(int(value))


def parse_bands(text: str) -> tuple[Band, ...]:
    """The bands of ``--bands`` text, checked: ``"remission=:11,severe=30:"``. **Pure.**

    The one definition of banding a numeric column into states, read by
    ``riseup.run.labels --bands`` and the dashboard's Study design tab alike. Each
    band is ``name=low:high``, ``low`` inclusive and ``high`` exclusive, either
    end left empty to leave it open; bands are separated by commas. So
    ``"remission=:11,severe=30:"`` writes ``remission`` for values below 11 and
    ``severe`` for values of 30 or more, and a value in neither gives no row
    (:func:`label_rows_from_columns`). The bands are returned in the order
    written; :func:`check_bands` holds the rules.

    Raises
    ------
    ValueError
        Text that is not bands; and what :func:`check_bands` refuses.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("--bands is a comma-separated list of name=low:high bands, such as \"low=:11,high=30:\"; "
                         "got nothing")
    bands = []
    for item in text.split(BAND_SEPARATOR):
        item = item.strip()
        name, sep, interval = item.partition(BAND_NAME_SEPARATOR)
        low_text, colon, high_text = interval.partition(BAND_END_SEPARATOR)
        if not sep or not colon or BAND_END_SEPARATOR in high_text:
            raise ValueError(f"band {item!r} is not name=low:high (low inclusive, high exclusive, either end left "
                             "empty to leave it open), such as \"low=:11\" or \"high=30:\"")
        ends = []
        for end, which in ((low_text, "low"), (high_text, "high")):
            end = end.strip()
            if not end:
                ends.append(None)
                continue
            try:
                ends.append(float(end))
            except ValueError:
                raise ValueError(f"band {item!r}: its {which} end {end!r} is not a number") from None
        bands.append(Band(name=name.strip(), low=ends[0], high=ends[1]))
    return check_bands(bands)


def check_bands(bands: t.Sequence[Band]) -> tuple[Band, ...]:
    """Refuse bands that cannot be written: at least one, each a valid state, non-empty, none overlapping. **Pure.**

    A band's name becomes a label state, so it must be one
    (``schema.ID_PATTERN``: letters, digits, ``.``, ``_``, ``-``; never the
    state separator) and distinct; its interval must hold a value
    (``low < high``, finite ends); and no value may fall in two bands, so two
    bands overlap when each starts below the other's end.

    Returns
    -------
    tuple of Band
        The bands, in the order given.

    Raises
    ------
    ValueError
        Naming the band and the rule.
    """
    bands = tuple(bands)
    if not bands:
        raise ValueError("--bands names no band: give at least one name=low:high")
    names = [band.name for band in bands]
    for band in bands:
        if not isinstance(band.name, str) or not schema.ID_PATTERN.fullmatch(band.name):
            raise ValueError(f"band name {band.name!r} is not a valid state: a state written from a band is letters, "
                             f"digits, '.', '_' or '-' ({schema.ID_PATTERN.pattern})")
        for end in (band.low, band.high):
            if end is not None and not np.isfinite(end):
                raise ValueError(f"band {band.name!r}: an end is a finite number, or left empty to leave it open")
        if band.low is not None and band.high is not None and not band.low < band.high:
            raise ValueError(f"band {band.name!r}: its low end ({_number_text(band.low)}, inclusive) must be below "
                             f"its high end ({_number_text(band.high)}, exclusive), or it holds no value")
    doubled = sorted({n for n in names if names.count(n) > 1})
    if doubled:
        raise ValueError(f"band name(s) {doubled} are given twice: each band writes its own state")
    for i, first in enumerate(bands):
        for second in bands[i + 1:]:
            starts_below_end = ((first.low is None or second.high is None or first.low < second.high)
                                and (second.low is None or first.high is None or second.low < first.high))
            if starts_below_end:
                raise ValueError(f"bands {first.name!r} ({first.describe('the value')}) and {second.name!r} "
                                 f"({second.describe('the value')}) overlap: a value in both would hold two states")
    return bands


def format_bands(bands: t.Sequence[Band]) -> str:
    """Bands as ``--bands`` takes them: the inverse of :func:`parse_bands`. **Pure.**"""
    def end(value: float | None) -> str:
        return "" if value is None else _number_text(value)

    return BAND_SEPARATOR.join(f"{band.name}{BAND_NAME_SEPARATOR}{end(band.low)}{BAND_END_SEPARATOR}{end(band.high)}"
                               for band in bands)


def band_states(values: pd.Series, bands: t.Sequence[Band]) -> pd.Series:
    """Each value's band, as a state (``string``), ``<NA>`` for a missing value or one in no band. **Pure.**

    ``bands`` must have passed :func:`check_bands`, so no value is in two.
    Aligned to ``values``.
    """
    out = pd.Series(pd.NA, index=values.index, dtype="string")
    for band in bands:
        out[band.holds(values)] = band.name
    return out


@dataclasses.dataclass(frozen=True)
class BuiltLabels:
    """A label file built from participants columns, before it is written (:func:`label_rows_from_columns`).

    Attributes
    ----------
    rows : pandas.DataFrame
        The label file's rows (``labeling.label_file_columns(mode, occasions=...)``),
        passing ``labeling.assert_label_file``.
    mode : str
        ``"span"`` or ``"session"``.
    placed_by : str
        :data:`PLACED_BY_SESSIONS_TABLE`, :data:`PLACED_BY_SESSION_ID` or :data:`PLACED_BY_SPAN`.
    states : pandas.DataFrame
        ``label_state``, ``n_rows``, ``n_participants``: every state written, sorted.
    descriptions : dict
        Each state's description from the columns' ``Levels``, its parts joined by
        ``"; "`` (``"Depression; acute"``), or ``None`` where no part has one.
    counts : dict
        ``{name: (n_rows, n_participants)}`` of the participants rows left out or
        flagged: ``no_value`` (no value of the state column: no row),
        ``no_band`` (in bands, a value in no band: no row),
        ``qualifier_missing:<column>`` (a row written with that part left out),
        ``not_placed`` (mapped to no store session by the sessions table: not
        written), ``not_in_store`` (naming a session the store does not hold:
        written).
    entry : dict
        The catalogue entry describing how the file was made, without its
        ``label_source_version``, which the writer computes. Its ``built_from``
        carries :func:`participants_fingerprint` of the columns read; a value
        file's carries ``"kind": "value"``, and its entry has no ``states``.
    unchecked : tuple of str
        The columns read without ``Levels``: their values are written as they
        are, neither checked nor described. For a value file, the column when
        ``participants.json`` has no entry for it (no ``Format``, range or
        ``Units`` checked or recorded).
    kind : str
        ``"state"`` or ``"value"`` (``labeling.LABEL_KINDS``). A value file has
        an empty :attr:`states` and :attr:`descriptions`. The default ``"state"``
        is a compatibility default, so a ``BuiltLabels`` made before value files
        keeps its meaning.
    """

    rows: pd.DataFrame
    mode: str
    placed_by: str
    states: pd.DataFrame
    descriptions: dict[str, str | None]
    counts: dict[str, tuple[int, int]]
    entry: dict
    unchecked: tuple[str, ...] = ()
    kind: str = "state"

    @property
    def occasions(self) -> bool:
        """Whether the rows carry ``occasion_id`` (a sessions table grouped them)."""
        return labeling.carries_occasions(self.rows)


#: The columns that name a participants row rather than say something about it: never a state or a part of one.
_KEY_COLUMNS: tuple[str, ...] = (schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN)


def _state_column(participants: pd.DataFrame, column: str, dictionary) -> participants_table.ParticipantColumn:
    """One column a state is read from, through the participants column contract."""
    if column in _KEY_COLUMNS:
        raise ValueError(f"participants column {column!r} names a participant or a session; a label state is a "
                         "claim about them, from a column of its own")
    try:
        read = participants_table.participant_column(participants, column, dictionary=dictionary)
    except participants_table.ParticipantColumnError as error:
        raise ValueError(str(error)) from None
    if read.kind not in _STATE_KINDS:
        raise ValueError(
            f"participants column {column!r} is read as {read.kind}, and a label state is a code or a word: if its "
            f"values are codes, say so with Levels in {participants_table.DICTIONARY_FILENAME} (each code mapped to "
            "what it means). A number is a value label: write it as one with --kind value (python -m "
            "riseup.run.labels), kind=\"value\" in labels.label_rows_from_columns; or cut it into named states with "
            "--bands, bands= there")
    holding = read.values.str.contains(STATE_SEPARATOR, regex=False).fillna(False).to_numpy(dtype=bool)
    if holding.any():
        raise ValueError(
            f"participants column {column!r} holds value(s) containing {STATE_SEPARATOR!r}, which joins a state to "
            f"its qualifiers, on {int(holding.sum()):,} row(s): a state could not be split back into its parts")
    return read


def _value_column(participants: pd.DataFrame, column: str, dictionary) -> participants_table.ParticipantColumn:
    """The column a value label is read from, through the participants column contract: a number, never a code."""
    if column in _KEY_COLUMNS:
        raise ValueError(f"participants column {column!r} names a participant or a session; a value label is a "
                         "number about them, from a column of its own")
    try:
        read = participants_table.participant_column(participants, column, dictionary=dictionary)
    except participants_table.ParticipantColumnError as error:
        raise ValueError(str(error)) from None
    if read.kind != participants_table.NUMERIC:
        hint = ("its Levels in participants.json make its values codes, so it is a state label: drop --kind value"
                if read.kind == participants_table.CATEGORICAL else
                "if its values are numbers stored as text, give it Units or Format 'number'/'integer' in "
                f"{participants_table.DICTIONARY_FILENAME}; a code or a word is a state label: drop --kind value")
        raise ValueError(f"participants column {column!r} is read as {read.kind}, and a value label is a number "
                         f"(--kind value, kind=\"value\"): {hint}")
    return read


def _banded_column(participants: pd.DataFrame, column: str, dictionary) -> participants_table.ParticipantColumn:
    """The column bands are read from (:func:`parse_bands`): a number, never a code or a word."""
    if column in _KEY_COLUMNS:
        raise ValueError(f"participants column {column!r} names a participant or a session; bands read a number "
                         "about them, from a column of its own")
    try:
        read = participants_table.participant_column(participants, column, dictionary=dictionary)
    except participants_table.ParticipantColumnError as error:
        raise ValueError(str(error)) from None
    if read.kind != participants_table.NUMERIC:
        hint = ("its Levels in participants.json make its values codes: use them as states as they are (drop "
                "--bands)" if read.kind == participants_table.CATEGORICAL else
                "if its values are numbers stored as text, give it Units or Format 'number'/'integer' in "
                f"{participants_table.DICTIONARY_FILENAME}")
        raise ValueError(f"--bands bands a numeric column, and participants column {column!r} is read as "
                         f"{read.kind}: {hint}")
    return read


def _occasion_ids(participants: pd.DataFrame) -> pd.Series:
    """Each participants row's occasion: its ordinal within the person.

    In order of ``timestamp``, then ``session_id`` (as text), then the file's own
    order: a file without ``timestamp`` is numbered by ``session_id``, so the ids
    name occasions and claim no time order there. Over every row of the person,
    so one row has one occasion whichever column a label file is built from.
    Aligned to ``participants``.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    order = pd.DataFrame({
        pid: participants[pid].astype(str).to_numpy(),
        "_time": (pd.to_datetime(participants["timestamp"]).to_numpy()
                  if "timestamp" in participants.columns else np.full(len(participants), np.datetime64("NaT"))),
        "_session": (participants[schema.SESSION_COLUMN].astype("string").fillna("").to_numpy()
                     if schema.SESSION_COLUMN in participants.columns else np.full(len(participants), "")),
        "_row": np.arange(len(participants)),
    }).sort_values([pid, "_time", "_session", "_row"], kind="stable", na_position="last")
    rank = order.groupby(pid, sort=False).cumcount() + 1
    ids = pd.Series([f"{OCCASION_PREFIX}{n:02d}" for n in rank], index=order["_row"].to_numpy())
    return pd.Series(ids.sort_index().to_numpy(), index=participants.index, dtype=schema.ID_DTYPE)


def participants_fingerprint(participants: pd.DataFrame, *, column: str, qualifiers: t.Sequence[str],
                             dictionary: t.Mapping[str, t.Any] | None, kind: str = "state",
                             bands: t.Sequence[Band] | t.Sequence[t.Mapping[str, t.Any]] | None = None) -> str:
    """A content hash of the participants columns a label file is built from: ``"sha256:<16 hex>"``. **Pure.**

    The file's key (``schema.participants_key``: ``participant_id``, and
    ``session_id``, ``timestamp`` and the label span where the file has them),
    the state column and each qualifier, over **every** row, a row with no state
    included: an occasion is a row's ordinal among all its person's rows, so an
    earlier visit renumbers them. And the ``Levels`` keys of the state and
    qualifier columns in ``dictionary`` (``participants.json``), which decide how
    a value is written (a true/false word takes its key's spelling,
    ``tables/participants``); a description, which spells nothing, is not in it.
    Independent of the file's row order and of every other column. Recorded in a
    label file's catalogue entry (``built_from["participants_fingerprint"]``,
    :func:`label_rows_from_columns`), where ``riseup.run.check_tables`` compares
    it with the participants file and its dictionary as they stand; it feeds no
    id.

    For a **value** file (``kind="value"``; no qualifiers) the key and the value
    column over every row, and the column's ``Units`` in ``dictionary``, which
    the file's catalogue entry records (``units``), in place of ``Levels`` keys,
    which a number has none of. A state file's fingerprint is as it was before
    value files: ``kind="state"`` is a compatibility default.

    For a **banded** state file (``bands``: :class:`Band` objects, or their
    catalogue form, ``Band.to_dict``) the bands too, in the order given: they
    decide which state each value writes, so a changed threshold is a changed
    file. A file built without bands hashes as it did before bands existed.

    Raises
    ------
    ValueError
        A column the file does not have; an unknown kind; qualifiers or bands
        with ``kind="value"``.
    """
    if kind not in labeling.LABEL_KINDS:
        raise ValueError(f"unknown label kind {kind!r}; known: {list(labeling.LABEL_KINDS)}")
    if kind == "value" and qualifiers:
        raise ValueError("a value label is one number from one column: it takes no qualifiers")
    if kind == "value" and bands is not None:
        raise ValueError("a value label is one number from one column: bands write states, not values")
    columns = list(dict.fromkeys([*schema.participants_key(participants), column, *qualifiers]))
    if kind == "value":
        extra: dict[str, t.Any] = {"kind": "value", "units": _units(dictionary, column)}
    else:
        extra = {name: (sorted(str(k) for k in (dictionary or {}).get(name, {}).get("Levels") or {})
                        if isinstance((dictionary or {}).get(name), dict) else None)
                 for name in [column, *qualifiers]}
        if bands is not None:
            extra["bands"] = [b.to_dict() if isinstance(b, Band) else
                              {"state": b["state"], "low": b["low"], "high": b["high"]} for b in bands]
    # The one hash of participants columns (a demographics source's version is another use of it).
    return participants_table.columns_fingerprint(participants, columns, extra)


def _units(dictionary: t.Mapping[str, t.Any] | None, column: str) -> str | None:
    """The column's ``Units`` in ``participants.json``, or ``None`` where it declares none."""
    entry = (dictionary or {}).get(column)
    units = entry.get("Units") if isinstance(entry, dict) else None
    return units if isinstance(units, str) else None


def label_rows_from_columns(
    participants: pd.DataFrame,
    *,
    column: str,
    mode: str,
    qualifiers: t.Sequence[str] = (),
    dictionary: t.Mapping[str, t.Any] | None,
    sessions: pd.DataFrame | None = None,
    store_sessions: pd.DataFrame | None = None,
    description: str | None = None,
    kind: str = "state",
    bands: t.Sequence[Band] | None = None,
) -> BuiltLabels:
    """A label file of ``mode`` from participants columns: the state from ``column``, qualified, or its value. **Pure.**

    The generic step from a participants file to a label file:
    nothing needing judgement, only columns read as they are.

    - **The state** is ``column``'s value (the value in the file is
      the state; ``Levels``, when the dictionary has them, describe and check it,
      through ``tables/participants.participant_column``). Each of
      ``qualifiers`` appends ``/value`` (:data:`STATE_SEPARATOR`), each part
      checked against its own column's ``Levels``; a missing qualifier is left
      out (a control has no phase), a missing ``column`` value gives no row, and
      a value holding the separator is refused. A missing qualifier adds no
      part, so two different combinations of values that write one state
      (``dep/yes`` from either of two qualifiers sharing the value ``yes``) are
      refused where the file holds them, naming the qualifier columns and the
      rows and people: a state means one claim. A column read as a number, a
      truth value or a date is refused, and so are ``participant_id`` and
      ``session_id``: a state is a code or a word about a row.
    - **The value** (``kind="value"``) is ``column``'s number, read through
      ``tables/participants.participant_column`` (``Format``, ``Minimum`` and
      ``Maximum`` checked where the dictionary gives them), into
      ``label_value``: a column read as anything but numeric is refused (a
      column with ``Levels`` holds codes, a state), and so are qualifiers and
      span mode. A missing value gives no row; a value that is
      not finite is refused by the gate. The entry records ``built_from`` with
      ``"kind": "value"`` (no qualifiers, no separator), no ``states``, and
      ``units`` only where ``participants.json`` declares the column's
      ``Units``.
    - **In bands** (``bands``, :func:`parse_bands`): the state is the band
      ``column``'s number falls in, each band ``[low, high)``; a value in no
      band gives no row and is counted (``no_band``), a missing one as
      ``no_value``. ``column`` must be read as numeric (a column with
      ``Levels`` holds codes, and is refused). Each state is described by its
      interval (``"hdrs_total ≥ 24"``), qualifiers append as to any state, and
      the entry's ``built_from`` records the bands (``Band.to_dict``), which
      enter :func:`participants_fingerprint`.
    - **span** mode reads the reserved ``label_start``/``label_end`` columns:
      a row carrying a state or a date is a label row, so a half-filled
      one is refused by the gate rather than dropped.
    - **session** mode places each row on store sessions. With
      ``sessions`` (the store's sessions table, already checked against the
      store and this file by ``tables/sessions.check_sessions``), on the store
      sessions it maps the row to, a row mapping to none is not written, and
      every row carries its **occasion** (:func:`_occasion_ids`). Without
      it, the participants file's ``session_id`` is the store's session: every
      row is written (a row with a state and no ``session_id`` is kept, so the
      gate refuses it, as a half-filled span is), a row naming a session
      ``store_sessions`` does not hold is counted, and none matching is refused.
      Either way two participants rows for one session are refused: a session
      holds one state, or one value.

    Parameters
    ----------
    participants : pandas.DataFrame
        The participants file, as ``tables/participants.read_participants``
        returns it, passing its gate.
    column : str
        The column holding the state.
    mode : str
        ``"span"`` or ``"session"`` (``labeling.LABEL_FILE_MODES``).
    qualifiers : sequence of str
        Columns whose values qualify the state, in order.
    dictionary : mapping or None
        ``tables/participants.read_dictionary``'s output; ``None`` when the
        root supplies none (the values are then written unchecked). Required, as
        for ``participant_column``, so no caller skips the ``Levels`` by accident.
    sessions : pandas.DataFrame, optional
        The store's sessions table (session mode).
    store_sessions : pandas.DataFrame, optional
        The store's sessions (``participant_id``, ``session_id``: a coverage
        table), for the count of rows naming a session it does not hold (session
        mode without ``sessions``). ``None`` counts nothing.
    description : str, optional
        Carried into the catalogue entry.
    kind : str
        ``"state"`` or ``"value"`` (``labeling.LABEL_KINDS``): the column's
        values as states, or as numbers (``label_value``). The default
        ``"state"`` is a compatibility default, so a call written before value
        files keeps its meaning, an exemption from the rule that a
        value-deciding parameter has no default.
    bands : sequence of Band, optional
        Band ``column``'s numbers into states (state files only); checked by
        :func:`check_bands`. ``None`` reads the column's values as the states.

    Returns
    -------
    BuiltLabels

    Raises
    ------
    ValueError
        What makes the file unbuildable, named: an unknown mode or kind, a column the file
        lacks or that fails its dictionary entry, a numeric state column, a value
        column that is not numeric, qualifiers or span mode with a value, a key
        column, a value holding the separator, two combinations of values writing
        one state, bands with a value file or on a column not read as numeric,
        bands that overlap or name an invalid state, no row with a value, span
        mode without the span
        columns, session mode with nothing naming the store's sessions, no row
        matching a store session, two rows on one session.
    schema.SchemaError
        From the label file's gate.
    """
    if mode not in labeling.LABEL_FILE_MODES:
        raise ValueError(f"unknown label file mode {mode!r}; known: {list(labeling.LABEL_FILE_MODES)}")
    if kind not in labeling.LABEL_KINDS:
        raise ValueError(f"unknown label kind {kind!r}; known: {list(labeling.LABEL_KINDS)}")
    qualifiers = list(qualifiers)
    if bands is not None and kind != "state":
        raise ValueError(f"bands write a state for each value of {column!r}, and a value file (--kind value) holds the "
                         "numbers themselves: drop --bands, or drop --kind value")
    if kind == "value":
        if qualifiers:
            raise ValueError(
                f"a value label is one number per session, from one column ({column!r}): qualifiers (--qualifier) "
                "qualify a state, so they are refused with a value (--kind value). Drop the qualifiers, or label "
                "the qualifier's states in a state file of their own")
        labeling.label_file_columns(mode, kind=kind)  # refuses a span-mode value file, saying why
    if len(set(qualifiers)) != len(qualifiers) or column in qualifiers:
        raise ValueError(f"the state column {column!r} and its qualifiers {qualifiers} must be distinct columns")
    pid = schema.PARTICIPANT_ID_COLUMN
    people = participants.reset_index(drop=True)

    def count(mask: np.ndarray) -> tuple[int, int]:
        return int(mask.sum()), int(people.loc[mask, pid].nunique())

    if kind == "value":
        read = _value_column(people, column, dictionary)
        # Without an entry nothing about the column was checked (no Format, no range) or recorded (no Units).
        unchecked = () if isinstance((dictionary or {}).get(column), dict) else (column,)
        label = read.values.astype("float64").reset_index(drop=True)
        has_label = label.notna().to_numpy(dtype=bool)
        counts: dict[str, tuple[int, int]] = {"no_value": count(~has_label)}
        built_from: dict[str, t.Any] = {"column": column, "kind": "value", "mode": mode,
                                        "participants_fingerprint": participants_fingerprint(
                                            people, column=column, qualifiers=[], dictionary=dictionary,
                                            kind="value")}
        rows, placed_by, placed_counts, sessions_fingerprint = _placed_on_sessions(
            people, label, label_column=schema.LABEL_VALUE_COLUMN, has_label=has_label, sessions=sessions,
            store_sessions=store_sessions, count=count, what="value")
        counts.update(placed_counts)
        if sessions_fingerprint is not None:
            built_from["sessions_fingerprint"] = sessions_fingerprint
        _refuse_empty_or_doubled(rows, column=column, mode=mode, what="value")
        columns = labeling.label_file_columns(mode, occasions=schema.OCCASION_COLUMN in rows.columns, kind=kind)
        rows = _restore_types(rows[list(columns)].reset_index(drop=True))
        labeling.assert_label_file(rows, mode=mode)
        built_from["placed_by"] = placed_by
        entry: dict[str, t.Any] = {"built_from": built_from}
        units = _units(dictionary, column)
        if units is not None:
            entry["units"] = units
        if description is not None:
            entry["description"] = description
        no_states = pd.DataFrame({schema.LABEL_STATE_COLUMN: pd.Series(dtype=schema.ID_DTYPE),
                                  "n_rows": pd.Series(dtype="int64"), "n_participants": pd.Series(dtype="int64")})
        return BuiltLabels(rows=rows, mode=mode, placed_by=placed_by, states=no_states, descriptions={},
                           counts=counts, entry=entry, unchecked=unchecked, kind="value")

    no_band = None
    if bands is not None:
        bands = check_bands(bands)
        number = _banded_column(people, column, dictionary)
        banded = band_states(number.values.reset_index(drop=True), bands)
        no_band = number.values.notna().to_numpy(dtype=bool) & banded.isna().to_numpy(dtype=bool)
        # The bands stand in for Levels: each state is a band, described by its interval.
        state_column = dataclasses.replace(number, kind=participants_table.CATEGORICAL, values=banded,
                                           levels={band.name: band.describe(column) for band in bands})
    else:
        state_column = _state_column(people, column, dictionary)
    parts = [state_column] + [_state_column(people, q, dictionary) for q in qualifiers]
    unchecked = tuple(part.name for part in parts if part.levels is None)
    state = state_column.values.astype("string").reset_index(drop=True)
    has_state = state.notna().to_numpy(dtype=bool)
    # Each row's description beside its state, part by part, so a missing
    # qualifier shifts nothing: "Depression; acute".
    described = [[(state_column.describe(v), v)] for v in state]
    counts = {"no_value": count(~has_state if no_band is None else ~has_state & ~no_band)}
    if no_band is not None:
        counts["no_band"] = count(no_band)
    lacking: dict[str, np.ndarray] = {}  # each qualifier's stated rows without it, counted once placed
    for qualifier in parts[1:]:
        value = qualifier.values.astype("string").reset_index(drop=True)
        present = value.notna().to_numpy(dtype=bool)
        lacking[qualifier.name] = has_state & ~present
        counts[f"qualifier_missing:{qualifier.name}"] = (0, 0)
        state = state.where(~(has_state & present), state + STATE_SEPARATOR + value)
        for i in np.flatnonzero(has_state & present):
            described[i].append((qualifier.describe(value[i]), value[i]))
    _refuse_merged_states(state, parts, has_state, count)
    row_description = pd.Series(
        [None if all(d is None for d, _ in pieces) else "; ".join(d if d is not None else str(v) for d, v in pieces)
         for pieces in described], dtype=object)

    built_from = {"column": column, "qualifiers": qualifiers, "separator": STATE_SEPARATOR, "mode": mode,
                  "participants_fingerprint": participants_fingerprint(
                      people, column=column, qualifiers=qualifiers, dictionary=dictionary, bands=bands)}
    if bands is not None:
        built_from["bands"] = [band.to_dict() for band in bands]
    if mode == "span":
        missing = [c for c in schema.LABEL_SPAN_COLUMNS if c not in people.columns]
        if missing:
            raise ValueError(f"span mode reads the reserved columns {list(schema.LABEL_SPAN_COLUMNS)}, and the "
                             f"participants file has no {missing}; use session mode, or add the spans")
        dated = people[list(schema.LABEL_SPAN_COLUMNS)].notna().any(axis=1).to_numpy(dtype=bool)
        # A dated row with no state is kept, so the gate refuses it as half-filled; a value in no band is no row.
        keep = has_state | (dated if no_band is None else dated & ~no_band)
        rows = pd.DataFrame({pid: people[pid], schema.LABEL_SPAN_COLUMNS[0]: people[schema.LABEL_SPAN_COLUMNS[0]],
                             schema.LABEL_SPAN_COLUMNS[1]: people[schema.LABEL_SPAN_COLUMNS[1]],
                             schema.LABEL_STATE_COLUMN: state}).loc[keep]
        placed_by = PLACED_BY_SPAN
    else:
        rows, placed_by, placed_counts, sessions_fingerprint = _placed_on_sessions(
            people, state, label_column=schema.LABEL_STATE_COLUMN, has_label=has_state, sessions=sessions,
            store_sessions=store_sessions, count=count, what="state")
        counts.update(placed_counts)
        if sessions_fingerprint is not None:
            built_from["sessions_fingerprint"] = sessions_fingerprint
    _refuse_empty_or_doubled(rows, column=column, mode=mode, what="state")
    # Each row's position in the participants file, for its description.
    source_rows = rows.index.to_numpy()
    written = np.zeros(len(people), dtype=bool)
    written[source_rows] = True
    for name, mask in lacking.items():
        counts[f"qualifier_missing:{name}"] = count(mask & written)
    columns = labeling.label_file_columns(mode, occasions=schema.OCCASION_COLUMN in rows.columns)
    rows = _restore_types(rows[list(columns)].reset_index(drop=True))
    labeling.assert_label_file(rows, mode=mode)

    stated = rows[schema.LABEL_STATE_COLUMN].notna().to_numpy(dtype=bool)
    states = (rows.loc[stated].groupby(schema.LABEL_STATE_COLUMN, observed=True)
              .agg(n_rows=(pid, "size"), n_participants=(pid, "nunique")).reset_index()
              .sort_values(schema.LABEL_STATE_COLUMN).reset_index(drop=True))
    descriptions = {str(s): d for s, d in zip(rows.loc[stated, schema.LABEL_STATE_COLUMN],
                                              row_description.to_numpy()[source_rows[stated]])}
    descriptions = {s: descriptions[s] for s in sorted(descriptions)}
    built_from["placed_by"] = placed_by
    entry = {"built_from": built_from, "states": sorted(descriptions), "state_descriptions": descriptions}
    if description is not None:
        entry["description"] = description
    return BuiltLabels(rows=rows, mode=mode, placed_by=placed_by, states=states, descriptions=descriptions,
                       counts=counts, entry=entry, unchecked=unchecked)


def _placed_on_sessions(people: pd.DataFrame, label: pd.Series, *, label_column: str, has_label: np.ndarray,
                        sessions: pd.DataFrame | None, store_sessions: pd.DataFrame | None,
                        count: t.Callable[[np.ndarray], tuple[int, int]], what: str,
                        ) -> tuple[pd.DataFrame, str, dict[str, tuple[int, int]], str | None]:
    """Session mode's placement of each labelled participants row on store sessions, either kind.

    The one definition :func:`label_rows_from_columns` places a state or a value
    by: through the store's sessions table where it has one (each row on the
    sessions it maps to, with its occasion; a row mapping to none counted as
    ``not_placed``), else on the participants file's ``session_id`` (every row
    kept, so the gate refuses one with no session; a row naming a session
    ``store_sessions`` does not hold counted as ``not_in_store``, none matching
    refused). ``label`` and ``has_label`` are aligned to ``people``; ``what``
    (``"state"``, ``"value"``) words the refusals.

    Returns
    -------
    tuple
        The rows (indexed by their participants row), how they were placed, the
        counts, and the sessions table's fingerprint (``None`` without one).
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    counts: dict[str, tuple[int, int]] = {}
    if sessions is not None:
        from riseup.preprocessing.tables import sessions as sessions_table

        placed = sessions_table.place_rows(sessions, people)
        placed = placed.loc[has_label[placed["row"].to_numpy()]]
        lost = has_label.copy()
        lost[placed["row"].to_numpy()] = False
        counts["not_placed"] = count(lost)
        if placed.empty and has_label.any():
            n_rows, _ = count(has_label)
            raise ValueError(
                f"none of the {n_rows:,} participants row(s) holding a {what} maps "
                "to a store session through the store's sessions table: the table and this participants file do not "
                "describe the same visits")
        at = placed["row"].to_numpy()
        rows = pd.DataFrame({
            pid: placed[pid].to_numpy(),
            schema.SESSION_COLUMN: placed[schema.SESSION_COLUMN].to_numpy(),
            schema.OCCASION_COLUMN: _occasion_ids(people).to_numpy()[at],
            label_column: label.to_numpy()[at],
        }, index=at)
        return rows, PLACED_BY_SESSIONS_TABLE, counts, sessions_table.fingerprint(sessions)
    if schema.SESSION_COLUMN not in people.columns:
        raise ValueError(
            "session mode places each row on a store session, and nothing here names one: the participants "
            "file has no session_id and the store holds no sessions table (wearables/sessions.parquet, mapping "
            "each store session to the participants row describing it). Write the store's sessions table, or "
            "label by span")
    session = people[schema.SESSION_COLUMN].astype(schema.ID_DTYPE)
    # A row with a label and no session_id is kept, so the label file's gate refuses it
    # (one rule for a half-filled label row, as in span mode).
    keep = has_label
    rows = pd.DataFrame({pid: people[pid], schema.SESSION_COLUMN: session, label_column: label}).loc[keep]
    if store_sessions is not None and len(rows):
        matched = labeling.matched_session_labels(rows, store_sessions)
        off = np.zeros(len(people), dtype=bool)
        off[np.flatnonzero(keep)[~matched]] = True
        counts["not_in_store"] = count(off)
        if not matched.any():
            n_rows, _ = count(keep)
            raise ValueError(
                f"none of the {n_rows:,} label row(s) names a session the store "
                "holds: the participants file's session_id is not the store's session here. A store whose "
                "sessions are cut from the data needs its sessions table (wearables/sessions.parquet), mapping "
                "each store session to the participants row describing it")
    return rows, PLACED_BY_SESSION_ID, counts, None


def _refuse_empty_or_doubled(rows: pd.DataFrame, *, column: str, mode: str, what: str) -> None:
    """Refuse a label file with no row, and in session mode one whose session two participants rows describe."""
    if rows.empty:
        raise ValueError(f"no participants row holds a value of {column!r} that names a label: there is nothing "
                         "to write")
    if mode != "session":
        return
    pid = schema.PARTICIPANT_ID_COLUMN
    doubled = (rows.duplicated([pid, schema.SESSION_COLUMN], keep=False)
               & rows[schema.SESSION_COLUMN].notna()).to_numpy(dtype=bool)
    if doubled.any():
        n_people = int(rows.loc[doubled, pid].nunique())
        n_sessions = int(rows.loc[doubled, [pid, schema.SESSION_COLUMN]].drop_duplicates().shape[0])
        raise ValueError(
            f"{n_sessions:,} session(s) of {n_people:,} participant(s) are "
            f"described by two participants rows or more, and a session holds one {what}: keep one row per "
            "session in the participants file, or label by span")


def _refuse_merged_states(state: pd.Series, parts: t.Sequence[participants_table.ParticipantColumn],
                          has_state: np.ndarray, count: t.Callable[[np.ndarray], tuple[int, int]]) -> None:
    """Refuse two different combinations of column values that write one state string (a missing qualifier
    adds no part, so ``dep/yes`` may come from either of two qualifiers holding ``yes``).

    Over the rows holding a state; a combination is the state column's value
    and each qualifier's, a missing one included. Names the qualifier columns
    whose presence differs between the colliding combinations, and counts rows,
    people and states, never a value.
    """
    if len(parts) < 3:
        return  # one qualifier: a state with the separator has it, one without lacks it
    missing = "\x00missing"  # numpy drops a trailing NUL, so the marker ends in text
    combos = pd.DataFrame({f"_{i}": part.values.astype("string").reset_index(drop=True).astype(object)
                           .where(lambda v: v.notna(), missing) for i, part in enumerate(parts)})
    combos["_state"] = state.astype(object)
    combos = combos.loc[has_state].drop_duplicates()
    merged = combos["_state"].duplicated(keep=False).to_numpy(dtype=bool)
    if not merged.any():
        return
    clash = combos.loc[merged]
    columns = [part.name for i, part in enumerate(parts) if i and
               (clash[f"_{i}"] == missing).groupby(clash["_state"].to_numpy()).nunique().gt(1).any()]
    n_states = int(clash["_state"].nunique())
    rows, people = count(has_state & state.isin(set(clash["_state"])).fillna(False).to_numpy(dtype=bool))
    raise ValueError(
        f"the qualifier columns {columns} let two different combinations of values write one state: {n_states} "
        f"state(s), on {rows} row(s) of {people} participant(s). A missing qualifier adds no part to the state, so "
        "a value of one qualifier, with the other missing, reads as the other's. Use distinct words in the qualifier "
        "columns (inpatient/outpatient, medicated/unmedicated, rather than yes/no in both), write an explicit "
        "state such as unknown where a value is missing, or use fewer qualifiers")


def label_rows_from_participants(participants: pd.DataFrame, *, mode: str,
                                 dictionary: t.Mapping[str, t.Any] | None) -> pd.DataFrame:
    """A participants file's label columns as a label file of ``mode``: its label rows only.

    :func:`label_rows_from_columns` with ``column="label_state"``: the
    participants file is an **input format** for :func:`write_label_file`,
    never a task's source. Its mode is read from its columns
    (``schema.label_mode``) and must be ``mode``: a file labelling by date range
    is not turned into session labels by dropping its dates, nor the reverse.

    - ``span``: the rows carrying any of ``label_start``, ``label_end``,
      ``label_state``; a row carrying none is a demographics row and is left
      out. A half-filled row is kept, so the gate refuses it rather than this
      function dropping it.
    - ``session``: the rows carrying ``label_state``; a row with a session but no
      state is a demographics row and is left out. ``session_id`` is taken as the
      store's session, as written.

    Parameters
    ----------
    participants : pandas.DataFrame
        A participants table, as ``tables/participants.read_participants`` returns it.
    mode : str
        ``"span"`` or ``"session"``.
    dictionary : mapping or None
        ``tables/participants.read_dictionary``'s output, so ``label_state`` is
        held to its ``Levels`` when it has them; ``None`` when the root has none.

    Returns
    -------
    pandas.DataFrame
        ``labeling.label_file_columns(mode)``, passing ``labeling.assert_label_file``.

    Raises
    ------
    ValueError
        A mode the file is not in, or a file with no label columns.
    schema.SchemaError
        From the gate.
    """
    found = schema.label_mode(participants)
    if found == "none":
        raise ValueError("the participants file carries no label columns (label_state, with dates or a session_id)")
    if found != mode:
        raise ValueError(
            f"the participants file labels in {found} mode "
            f"({'by date range' if found == 'span' else 'by session'}), and mode {mode!r} was asked for")
    return label_rows_from_columns(participants, column=schema.LABEL_STATE_COLUMN, mode=mode,
                                   dictionary=dictionary).rows
