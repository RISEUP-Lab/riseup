"""Attach externally supplied clinical labels to preprocessed windows.

Every other module in ``riseup/preprocessing/`` answers *what was this person's
body doing*. This one answers *what was their clinical status while it did
that*, by reading label spans out of the **supplied** ``participants`` table
(found, read and validated by ``tables/participants.py``), or out of a label
file (:func:`assert_label_file`; read by ``riseup/preprocessing/outcomes/labels.py``), and
reporting what each window overlapped.

The recording domain and the label domain
-----------------------------------------
This is the one idea the module is built on, and getting it wrong is the
failure mode worth guarding.

``windowing/segments.py`` and ``windowing/dense.py`` live in the **recording**
domain: their world begins when the device switched on and ends when it
stopped. A clinical timeline does not work that way. An EHR asserts an episode
from August 1st to August 10th whether or not a Fitbit was charging, so a span
may legitimately begin before the first recorded day and end after the last.

So the dense array here is keyed **by participant over the supplied label
timeline**, never by coverage block. Two consequences, both deliberate:

- ``label_facts`` joins on ``(participant_id, window_start, window_end)`` --
  the only key both consumers share. ``windowing/classical.py``'s feature rows
  carry no ``block_id`` (``schema.WINDOWED_FEATURE_COLUMNS`` does not declare
  one), so a block-keyed lookup would force a new column into the feature store.
- ``days_to_next_labelled_transition`` stays correct at the end of a recording.
  A block-clipped array cannot see a transition documented three days after the
  device stopped, and the rows it would blank are the **last window of every
  recording** -- exactly the rows a prospective-detection task is built to find.

Facts, not labels
-----------------
This module reports what a window *overlapped* -- ``n_states_in_window``,
``dominant_state_fraction``, ``days_to_next_labelled_transition`` -- and never
which class it belongs to. Label-at-start, label-at-end, majority-duration and
drop-if-mixed are then each one line downstream, and a hot/cold rule is a
threshold. That is what keeps the open scientific questions (hot vs
cold windows, event definitions, tolerance thresholds, multiple episodes)
genuinely open rather than silently answered here.

Facts are computed over the input span **and** the target span. A window that
is entirely euthymic and whose target day is the onset day is the gold-standard
prospective case, and it is indistinguishable from a window holding four
post-onset days unless facts about both spans reach the row.

No scientific content
---------------------
There is no EHR offset in this module, and no parameter that could acquire one.
Prodromal wearable signal may emerge months
before EHR documentation -- cohort- and condition-specific, and explicitly
unmeasured. Rather than apply an offset we do not know, the **owner expresses
their belief as data**: they supply whatever spans they mean (``euthymic``,
``prodromal``, ``episode``) and this module reads them. Everything needing
scientific judgement is quarantined where the judgement lives, which is the
``fetch``/``adapt`` discipline applied one layer up.

Because the offset has left our control, the provenance it used to carry is
replaced rather than dropped: ``label_source_version`` is a **content hash** of
the label-bearing columns, on every returned row. A hand-maintained version
string is a promise; a hash is a mechanism, and an owner who silently edits a
span cannot forget to bump it. A parameter with no per-row slot is the recorded
SCR-threshold mistake, and ``prv_window_length_s`` is the precedent for not
repeating it.

Joined, never stored
--------------------
:func:`label_facts` returns a frame. Nothing is written into
``features/<config>/``. Labels get revised while cosinor fits do not, so a
stored label column would force either a label key in
``io/features.CONFIG_KEYS`` -- one complete feature store per candidate label
rule, every cosinor refitted -- or no key, and a store silently mixing rules.
A ``bincount`` over an int8 array is free; a cosinor fit is not, and welding
them makes the free one inherit the expensive one's lifetime. The deep-learning
path forces this regardless: it enumerates tens of millions of windows by arithmetic and
materialises nothing, so there is no row to write a fact onto.

The column contract therefore lives **here**, as module-level constants -- what
``rawsignal.py`` does for the raw signal table, and for the same reason: a
handoff format between two layers is not a canonical table and does not belong
in ``schema.py``. The one exception is the three optional columns the *supplied
file* carries (``label_start``/``label_end``/``label_state``), which are an
inbound file contract and are declared in ``schema.PARTICIPANT_DTYPES``.

States and values
-----------------
A label file asserts a **state** (``label_state``, text) or, in session mode
only, a **value** (``label_value``, a number such as a rating total); its
**kind** is read from its columns (:func:`label_file_kind`), as its mode is
(:func:`label_file_mode`). The dense timeline and the label facts are about
states. A value file has no timeline here: the task layer gives each unit of a
labelled session that session's value. A span-mode value file is refused until
the first cohort that needs one.

Optional, not required
----------------------
Among the modules of ``riseup/`` that import this one: ``riseup/preprocessing/outcomes/labels.py``
(reading a labelling through :func:`assert_label_file`),
``riseup/models/tasks/units.py`` (the label facts each unit's target is decided
from) and ``riseup/viz/views/recording.py`` (the label lane of a recording); a
cohort pathway may also check its label files as it writes them. A **supervised** fit reads targets derived from labels:
the task layer turns these facts into one class per unit. A **pre-training**
run never enters this module -- it goes ``find_coverage_blocks`` ->
``enumerate_windows`` -> ``hydrate_epochs`` -- and a cohort that supplied no
labels at all is mode ``none`` and is entirely legitimate. Because labels are
joined, never stored, a pre-training run and a supervised run consume
byte-identical preprocessing output.

Absence is always unknown
-------------------------
A day in no span is unlabelled, **never** euthymic. Folding "unknown" into a
control label teaches a model that undocumented episodes look healthy. A data
owner who wants a closed world supplies euthymic spans explicitly. This is
structural rather than enforced: there is no mechanism here by which absence
could become a state.

Mechanical join only. This module does not decide what a label means or how
episode boundaries are drawn -- those are supplied externally, same as for
``windowing/classical.py``. It also does not build model-ready batches or
splits; that is ``riseup/models/``'s job, and this
module's output is what that side joins onto its windows.
"""

from __future__ import annotations

import dataclasses
import hashlib
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing import schema
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.windowing.dense import NS_PER_DAY

# --- the column contract ----------------------------------------------------

#: The code for a day no supplied span covers.
#:
#: **Negative on purpose**, and the value is load-bearing three times over. It
#: can never collide with a vocabulary code; ``codes[i]`` misused as an index
#: would read the *last* element under a ``0`` sentinel and raise nowhere; and
#: ``pandas.Categorical.from_codes`` reads ``-1`` as null natively, so the
#: sentinel converts to ``<NA>`` with no translation step to get wrong.
LABEL_UNLABELLED: int = -1

#: Vocabulary codes occupy ``0..126``, so 127 states fit in ``int8`` alongside
#: :data:`LABEL_UNLABELLED`. A cohort past this is not a labelling problem, it
#: is a free-text column that was never a vocabulary.
MAX_LABEL_STATES: int = 127

#: Facts about the input span. Always returned by :func:`label_facts`.
LABEL_FACT_COLUMNS: list[str] = [
    # The state on the window's first and LAST day. `state_at_window_end` is
    # `codes[row_stop - 1]`: `window_end` is exclusive, so `codes[row_stop]`
    # would silently return the day AFTER the window -- plausible, wrong, and
    # invisible. Pinned by test.
    "state_at_window_start",
    "state_at_window_end",
    # How many distinct states the window overlapped. `LABEL_UNLABELLED` is not
    # a state and is never counted, so a window of four episode days and three
    # unlabelled ones reports 1, not 2.
    "n_states_in_window",
    # The most-days state, and its share OF THE WHOLE WINDOW -- not of the
    # labelled days. Denominating over the labelled days would hide a gap: a
    # fraction below 1.0 is itself the signal that days are missing.
    "dominant_state",
    "dominant_state_fraction",
    # True when two states tie for most days. `dominant_state` is then <NA>
    # rather than an arbitrary winner: `argmax` breaks a tie by lowest code,
    # which is alphabetical order of the state names and therefore a policy,
    # smuggled into a module whose entire purpose is to emit facts instead.
    "dominant_state_is_tied",
    # Distance in days to the nearest state change, measured against the
    # window's own half-open bounds. <NA> when no such transition is KNOWN --
    # see `LabelTimeline.transitions` for when a boundary is not a transition.
    "days_since_prev_labelled_transition",
    "days_to_next_labelled_transition",
    # One of LABEL_STATUS_VALUES.
    "label_status",
]

#: The same facts over the target span, ``target_``-prefixed -- matching
#: ``segments.WINDOW_COLUMNS``' own ``window_*``/``target_*`` convention.
#:
#: Returned **only** when the windows frame carries a target span. Emitting them
#: all-null when it does not would read as "we looked and found nothing" where
#: the truth is "you never asked" -- absence made to look like data, which is
#: the failure the package exists to prevent.
TARGET_FACT_COLUMNS: list[str] = [f"target_{c}" for c in LABEL_FACT_COLUMNS]

#: On every returned row, always. The replacement for an EHR offset (see "No
#: scientific content" above): two revisions of the supplied file must be distinguishable from the
#: returned frame alone.
LABEL_PROVENANCE_COLUMNS: list[str] = ["label_source_version"]

#: The values ``label_status`` can take.
#:
#: There is deliberately no ``conflict``. An earlier draft carried one, but span
#: overlap is refused at the gate and session-mode ambiguity is refused at build
#: time, so no surviving path can produce it -- and a status value that can never
#: occur advertises a state the data can never be in.
LABEL_STATUS_VALUES: tuple[str, ...] = ("labelled", "partial_gap", "gap")

#: Columns naming the input and target spans in a windows frame.
WINDOW_SPAN_COLUMNS: tuple[str, str] = ("window_start", "window_end")
TARGET_SPAN_COLUMNS: tuple[str, str] = ("target_start", "target_end")

#: Windows processed per chunk, in :func:`label_facts` and in the gather inside
#: :func:`_accumulate`, so a cohort-scale call never holds the whole cohort's
#: working set at once. At tens of millions of windows of length 7 the gather
#: matrix alone would be hundreds of MB, and the per-span temporaries (an ``(n, n_states)`` count
#: matrix plus ~eight full-length int64 arrays) several GB more. Both are
#: bounded regardless of cohort size, the byte-budget discipline applied to
#: memory; the measured peak is in the
#: :func:`label_facts` docstring.
_GATHER_CHUNK_ROWS: int = 1_000_000


@dataclasses.dataclass(frozen=True)
class LabelTimeline:
    """A cohort's supplied clinical timeline, densified to one code per day.

    Immutable, holds no file handle, and is built from ``participants`` alone
    (plus coverage blocks in session mode, which have no dates of their own).
    That independence is the point: a label timeline is a fact about a person,
    not about their device.

    Attributes
    ----------
    codes : numpy.ndarray
        ``int8``, 1-D, :data:`LABEL_UNLABELLED` wherever no supplied span covers
        the day. Length equals ``index["row_stop"].iloc[-1]``.
    index : pandas.DataFrame
        One row per labelled participant: ``participant_id``, ``origin_date``,
        ``n_days``, ``row_start``, ``row_stop``. Half-open row bounds into
        :attr:`codes`. The same shape as ``dense.plan_dense_layout`` one grain
        coarser -- days rather than epochs.
    vocabulary : dict
        State string -> ``int8`` code, in deterministic **sorted** order. Codes
        are assigned from the states actually present, so they are **not
        portable across cohorts**: a cohort missing one state assigns different
        integers to the same names. Never persist or transmit :attr:`codes`
        without this.
    transitions : pandas.DataFrame
        ``participant_id``, ``transition_date``, ``from_code``, ``to_code``. One
        row per **known** state change.

        A change is known only where two spans **abut** -- the day after one
        span's inclusive end is the next span's start -- and the states differ.
        Where an unlabelled gap separates two spans the state did change, but
        nothing says *when* within the gap, and naming a date there would
        fabricate an onset. Empty in session mode; see
        :func:`build_label_timeline`.
    label_source_version : str
        ``"sha256:<16 hex>"`` over the label-bearing columns, sorted so that
        re-ordering rows in the supplied file does not change it.
    """

    codes: np.ndarray
    index: pd.DataFrame
    vocabulary: dict[str, int]
    transitions: pd.DataFrame
    label_source_version: str

    @property
    def states(self) -> list[str]:
        """The vocabulary's state names, in code order."""
        return sorted(self.vocabulary, key=self.vocabulary.__getitem__)


def detect_label_mode(participants: pd.DataFrame) -> str:
    """Which labelling mode a supplied participants frame declares.

    Thin delegation to :func:`schema.label_mode`, which owns the rule so the
    conformance gate and this module cannot drift apart. See there for the
    decision table and for why neither refusal may fall through to ``"none"``.

    Parameters
    ----------
    participants : pd.DataFrame
        The supplied participants table.

    Returns
    -------
    str
        ``"span"``, ``"session"`` or ``"none"``.

    Raises
    ------
    schema.SchemaError
        On a span with no state, or a state with no way to place it in time.
    """
    return schema.label_mode(participants)


def _label_rows(participants: pd.DataFrame) -> pd.DataFrame:
    """The rows that actually carry a label, with nulls dropped.

    A null ``label_state`` marks a **non-label row**: the supplied file is one
    long table holding demographics *and* label spans, so a demographics row
    contributes no day and no vocabulary entry. A row explicitly naming
    ``"unknown"`` is different -- that is a state the owner chose, and it is
    honoured as one.
    """
    state = schema.LABEL_STATE_COLUMN
    if state not in participants.columns:
        return participants.iloc[0:0]
    return participants[participants[state].notna()]


def describe_label_allocation(participants: pd.DataFrame) -> str:
    """One line stating what :func:`build_label_timeline` will allocate.

    Call it **before** building, never after -- the same discipline
    ``dense.describe_allocation`` enforces on a hydration: "state the byte volume up front", applied to memory.

    Parameters
    ----------
    participants : pd.DataFrame
        The supplied participants table.

    Returns
    -------
    str
        Participant count, total day-slots, longest single timeline and the
        resulting allocation in MiB.
    """
    mode = detect_label_mode(participants)
    if mode != "span":
        return f"label mode {mode!r}: allocation cannot be priced from participants alone"

    rows = _label_rows(participants).dropna(subset=list(schema.LABEL_SPAN_COLUMNS))
    if rows.empty:
        return "0 participants -> 0 day-slots (0.00 MiB)"

    start, end = schema.LABEL_SPAN_COLUMNS
    grouped = rows.groupby(schema.PARTICIPANT_ID_COLUMN, sort=False)
    spans = (grouped[end].max() - grouped[start].min()).dt.days + 1
    total = int(spans.sum())
    return (
        f"{len(spans):,} participants -> {total:,} day-slots "
        f"(int8 = {total / 1024**2:.2f} MiB); "
        f"longest timeline {int(spans.max()):,} days"
    )


def _session_spans(participants: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """Turn per-session labels into dated spans, using each block's extent.

    Session mode supplies a state per deployment and no dates, so the calendar
    extent has to come from the coverage blocks. This is the one place the label
    timeline is derived from the recording -- unavoidable, and the reason
    session mode reports no transitions.
    """
    if blocks is None:
        raise ValueError(
            "session mode needs `blocks`: the supplied labels carry a state per "
            "session and no dates, so the deployment's calendar extent must come "
            "from segments.find_coverage_blocks. Build the blocks first and pass "
            "them in."
        )

    session = schema.SESSION_COLUMN
    if session not in blocks.columns:
        raise ValueError(
            f"session mode needs {session!r} on the coverage blocks, and this "
            "block table has none."
        )

    # A block whose days disagree on session carries <NA> (BLOCK_DTYPES), which
    # is precisely the `respect_sessions=False` case: sessions do not bound
    # windows, yet session-mode labelling says sessions define the label. Both
    # cannot hold. Refuse here rather than emit a status value someone clears
    # with dropna() months later -- this is a contradiction between two operator
    # choices, and it belongs at the call site while the person who set the flag
    # is standing there.
    unresolved = int(blocks[session].isna().sum())
    if unresolved:
        raise ValueError(
            f"session-mode labelling needs a resolvable {session!r} on every "
            f"coverage block, and {unresolved} of {len(blocks)} block(s) carry "
            "<NA>. Causes, in order of likelihood: find_coverage_blocks was "
            "called with respect_sessions=False, so a block spans two "
            "deployments; the cohort does not populate session_id on epochs at "
            "all (a continuously recorded vendor dataset may not); or a session's "
            "epochs carry a null session_id. "
            "The affected participants are deliberately not named."
        )

    rows = _label_rows(participants)
    if session not in rows.columns:
        raise ValueError(
            f"session mode needs {session!r} on the participants table."
        )

    start, end = schema.LABEL_SPAN_COLUMNS
    extents = (
        blocks.groupby([schema.PARTICIPANT_ID_COLUMN, session], sort=False)
        .agg(**{start: ("first_date", "min"), end: ("last_date", "max")})
        .reset_index()
    )
    keyed = rows[[schema.PARTICIPANT_ID_COLUMN, session, schema.LABEL_STATE_COLUMN]]
    # A label naming a session no coverage block carries would otherwise vanish
    # in the inner join, and the timeline built from the rest would look
    # healthy: counted in a warning, refused when none matches.
    matched = matched_session_labels(keyed, blocks)
    report_unmatched_session_labels(keyed, matched, what="the timeline", stacklevel=3)
    merged = keyed.loc[matched].merge(extents, on=[schema.PARTICIPANT_ID_COLUMN, session], how="inner")
    return merged.drop(columns=[session])


def matched_session_labels(rows: pd.DataFrame, sessions: pd.DataFrame) -> np.ndarray:
    """Which session-mode label rows name a session the recording holds.

    The one definition of "a session label matches a recording": its
    ``(participant_id, session_id)`` is among those ``sessions`` carries. A
    null ``session_id`` on either side matches nothing.

    Parameters
    ----------
    rows : pd.DataFrame
        With ``participant_id`` and ``session_id``: a session-mode label file,
        or the label rows of a participants table.
    sessions : pd.DataFrame
        With the same two columns: a coverage table, its blocks, or a unit grid.

    Returns
    -------
    numpy.ndarray
        ``bool``, one per row of ``rows``, in order.
    """
    key = [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN]
    if rows.empty:
        return np.zeros(0, dtype=bool)
    held = sessions[key].dropna().astype("string").drop_duplicates()
    probe = rows[key].astype("string").reset_index(drop=True)
    found = probe.merge(held.assign(_found=True), on=key, how="left")["_found"]
    return found.notna().to_numpy(dtype=bool)


def report_unmatched_session_labels(
    rows: pd.DataFrame, matched: np.ndarray, *, what: str, stacklevel: int = 2
) -> int:
    """Warn about session labels naming no recorded session, and refuse when none matches.

    A session label whose session the recording does not hold would otherwise
    vanish at a join, and what is built from the rest would look healthy
    (a label names a canonical session, never a visit code).
    Counts only, never an identifier; every count exact
    (a printed count is not an export). The words are a reader's who does not
    code, since the dashboard shows a run's output as it is: the sessions in
    the label file that have no recordings, and are left out. Sessions are
    counted, not rows, since a session may hold one row per occasion.

    Parameters
    ----------
    rows : pd.DataFrame
        The session-mode label rows :func:`matched_session_labels` was given.
    matched : numpy.ndarray
        Its output.
    what : str
        What is built from the matched rows, for the refusal ("the units").
    stacklevel : int
        Passed to :func:`warnings.warn`.

    Returns
    -------
    int
        How many rows matched no session.

    Raises
    ------
    ValueError
        When ``rows`` is not empty and no row matches.
    """
    n_unmatched = int((~matched).sum())
    if not n_unmatched:
        return 0
    key = [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN]
    sessions = rows[key].astype("string").reset_index(drop=True)
    n_sessions = len(sessions.drop_duplicates())
    unmatched = sessions.loc[~np.asarray(matched, dtype=bool)].drop_duplicates()
    n_without, n_people = len(unmatched), int(unmatched[schema.PARTICIPANT_ID_COLUMN].nunique())
    counts = (
        f"{n_without:,} of the {n_sessions:,} sessions in the label file "
        f"({n_people:,} participant{'' if n_people == 1 else 's'}) "
        f"{'has' if n_without == 1 else 'have'} no recordings"
    )
    remedy = (
        f"If {'it was' if n_without == 1 else 'they were'} recorded, the label file may name "
        f"{'it' if n_without == 1 else 'them'} by a study's "
        "visit codes rather than by the recordings' own sessions: the "
        "dataset's sessions table (wearables/sessions.parquet) maps one to "
        "the other. Name the recordings' sessions, or label by dates instead."
    )
    if not matched.any():
        raise ValueError(
            f"no supplied session label matches a recorded session, so {what} "
            f"would be empty while looking healthy: {counts}. {remedy}"
        )
    warnings.warn(
        f"{counts}, and {'is' if n_without == 1 else 'are'} left out: only the "
        f"sessions with recordings are used for {what}. {remedy}",
        stacklevel=stacklevel + 1,
    )
    return n_unmatched


def value_range(values: pd.Series) -> str:
    """The range of a value label file's values, exactly, on every root: ``"0 to 36"``.

    **No floor applies**, on a local root or a governed one. A range printed by a
    runner is seen inside the environment the data lives in, which is not an
    export; whether a number may leave it is the researcher's judgement at an
    explicit export step.

    Parameters
    ----------
    values : pandas.Series
        The values (``label_value``); nulls are not counted.

    Returns
    -------
    str
        ``"<min> to <max>"`` (each with ``:g``), or ``"no values"`` when there
        are none.
    """
    present = pd.to_numeric(values, errors="coerce").dropna()
    if present.empty:
        return "no values"
    return f"{float(present.min()):g} to {float(present.max()):g}"


#: The candidate columns :func:`label_source_version` hashes, in this order: those
#: a table carries enter the hash, and a table without one hashes as it did
#: before the column was named. ``label_value`` (``schema.LABEL_VALUE_COLUMN``)
#: is the value kind's column; it was a candidate before the kind was built,
#: so building value files moved no existing version, and two
#: value files of the same sessions with different values can never share one. A label
#: column the package starts reading joins this tuple, at its end, in the same
#: change: ``occasion_id`` did, so a session-mode file
#: grouping its sessions into occasions has a version of its own while a file
#: without the column hashes as before. The one definition: nothing else lists
#: them.
LABEL_VERSION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    *schema.LABEL_SPAN_COLUMNS,
    schema.LABEL_STATE_COLUMN,
    schema.SESSION_COLUMN,
    schema.LABEL_VALUE_COLUMN,
    schema.OCCASION_COLUMN,
)


def label_source_version(participants: pd.DataFrame) -> str:
    """A content hash of the label-bearing columns: ``"sha256:<16 hex>"``.

    The columns hashed are those of :data:`LABEL_VERSION_COLUMNS` the table
    carries, in that order.

    The value :attr:`LabelTimeline.label_source_version` carries, computed
    without building the dense timeline, so a reader can check a label file
    against a recorded version cheaply.

    Sorted before hashing, so permuting rows in the supplied file leaves the
    hash unchanged while editing a span changes it. Without the sort, "two runs
    are distinguishable" would degrade into "two runs are gratuitously
    different", and the value would stop meaning anything.

    Parameters
    ----------
    participants : pd.DataFrame
        A participants table, or a label file (:func:`assert_label_file`).

    Returns
    -------
    str
    """
    columns = [c for c in LABEL_VERSION_COLUMNS if c in participants.columns]
    subset = participants[columns].astype("string").fillna("")
    subset = subset.sort_values(columns, kind="stable")
    payload = subset.to_csv(index=False, lineterminator="\n", header=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()[:16]


#: The columns of a **span-mode** label file, in order: the span-mode label
#: triple keyed by participant, and nothing else (no demographics, no session).
#: A row says the participant carried ``label_state`` on every day from
#: ``label_start`` to ``label_end``, both included.
LABEL_FILE_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    *schema.LABEL_SPAN_COLUMNS,
    schema.LABEL_STATE_COLUMN,
)

#: The columns of a **session-mode** label file, in order. A row says the whole
#: recording of that session carries ``label_state``, as a
#: study's spreadsheet records it: no dates, because the study asserted none.
#: ``session_id`` is the canonical session of the coverage table (where a store
#: cuts its sessions from the data, a deployment), never the study's visit code.
LABEL_FILE_SESSION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    schema.LABEL_STATE_COLUMN,
)

#: The columns of a session-mode label file whose sessions are grouped into
#: **occasions**, in order: the three-column form with
#: ``occasion_id`` before the state. An occasion is a study's assessment (a
#: visit) whose recording the canonical store holds as one or more sessions (a
#: visit's deployments, say); the rows of one occasion carry one state, and a
#: session belongs to at most one occasion (the key is still one row per
#: ``(participant_id, session_id)``). It is outcome-side only: no canonical
#: table carries it, and a task reaches it through ``session_id``.
LABEL_FILE_OCCASION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    schema.OCCASION_COLUMN,
    schema.LABEL_STATE_COLUMN,
)

#: The columns of a session-mode **value** label file, in order: a row says the
#: whole recording of that session carries the number ``label_value``
#: (``schema.LABEL_VALUE_COLUMN``; a rating total at the visit the session
#: records, say), as :data:`LABEL_FILE_SESSION_COLUMNS` says it carries a state.
#: One row per ``(participant_id, session_id)``, as there.
LABEL_FILE_VALUE_SESSION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    schema.LABEL_VALUE_COLUMN,
)

#: The columns of a session-mode value label file whose sessions are grouped into
#: occasions, in order: :data:`LABEL_FILE_VALUE_SESSION_COLUMNS` with
#: ``occasion_id`` before the value, as :data:`LABEL_FILE_OCCASION_COLUMNS` has
#: it before the state. The rows of one occasion carry one value.
LABEL_FILE_VALUE_OCCASION_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    schema.OCCASION_COLUMN,
    schema.LABEL_VALUE_COLUMN,
)

#: The modes of a label file -- what a row attaches to -- in the order
#: :func:`label_file_mode` names them. The one definition: a task spec's
#: ``labelling_mode`` is one of these (``riseup.models.tasks.spec``).
LABEL_FILE_MODES: tuple[str, ...] = ("span", "session")

#: The kinds of a label file -- what a row asserts -- read from its columns by
#: :func:`label_file_kind`: ``"state"`` (``label_state``, text) or ``"value"``
#: (``label_value``, a number). The one definition.
LABEL_KINDS: tuple[str, ...] = ("state", "value")

#: Each kind's columns per mode, in order. A kind with no entry for a mode is not
#: built in it: span-mode value files wait for the cohort that needs them.
_FORMS: dict[str, dict[str, tuple[str, ...]]] = {
    "state": {"span": LABEL_FILE_COLUMNS, "session": LABEL_FILE_SESSION_COLUMNS},
    "value": {"session": LABEL_FILE_VALUE_SESSION_COLUMNS},
}

#: Each kind's session-mode form with ``occasion_id``.
_OCCASION_FORMS: dict[str, tuple[str, ...]] = {
    "state": LABEL_FILE_OCCASION_COLUMNS,
    "value": LABEL_FILE_VALUE_OCCASION_COLUMNS,
}

#: Why a span-mode value file is refused, in every message that refuses one.
_SPAN_VALUES_NOT_BUILT: str = (
    f"a value label file in span mode (a number over dated days, {schema.LABEL_VALUE_COLUMN!r} with "
    f"{list(schema.LABEL_SPAN_COLUMNS)}) is not built: value files are session mode only for now, and span mode "
    "is built with the first cohort that needs it. Write "
    f"one row per recording session instead: {list(LABEL_FILE_VALUE_SESSION_COLUMNS)}"
)


def label_file_columns(mode: str, *, occasions: bool = False, kind: str = "state") -> tuple[str, ...]:
    """The columns of a label file of ``mode`` and ``kind``, in order.

    Parameters
    ----------
    mode : str
        :data:`LABEL_FILE_MODES`.
    occasions : bool
        The session-mode form carrying ``occasion_id``
        (:data:`LABEL_FILE_OCCASION_COLUMNS`, :data:`LABEL_FILE_VALUE_OCCASION_COLUMNS`).
        Session mode only.
    kind : str
        :data:`LABEL_KINDS`: ``"state"`` or ``"value"``. The default
        ``"state"`` is a compatibility default: it exists so that every call
        written before value files keeps its meaning, an exemption from the rule
        that a value-deciding parameter has no default.

    Raises
    ------
    ValueError
        A mode not in :data:`LABEL_FILE_MODES`, or a kind not in
        :data:`LABEL_KINDS`; ``occasions`` in span mode; a value file in span
        mode (not built).
    """
    if mode not in LABEL_FILE_MODES:
        raise ValueError(f"unknown label file mode {mode!r}; known: {list(LABEL_FILE_MODES)}")
    if kind not in LABEL_KINDS:
        raise ValueError(f"unknown label kind {kind!r}; known: {list(LABEL_KINDS)}")
    if kind == "value" and mode == "span":
        raise ValueError(_SPAN_VALUES_NOT_BUILT)
    if occasions:
        if mode != "session":
            raise ValueError(
                f"{schema.OCCASION_COLUMN!r} groups recording sessions, so only a session-mode label file "
                f"carries it, not a {mode}-mode one")
        return _OCCASION_FORMS[kind]
    return _FORMS[kind][mode]


def carries_occasions(rows: pd.DataFrame) -> bool:
    """Whether a label file carries ``occasion_id`` (:data:`LABEL_FILE_OCCASION_COLUMNS`).

    The one test the reader, the writer and the task layer ask, so the form is
    read from the columns everywhere the same way.
    """
    return schema.OCCASION_COLUMN in rows.columns


def label_file_kind(rows: pd.DataFrame) -> str:
    """A label file's kind, read from its columns: ``"state"`` or ``"value"`` (:data:`LABEL_KINDS`).

    The one definition of the kind, as :func:`label_file_mode` is of the mode:
    ``label_state`` makes a state file, ``label_value`` a value file, never the
    dtype or the values.

    Parameters
    ----------
    rows : pd.DataFrame
        A candidate label file.

    Raises
    ------
    ValueError
        Both columns, or neither.
    """
    state = schema.LABEL_STATE_COLUMN in rows.columns
    value = schema.LABEL_VALUE_COLUMN in rows.columns
    if state and value:
        raise ValueError(
            f"a label file holds {schema.LABEL_STATE_COLUMN!r} (a state) or {schema.LABEL_VALUE_COLUMN!r} (a "
            "number), not both: a labelling asserts one kind of label, so write each as a file of its own")
    if not (state or value):
        raise ValueError(
            f"a label file holds {schema.LABEL_STATE_COLUMN!r} (a state, text) or {schema.LABEL_VALUE_COLUMN!r} "
            f"(a number, session mode), and this one holds neither: got {list(rows.columns)}")
    return "value" if value else "state"


def label_file_mode(rows: pd.DataFrame) -> str:
    """A label file's mode, read from its column set (in any order).

    Parameters
    ----------
    rows : pd.DataFrame
        A candidate label file.

    Returns
    -------
    str
        ``"span"`` for :data:`LABEL_FILE_COLUMNS`, ``"session"`` for
        :data:`LABEL_FILE_SESSION_COLUMNS`, :data:`LABEL_FILE_OCCASION_COLUMNS`
        and the value forms :data:`LABEL_FILE_VALUE_SESSION_COLUMNS` and
        :data:`LABEL_FILE_VALUE_OCCASION_COLUMNS` (:func:`carries_occasions`
        and :func:`label_file_kind` tell the session forms apart).

    Raises
    ------
    ValueError
        A value file in span mode, saying why; any other column set,
        naming every form's columns.
    """
    held = set(rows.columns)
    forms = [(mode, columns) for by_mode in _FORMS.values() for mode, columns in by_mode.items()]
    forms += [("session", columns) for columns in _OCCASION_FORMS.values()]
    for mode, columns in forms:
        if held == set(columns) and len(rows.columns) == len(columns):
            return mode
    if schema.LABEL_VALUE_COLUMN in held and schema.LABEL_STATE_COLUMN not in held \
            and held & set(schema.LABEL_SPAN_COLUMNS):
        raise ValueError(_SPAN_VALUES_NOT_BUILT)
    raise ValueError(
        f"a label file has exactly the columns {list(LABEL_FILE_COLUMNS)} (span mode: dated days), "
        f"{list(LABEL_FILE_SESSION_COLUMNS)} (session mode: a whole recording session) or "
        f"{list(LABEL_FILE_OCCASION_COLUMNS)} (session mode, the sessions grouped into occasions); "
        f"a value file, a number per session, {list(LABEL_FILE_VALUE_SESSION_COLUMNS)} or "
        f"{list(LABEL_FILE_VALUE_OCCASION_COLUMNS)}; got {list(rows.columns)}"
    )


def _file_name(name: str) -> str:
    """How a message names a label file: ``label file 'depressive_trait'``, or the default."""
    return name if name == "label file" else f"label file {name!r}"


def assert_label_file(rows: pd.DataFrame, *, mode: str | None = None, name: str = "label file") -> None:
    """Assert a frame is a label file of one mode and one kind, held apart from ``participants``.

    A dataset may keep its labels in the participants table, or one labelling
    per file (``<root>/labels/<name>.parquet``) so that several labellings
    share one set of demographics. A label file is exactly the columns of its
    mode and its kind (:func:`label_file_kind`), in that order: a **state** file
    is :data:`LABEL_FILE_COLUMNS` in span mode, or :data:`LABEL_FILE_SESSION_COLUMNS`
    or :data:`LABEL_FILE_OCCASION_COLUMNS` in session mode; a **value** file is
    :data:`LABEL_FILE_VALUE_SESSION_COLUMNS` or
    :data:`LABEL_FILE_VALUE_OCCASION_COLUMNS`, in session mode only (a span-mode
    value file is refused). It passes the participants gate
    (``schema.assert_canonical_participants``: dtypes and identifiers; for
    span mode also midnight dates and closed spans that do not overlap within
    a participant; for session mode one row per ``(participant_id,
    session_id)``).

    Refusals that are the label file's own, and stricter than the participants
    gate, where such rows are legitimate:

    - **A row that labels nothing**: in span mode no span and no state, in
      session mode no state, in a value file no value. In ``participants`` such
      a row carries demographics; a label file carries labels only, so here it
      says nothing at all, and **a missing label is no row**. Refused with the
      number of such rows.
    - **An empty-string state** (``""``). It is not null, so it would otherwise
      become a state named by nothing. Only the empty string: a whitespace-only
      state is left to the near-duplicate report
      (:func:`label_vocabulary_report`).
    - **A value that is not a finite** ``float64``: another dtype (a reader
      restores an integer column first, ``outcomes.labels``, where nothing is
      lost), or ``inf``. A value label is a measured number.
    - **Span mode: a date that is not one**: a ``label_start`` or
      ``label_end`` column that a reader left as written (``outcomes/labels``)
      because a value in it is a number, a time zone or text in a form other
      than a full calendar date in ISO 8601. Refused with the column and its
      first rows named, counting the first row of values as row 1, rather than
      by its type.
    - **Session mode: a null ``session_id``**, which names no session.
    - **Occasions** (:data:`LABEL_FILE_OCCASION_COLUMNS`,
      :data:`LABEL_FILE_VALUE_OCCASION_COLUMNS`): an ``occasion_id`` that is
      null, not :data:`schema.ID_DTYPE`, or not an identifier
      (``schema.ID_PATTERN``); and **an occasion whose rows carry two states**,
      or two values, or more -- an occasion is scored once (``level:
      "occasion"``), against one label. Each session is in at most one occasion
      by the key.

    Parameters
    ----------
    rows : pd.DataFrame
        Candidate label file.
    mode : str, optional
        :data:`LABEL_FILE_MODES`; read from the columns
        (:func:`label_file_mode`) when ``None``. A mode given must be the
        columns' own. The kind is always read from the columns.
    name : str
        The labelling's name (the file's stem), used in every message.

    Raises
    ------
    schema.SchemaError
        On a row that labels nothing, an empty-string state, a span date that
        is not a date, a value that is not
        a finite ``float64``, a null ``session_id`` in session mode, a bad
        ``occasion_id`` or an occasion of two states or two values, or a
        failure of the participants gate.
    ValueError
        On columns that are not exactly one form's, in its order, or not the
        mode given; on a value file in span mode.
    """
    where = _file_name(name)
    prefix = "" if name == "label file" else f"{where}: "
    try:
        if mode is None:
            mode = label_file_mode(rows)
        kind = label_file_kind(rows)
        occasions = mode == "session" and carries_occasions(rows)
        expected = label_file_columns(mode, occasions=occasions, kind=kind)
    except ValueError as error:
        raise ValueError(f"{prefix}{error}") from None
    if tuple(rows.columns) != expected:
        raise ValueError(
            f"{where}: a {mode}-mode {'value ' if kind == 'value' else ''}label file has exactly the columns "
            f"{list(expected)}, in that order, got {list(rows.columns)}"
        )
    if kind == "value":
        _assert_value_file(rows, where, occasions=occasions)
        return
    state_column = schema.LABEL_STATE_COLUMN
    if mode == "span":
        label_columns = [*schema.LABEL_SPAN_COLUMNS, state_column]
        n_empty_rows = int(rows[label_columns].isna().all(axis=1).sum())
        if n_empty_rows:
            raise schema.SchemaError(
                f"{where}: {n_empty_rows} row(s) have no {label_columns[0]!r}, no "
                f"{label_columns[1]!r} and no {label_columns[2]!r}. A label file holds "
                "labels only, and a missing label is no row: delete these rows. "
                "(Demographics belong in the participants file.)"
            )
    else:
        n_empty_rows = int(rows[state_column].isna().sum())
        if n_empty_rows:
            raise schema.SchemaError(
                f"{where}: {n_empty_rows} row(s) have no {state_column!r}. A label file holds "
                "labels only, and a missing label is no row: delete these rows."
            )
        n_no_session = int(rows[schema.SESSION_COLUMN].isna().sum())
        if n_no_session:
            raise schema.SchemaError(
                f"{where}: {n_no_session} row(s) have no {schema.SESSION_COLUMN!r}. A session-mode "
                "row labels one recording session, so it must name one: the session_id of the "
                "store's coverage table, never a visit code."
            )
    state = rows[state_column]
    n_empty_states = int((state.astype("string") == "").fillna(False).sum())
    if n_empty_states:
        raise schema.SchemaError(
            f"{where}: {n_empty_states} row(s) have an empty "
            f"{state_column!r} (the empty string). A state is a "
            "name such as 'episode' or 'euthymic'; write it, or delete the row "
            "if the label is missing."
        )
    if mode == "span":
        _assert_span_dates_read(rows, where)
    schema.assert_canonical_participants(rows, table=where)
    found = schema.label_mode(rows, where)
    if found != mode:
        raise ValueError(f"{where}: the columns are those of a {mode}-mode file, read as {found!r}")
    if occasions:
        _assert_occasions(rows, where)


def _assert_span_dates_read(rows: pd.DataFrame, where: str) -> None:
    """The span-date check of :func:`assert_label_file`, before the participants gate's types: a span column a reader
    left as it was read (``outcomes/labels``) because a value in it is not a date it reads, refused with its rows.

    A date is read by the participants file's rule (``tables/participants.dates_as_written``): ``date32`` or
    ``datetime64`` values, or text that is a full calendar date in ISO 8601 without a time zone, never a number.
    The frame does not say whether its file had a header, so the first row of values is row 1, as in the
    participants file's messages (``tables/participants.FIRST_ROW_WORDS``).
    """
    parts = [words for column in schema.LABEL_SPAN_COLUMNS
             if not pd.api.types.is_datetime64_dtype(rows[column].dtype)
             and (words := participants_table.unread_dates_named(rows[column], column)) is not None]
    if parts:
        raise schema.SchemaError(
            f"{where}: {'; '.join(parts)}, {participants_table.FIRST_ROW_WORDS}. Write each date in full, as the "
            "text 2025-02-18 or 20250218 with no time of day, or store it as a date: a number is never read as one, "
            "nor a time zone.")


def _assert_value_file(rows: pd.DataFrame, where: str, *, occasions: bool) -> None:
    """The value-kind checks of :func:`assert_label_file`, after its column check: the value, the session, the
    participants gate, the occasions."""
    column = schema.LABEL_VALUE_COLUMN
    if str(rows[column].dtype) != "float64":
        raise schema.SchemaError(
            f"{where}: {column!r} must be float64 (a number), got {rows[column].dtype}. A value label is a "
            "measured number, such as a rating total; a code or a word is a state (label_state).")
    n_empty_rows = int(rows[column].isna().sum())
    if n_empty_rows:
        raise schema.SchemaError(
            f"{where}: {n_empty_rows} row(s) have no {column!r}. A label file holds labels only, and a missing "
            "label is no row: delete these rows.")
    n_infinite = int((~np.isfinite(rows[column].to_numpy(dtype="float64"))).sum())
    if n_infinite:
        raise schema.SchemaError(
            f"{where}: {n_infinite} row(s) have a {column!r} that is not finite (inf). A value label is a "
            "measured number: write the number, or delete the row if it is missing.")
    n_no_session = int(rows[schema.SESSION_COLUMN].isna().sum())
    if n_no_session:
        raise schema.SchemaError(
            f"{where}: {n_no_session} row(s) have no {schema.SESSION_COLUMN!r}. A session-mode "
            "row labels one recording session, so it must name one: the session_id of the "
            "store's coverage table, never a visit code.")
    schema.assert_canonical_participants(rows, table=where)
    if occasions:
        _assert_occasions(rows, where, label=column)


def _assert_occasions(rows: pd.DataFrame, where: str, *, label: str = schema.LABEL_STATE_COLUMN) -> None:
    """The ``occasion_id`` checks of :func:`assert_label_file`: an identifier on every row, one label per occasion.

    ``label`` is the file's label column, ``label_state`` or ``label_value``.
    """
    column = schema.OCCASION_COLUMN
    if str(rows[column].dtype) != schema.ID_DTYPE:
        raise schema.SchemaError(
            f"{where}: {column!r} must be {schema.ID_DTYPE!r} (an identifier, like session_id), "
            f"got {rows[column].dtype}")
    n_null = int(rows[column].isna().sum())
    if n_null:
        raise schema.SchemaError(
            f"{where}: {n_null} row(s) have no {column!r}. A file carrying occasions names one on every row; "
            "a session that belongs to no occasion of the study is no row.")
    bad = ~rows[column].astype("string").str.fullmatch(schema.ID_PATTERN.pattern).fillna(False)
    if bad.any():
        raise schema.SchemaError(
            f"{where}: {int(bad.sum())} row(s) have an {column!r} that is not an identifier "
            f"({schema.ID_PATTERN.pattern}). The values are deliberately not shown.")
    held = rows.groupby([schema.PARTICIPANT_ID_COLUMN, column], observed=True)[label].nunique()
    n_torn = int((held > 1).sum())
    if n_torn:
        what = "value" if label == schema.LABEL_VALUE_COLUMN else "state"
        raise schema.SchemaError(
            f"{where}: {n_torn:,} occasion(s) carry two {what}s or more across their sessions. "
            f"An occasion is one assessment, scored once against one {what}: give its sessions one {what}, or "
            "split it into two occasions. The occasions are deliberately not named.")


def session_labels_to_spans(rows: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """A session-mode label file as span rows: each labelled session from its first to its last recorded day.

    **A converter for users, not the task layer's route.** A task with
    ``labelling_mode`` ``session`` attaches each unit its own session's row
    directly (``riseup.models.tasks.units.build_units``). Converting claims the
    state on every calendar day between a session's first and last recorded
    day, including days with no recording inside that range, which the study
    did not assert; use it when a span-mode file is what you
    need, knowing that.

    Parameters
    ----------
    rows : pd.DataFrame
        A session-mode label file (:data:`LABEL_FILE_SESSION_COLUMNS`); checked
        with :func:`assert_label_file`.
    coverage : pd.DataFrame
        A canonical coverage table (``schema.COVERAGE_COLUMNS``): its ``date``
        per ``(participant_id, session_id)`` gives each session's extent.

    Returns
    -------
    pd.DataFrame
        :data:`LABEL_FILE_COLUMNS`, one row per labelled session that the
        coverage table holds, passing :func:`assert_label_file`.

    Raises
    ------
    ValueError
        A value file (its spans would be a span-mode value file, not built);
        the coverage table records no session; no label matches a recorded
        session (some unmatched are counted in a warning, never named); two of
        a participant's labelled sessions share a calendar day, or one lies
        within another's first-to-last range, since span-mode spans may not
        overlap.
    """
    assert_label_file(rows, mode="session")
    if label_file_kind(rows) == "value":
        raise ValueError(
            "a value label file converted to spans would be a span-mode value file, which is not built: keep the "
            "session-mode value file, which a task reads per session directly")
    pid, session = schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN
    start, end = schema.LABEL_SPAN_COLUMNS
    if session not in coverage.columns or not coverage[session].notna().any():
        raise ValueError(
            "this store records no recording sessions (the coverage table's session_id is empty), so a "
            "session label has nothing to attach to: label by span instead"
        )
    sessions = coverage[[pid, session, "date"]].dropna(subset=[session])
    matched = matched_session_labels(rows, sessions)
    report_unmatched_session_labels(rows, matched, what="the spans", stacklevel=2)
    extents = (
        sessions.astype({pid: "string", session: "string"})
        .groupby([pid, session], observed=True)["date"]
        .agg(**{start: "min", end: "max"})
        .reset_index()
    )
    keyed = rows.loc[matched].astype({pid: "string", session: "string"})
    spans = keyed.merge(extents, on=[pid, session], how="inner")
    spans = spans.sort_values([pid, start], kind="stable").reset_index(drop=True)
    after = spans[end] + pd.Timedelta(1, "D")
    same = spans[pid] == spans[pid].shift(-1)
    overlapping = int((same & (after > spans[start].shift(-1))).sum())
    if overlapping:
        raise ValueError(
            f"{overlapping} pair(s) of one participant's labelled sessions share a calendar day, or one "
            "lies within another's first-to-last recorded range, so their spans would overlap, which a "
            "span-mode label file forbids (one state per day). Keep the session-mode file: a task with "
            "labelling_mode 'session' reads it directly. The participants are deliberately not named."
        )
    out = spans[list(LABEL_FILE_COLUMNS)].astype(
        {pid: schema.ID_DTYPE, start: "datetime64[ns]", end: "datetime64[ns]",
         schema.LABEL_STATE_COLUMN: schema.ID_DTYPE}
    )
    assert_label_file(out, mode="span")
    return out


def _warn_near_duplicate_states(states: list[str]) -> list[str]:
    """State names differing only by case or surrounding whitespace.

    ``"euthymic"`` and ``"Euthymic"`` in one file silently become two states,
    and then every ``n_states_in_window`` is wrong. Reported rather than
    normalised: collapsing them would be this package guessing at the owner's
    vocabulary.
    """
    seen: dict[str, list[str]] = {}
    for state in states:
        seen.setdefault(state.strip().casefold(), []).append(state)
    return [f"{group!r} differ only by case or whitespace" for group in seen.values() if len(group) > 1]


def build_label_timeline(
    participants: pd.DataFrame,
    *,
    max_timeline_days: int,
    mode: str | None = None,
    blocks: pd.DataFrame | None = None,
) -> LabelTimeline:
    """Densify supplied label spans to one ``int8`` code per participant-day.

    Parameters
    ----------
    participants : pd.DataFrame
        The **supplied** participants table, already through
        ``tables/participants.check_participants``.
    max_timeline_days : int
        Refuse any participant whose timeline (earliest ``label_start`` to
        latest ``label_end``) spans more days than this. Required, no default. The guard exists because the array is dense: a
        typo'd ``1980`` start date costs ~16,000 slots for one person, and a
        mistyped century is far likelier than a genuine forty-year span.
    mode : str, optional
        :func:`detect_label_mode` when None. Pass it explicitly only to assert
        an expectation.
    blocks : pd.DataFrame, optional
        ``segments.find_coverage_blocks`` output. **Required in session mode**
        and **refused in span mode** -- a caller passing it there has
        misunderstood which domain this function lives in, and silently ignoring
        it would let them keep believing it.

    Returns
    -------
    LabelTimeline

    Raises
    ------
    ValueError
        On mode ``none``; on ``blocks`` supplied in span mode or missing in
        session mode; on more than :data:`MAX_LABEL_STATES` states; or on a
        timeline longer than ``max_timeline_days``.
    """
    if max_timeline_days < 1:
        raise ValueError(
            f"max_timeline_days must be at least 1, got {max_timeline_days!r}"
        )

    mode = mode or detect_label_mode(participants)
    if mode == "none":
        raise ValueError(
            "this cohort supplied no labels, so there is no timeline to build. "
            "Mode 'none' is legitimate -- check detect_label_mode() and skip the "
            "label join entirely rather than building an empty timeline; a "
            "self-supervised run needs no labels at all."
        )

    if mode == "session":
        spans = _session_spans(participants, blocks)
        # In session mode the timeline is derived from recording coverage, so a
        # "transition" between two deployments has no knowable date. For a
        # participant euthymic in one session and in episode in the next, months
        # later, the state did change -- but writing the first day of the
        # second session as the transition fabricates an onset date out of a
        # battery life. Empty, and both distance columns come back <NA>.
        transitions_known = False
    else:
        if blocks is not None:
            raise ValueError(
                "`blocks` was passed in span mode. Span labels carry their own "
                "dates, and this module lives in the label domain, not the "
                "recording domain: clipping a timeline to coverage blocks would "
                "hide any transition documented after the device stopped. Drop "
                "the argument."
            )
        # The gate's own rule, applied here too: a frame reaching this point
        # need not have passed check_participants, and a state with a blank
        # date must refuse, never vanish into the dropna below (which then
        # removes demographics rows only).
        schema.assert_label_rows_complete(participants, "participants")
        spans = _label_rows(participants).dropna(subset=list(schema.LABEL_SPAN_COLUMNS))
        transitions_known = True

    start_col, end_col = schema.LABEL_SPAN_COLUMNS
    state_col = schema.LABEL_STATE_COLUMN
    pid = schema.PARTICIPANT_ID_COLUMN

    if spans.empty:
        return LabelTimeline(
            codes=np.empty(0, dtype=np.int8),
            index=_empty_index(),
            vocabulary={},
            transitions=_empty_transitions(),
            label_source_version=label_source_version(participants),
        )

    spans = spans[[pid, start_col, end_col, state_col]].sort_values(
        [pid, start_col], kind="stable"
    )

    states = sorted(spans[state_col].dropna().unique().tolist())
    if len(states) > MAX_LABEL_STATES:
        raise ValueError(
            f"{len(states)} distinct label states, above the {MAX_LABEL_STATES} "
            "an int8 vocabulary can carry. A column with this many values is "
            "free text rather than a state vocabulary; check "
            f"{state_col!r} for uncontrolled entry."
        )
    vocabulary = {state: code for code, state in enumerate(states)}

    # --- per-participant layout, mirroring dense.plan_dense_layout ----------
    grouped = spans.groupby(pid, sort=True)
    index = pd.DataFrame(
        {
            "origin_date": grouped[start_col].min(),
            "last_date": grouped[end_col].max(),
        }
    ).reset_index()
    index["n_days"] = (index["last_date"] - index["origin_date"]).dt.days + 1

    too_long = index[index["n_days"] > max_timeline_days]
    if not too_long.empty:
        raise ValueError(
            f"{len(too_long)} participant(s) have a label timeline longer than "
            f"max_timeline_days={max_timeline_days:,} (longest: "
            f"{int(too_long['n_days'].max()):,} days). The array is dense, so an "
            "implausible span is expensive as well as wrong -- a mistyped year "
            "in label_start is the usual cause. The participant_ids are "
            "deliberately not shown."
        )

    index["row_stop"] = index["n_days"].cumsum()
    index["row_start"] = index["row_stop"] - index["n_days"]
    index = index.drop(columns=["last_date"])

    codes = np.full(int(index["row_stop"].iloc[-1]), LABEL_UNLABELLED, dtype=np.int8)

    origins = index.set_index(pid)["origin_date"]
    row_starts = index.set_index(pid)["row_start"]
    span_origin = spans[pid].map(origins).to_numpy("datetime64[ns]").astype("int64")
    span_row_start = spans[pid].map(row_starts).to_numpy(dtype="int64")
    offset = (spans[start_col].to_numpy("datetime64[ns]").astype("int64") - span_origin)
    offset //= NS_PER_DAY
    # Closed spans in the file, half-open internally -- the conversion happens
    # once, here.
    length = (
        spans[end_col].to_numpy("datetime64[ns]").astype("int64")
        - spans[start_col].to_numpy("datetime64[ns]").astype("int64")
    ) // NS_PER_DAY + 1
    span_codes = spans[state_col].map(vocabulary).to_numpy(dtype="int8")

    starts = span_row_start + offset
    for begin, run, code in zip(starts, length, span_codes):
        codes[begin : begin + run] = code

    transitions = (
        _find_transitions(spans, vocabulary) if transitions_known else _empty_transitions()
    )

    return LabelTimeline(
        codes=codes,
        index=index[[pid, "origin_date", "n_days", "row_start", "row_stop"]].reset_index(
            drop=True
        ),
        vocabulary=vocabulary,
        transitions=transitions,
        label_source_version=label_source_version(participants),
    )


def _empty_index() -> pd.DataFrame:
    return pd.DataFrame(
        {
            schema.PARTICIPANT_ID_COLUMN: pd.Series(dtype=schema.ID_DTYPE),
            "origin_date": pd.Series(dtype="datetime64[ns]"),
            "n_days": pd.Series(dtype="int64"),
            "row_start": pd.Series(dtype="int64"),
            "row_stop": pd.Series(dtype="int64"),
        }
    )


def _empty_transitions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            schema.PARTICIPANT_ID_COLUMN: pd.Series(dtype=schema.ID_DTYPE),
            "transition_date": pd.Series(dtype="datetime64[ns]"),
            "from_code": pd.Series(dtype="int8"),
            "to_code": pd.Series(dtype="int8"),
        }
    )


def _find_transitions(spans: pd.DataFrame, vocabulary: dict[str, int]) -> pd.DataFrame:
    """State changes with a **knowable** date.

    Only where consecutive spans abut: the day after one span's inclusive end
    is the next span's start, and the states differ. A gap between two spans
    means the state changed at an unknown moment inside it, and this package
    does not invent one.

    The start and end of a participant's timeline are likewise **not**
    transitions -- they are the boundaries of what the owner told us, not
    changes in the person.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    start_col, end_col = schema.LABEL_SPAN_COLUMNS
    state_col = schema.LABEL_STATE_COLUMN

    nxt_pid = spans[pid].shift(-1)
    nxt_start = spans[start_col].shift(-1)
    nxt_state = spans[state_col].shift(-1)
    abuts = (
        (spans[pid] == nxt_pid)
        & (spans[end_col] + pd.Timedelta(1, "D") == nxt_start)
        & (spans[state_col] != nxt_state)
    )
    if not abuts.any():
        return _empty_transitions()

    rows = spans[abuts]
    return pd.DataFrame(
        {
            pid: rows[pid].to_numpy(),
            "transition_date": nxt_start[abuts].to_numpy(),
            "from_code": rows[state_col].map(vocabulary).to_numpy(dtype="int8"),
            "to_code": nxt_state[abuts].map(vocabulary).to_numpy(dtype="int8"),
        }
    ).astype({pid: schema.ID_DTYPE})


def label_facts(
    windows: pd.DataFrame,
    timeline: LabelTimeline,
    *,
    include_target: bool | None = None,
) -> pd.DataFrame:
    """Facts about the states each window overlapped. Never a class.

    Parameters
    ----------
    windows : pd.DataFrame
        Must carry ``participant_id``, ``window_start`` and ``window_end``
        (half-open, midnight-aligned). May carry ``target_start``/``target_end``
        -- see ``include_target``. Accepts ``segments.enumerate_windows`` output
        and ``io/features`` output unchanged; nothing else is read, so extra
        columns are ignored rather than validated.
    timeline : LabelTimeline
        :func:`build_label_timeline` output.
    include_target : bool, optional
        None (default) computes target facts if and only if ``windows`` carries
        both target columns. True requires them and raises if absent. False
        skips them even when present.

    Returns
    -------
    pd.DataFrame
        :data:`LABEL_FACT_COLUMNS`, optionally :data:`TARGET_FACT_COLUMNS`, plus
        :data:`LABEL_PROVENANCE_COLUMNS`. **Aligned to ``windows.index``**, not
        merged, so ``windows.join(label_facts(...))`` is always correct and
        never reorders -- the same contract ``dense.span_rows`` gives.

    Notes
    -----
    **Memory is bounded per chunk, and measured**. Synthesised to a cohort's shape -- every participant
    of a cohort-scale store, two abutting spans each, millions of windows of length 7 -- peak RSS over
    baseline was **3.46 GiB in one pass** against **1.32 GiB chunked** at :data:`_GATHER_CHUNK_ROWS`,
    at the same wall time (4.8 s against 5.1 s). What remains is dominated by
    the *returned* frame and the ``windows`` frame themselves, which scale
    with the call however it is chunked; at the DL path's tens of millions of
    windows that is still several GB, so a cohort-scale caller should join per participant
    batch, as the DL reader streams anyway, rather than over one frame.
    """
    missing = [
        c
        for c in (schema.PARTICIPANT_ID_COLUMN, *WINDOW_SPAN_COLUMNS)
        if c not in windows.columns
    ]
    if missing:
        raise ValueError(f"windows is missing required column(s) {missing}")

    has_target = all(c in windows.columns for c in TARGET_SPAN_COLUMNS)
    if include_target is True and not has_target:
        raise ValueError(
            f"include_target=True but windows carries no {list(TARGET_SPAN_COLUMNS)}. "
            "segments.enumerate_windows emits them when target_gap_days and "
            "target_horizon_days are given; windowing/classical.py never does."
        )
    want_target = has_target if include_target is None else include_target

    # Row-chunked, so the working set is bounded by `_GATHER_CHUNK_ROWS` rather
    # than by the cohort. `_facts_for_span`
    # allocates an `(n, n_states)` count matrix plus ~eight full-length int64
    # temporaries; at the DL path's tens of millions of windows that is several GB before the
    # gather itself, which `_accumulate` had bounded on its own. One empty
    # chunk when `windows` is empty, so the shape comes back typed.
    starts = range(0, max(len(windows), 1), _GATHER_CHUNK_ROWS)
    frames = []
    for start in starts:
        chunk = windows.iloc[start : start + _GATHER_CHUNK_ROWS]
        facts = _facts_for_span(chunk, timeline, *WINDOW_SPAN_COLUMNS)
        if want_target:
            target = _facts_for_span(chunk, timeline, *TARGET_SPAN_COLUMNS)
            facts.update({f"target_{k}": v for k, v in target.items()})
        frames.append(pd.DataFrame(facts, index=chunk.index))
    # Categoricals built on the same vocabulary concatenate as categoricals,
    # so a chunked result has the same dtypes as a one-shot one -- pinned by
    # test.
    frame = frames[0] if len(frames) == 1 else pd.concat(frames)
    frame["label_source_version"] = pd.Categorical(
        [timeline.label_source_version] * len(windows),
        categories=[timeline.label_source_version],
    )
    ordered = LABEL_FACT_COLUMNS + (TARGET_FACT_COLUMNS if want_target else [])
    return frame[ordered + LABEL_PROVENANCE_COLUMNS]


def _facts_for_span(
    windows: pd.DataFrame,
    timeline: LabelTimeline,
    start_column: str,
    end_column: str,
) -> dict[str, object]:
    """Compute one span's facts. Shared by the input and target spans."""
    pid = schema.PARTICIPANT_ID_COLUMN
    n = len(windows)
    n_states = len(timeline.vocabulary)

    lookup = timeline.index.set_index(pid)
    row_start_of = windows[pid].map(lookup["row_start"])
    origin_of = windows[pid].map(lookup["origin_date"])
    n_days_of = windows[pid].map(lookup["n_days"])

    start_days = _to_day_offset(windows[start_column], origin_of)
    end_days = _to_day_offset(windows[end_column], origin_of)
    lengths = end_days - start_days

    known = (
        row_start_of.notna().to_numpy()
        & windows[start_column].notna().to_numpy()
        & windows[end_column].notna().to_numpy()
        & (lengths > 0)
        # A window may extend past the timeline; only the overlap is read.
        & (end_days > 0)
        & (start_days < n_days_of.fillna(0).to_numpy())
    )

    counts = np.zeros((n, max(n_states, 1)), dtype=np.int32)
    at_start = np.full(n, LABEL_UNLABELLED, dtype=np.int8)
    at_end = np.full(n, LABEL_UNLABELLED, dtype=np.int8)

    if known.any() and n_states:
        _accumulate(
            timeline.codes,
            np.where(known, row_start_of.fillna(0).to_numpy(dtype="int64"), 0),
            np.where(known, start_days, 0),
            np.where(known, end_days, 0),
            np.where(known, n_days_of.fillna(0).to_numpy(dtype="int64"), 0),
            known,
            counts,
            at_start,
            at_end,
        )

    labelled_days = counts.sum(axis=1)
    span_days = np.where(known, lengths, 0)
    top = counts.max(axis=1) if n_states else np.zeros(n, dtype=np.int32)
    n_top = (counts == top[:, None]).sum(axis=1) if n_states else np.zeros(n, dtype=np.int64)
    tied = (top > 0) & (n_top > 1)

    dominant = np.where(
        (top > 0) & ~tied, counts.argmax(axis=1), LABEL_UNLABELLED
    ).astype(np.int8)

    status = np.where(
        ~known | (span_days == 0),
        "gap",
        np.where(
            labelled_days == 0,
            "gap",
            np.where(labelled_days == span_days, "labelled", "partial_gap"),
        ),
    )

    prev_days, next_days = _transition_distances(
        windows, timeline, start_column, end_column, known
    )

    fraction = np.divide(
        top,
        span_days,
        out=np.full(n, np.nan),
        where=(span_days > 0),
    )

    return {
        "state_at_window_start": _as_categorical(at_start, timeline),
        "state_at_window_end": _as_categorical(at_end, timeline),
        "n_states_in_window": pd.array((counts > 0).sum(axis=1), dtype="Int64"),
        "dominant_state": _as_categorical(dominant, timeline),
        "dominant_state_fraction": pd.array(
            np.where(top > 0, fraction, np.nan), dtype="Float64"
        ),
        "dominant_state_is_tied": pd.array(tied, dtype="boolean"),
        "days_since_prev_labelled_transition": prev_days,
        "days_to_next_labelled_transition": next_days,
        "label_status": pd.Categorical(status, categories=list(LABEL_STATUS_VALUES)),
    }


def _accumulate(codes, row_start, start_days, end_days, n_days, known, counts, at_start, at_end):
    """Fill ``counts``/``at_start``/``at_end`` for every known window.

    Chunked so the ``(rows, length)`` index matrix stays bounded regardless of
    cohort size, and grouped by window length so the gather is vectorised rather
    than a Python loop over windows -- at tens of millions of windows the loop is the whole
    cost of the module.
    """
    lo = np.maximum(start_days, 0)
    hi = np.minimum(end_days, n_days)
    span = np.where(known, hi - lo, 0)

    for length in np.unique(span[span > 0]):
        rows = np.flatnonzero(span == length)
        for chunk in np.array_split(rows, max(1, len(rows) // _GATHER_CHUNK_ROWS + 1)):
            base = row_start[chunk] + lo[chunk]
            gathered = codes[base[:, None] + np.arange(length)]
            # One pass per state reads like an O(states) cliff and is not one:
            # the gather dominates. Measured on 500k windows -- 2 states 0.29 s,
            # 10 states 0.32 s, 40 states 0.51 s, 120 states 1.01 s. Sixty times
            # the vocabulary costs 3.5x, so this stays a readable loop rather
            # than an offset-encoded `bincount`.
            for code in range(counts.shape[1]):
                counts[chunk, code] = (gathered == code).sum(axis=1)
            # The window's own first and last day, NOT the clipped ones -- a
            # window starting before the timeline has no state on its first day.
            first_in = start_days[chunk] >= 0
            last_in = end_days[chunk] <= n_days[chunk]
            at_start[chunk] = np.where(first_in, gathered[:, 0], LABEL_UNLABELLED)
            at_end[chunk] = np.where(last_in, gathered[:, -1], LABEL_UNLABELLED)


def _to_day_offset(values: pd.Series, origin: pd.Series) -> np.ndarray:
    """Whole days from ``origin`` to ``values``, as int64 (0 where either is null)."""
    v = values.to_numpy("datetime64[ns]").astype("int64")
    o = origin.to_numpy("datetime64[ns]").astype("int64")
    out = np.zeros(len(values), dtype="int64")
    ok = values.notna().to_numpy() & origin.notna().to_numpy()
    out[ok] = (v[ok] - o[ok]) // NS_PER_DAY
    return out


def _as_categorical(codes: np.ndarray, timeline: LabelTimeline) -> pd.Categorical:
    """Codes to state names. ``-1`` becomes ``<NA>`` natively -- see
    :data:`LABEL_UNLABELLED`."""
    return pd.Categorical.from_codes(codes.astype("int64"), categories=timeline.states)


def _transition_distances(windows, timeline, start_column, end_column, known):
    """Days to the next and since the previous **known** transition.

    Both measured against the window's own half-open bounds: the next transition
    is the first one at or after ``window_end``, so ``0`` means "the state
    changes on the very first day after this window" -- the gold-standard
    prospective case.

    **Reported only where the window overlaps the participant's label timeline.**
    A window entirely outside it comes back ``<NA>`` on both columns even when a
    transition demonstrably exists nearby, and that is deliberate rather than a
    limit of the lookup. Such a window is ``label_status="gap"``: the owner told
    us nothing about any of its days. Answering "the last transition was 12 days
    ago" there invites the reading "and the state has been X ever since", which
    is exactly the closed-world assumption this module forbids -- the same reason a
    day in no span is never a control label. Outside the labelled world we
    report nothing, and the two columns agree with ``label_status`` rather than
    quietly making an exception to it.

    A window that *straddles* an edge does overlap, so it is reported normally.
    """
    n = len(windows)
    empty = pd.array([pd.NA] * n, dtype="Int64")
    if timeline.transitions.empty:
        return empty, empty.copy()

    pid = schema.PARTICIPANT_ID_COLUMN
    trans = timeline.transitions.sort_values([pid, "transition_date"], kind="stable")

    # One sortable key per (participant, day) so a single global searchsorted
    # respects participant boundaries: codes are dense from a categorical built
    # on the union of both id sets, and the day component is offset to stay
    # non-negative.
    all_ids = pd.Categorical(
        pd.concat([trans[pid], windows[pid]], ignore_index=True).astype("string")
    )
    t_code = all_ids.codes[: len(trans)].astype("int64")
    w_code = all_ids.codes[len(trans) :].astype("int64")

    t_day = trans["transition_date"].to_numpy("datetime64[ns]").astype("int64") // NS_PER_DAY
    start_day = windows[start_column].to_numpy("datetime64[ns]").astype("int64") // NS_PER_DAY
    end_day = windows[end_column].to_numpy("datetime64[ns]").astype("int64") // NS_PER_DAY

    floor = min(t_day.min(), start_day.min() if n else 0)
    stride = int(max(t_day.max(), end_day.max() if n else 0) - floor) + 2
    t_key = t_code * stride + (t_day - floor)

    valid = known & windows[pid].isin(set(trans[pid])).to_numpy()
    valid &= windows[start_column].notna().to_numpy() & windows[end_column].notna().to_numpy()

    lo = np.searchsorted(t_code, w_code, side="left")
    hi = np.searchsorted(t_code, w_code, side="right")

    nxt = np.searchsorted(t_key, w_code * stride + (end_day - floor), side="left")
    has_next = valid & (nxt < hi)
    next_days = np.where(has_next, t_day[np.clip(nxt, 0, len(t_day) - 1)] - end_day, 0)

    prv = np.searchsorted(t_key, w_code * stride + (start_day - floor), side="right") - 1
    has_prev = valid & (prv >= lo)
    prev_days = np.where(has_prev, start_day - t_day[np.clip(prv, 0, len(t_day) - 1)], 0)

    return _masked_int(prev_days, has_prev), _masked_int(next_days, has_next)


def _masked_int(values: np.ndarray, mask: np.ndarray):
    """``Int64`` array, ``<NA>`` wherever ``mask`` is False."""
    out = pd.array(values, dtype="Int64")
    out[~mask] = pd.NA
    return out


def label_vocabulary_report(timeline: LabelTimeline, *, progress: bool = True) -> dict:
    """What the label vocabulary contains, and what it cost.

    ``progress`` draws one bar over the vocabulary (each state is a pass over
    every participant's slice); ``False`` for a caller inside its own bar --
    the ``read_canonical_tables(progress=)`` precedent.

    **Returned, never written.** No module writes to disk as a side effect of
    computation; ``io/canonical.py`` and
    ``io/features.py`` are the sanctioned writers and this is neither a
    canonical table nor a feature. A script persists it, which also keeps
    the arithmetic unit-testable where a notebook cell could not be.

    Not inside ``features/<config>/``, which would recreate the coupling the
    join-don't-store rule exists to prevent, and not in ``wearables/qc/``, which
    is recording-grain where this is cohort-grain.

    Disclosure
    ----------
    Every count is exact: a per-state breakdown is a
    summary statistic, and whether one may leave a governed environment is the
    researcher's judgement when they export it. A notebook run on a governed
    cohort floors it before its output is committed.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    per_state: dict[str, dict] = {}

    for state, code in tqdm(
        timeline.vocabulary.items(), desc="label states", disable=not progress, leave=False
    ):
        mask = timeline.codes == code
        n_days = int(mask.sum())
        n_participants = 0
        for row in timeline.index.itertuples():
            if mask[row.row_start : row.row_stop].any():
                n_participants += 1
        per_state[state] = {"n_participants": n_participants, "n_days": n_days}

    total = int(timeline.codes.size)
    unlabelled = int((timeline.codes == LABEL_UNLABELLED).sum())
    return {
        "vocabulary": dict(timeline.vocabulary),
        "n_participants": int(len(timeline.index)),
        "per_state": per_state,
        "n_day_slots": total,
        "unlabelled_days": unlabelled,
        "unlabelled_fraction": (unlabelled / total) if total else float("nan"),
        "n_transitions": int(len(timeline.transitions)),
        "near_duplicate_states": _warn_near_duplicate_states(timeline.states),
        "label_source_version": timeline.label_source_version,
    }
