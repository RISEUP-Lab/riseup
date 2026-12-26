"""What a dataset root *is*, and what it therefore lets you do.

The view model behind the dashboard's first tab. It answers one question --
**what did I find here, and for everything I cannot offer, why?** -- and it
answers it from measured content only.

**Nothing here asks which cohort a root is.** That is the rule this module
exists to hold. The first root a researcher points the app at is their own,
and it is on no list: most cohorts have no adapter in this package, and a
stranger's dataset has no entry anywhere. So every question below is answered
from evidence -- does ``wearables/`` exist, does the participants file parse,
which canonical columns carry values, which extensions sit in ``sourcedata/``
-- and never from an acronym, a directory name or a known column set. A rule
keyed on a few known roots protects those roots and silently protects
nothing on the one in front of the user.

The report is **pure data**: no formatting, no colour, no counts rendered
through the disclosure floor. Those belong to whatever draws it, which is what
lets one report feed a dashboard pane, a notebook and a paper figure without
the three drifting apart.

:func:`describe_root` **does not raise** for anything wrong with the root
itself. A root is usually partly broken -- that is the normal case, not the
exceptional one -- so each finding is gathered independently and a failure is
recorded as that field's problem. One unreadable key must not cost the reader
the other twelve findings.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing import provenance
from riseup.preprocessing import rawsignal
from riseup.preprocessing import schema
from riseup.preprocessing.datasets import compliance
from riseup.preprocessing.datasets import layout
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import run_marker
from riseup.preprocessing.io import tree
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.preprocessing.outcomes import split_files
from riseup.preprocessing.sensors.bvp import epoching as bvp_epoching
from riseup.preprocessing.sensors.eda import epoching as eda_epoching
from riseup.preprocessing.tables import covariates as covariates_table
from riseup.preprocessing.tables import participants as participants_table
from riseup.viz import extracts
from riseup.viz import figures
from riseup.viz.views import cohort
from riseup.viz.words import plural

if t.TYPE_CHECKING:  # pragma: no cover
    from riseup.viz.views.cohort_summary import Membership

#: Entries the on-disk specification of a dataset root accounts for, each name
#: taken from the module that defines it.
#:
#: Everything else is *reported* rather than ignored: a root normally carries
#: working files nobody wrote down -- a vendor export, a backup, a
#: ``__pycache__`` -- and a reader deciding whether they are looking at the
#: dataset they think they are needs to see them. Reported is not the same as
#: refused; none of these make a root unusable.
KNOWN_ROOT_ENTRIES: frozenset[str] = frozenset(
    {
        canonical.DESCRIPTION_NAME,
        participants_table.DICTIONARY_FILENAME,
        *(f"{participants_table.PARTICIPANTS_STEM}.{fmt}" for fmt in paths.SUPPORTED_FORMATS),
        # The supplied covariates table and its dictionary (tables/covariates.py).
        covariates_table.DICTIONARY_FILENAME,
        *(f"{covariates_table.COVARIATES_STEM}.{fmt}" for fmt in paths.SUPPORTED_FORMATS),
        layout.SOURCEDATA_DIR,
        paths.WEARABLES_DIRNAME,
        canonical.FEATURES_DIRNAME,
        "cache",
        # The outcome contract: label files and frozen splits.
        labels_io.LABELS_DIRNAME,
        split_files.SPLITS_DIRNAME,
        # What the model, analysis and experiment layers write.
        paths.RUNS_DIRNAME,
        paths.MODELS_DIRNAME,
        paths.NORMALISATION_DIRNAME,
        paths.ANALYSIS_DIRNAME,
        paths.SPECS_DIRNAME,
        figures.FIGURES_DIRNAME,
        extracts.EXTRACTS_DIRNAME,
        run_marker.MARKER,
        run_marker.READING,
    }
)

#: The keys ``dataset_description.json`` is expected to carry.
#:
#: Absent keys are reported, not refused here; those RISE UP needs
#: (:data:`NEEDED_KEYS`) are reported apart. ``DeploymentRegime`` is
#: *deliberately* optional, because a regime has to be earned by observing the
#: files rather than read off a datasheet.
DESCRIPTION_KEYS: tuple[str, ...] = (
    "Name",
    "Acronym",
    "RISEUPVersion",
    "License",
    "TabularFileFormat",
    "DeploymentRegime",
    "Authors",
)

@dataclasses.dataclass(frozen=True)
class TableState:
    """One canonical table's state on disk.

    ``epochs`` and ``coverage`` carry one of these *per resolution*
    (``canonical.PER_RESOLUTION_TABLES``), because two resolutions are two tables
    and one may be stale while the other is finished.
    """

    table: str
    epoch_length_s: int | None
    state: str

    @property
    def label(self) -> str:
        """``"epochs (60 s)"`` / ``"daily"`` -- for a reader, not a key."""
        if self.epoch_length_s is None:
            return self.table
        return f"{self.table} ({self.epoch_length_s} s)"


#: What a blocked capability is waiting for.
#:
#: Several capabilities usually fail for the *same* reason: a root with no
#: store blocks four of them at once, and listing four refusals invites the
#: reader to solve four problems. The cause is what lets a caller collapse
#: them back into the one thing to do -- see :func:`unlocks`.
CAUSE_ROOT: str = "root"
CAUSE_CANONICAL: str = "canonical-tables"
CAUSE_REBUILD: str = "rebuild"
CAUSE_PARTICIPANTS: str = "participants"
CAUSE_LABELS: str = "labels"
CAUSE_RECORDINGS: str = "recordings"
#: The last recorded build did not finish, and every table reads as finished (``canonical.last_build``).
CAUSE_BUILD_STOPPED: str = "build-stopped"
#: The last recorded build has not finished, and a run is writing the dataset now.
CAUSE_BUILD_RUNNING: str = "build-running"

#: One sentence per cause, addressed to the person who has to act on it.
#:
#: These are read by a clinical researcher, so they say what to do rather than
#: what our machinery is called. "Canonical tables" is
#: the one term kept, because it is the contract the whole platform is written
#: against and the reader meets it everywhere; the page glosses it where it
#: first appears.
REMEDIES: dict[str, str] = {
    CAUSE_ROOT: "Choose a folder that exists on this machine.",
    CAUSE_CANONICAL: (
        "Add the canonical tables: either put your own under `wearables/`, or "
        "go to the **Preprocess** tab and let RISE UP build them from the "
        "recordings in `sourcedata/`."
    ),
    CAUSE_REBUILD: (
        "Finish the build of the canonical tables on the **Preprocess** tab, or let it finish if it is "
        "running. Until then a read may miss participants or return the previous version."
    ),
    # Every table reads as finished here (a part-written one is CAUSE_REBUILD's), so running the same build
    # again without replacing them stops at once, saying they are already there: a rebuild is what works.
    # Viewing alone waits on it: features are computed all the same (UNFINISHED_BUILD_CAVEAT).
    CAUSE_BUILD_STOPPED: (
        "Rebuild the canonical tables on the **Preprocess** tab. Their last build did not finish, so the "
        "recordings you would view, though each table reads as finished, may be from an earlier build."
    ),
    CAUSE_BUILD_RUNNING: (
        "Wait for the run writing this dataset to end: the **Preprocess** tab follows it. Until then the "
        "canonical tables may be part-written or from an earlier build."
    ),
    CAUSE_PARTICIPANTS: (
        "Add a participants file: the spreadsheet that says who each "
        "recording belongs to. RISE UP never creates one."
    ),
    # Study design's own names for the step: its bar's (``study_design.STEP_TITLES``) and its heading's
    # (``study_design.PANE_TITLES``), pinned by ``tests/viz/test_dataset_view.py``. Not imported: that module
    # reaches this one through ``preprocess``.
    CAUSE_LABELS: (
        "Make a label file from a column of your participants file, on the "
        "**Study design** tab, at step ② **Labels** (*Which labels do you want to use?*)."
    ),
    CAUSE_RECORDINGS: (
        "Put the original recordings in a `sourcedata/` folder inside this "
        "one. They are only needed if you want RISE UP to build the canonical "
        "tables for you."
    ),
}

#: The five things a dataset folder can let you do, in a reader's words. Each
#: is a phrase that completes "You can ..." and "Not yet: ...", so the page can
#: list them and join them without rewording either.
CAN_VIEW: str = "view each participant's recordings"
CAN_FEATURES: str = "compute features such as activity levels and circadian rhythms"
CAN_COHORT: str = "see who is in the study and filter people by their details"
CAN_LABELS: str = "use clinical labels to train and test models"
CAN_BUILD: str = "build the canonical tables from the original recordings"

#: :data:`CAN_BUILD` as it is said when the canonical tables are already
#: built and finished: building them again is a rebuild.
CAN_REBUILD_WORDS: str = "rebuild the canonical tables from the original recordings"

#: The mark tying a capability to its note in :data:`CAVEATS`, after the
#: capability and before the note, escaped so Markdown shows it rather than
#: reading it as emphasis.
CAVEAT_MARK: str = "\\*"

#: Where in the app each one is done, named as its tabs are labelled.
WHERE: dict[str, str] = {
    CAN_VIEW: "Explore ▸ Recording",
    CAN_FEATURES: "Preprocess ▸ Features",
    CAN_COHORT: "Explore ▸ Cohort",
    CAN_LABELS: "Study design",
    CAN_BUILD: "Preprocess",
}

#: A condition on a capability that is real but cannot be measured from here.
#:
#: The feature sweep runs on any epochs table, and the *circadian* half of what
#: it computes needs a window of at least the configured minimum valid days: a
#: recording shorter than that reports `CIRCADIAN_NOT_APPLICABLE` per window
#: rather than failing, and its descriptive features still compute. Measuring
#: whether any participant has enough consecutive days would mean reading the
#: epochs of the whole cohort, which this page deliberately never does -- so
#: the condition is stated beside the capability rather than guessed at.
CAVEATS: dict[str, str] = {
    CAN_FEATURES: (
        "Circadian features (cosinor, IS, IV, RA) need several whole days of "
        "recording; a shorter recording still gets the simpler ones, such as the "
        "mean and its variability."
    ),
}

#: Said beside computing features where the last build of the canonical tables left a whole epochs table and never
#: recorded itself as finished: here and above the Features pane's button. The sweep reads the table and records the
#: unfinished build (``features.UNFINISHED_BUILD_KEY``), so the set is known to be out of date after a rebuild.
UNFINISHED_BUILD_CAVEAT: str = (
    "The last build of the canonical tables did not finish. If the tables are rebuilt, features computed now have "
    "to be computed again."
)

#: File extensions RISE UP can actually read, and what reads them.
#:
#: 🛑 **The presence of files is not the presence of readable files.** An
#: earlier version of this module offered "process the original recordings"
#: whenever ``sourcedata/`` held anything at all, so a folder of notes, or of
#: vendor exports no pipeline covers, read as ready to process. This table is
#: the check, and it **grows one entry per adapter** -- a format absent here is
#: one RISE UP has no reader for yet, which is a fact to report rather than to
#: guess around.
#:
#: ``csv`` is the loose one: it is Empatica E4's native form, and it is also
#: what any spreadsheet exports to. Claiming a folder of CSVs is *possibly*
#: readable and letting the Preprocess tab decide is the honest side to err on;
#: claiming a ``.cwa`` is readable is a certainty.
READABLE_SOURCEDATA: dict[str, str] = {
    "cwa": "Axivity",
    "avro": "Empatica EmbracePlus",
    "csv": "Empatica E4",
}

#: What the root itself turned out to be.
#:
#: Checked only for a local root. A bucket prefix is reported as
#: :data:`ROOT_REMOTE` without a lookup, because "this is not a directory" is
#: a claim object storage does not really answer, and being wrong about it
#: would block a governed platform's only route in.
#: How a file with no extension at all is named in the census. A real state:
#: some devices write one, and it is a different fact from "an extension RISE
#: UP does not know".
NO_EXTENSION: str = "no file extension"

ROOT_DIRECTORY: str = "directory"
ROOT_MISSING: str = "missing"
ROOT_NOT_A_DIRECTORY: str = "not-a-directory"
ROOT_REMOTE: str = "remote"

#: Each declared deployment regime (``canonical.DEPLOYMENT_REGIMES``) in words.
REGIME_WORDS: dict[str, str] = {
    "continuous": "each device stays with its participant, so a gap is a gap in wear",
    "episodic": "devices are issued for a while and returned, so a gap between visits is expected",
}

#: Each declared deployment regime as its name, after its words in :data:`REGIME_WORDS`.
REGIME_NAMES: dict[str, str] = {
    "continuous": "continuous deployment",
    "episodic": "episodic deployment",
}

#: Each table format (``paths.SUPPORTED_FORMATS``) as a reader names it.
FORMAT_WORDS: dict[str, str] = {"parquet": "Parquet", "csv": "CSV", "tsv": "TSV"}

#: Each key of :data:`DESCRIPTION_KEYS` in words, for the line that says which
#: details the description leaves out.
DESCRIPTION_KEY_WORDS: dict[str, str] = {
    "Name": "name",
    "Acronym": "short name",
    "RISEUPVersion": "RISE UP version",
    "License": "licence",
    "TabularFileFormat": "table format",
    "DeploymentRegime": "how devices were deployed",
    "Authors": "authors",
}

#: The keys left out of the "Not given" line when missing: RISE UP needs none
#: of them and a reader can do nothing with their absence. ``RISEUPVersion``
#: says which RISE UP wrote the description; a hand-written one has none.
NOT_SAID_WHEN_MISSING: tuple[str, ...] = ("RISEUPVersion",)

#: The keys RISE UP needs, listed apart from the rest when missing: the ones
#: every adapter's folder check requires
#: (``datasets.compliance.REQUIRED_DESCRIPTION_FIELDS``). Without
#: ``TabularFileFormat`` no table is written, since
#: ``canonical.dataset_tabular_format`` refuses to guess how they are stored.
#: Without ``Acronym`` a build cannot name the study on its rows (unless the
#: command is given their source), and no experiment runs on the folder
#: (``models.io.runs.require_cohort``), so it is needed on every folder, one of
#: tables a user brings included.
NEEDED_KEYS: tuple[str, ...] = compliance.REQUIRED_DESCRIPTION_FIELDS

#: What each canonical table holds, in a phrase (``canonical.CANONICAL_TABLES``).
#: Checked against the tables' columns (``schema.EPOCH_COLUMNS``,
#: ``schema.SLEEP_EPISODE_COLUMNS``, ``schema.DAILY_COLUMNS``): ``daily`` holds wear
#: and day validity with two daily summaries, not a daily mean of every signal,
#: which is what the feature sets compute.
TABLE_WORDS: dict[str, str] = {
    "epochs": (
        "the recording cut into fixed time slots, one row per slot, each signal "
        "summarised over it"
    ),
    "coverage": "which calendar days hold data",
    "intervals": (
        "one row per night – when sleep began and ended, how long and how well the "
        "person slept, and, where the device records pulse, the night's "
        "pulse-rate variability"
    ),
    "daily": (
        "one row per calendar day – how long the device was worn, whether the day "
        "counts as valid, and the day's total steps and resting pulse rate, where "
        "the device measures them"
    ),
}

#: The epoch columns each signal a build may leave out writes, by the signal's name as a build's ``sensors`` setting
#: records it (``rawsignal.MODALITY_*``, the runners' ``--sensors`` choices): its pipeline's own output columns. Movement
#: is always processed, so it has no entry.
SIGNAL_COLUMNS: dict[str, tuple[str, ...]] = {
    rawsignal.MODALITY_EDA: eda_epoching.EDA_CHANNELS,
    rawsignal.MODALITY_BVP: bvp_epoching.BVP_CHANNELS,
}

#: Above the signals the original recordings hold and the canonical tables lack (:func:`unprocessed_columns`).
NOT_PROCESSED_TITLE: str = "Not processed yet"

#: What a reader is told of them, and how to add them.
NOT_PROCESSED_WORDS: str = (
    "The original recordings hold these signals, and the last build of the canonical tables left them out, "
    "so their columns are empty. To add them, build the tables again on the **Preprocess** tab with them "
    "ticked under **Signals to process**."
)

#: Above the signals neither the tables nor the build can say anything of: the dataset lacks them.
NOT_MEASURED_TITLE: str = "Not measured in this dataset"

#: What a reader is told of them.
NOT_MEASURED_WORDS: str = "The tables have room for these, and every row is empty."

#: Epoch columns that are not a measured signal but are worth naming, in words.
#: The provenance columns (``session_id``, ``source``) are left out: they say
#: where a row came from, not what was measured.
ALSO_RECORDED_WORDS: dict[str, str] = {
    "wear_flag": "whether the device was worn",
    "sleep_stage": "sleep or wake",
}


@dataclasses.dataclass(frozen=True)
class Capability:
    """One thing this root does or does not let you do, and why not.

    The ``reason`` is the point. An unavailable capability with no reason is a
    dead end; with one it is a to-do list.

    ``cause`` groups the blocked ones by the single thing that would unlock
    them, so a reader is given one job rather than five refusals. ``detail`` is
    the one specific the cause's remedy cannot say (which tables are mid-rebuild,
    which file types were found), shown beside it; it is ``None`` where the
    remedy already says everything. ``caveat`` is a condition of this root's on
    an available one, said after :data:`CAVEATS`' own.
    """

    name: str
    available: bool
    reason: str | None = None
    cause: str | None = None
    detail: str | None = None
    caveat: str | None = None


@dataclasses.dataclass(frozen=True)
class Unlock:
    """One thing to do, and everything it would make possible.

    Attributes
    ----------
    cause : str
        Which entry of :data:`REMEDIES` this is.
    summary : str
        What this is holding up: the waiting capabilities' names, joined
        ("view each participant's recordings and compute features ..."). The
        names are written to be joined, so the phrase is always the true list.
    remedy : str
        The sentence to show.
    names : tuple of str
        The capabilities waiting on it, in the order they were reported.
    details : tuple of str
        Their distinct :attr:`Capability.detail` values, in order.
    """

    cause: str
    summary: str
    remedy: str
    names: tuple[str, ...]
    details: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class RootReport:
    """Everything measured about one dataset root."""

    root: str
    root_kind: str

    # -- dataset_description.json
    description_present: bool
    description_keys: tuple[str, ...]
    name: str | None
    acronym: str | None
    tabular_format: str | None
    deployment_regime: str | None
    description_problems: tuple[str, ...]

    # -- the supplied participants file
    participants_present: bool
    participants_filename: str | None
    participants_problems: tuple[str, ...]
    participants_columns: tuple[str, ...]
    n_participants_rows: int | None
    n_participants_supplied: int | None
    grouping_candidates: tuple[str, ...]
    participants_dictionary_present: bool
    label_mode: str | None
    invalid_identifier_count: int
    invalid_identifiers: tuple[str, ...]

    # -- the canonical store
    table_states: tuple[TableState, ...]
    epoch_lengths: tuple[int, ...]
    populated_epoch_columns: tuple[str, ...]
    empty_epoch_columns: tuple[str, ...]
    n_participants_in_store: int | None
    store_bytes: int | None
    store_problems: tuple[str, ...]
    #: Whether the store's last recorded build finished (``canonical.last_build``): the table
    #: states cannot say, since a build that stopped can leave an earlier build's tables complete.
    last_build: canonical.LastBuild
    #: Whether computing features from the finest epochs table has to wait for that build
    #: (``canonical.epochs_await_build``, the sweep's own rule).
    epochs_await_build: bool

    # -- the label files under labels/
    label_files: tuple[str, ...]
    label_files_problems: tuple[str, ...]

    # -- the rest of the root
    feature_configs: tuple[str, ...]
    sourcedata_extensions: tuple[tuple[str, int], ...]
    unrecognised_entries: tuple[str, ...]

    @property
    def missing_description_keys(self) -> tuple[str, ...]:
        """Expected keys the description does not carry, in declared order. A blank ``Acronym`` counts as none
        (:attr:`acronym`), as the folder check and every build read it."""
        return tuple(k for k in DESCRIPTION_KEYS
                     if k not in self.description_keys or (k == compliance.ACRONYM_FIELD and not self.acronym))

    def state_of(self, table: str, epoch_length_s: int | None = None) -> str:
        """The recorded state of one table, or ``absent`` if it was not seen."""
        for entry in self.table_states:
            if entry.table == table and entry.epoch_length_s == epoch_length_s:
                return entry.state
        return canonical.STATE_ABSENT


# --- the pieces -------------------------------------------------------------


def _describe_description(
    root: paths.StorePath, filesystem
) -> tuple[bool, tuple[str, ...], str | None, str | None, str | None, str | None, list[str]]:
    """Read ``dataset_description.json``, one key at a time.

    Each read is caught separately because they fail for unrelated reasons and
    an unreadable one must not hide the others. ``dataset_deployment_regime``
    in particular **raises** on a value nobody recognises -- deliberately, so a
    typo'd ``"episodal"`` cannot come back as "no opinion" -- and that raise
    would otherwise take the whole report with it.
    """
    problems: list[str] = []
    description_path = paths.join(root, canonical.DESCRIPTION_NAME)
    present = paths.exists(description_path, filesystem)
    keys: tuple[str, ...] = ()
    name: str | None = None

    if present:
        try:
            import json

            parsed = json.loads(paths.read_text(description_path, filesystem))
            keys = tuple(parsed)
            if isinstance(parsed.get("Name"), str) and parsed["Name"].strip():
                name = parsed["Name"].strip()
        except (ValueError, OSError, AttributeError) as exc:
            problems.append(f"{canonical.DESCRIPTION_NAME} does not parse: {exc}")

    acronym = fmt = regime = None
    if not present:
        # 🛑 An absent file is not a failed read. Asking each key reader anyway
        # returns three `FileNotFoundError`s written for whoever is building a
        # store, and the page then shows a developer's error underneath its own
        # sentence saying the file is not there. `description_present` already
        # carries the fact; a non-question must not look like a failed answer.
        return present, keys, name, acronym, fmt, regime, problems

    for field, reader in (
        ("acronym", canonical.dataset_acronym),
        ("tabular_format", canonical.dataset_tabular_format),
        ("deployment_regime", canonical.dataset_deployment_regime),
    ):
        try:
            value = reader(root, filesystem=filesystem)
        except (ValueError, FileNotFoundError, OSError) as exc:
            problems.append(str(exc))
            continue
        if field == "acronym":
            # A blank short name is none (provenance.compose_source): it names no study on a row.
            acronym = value if provenance.compose_source(value, None) is not None else None
        elif field == "tabular_format":
            fmt = value
        else:
            regime = value

    return present, keys, name, acronym, fmt, regime, problems


def _describe_participants(root: paths.StorePath, filesystem) -> dict[str, t.Any]:
    """Measure the supplied participants file, whatever state it is in.

    ``validate_participants_file`` is the one call that reports *every* reason
    a root's participants table is unusable, folding discovery failures into
    its list instead of raising -- so the whole panel is one call and the
    messages it returns are already written to be read by a person.
    """
    out: dict[str, t.Any] = {
        # Any of the accepted names, so a folder holding two (refused, as
        # ambiguous) is told its file is unusable rather than missing.
        "participants_present": any(
            paths.exists(
                paths.join(root, f"{participants_table.PARTICIPANTS_STEM}.{fmt}"), filesystem
            )
            for fmt in paths.SUPPORTED_FORMATS
        ),
        "participants_filename": None,
        "participants_problems": tuple(
            participants_table.validate_participants_file(root, filesystem=filesystem)
        ),
        "participants_columns": (),
        "n_participants_rows": None,
        "n_participants_supplied": None,
        "grouping_candidates": (),
        "participants_dictionary_present": paths.exists(
            paths.join(root, participants_table.DICTIONARY_FILENAME), filesystem
        ),
        "label_mode": None,
        "invalid_identifier_count": 0,
        "invalid_identifiers": (),
    }

    try:
        found = participants_table.find_participants_file(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError):
        return out
    out["participants_filename"] = paths.basename(found)

    try:
        frame = participants_table.read_participants(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError, OSError):
        return out

    out["participants_columns"] = tuple(str(c) for c in frame.columns)
    out["n_participants_rows"] = int(len(frame))
    if schema.PARTICIPANT_ID_COLUMN in frame.columns:
        ids = frame[schema.PARTICIPANT_ID_COLUMN].astype("string")
        out["n_participants_supplied"] = int(ids.nunique(dropna=True))
        bad = ids[~ids.str.fullmatch(schema.ID_PATTERN.pattern).fillna(False)]
        out["invalid_identifier_count"] = int(len(bad))
        out["invalid_identifiers"] = tuple(
            sorted({str(v) for v in bad.dropna().unique()})
        )

    try:
        out["label_mode"] = schema.label_mode(frame)
    except schema.SchemaError as exc:
        out["participants_problems"] = out["participants_problems"] + (str(exc),)

    # The column profile is the one definition of "can this column group
    # people"; this report carries its answer, not a second approximation.
    try:
        out["grouping_candidates"] = cohort.profile_participants(frame).groupable
    except ValueError:
        pass  # no participant_id: already reported as a participants problem
    return out


def _describe_store(root: paths.StorePath, filesystem) -> dict[str, t.Any]:
    """Measure the canonical store from listings and column presence.

    Deliberately cheap: ``canonical_table_state`` and ``available_epoch_lengths``
    answer from listings, ``cohort_participants`` from the shard index (opening
    no shard), and ``store_sizes`` from directory entries. Nothing here reads a
    table's values; which epoch channels carry values is :func:`epoch_columns`'s
    question, answered from the epoch files' footers.
    """
    out: dict[str, t.Any] = {
        "table_states": (),
        "epoch_lengths": (),
        "populated_epoch_columns": (),
        "empty_epoch_columns": (),
        "n_participants_in_store": None,
        "store_bytes": None,
        "store_problems": (),
        "last_build": canonical.LastBuild(canonical.BUILD_UNRECORDED),
        "epochs_await_build": False,
    }
    problems: list[str] = []

    wearables = paths.join(root, paths.WEARABLES_DIRNAME)
    if not paths.is_dir(wearables, filesystem):
        return out

    try:
        out["last_build"] = canonical.last_build(root, filesystem=filesystem)
    except (ValueError, OSError) as exc:
        problems.append(f"the build record could not be read: {exc}")

    lengths, states, found = table_states(root, filesystem)
    problems.extend(found)
    out["epoch_lengths"] = lengths
    out["table_states"] = states
    try:
        out["epochs_await_build"] = canonical.epochs_await_build(
            root, out["last_build"], epoch_length_s=lengths[0] if lengths else None, filesystem=filesystem)
    except (ValueError, OSError) as exc:
        problems.append(f"the epochs table's state could not be read: {exc}")

    if lengths:
        try:
            people = canonical.cohort_participants(
                root, "epochs", epoch_length_s=lengths[0], filesystem=filesystem
            )
            out["n_participants_in_store"] = int(people["participant_id"].nunique())
        except (ValueError, FileNotFoundError, OSError) as exc:
            problems.append(f"the store's participant list could not be read: {exc}")

    try:
        sizes = tree.store_sizes(wearables, filesystem=filesystem)
        root_row = sizes.loc[sizes["depth"] == 0, "n_bytes"]
        if len(root_row):
            out["store_bytes"] = int(root_row.iloc[0])
    except (ValueError, FileNotFoundError, OSError) as exc:
        problems.append(f"the store's size could not be measured: {exc}")

    out["store_problems"] = tuple(problems)
    return out


def table_states(
    root: paths.StorePath, filesystem=None
) -> tuple[tuple[int, ...], tuple[TableState, ...], tuple[str, ...]]:
    """Every canonical table present in the store, and its state. Listings only.

    Returns
    -------
    epoch_lengths : tuple of int
    states : tuple of TableState
        One per table present (``epochs`` once per resolution); an absent
        table is left out.
    problems : tuple of str
        What could not be determined, and why.
    """
    problems: list[str] = []
    try:
        lengths = tuple(canonical.available_epoch_lengths(root, filesystem=filesystem))
    except (ValueError, FileNotFoundError, OSError) as exc:
        lengths = ()
        problems.append(f"epoch resolutions could not be listed: {exc}")
    states: list[TableState] = []
    for table in canonical.CANONICAL_TABLES:
        wanted = lengths if table in canonical.PER_RESOLUTION_TABLES else (None,)
        for length in wanted:
            try:
                state = canonical.canonical_table_state(
                    root, table, epoch_length_s=length, filesystem=filesystem
                )
            except (ValueError, FileNotFoundError, OSError) as exc:
                problems.append(f"{table}: state could not be determined: {exc}")
                continue
            if state != canonical.STATE_ABSENT:
                states.append(TableState(table, length, state))
    return lengths, tuple(states), tuple(problems)


def epoch_columns(
    root: paths.StorePath, filesystem, *, epoch_length_s: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Which declared epoch channels actually carry values, and which do not.

    ``epochs`` is a *declared channel set*, so a column is present on every
    row of every cohort whether or not that cohort measured it. Reporting
    presence would therefore tell a reader nothing, and would present an
    all-null column as an available signal -- absence looking like data. So
    this asks whether any row of the **whole table** holds a value, never one
    participant's rows: a channel can depend on the device (a tracker with no
    heart-rate sensor), so one person's empty channel says nothing about the
    cohort's. A parquet table answers from its files' footers
    (``canonical.epoch_columns_without_values``), opening no column chunk; a
    text table has no footer, so its channel columns are read whole (a text
    table is local only).
    """
    try:
        names = canonical.epoch_table_columns(root, epoch_length_s, filesystem=filesystem)
        channels = [
            str(c) for c in names or ()
            if c not in (schema.PARTICIPANT_ID_COLUMN, "timestamp", "epoch_length_s")
        ]
        if not channels:
            return (), ()
        if canonical.dataset_tabular_format(root, filesystem=filesystem) == "parquet":
            empty = set(canonical.epoch_columns_without_values(
                root, epoch_length_s, channels, filesystem=filesystem
            ))
        else:
            epochs = canonical.read_canonical_tables(
                root,
                tables=["epochs"],
                epoch_length_s=epoch_length_s,
                columns=channels,
                filesystem=filesystem,
                progress=False,
            )["epochs"]
            empty = {c for c in channels if not epochs[c].notna().any()}
    except (ValueError, FileNotFoundError, OSError):
        return (), ()

    return (
        tuple(c for c in channels if c not in empty),
        tuple(c for c in channels if c in empty),
    )


def _describe_sourcedata(
    root: paths.StorePath, filesystem
) -> tuple[tuple[str, int], ...]:
    """Which file extensions dominate ``sourcedata/``, most frequent first.

    The generic form of "is there raw signal here". An extension is evidence;
    a directory name is not. An unrecognised extension is reported as what it
    is rather than guessed at -- naming the device from a folder would be
    inventing a fact about the cohort.
    """
    source = paths.join(root, layout.SOURCEDATA_DIR)
    if not paths.is_dir(source, filesystem):
        return ()
    try:
        entries = tree.file_sizes(source, filesystem=filesystem)
    except (ValueError, FileNotFoundError, OSError):
        return ()
    if not len(entries):
        return ()

    names = entries["path"].astype("string").str.rsplit("/", n=1).str[-1]
    # 🛑 Dotfiles are dropped, not merely stripped of their dot. `.DS_Store`
    # read naively comes back as the extension "ds_store"; stripped, it comes
    # back as a file with no extension and is reported as though the folder
    # held one recording in an unknown format. It is the operating system's
    # clutter and it is never data, so it is not counted.
    names = names[~names.str.startswith(".")]
    if names.empty:
        return ()
    suffixes = (
        names.str.rsplit(".", n=1)
        .str[-1]
        .str.lower()
        .where(names.str.contains(r"\.", regex=True), "")
    )
    counts = suffixes.value_counts()
    return tuple(
        (str(ext) if ext else NO_EXTENSION, int(n)) for ext, n in counts.items()
    )


def _describe_label_files(
    root: paths.StorePath, filesystem
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The label files under ``labels/``, by name, and why they could not be listed.

    The outcome contract keeps a dataset's labels in these files as well as, or
    instead of, in the participants file, so whether a model has anything to be
    evaluated against is answered from both. ``labels.list_labellings`` reads
    the listing and the catalogue only, never a label file.
    """
    try:
        listed = labels_io.list_labellings(root, filesystem=filesystem)
    except (ValueError, OSError) as exc:
        return (), (f"the label files in {labels_io.LABELS_DIRNAME}/ could not be listed: {exc}",)
    return tuple(str(name) for name in listed["name"]), ()


def _unrecognised_entries(root: paths.StorePath, filesystem) -> tuple[str, ...]:
    """Root-level entries the on-disk specification does not account for."""
    try:
        listed = paths.list_dir(root, filesystem)
    except (ValueError, FileNotFoundError, OSError):
        return ()
    return tuple(
        sorted(name for name, _ in listed if name not in KNOWN_ROOT_ENTRIES)
    )


def feature_configs(root: paths.StorePath, filesystem) -> tuple[str, ...]:
    """The window configurations ``features/`` holds, by directory name.

    The configuration is *in the path*, so this needs no file read: the package's one listing
    (``io.features.list_feature_sets``), empty where there is no folder to list.
    """
    try:
        return tuple(features_io.list_feature_sets(root, filesystem=filesystem))
    except (ValueError, OSError):
        return ()


# --- the entry point --------------------------------------------------------


def _nothing_to_report(root: str, kind: str) -> RootReport:
    """A report about a root that is not there.

    Written out in full rather than given field defaults: a report with
    defaults can be half-built by accident, and every field here is a
    *measurement*, so the empty value has to be a deliberate statement that
    nothing was measured.
    """
    return RootReport(
        root=root,
        root_kind=kind,
        description_present=False,
        description_keys=(),
        name=None,
        acronym=None,
        tabular_format=None,
        deployment_regime=None,
        description_problems=(),
        participants_present=False,
        participants_filename=None,
        participants_problems=(),
        participants_columns=(),
        n_participants_rows=None,
        n_participants_supplied=None,
        grouping_candidates=(),
        participants_dictionary_present=False,
        label_mode=None,
        invalid_identifier_count=0,
        invalid_identifiers=(),
        table_states=(),
        epoch_lengths=(),
        populated_epoch_columns=(),
        empty_epoch_columns=(),
        n_participants_in_store=None,
        store_bytes=None,
        store_problems=(),
        last_build=canonical.LastBuild(canonical.BUILD_UNRECORDED),
        epochs_await_build=False,
        label_files=(),
        label_files_problems=(),
        feature_configs=(),
        sourcedata_extensions=(),
        unrecognised_entries=(),
    )


def _describe_root_kind(root: paths.StorePath, filesystem) -> str:
    """Whether the root is a folder at all.

    The first question, and until this module asked it the answer arrived as
    an operating-system error inside an unrelated finding: a path that did not
    exist produced a full report of eight things this root could not do, one of
    them reading ``[Errno 2] No such file or directory``. A reader cannot act
    on that, and the thing they need to know is not in it.

    Only a local root is checked. See :data:`ROOT_REMOTE`.
    """
    if filesystem is not None or paths.is_remote(root):
        return ROOT_REMOTE
    if paths.is_dir(root, filesystem):
        return ROOT_DIRECTORY
    return ROOT_NOT_A_DIRECTORY if paths.exists(root, filesystem) else ROOT_MISSING


def describe_root(
    root: paths.StorePath,
    *,
    filesystem: "t.Any | None" = None,
) -> RootReport:
    """Measure one dataset root and report what it lets you do.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI. A ``gs://`` root **requires**
        ``filesystem``; without one this raises rather than reporting the root
        as absent, because ``pathlib`` would collapse the URI to a relative
        local path and send a reader hunting for something sitting exactly
        where they put it.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    RootReport
        Pure data. Nothing in it is formatted, and no count in it has passed
        the disclosure floor -- that is the caller's to apply at the point of
        rendering.

    Raises
    ------
    ValueError
        Only for a root that cannot be *addressed* -- a bucket URI with no
        ``filesystem``. Everything wrong with the root's *contents* is
        reported in the returned fields, never raised: a partly broken root is
        the normal case, and a reader needs all of its findings rather than
        the first one that failed.
    """
    located = paths.location(root, filesystem)
    kind = _describe_root_kind(located, filesystem)
    if kind in (ROOT_MISSING, ROOT_NOT_A_DIRECTORY):
        # Nothing to measure, and measuring anyway does harm: every reader
        # below assumes a directory, and one of them raises `NotADirectoryError`
        # on a path naming a file -- which would reach a researcher as a
        # traceback on the page.
        return _nothing_to_report(str(located), kind)

    present, keys, name, acronym, fmt, regime, description_problems = _describe_description(
        located, filesystem
    )
    people = _describe_participants(located, filesystem)
    store = _describe_store(located, filesystem)

    populated: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()
    if store["epoch_lengths"]:
        usable = [
            entry.epoch_length_s
            for entry in store["table_states"]
            if entry.table == "epochs" and entry.state == canonical.STATE_COMPLETE
        ]
        if usable:
            populated, empty = epoch_columns(
                located, filesystem, epoch_length_s=usable[0]
            )
    label_files, label_files_problems = _describe_label_files(located, filesystem)

    return RootReport(
        root=str(located),
        root_kind=kind,
        description_present=present,
        description_keys=keys,
        name=name,
        acronym=acronym,
        tabular_format=fmt,
        deployment_regime=regime,
        description_problems=tuple(description_problems),
        table_states=store["table_states"],
        epoch_lengths=store["epoch_lengths"],
        populated_epoch_columns=populated,
        empty_epoch_columns=empty,
        n_participants_in_store=store["n_participants_in_store"],
        store_bytes=store["store_bytes"],
        store_problems=store["store_problems"],
        last_build=store["last_build"],
        epochs_await_build=store["epochs_await_build"],
        label_files=label_files,
        label_files_problems=label_files_problems,
        feature_configs=feature_configs(located, filesystem),
        sourcedata_extensions=_describe_sourcedata(located, filesystem),
        unrecognised_entries=_unrecognised_entries(located, filesystem),
        **people,
    )


def capabilities(report: RootReport) -> tuple[Capability, ...]:
    """Turn a measured report into what the root does and does not support.

    The derivation is pure and lives here rather than in the application, so
    that the reason an option is greyed out is a tested statement rather than
    a UI accident.

    **Five of them, each a thing a reader does in a named tab** (:data:`WHERE`).
    Viewing the recordings and reading the canonical tables used to be two
    lines; every view of a recording reads the epochs table, so the first never
    offered anything the second did not. Which tables a dataset holds is
    reported table by table further down the same page.

    A **stale** table makes viewing unavailable rather than merely flagged.
    That state reads as success (the table is present and a read of it returns
    rows) and what comes back is the previous build, so offering to explore it
    would be offering superseded data.

    Each blocked capability carries a ``cause`` wherever there is something the
    reader could do about it; :func:`unlocks` turns those into one job each.

    **Building the tables is left out where they came ready-made**: finished
    canonical tables (:func:`all_tables_finished`) and no ``sourcedata/``
    files. Nothing is missing there and nothing is waiting to be done, so it is
    neither "not yet" nor a fact to state.
    """
    if report.root_kind == ROOT_MISSING:
        return (
            Capability(
                "open this dataset",
                False,
                "there is no folder at this path on this machine",
                CAUSE_ROOT,
            ),
        )
    if report.root_kind == ROOT_NOT_A_DIRECTORY:
        return (
            Capability(
                "open this dataset",
                False,
                "this path names a file, not a folder",
                CAUSE_ROOT,
            ),
        )

    out: list[Capability] = []

    stale = [e.label for e in report.table_states if e.state == canonical.STATE_STALE]
    partial = [e.label for e in report.table_states if e.state == canonical.STATE_PARTIAL]
    length = report.epoch_lengths[0] if report.epoch_lengths else None
    epochs = report.state_of("epochs", length)
    running = report.last_build.state == canonical.BUILD_RUNNING
    stopped = report.last_build.state == canonical.BUILD_STOPPED
    started = f"The last build was started {_started_words(report.last_build)}."
    # No epochs table: the job is adding the tables, or finishing the build that stopped before writing them.
    missing = CAUSE_REBUILD if report.epochs_await_build else CAUSE_CANONICAL

    # Viewing reads every table a recording is drawn from, so one table caught
    # mid-rebuild refuses it; the features read only the epochs table. A table
    # that reads as finished in a store whose last build did not finish may be an
    # earlier build's (canonical.last_build), so viewing is refused like over a
    # stale one; features are computed from it, their build unknown.
    if running:
        out.append(Capability(
            CAN_VIEW, False,
            "a run is writing this dataset, and the last build of the canonical tables has not finished",
            CAUSE_BUILD_RUNNING, started,
        ))
    elif stale:
        detail = "Being rebuilt, or left part-way: " + ", ".join(stale) + "."
        out.append(Capability(
            CAN_VIEW, False,
            "a rebuild of " + ", ".join(stale) + " is in progress or was interrupted; "
            "what a read returns is the previous version",
            CAUSE_REBUILD, detail,
        ))
    elif partial:
        out.append(Capability(
            CAN_VIEW, False,
            "no completion marker on " + ", ".join(partial) + ", so a read of it could "
            "quietly give you part of the cohort",
            CAUSE_REBUILD, "Never marked finished: " + ", ".join(partial) + ".",
        ))
    elif epochs == canonical.STATE_COMPLETE and stopped:
        out.append(Capability(
            CAN_VIEW, False,
            "the last build of the canonical tables did not finish, so they may be from an earlier build",
            CAUSE_BUILD_STOPPED, started,
        ))
    elif epochs == canonical.STATE_COMPLETE:
        out.append(Capability(CAN_VIEW, True))
    elif report.table_states:
        out.append(Capability(
            CAN_VIEW, False,
            "this dataset has no epochs table, the bin-by-bin record every view of a "
            "recording is drawn from",
            missing, "The epochs table, the record itself, is missing.",
        ))
    else:
        out.append(Capability(
            CAN_VIEW, False, "this dataset has no canonical tables yet", missing,
        ))

    if running:
        out.append(Capability(
            CAN_FEATURES, False,
            "a run is writing this dataset, and the last build of the canonical tables has not finished",
            CAUSE_BUILD_RUNNING, started,
        ))
    elif report.epochs_await_build:
        out.append(Capability(
            CAN_FEATURES, False,
            "the last build of the canonical tables did not finish, and left the epochs table unfinished",
            CAUSE_REBUILD, started,
        ))
    elif epochs == canonical.STATE_COMPLETE:
        out.append(Capability(CAN_FEATURES, True, caveat=UNFINISHED_BUILD_CAVEAT if stopped else None))
    elif epochs == canonical.STATE_ABSENT:
        out.append(Capability(
            CAN_FEATURES, False,
            "this dataset has no epochs table, the bin-by-bin record features are "
            "computed from",
            CAUSE_CANONICAL,
        ))
    elif epochs == canonical.STATE_STALE:
        out.append(Capability(
            CAN_FEATURES, False,
            "the epochs table is part-way through being rebuilt, so what a read "
            "returns is the previous version",
            CAUSE_REBUILD,
        ))
    else:
        out.append(Capability(
            CAN_FEATURES, False,
            "the epochs table was never marked finished, so reading it could "
            "quietly give you part of the cohort",
            CAUSE_REBUILD,
        ))

    if report.participants_problems:
        reason = (
            "there is no participants file" if not report.participants_present
            else "the participants file cannot be used: " + report.participants_problems[0]
        )
        out.append(Capability(CAN_COHORT, False, reason, CAUSE_PARTICIPANTS))
    elif report.grouping_candidates:
        out.append(Capability(CAN_COHORT, True))
    else:
        # No cause: there is nothing to add to the folder that would fix
        # this. It is a fact about the spreadsheet, and the reader is
        # better told it plainly than handed a job that would not help.
        out.append(Capability(
            CAN_COHORT, False,
            "no column in the participants file divides this cohort: grouping needs "
            "a column with a few values that many people share, such as sex or "
            "study arm",
        ))

    out.append(_labels_capability(report))

    readable = [
        READABLE_SOURCEDATA[extension]
        for extension, _ in report.sourcedata_extensions
        if extension in READABLE_SOURCEDATA
    ]
    if readable:
        out.append(Capability(CAN_BUILD, True))
    elif report.sourcedata_extensions:
        found = ", ".join(
            f".{extension}" if extension != NO_EXTENSION else extension
            for extension, _ in report.sourcedata_extensions[:4]
        )
        out.append(Capability(
            CAN_BUILD, False,
            f"the files under sourcedata/ are {found}, and RISE UP has no reader for "
            "those yet",
            CAUSE_RECORDINGS,
            f"The files in `sourcedata/` are {found}, and RISE UP has no reader for "
            "those yet.",
        ))
    elif not all_tables_finished(report):
        # With finished tables and no recordings, the tables came ready-made: not listed (the docstring).
        out.append(Capability(
            CAN_BUILD, False,
            "there is no sourcedata/ folder here holding recordings",
            CAUSE_RECORDINGS,
        ))

    return tuple(out)


def _labels_capability(report: RootReport) -> Capability:
    """Whether the dataset has clinical labels to train and test a model with.

    A dataset's labels are in one of two places: its label files under
    ``labels/``, or label columns of the participants file (``label_start``,
    ``label_end`` and ``label_state``, or ``session_id`` and ``label_state``).
    Either is enough. With neither, a usable participants file is where label
    files are made from (Study design's step ② Labels), so that is the job offered;
    without a usable one, the job is the participants file itself.
    """
    if report.label_files or report.label_mode in ("span", "session"):
        return Capability(CAN_LABELS, True)
    if report.label_files_problems:
        # Something is there and unreadable: a fact to state, not a file to add.
        return Capability(
            CAN_LABELS, False,
            "the label files could not be read: " + report.label_files_problems[0],
        )
    if report.participants_problems:
        return Capability(
            CAN_LABELS, False,
            "no label files, and no usable participants file to make one from",
            CAUSE_PARTICIPANTS,
        )
    return Capability(
        CAN_LABELS, False,
        f"no label files in `{labels_io.LABELS_DIRNAME}/`, and no label columns in the "
        "participants file (`label_start`, `label_end` and `label_state`, or "
        "`session_id` and `label_state`): there is nothing to evaluate a model against",
        CAUSE_LABELS,
    )


def holds_no_dataset(report: RootReport) -> bool:
    """Whether the folder holds none of the things RISE UP looks for.

    No description, no participants file, no canonical tables, no recordings,
    no label files and no feature sets: a folder opened by mistake, or one
    still to be assembled. The page then says so once, with what a dataset
    folder holds, instead of a refusal for every part of it.
    """
    return (
        report.root_kind in (ROOT_DIRECTORY, ROOT_REMOTE)
        and not report.description_present
        and not report.participants_present
        and not report.table_states
        and not report.sourcedata_extensions
        and not report.label_files
        and not report.feature_configs
    )


def description_words(report: RootReport) -> tuple[str, ...]:
    """The description's facts as short phrases: name, short name, format, regime."""
    out: list[str] = []
    if report.name:
        out.append(f"**{report.name}**")
    if report.acronym:
        out.append(f"short name `{report.acronym}`")
    if report.tabular_format:
        fmt = FORMAT_WORDS.get(report.tabular_format, report.tabular_format)
        out.append(f"tables saved as {fmt}")
    if report.deployment_regime:
        words = REGIME_WORDS.get(report.deployment_regime)
        name = REGIME_NAMES.get(report.deployment_regime, report.deployment_regime)
        out.append(f"{words} ({name})" if words else report.deployment_regime)
    return tuple(out)


def missing_description_words(report: RootReport) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The keys the description leaves out, in words: those RISE UP needs, then the rest."""
    missing = report.missing_description_keys
    needed = tuple(DESCRIPTION_KEY_WORDS.get(k, k) for k in missing if k in NEEDED_KEYS)
    optional = tuple(DESCRIPTION_KEY_WORDS.get(k, k) for k in missing
                     if k not in NEEDED_KEYS and k not in NOT_SAID_WHEN_MISSING)
    return needed, optional


def available_words(capability: Capability, report: RootReport) -> str:
    """An available capability as its line under "You can:". **Pure.**

    :data:`CAN_BUILD` reads as :data:`CAN_REBUILD_WORDS` where the canonical
    tables are already finished (:func:`all_tables_finished`), and a capability
    with a note (:func:`caveat_words`) ends with :data:`CAVEAT_MARK`, which starts
    the note.
    """
    name = capability.name
    if name == CAN_BUILD and all_tables_finished(report):
        name = CAN_REBUILD_WORDS
    if caveat_words(capability):
        name += CAVEAT_MARK
    where = WHERE.get(capability.name)
    return f"{name} · *{where}*" if where else name


def caveat_words(capability: Capability) -> str | None:
    """The note under "You can:" for ``capability``, led by :data:`CAVEAT_MARK`; ``None`` without one. **Pure.**

    :data:`CAVEATS`' own, then this root's (:attr:`Capability.caveat`).
    """
    note = " ".join(n for n in (CAVEATS.get(capability.name), capability.caveat) if n)
    return f"{CAVEAT_MARK} {note}" if note else None


def all_tables_finished(report: RootReport) -> bool:
    """Whether every canonical table present is finished, at least one is, and their last build finished.

    A store with no build record counts by its tables alone: its build is
    unknown, never unfinished (``canonical.last_build``).
    """
    return (
        bool(report.table_states)
        and not report.last_build.unfinished
        and all(e.state == canonical.STATE_COMPLETE for e in report.table_states)
    )


#: How a table that reads as finished is shown in a store whose last recorded build has not finished
#: (:func:`shown_state`): its own state cannot say which build wrote it.
STATE_FROM_UNFINISHED_BUILD: str = "from-unfinished-build"


def shown_state(state: str, last: canonical.LastBuild) -> str:
    """A table's state as a page shows it: ``state``, but :data:`STATE_FROM_UNFINISHED_BUILD` for a finished
    table under an unfinished build. **Pure.**"""
    if state == canonical.STATE_COMPLETE and last.unfinished:
        return STATE_FROM_UNFINISHED_BUILD
    return state


def recorded_time_words(when: t.Any) -> str:
    """``2026-11-18 17:04 UTC``, a time a record holds (ISO 8601, UTC) as the pages write it; ``at a time not
    recorded`` where it holds none. **Pure.**"""
    return f"{str(when)[:16].replace('T', ' ')} UTC" if when else "at a time not recorded"


def _started_words(last: canonical.LastBuild) -> str:
    """When the last build started (:func:`recorded_time_words`)."""
    return recorded_time_words(last.started_utc)


#: How many ids a sentence names before saying how many more there are.
_NAMED: int = 10


def _some_names(ids: t.Sequence[str]) -> str:
    """``a``; ``a and b``; ``a, b and c``; past :data:`_NAMED` ids, the first of them and ``and 5 more``."""
    named = list(ids[:_NAMED])
    if len(ids) > _NAMED:
        return ", ".join(named) + f" and {len(ids) - _NAMED:,} more"
    return named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]


def unfinished_build_words(
    last: canonical.LastBuild, members: "Membership | None" = None, *, tables: bool = True
) -> str | None:
    """What a page says of a store whose last recorded build has not finished; ``None`` otherwise. **Pure.**

    ``last`` is ``canonical.last_build``. A finished build, and a store with no
    record (unknown, never out of date), are not spoken of here. ``tables`` says
    whether any canonical table is there to speak of (a build stopped in its
    first batch leaves none). A stopped build names, where ``members`` is given
    (:func:`store_membership`), the participants of the participants file the
    tables do not hold. What to do next is the page's to say: it differs with
    what the page offers.
    """
    if not last.unfinished:
        return None
    when = _started_words(last)
    if last.state == canonical.BUILD_RUNNING:
        return (f"**The last build of these tables, started {when}, has not finished, and a run is writing this "
                "dataset now.**" + (" Until it ends, the tables here may be part-written or from an earlier build."
                                    if tables else ""))
    said = (f"**The last build of these tables, started {when}, did not finish.**"
            + (" The tables here may be from an earlier build." if tables else ""))
    if members is not None and members.n_file and members.not_recorded:
        n = len(members.not_recorded)
        said += (f" Of the {plural(members.n_file, 'participant')} in the participants file, {n:,} "
                 f"{'is' if n == 1 else 'are'} not in them: {_some_names(members.not_recorded)}.")
    return said


def store_membership(root: paths.StorePath, filesystem=None) -> "Membership | None":
    """Who of the participants file the canonical tables hold, counted as Explore ▸ Cohort counts them.

    The participants file (``tables/participants.read_participants``) against
    the people with epochs at the finest resolution
    (``viz.views.recording.list_participants``, listings and the shard index
    only), through ``viz.views.cohort_summary.membership``. ``None`` where
    either cannot be read: no participants file, or no finished epochs table.
    """
    from riseup.viz.views import cohort_summary
    from riseup.viz.views import recording as recording_view

    try:
        participants = participants_table.read_participants(root, filesystem=filesystem)
        lengths = sorted(canonical.available_epoch_lengths(root, filesystem=filesystem))
        if not lengths or schema.PARTICIPANT_ID_COLUMN not in participants.columns:
            return None
        people = recording_view.list_participants(root, epoch_length_s=lengths[0], filesystem=filesystem)
    except (recording_view.StoreNotReadable, FileNotFoundError, ValueError, OSError):
        return None
    return cohort_summary.membership(participants, people)


def tables_in_words(report: RootReport) -> tuple[str, ...]:
    """One phrase per table present, ``epochs`` once with all its resolutions.

    ``"epochs, 1 min and 1 h: the record itself, bin by bin"``. The resolutions
    are named the way the Explore tab names them
    (``viz.views.recording.resolution_label``).
    """
    from riseup.viz.views import recording as recording_view

    out: list[str] = []
    for table in canonical.CANONICAL_TABLES:
        lengths = [e.epoch_length_s for e in report.table_states
                   if e.table == table and e.epoch_length_s is not None]
        present = any(e.table == table for e in report.table_states)
        if not present:
            continue
        named = table
        if lengths:
            named += ", " + " and ".join(recording_view.resolution_label(n) for n in lengths)
        out.append(f"{named}: {TABLE_WORDS.get(table, table)}")
    return tuple(out)


def signals_in_words(
    columns: t.Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Epoch columns sorted into what a reader asks of them, each in words.

    Returns the measured signals, the quality measures beside them
    (``viz.views.preprocess.QUALITY_CHANNELS``) and the other columns worth
    naming (:data:`ALSO_RECORDED_WORDS`), each labelled as the Explore tab
    labels it (``viz.views.recording.CHANNEL_LABELS``). Provenance columns
    (``session_id``, ``source``) are in none of the three: they are not a
    measurement.
    """
    # Imported here: ``views.preprocess`` imports this module.
    from riseup.viz.views import preprocess as preprocess_view
    from riseup.viz.views import recording as recording_view

    quality = set(preprocess_view.QUALITY_CHANNELS)
    labels = recording_view.CHANNEL_LABELS
    signals = tuple(labels[c] for c in columns if c in labels and c not in quality)
    measures = tuple(labels[c] for c in columns if c in labels and c in quality)
    also = tuple(ALSO_RECORDED_WORDS[c] for c in columns if c in ALSO_RECORDED_WORDS)
    return signals, measures, also


def unprocessed_columns(report: RootReport) -> tuple[str, ...]:
    """The empty epoch columns the original recordings could fill: a signal the last build left out. **Pure.**

    From evidence, never the dataset's name: the dataset holds original
    recordings (``sourcedata/`` has files), and the build that wrote the tables
    finished and recorded which signals it processed (its ``sensors`` setting,
    which a runner offers only where the recordings carry several signals).
    The columns of a signal it left out (:data:`SIGNAL_COLUMNS`) are empty
    because it was not processed, not because it was not measured. Without
    that evidence (tables brought ready-made, a build that did not finish, one
    that records no choice of signals) nothing is said to be unprocessed.
    """
    if not report.sourcedata_extensions or report.last_build.state != canonical.BUILD_FINISHED:
        return ()
    settings = (report.last_build.record or {}).get("settings")
    processed = settings.get("sensors") if isinstance(settings, dict) else None
    if not isinstance(processed, (list, tuple)):
        return ()
    left_out = {c for signal, columns in SIGNAL_COLUMNS.items() if signal not in processed for c in columns}
    return tuple(c for c in report.empty_epoch_columns if c in left_out)


def unlocks(capabilities: t.Sequence[Capability]) -> tuple[Unlock, ...]:
    """The blocked capabilities, collapsed into one job each.

    Five refusals on a page invite a reader to solve five problems; usually
    there are one or two, each blocking several. Grouping is done here rather
    than in the application because which capabilities share a fate is a
    statement about the dataset, and it is the kind of statement that should be
    tested.

    Capabilities blocked by something the reader cannot act on carry no cause
    and appear in no group, so a page can show them as the plain facts they
    are.

    Parameters
    ----------
    capabilities : sequence of Capability
        As returned by :func:`capabilities`.

    Returns
    -------
    tuple of Unlock
        In the order the causes were first met, so the most fundamental
        (a missing folder, then missing tables) comes first.
    """
    order: list[str] = []
    grouped: dict[str, list[Capability]] = {}
    for capability in capabilities:
        if capability.available or capability.cause is None:
            continue
        if capability.cause not in grouped:
            grouped[capability.cause] = []
            order.append(capability.cause)
        grouped[capability.cause].append(capability)
    out: list[Unlock] = []
    for cause in order:
        names = tuple(c.name for c in grouped[cause])
        details = tuple(dict.fromkeys(c.detail for c in grouped[cause] if c.detail))
        out.append(Unlock(cause, join_names(names), REMEDIES[cause], names, details))
    return tuple(out)


#: The name length :data:`ROOM_BELOW_ROOT` assumes for a label file and for a model's key: longer than a typical
#: label file's name and than most models' (``dummy_prior``, 11; ``sklearn_regressor``, 17).
TYPICAL_NAME_CHARS: int = 20

#: The outer rounds :data:`ROOM_BELOW_ROOT` assumes: nested cross-validation's, up to ten (``o0`` to ``o9``).
TYPICAL_OUTER_ROUNDS: int = 10

#: How many characters below a dataset root a typical experiment writes, the separator after the root included:
#: the deepest file of its deepest round (``riseup.models.io.runs.longest_round_path``, which this module may not
#: import: ``tests/viz/test_dataset_view.py`` measures it there and holds this number to it). It assumes a label
#: file and a model named in :data:`TYPICAL_NAME_CHARS` characters each, nested cross-validation with a holdout
#: inner split over up to :data:`TYPICAL_OUTER_ROUNDS` outer rounds, and a model that reports no training curve
#: (a baseline, a logistic regression, a forest, a boosting model without early stopping, its default): the
#: deepest file is then a round's selection predictions, through its temporary name. A boosting model with early
#: stopping, or a network, writes TensorBoard's event file, 18 characters deeper; longer names need more. Each
#: experiment checks its own paths before it writes anything (:func:`run_path_notice`).
ROOM_BELOW_ROOT: int = 204


def long_path_notice(root: paths.StorePath, limit: int | None) -> str | None:
    """What to tell a user whose dataset folder leaves too little room under this machine's path limit, or ``None``.

    ``limit`` is ``paths.path_length_limit()``, which is ``None`` on macOS, on
    Linux and on a Windows with long paths on; then, and for a bucket, nothing
    is said. Otherwise a root longer than ``limit - ROOM_BELOW_ROOT``
    characters may fail when a model run saves its results deep inside it.
    """
    if limit is None or paths.is_remote(root):
        return None
    text = str(root)
    if len(text) + ROOM_BELOW_ROOT <= limit:
        return None
    return (
        f"This dataset's folder path is {len(text)} characters long, and Windows on this computer limits a "
        f"file's path to {limit} characters. A typical experiment saves results up to {ROOM_BELOW_ROOT} "
        f"characters deeper inside the dataset, counting the temporary file each is first written to, so they "
        f"may fail to save here; an experiment checks its own before it starts. Move the dataset to a folder "
        f"with a shorter path, such as C:\\data\\{paths.basename(paths.as_location(text))}, or ask whoever "
        "manages this computer to turn on long paths in Windows."
    )


def run_path_notice(root: paths.StorePath, longest: str, limit: int | None, *, labelling: str | None,
                    model_keys: t.Sequence[str]) -> str | None:
    """Why an experiment cannot save its results under this machine's path limit, and what to shorten; or ``None``.

    ``longest`` is the longest path the experiment's runs would write
    (``riseup.models.io.runs.longest_round_path``, handed over by the caller,
    since ``viz`` imports no ``models``), ``limit`` this machine's
    (``paths.path_length_limit()``: ``None`` on macOS, on Linux and on a
    Windows with long paths on). ``None`` when the path fits, when no limit
    applies, and for a bucket. Otherwise the words say how long the path is,
    the limit, how many characters to save, and the ways to save them, the
    shorter dataset folder first: then the label file's name and the longest
    model name, which are part of every result's path, and Windows' long paths.
    """
    if limit is None or paths.is_remote(root) or len(longest) <= limit:
        return None
    text = str(root)
    over = len(longest) - limit
    names = []
    if labelling:
        names.append(f'the label file "{labelling}" ({plural(len(labelling), "character")})')
    if model_keys:
        model = max(model_keys, key=len)
        names.append(f'the model "{model}" ({plural(len(model), "character")})')
    return (
        f"This experiment would save files whose path is up to {len(longest)} characters long, and Windows on this "
        f"computer limits a file's path to {limit} characters, so it was not started and nothing was written. "
        f"The path has to be {plural(over, 'character')} shorter. The simplest way is to move the dataset to a "
        f"folder with a shorter path, such as C:\\data\\{paths.basename(paths.as_location(text))} (its folder's "
        f"path is {len(text)} characters now). "
        + (f"The path also holds {join_names(names)}: a label file or a model with a shorter name saves "
           "characters too. " if names else "")
        + "Or ask whoever manages this computer to turn on long paths in Windows."
    )


def join_names(names: t.Sequence[str]) -> str:
    """``a``; ``a, and b``; ``a, b, and c``: capability names as one phrase.

    The comma before the last "and" is deliberate: a name may hold an "and" of
    its own ("see who is in the study and filter people ..."), and without it
    the reader cannot tell where one name ends.
    """
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]
