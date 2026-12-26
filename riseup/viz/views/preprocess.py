"""What the Preprocess tab decides: which pathway, which settings, which action.

The view model behind *Preprocess ▸ Canonical tables*.
Everything here is a judgement about a dataset root, made from
evidence and testable with no browser; the tab only lays it out, and
``riseup.dashboard.jobs`` launches what it composes.

**The pathway is suggested by the checks themselves.** Every pathway's
input gate runs on the open root, and the suggestion is whichever passes --
never a guess from an extension or a folder name -- so the suggestion and the
launch gate cannot disagree. :func:`suggest_pathway` holds the rule.

**The settings come from the runner's own parser** (:func:`settings_for`). A
runner's ``build_parser()`` is the one definition of its command line; this
module sorts its options into the three groups the tab shows -- the ones with
no default, a few common ones, and the rest in sections by stage
(:data:`SECTIONS`), every one editable -- and adds words a clinical researcher
can act on (:data:`SETTINGS_GUIDE`, :func:`guide_for`), how each is drawn and in
what units (``WIDGET_*``, :func:`choice_words`), and which of them were changed
(:func:`changed_settings`). An option the tab
must never pass (``--with-features``: features are the next pane's) is left
out of all three.

**The action follows the store's state**: build an absent store,
resume a partial one, finish a stale rebuild, rebuild a complete one only
behind a confirmation, and nothing but monitoring while a run is live
(:func:`action_for`). Progress is read off the store itself
(:func:`progress`): a batch is a shard, so the shards written *are* the
progress, and a page opened after a browser restart reads it correctly.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import re
import shlex
import typing as t

from riseup.preprocessing import build_settings
from riseup.preprocessing import datasets
from riseup.preprocessing import rawsignal
from riseup.preprocessing import schema
from riseup.preprocessing import timebase
from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import processes
from riseup.preprocessing.io.paths import is_remote
from riseup.preprocessing.outcomes import splits
from riseup.preprocessing.tables import epochs as epoch_tables
from riseup.preprocessing.windowing.features.circadian import CIRCADIAN_DEFINITIONS
from riseup.run import _entry
from riseup.viz.views import dataset as dataset_view
from riseup.viz.views import effort as effort_view
from riseup.viz.words import plural

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

    from riseup.viz.views.cohort_summary import Membership

# --------------------------------------------------------------------------
# Pathways
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Step:
    """One command a pathway runs, in the order the pathway runs them."""

    runner: str
    title: str
    button: str


@dataclasses.dataclass(frozen=True)
class Pathway:
    """A route from a dataset root to the canonical tables.

    Attributes
    ----------
    key : str
        ``"axivity"``, ``"e4"``, ``"eplus"``, ``"aou"`` or :data:`OWN_TABLES`.
    label : str
        What the reader sees.
    steps : tuple of Step
    reads_recordings : bool
        Whether it reads original recordings from a local disk. Such a pathway
        is never offered on a bucket: raw signal is local-only.
    """

    key: str
    label: str
    steps: tuple[Step, ...]
    reads_recordings: bool


#: The pathway that builds nothing: a user's own tables, checked.
OWN_TABLES: str = "own"

#: Whether All of Us's pathway is installed here (``datasets.pathway_available``):
#: the public package ships without it. Where it is absent, the pathway and its
#: runner's words are not defined at all, so it is never offered and nothing
#: names its runner; the plain words of two of its settings (``wear_rule``,
#: ``min_valid_fraction``) stay in :data:`SETTINGS_GUIDE`, unread there.
AOU_INSTALLED: bool = datasets.pathway_available("aou")

#: Every pathway, in the order they are listed. Device pathways first, then the
#: named data source (All of Us is not a device format, and is listed only
#: where :data:`AOU_INSTALLED`), then the user's own tables. Not
#: ``datasets.DATASET_ADAPTERS``: that registry deliberately leaves out AoU.
PATHWAYS: dict[str, Pathway] = {
    "axivity": Pathway("axivity", "Axivity", (Step("axivity", "Build tables", "Build tables"),), True),
    "e4": Pathway("e4", "Empatica E4", (Step("e4", "Build tables", "Build tables"),), True),
    "eplus": Pathway(
        "eplus",
        "Empatica EmbracePlus",
        (
            Step("eplus_materialize", "Index the recordings", "Index the recordings"),
            Step("eplus", "Build tables", "Build tables"),
        ),
        True,
    ),
    **({"aou": Pathway("aou", "All of Us", (Step("aou", "Build tables", "Build tables"),), False)}
       if AOU_INSTALLED else {}),
    OWN_TABLES: Pathway(
        OWN_TABLES, "My own canonical tables",
        (Step("check_tables", "Check my tables", "Check my tables"),), False,
    ),
}


def offered_pathways(root: paths.StorePath) -> tuple[str, ...]:
    """The pathways that can apply to ``root`` at all.

    A bucket holds no original recordings RISE UP reads (raw signal is read
    from a local disk, and the governed platform holds only All of Us), so on
    a bucket the device pathways are not offered rather than failed. A pathway
    whose package is not installed is not in :data:`PATHWAYS`, so is never
    offered.
    """
    remote = is_remote(root)
    return tuple(k for k, p in PATHWAYS.items() if not (remote and p.reads_recordings))


def own_tables_report(root: paths.StorePath, filesystem=None) -> ComplianceReport:
    """Whether ``root`` holds canonical tables to check, from listings only.

    The pre-check behind "My own canonical tables". The real check reads a
    sample of the tables (``riseup.run.check_tables``) and runs when the user
    asks for it; this only says whether there is anything to check.
    """
    lengths, states, problems = dataset_view.table_states(root, filesystem)
    checks: list[Check] = []
    if not any(s.table == "epochs" for s in states):
        checks.append(Check("canonical tables", FAIL, "There is no epochs table in wearables/."))
    else:
        checks.append(Check("canonical tables", PASS,
                            "Found: " + ", ".join(s.label for s in states) + "."))
    for problem in problems:
        checks.append(Check("canonical tables", FAIL, problem))
    return ComplianceReport("canonical tables", str(root), tuple(checks), adapter=False)


#: What step ① says, as a warning, of a device folder whose ``dataset_description.json`` gives no study short name
#: (``Acronym``), in place of the folder check's words for a command. Such a folder is built once step ② is given
#: the rows' source (:func:`asks_for_source`); the command checks the folder again, with that source, before it reads
#: any recording, and refuses it with neither.
NO_SHORT_NAME_WORDS: str = (
    "gives no short name for the study (Acronym), which begins the source label on every row of the tables. "
    "Add one to the file, such as \"Acronym\": \"mystudy\", or type the label yourself in "
    "**Source label** under ② Settings.")

#: The setting that gives every row its source (``--source``), asked for where the folder gives no short name.
SOURCE_SETTING: str = "source"

#: Said under "Needs your decision" when the folder gives no short name (:func:`asks_for_source`).
SOURCE_ASKED_WORDS: str = (
    "This folder gives no short name for the study, so the tables need their source label from you: the study's "
    "short name, then the device (mystudy_E4, say). Every row carries it, and values are compared only within one "
    "source.")


def _no_short_name(root: paths.StorePath) -> bool:
    """Whether ``root``'s description gives no short name a row's source can be composed from: the build's own rule
    (``provenance.compose_source``, which reads a blank one as none). ``False`` where the file cannot be read, which
    the folder check reports itself."""
    from riseup.preprocessing import provenance

    try:
        return provenance.compose_source(canonical.dataset_acronym(root), None) is None
    except (ValueError, OSError):
        return False


def _device_check(key: str, root: paths.StorePath) -> ComplianceReport:
    """A device pathway's folder check as step ① runs it: without a source, which step ② gives.

    Run with ``source_needed=False``, so a folder without a short name passes with a warning rather than failing:
    the tab asks for the rows' source in step ② (:func:`asks_for_source`), and the command it launches checks the
    folder again with that source, refusing a blank one. The check's warning, worded for a command, is said in the
    tab's words (:data:`NO_SHORT_NAME_WORDS`): under ``source_needed=False`` a ``warn`` on the description is the
    missing short name's (``datasets.compliance.check_dataset_description``).
    """
    report = datasets.get_root_check(key)(root, source_needed=False)
    if not _no_short_name(root):
        return report
    return dataclasses.replace(report, checks=tuple(
        Check(c.name, c.status, NO_SHORT_NAME_WORDS, c.items)
        if c.name == canonical.DESCRIPTION_NAME and c.status == WARN else c
        for c in report.checks))


def asks_for_source(report: ComplianceReport | None) -> bool:
    """Whether step ② must ask for the rows' source: the folder gives no short name (:data:`NO_SHORT_NAME_WORDS`).

    Then the source label is drawn under "Needs your decision" (:func:`with_source_asked`), and the build waits for
    it, since the command refuses a folder with neither. **Pure.**
    """
    return report is not None and any(c.detail == NO_SHORT_NAME_WORDS for c in report.checks)


def with_source_asked(settings: t.Sequence["Setting"]) -> tuple["Setting", ...]:
    """``settings`` with the rows' source (:data:`SOURCE_SETTING`) first among those needing the reader's decision,
    the rest in their order. **Pure.**"""
    asked = [dataclasses.replace(s, group=GROUP_REQUIRED) if s.dest == SOURCE_SETTING else s for s in settings]
    return tuple([s for s in asked if s.dest == SOURCE_SETTING] + [s for s in asked if s.dest != SOURCE_SETTING])


def check_pathway(
    key: str,
    root: paths.StorePath,
    *,
    cache_root: paths.StorePath | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> ComplianceReport:
    """Run one pathway's input gate on ``root``. Never raises for the root's sake.

    A check that crashes is itself a finding -- a root is usually partly
    broken -- so it comes back as a one-line ``fail`` report naming the error.
    A device pathway's check runs without a source (:func:`_device_check`): a
    folder without a short name passes with a warning, and step ② asks for
    the rows' source (:func:`asks_for_source`).

    Raises
    ------
    ValueError
        If ``key`` is not one of :data:`PATHWAYS` (All of Us where its package
        is not installed): a question about the caller, not about the root.
    """
    if key not in PATHWAYS:
        raise ValueError(f"no pathway {key!r} here; the pathways are {tuple(PATHWAYS)}")
    try:
        if key == OWN_TABLES:
            return own_tables_report(root, filesystem)
        if key == "aou":
            from riseup.preprocessing.datasets.aou import compliance as aou_compliance

            return aou_compliance.check_root(root, cache_root=cache_root, filesystem=filesystem)
        return _device_check(key, root)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a finding
        return ComplianceReport(
            PATHWAYS[key].label, str(root),
            (Check("check", FAIL, f"The check could not run: {type(exc).__name__}: {exc}"),),
            adapter=key != OWN_TABLES,
        )


#: Kinds of :class:`Suggestion`.
SUGGEST_ONE = "one"
SUGGEST_SEVERAL = "several"
SUGGEST_OWN = "own"
SUGGEST_CLOSEST = "closest"
SUGGEST_NONE = "none"


@dataclasses.dataclass(frozen=True)
class Suggestion:
    """Which pathway fits the root, and how sure that is.

    Attributes
    ----------
    kind : str
        :data:`SUGGEST_ONE` (exactly one pathway passes), :data:`SUGGEST_SEVERAL`
        (more than one: ask), :data:`SUGGEST_OWN` (tables but no recordings),
        :data:`SUGGEST_CLOSEST` (none passes; this one came nearest) or
        :data:`SUGGEST_NONE` (nothing matched at all).
    key : str or None
        The pathway to pre-select.
    candidates : tuple of str
        For :data:`SUGGEST_SEVERAL`, the pathways that pass.
    """

    kind: str
    key: str | None
    candidates: tuple[str, ...] = ()


def suggest_pathway(
    reports: t.Mapping[str, ComplianceReport], *, has_recordings: bool
) -> Suggestion:
    """The pathway to pre-select, from the checks' own verdicts.

    Parameters
    ----------
    reports : mapping of str to ComplianceReport
        One per offered pathway, by key.
    has_recordings : bool
        Whether the root has a ``sourcedata/`` folder.

    Notes
    -----
    The rule: one building pathway passes → it;
    several → ask; none, with tables and no recordings → the user's own
    tables; none otherwise → the one that came nearest, but only among those
    where at least one check passed, so a root that matches nothing is not
    told it "nearly" matches a layout it shares nothing with.
    """
    building = {k: r for k, r in reports.items() if k != OWN_TABLES}
    passing = tuple(k for k, r in building.items() if r.ok)
    if len(passing) == 1:
        return Suggestion(SUGGEST_ONE, passing[0], passing)
    if len(passing) > 1:
        return Suggestion(SUGGEST_SEVERAL, passing[0], passing)
    own = reports.get(OWN_TABLES)
    if own is not None and own.ok and not has_recordings:
        return Suggestion(SUGGEST_OWN, OWN_TABLES)
    near = [
        (len(r.failures), -sum(c.status == PASS for c in r.checks), k)
        for k, r in building.items()
        if any(c.status == PASS for c in r.checks)
    ]
    if near:
        return Suggestion(SUGGEST_CLOSEST, min(near)[2])
    if own is not None and own.ok:
        return Suggestion(SUGGEST_OWN, OWN_TABLES)
    return Suggestion(SUGGEST_NONE, None)


# --------------------------------------------------------------------------
# What the dataset has now
# --------------------------------------------------------------------------

#: Overall states of a store, as :func:`store_summary` reduces its tables.
STORE_ABSENT = canonical.STATE_ABSENT
STORE_PARTIAL = canonical.STATE_PARTIAL
STORE_COMPLETE = canonical.STATE_COMPLETE
STORE_STALE = canonical.STATE_STALE


@dataclasses.dataclass(frozen=True)
class FeatureSet:
    """One ``features/<config>/`` directory and which build of the tables it read.

    ``from_earlier_build`` is :func:`from_earlier_build` of the build it read
    (``features.build_read``, finished or not) and the store's last recorded
    build, finished or not: ``True`` when it read another build, ``None`` when
    either is unknown. A build that never recorded itself as finished is known
    by its own id; only a set or a store with no build recorded is *unknown*,
    never "out of date".
    """

    slug: str
    canonical_build_id: str | None
    from_earlier_build: bool | None
    config: dict = dataclasses.field(default_factory=dict)
    complete: bool = False


def from_earlier_build(read: str | None, current: str | None) -> bool | None:
    """Whether something derived from the tables read another build than the current one. **Pure.**

    ``current`` is the store's last recorded build, finished or not
    (``canonical.LastBuild.build_id``), and ``read`` the build the set read,
    finished or not (``features.build_read``): a build that never recorded
    itself as finished is known by its own id. The answer is
    ``canonical.is_other_build``'s, the rule every reader that refuses a set
    from another build applies against the same build (``tabular.check_store``,
    the sweep's resume), with ``None`` where either build is unknown (nothing
    recorded), so a page can say "unknown" rather than "current"; unknown is
    never out of date.
    """
    if not read or not current:
        return None
    return canonical.is_other_build(read, current)


#: How many characters of a build's id a page shows: enough to tell builds apart at a glance, short enough for a
#: table cell. *Settings used* names the tables' build so, and *Settings of each feature set* the build each set read,
#: so the two can be matched by eye.
SHORT_BUILD_ID: int = 12


def short_build_id(build_id: t.Any) -> str:
    """A build's id as a page shows it: its first :data:`SHORT_BUILD_ID` characters. **Pure.**"""
    return str(build_id)[:SHORT_BUILD_ID]


#: The row of the Features pane's *Settings of each feature set* naming the build of the canonical tables each set
#: read (:func:`set_build_words`). One row for both keys a set may record it under, so it is named for what it
#: holds rather than for either key.
SET_BUILD_ROW: str = "build of the tables"

#: What :func:`set_build_words` adds after a build that had not recorded itself as finished when the set began.
SET_BUILD_UNFINISHED: str = "unfinished when this set began"

#: What :func:`set_build_words` says of a set that recorded no build: unknown, never out of date.
SET_BUILD_UNKNOWN: str = "unknown"


def set_build_words(config: t.Mapping[str, t.Any]) -> str:
    """The build of the canonical tables a feature set read, as *Settings of each feature set* shows it. **Pure.**

    The build is ``features.build_read``'s, the one that judges the set (:func:`from_earlier_build`), shown by its
    first characters (:func:`short_build_id`). A set records it under ``canonical_build_id`` when that build had
    recorded itself as finished, and under ``features.UNFINISHED_BUILD_KEY`` when its record was still open; the key
    holding the id ``build_read`` gives says which, and the second is followed by :data:`SET_BUILD_UNFINISHED` in
    brackets. The words are said of the set's beginning because that is when ``config.json`` is written: a sweep
    resumed after the build finished compares the file and never rewrites it (``features._sync_config``). A set that
    recorded neither key is :data:`SET_BUILD_UNKNOWN`.

    Parameters
    ----------
    config : mapping
        The set's ``config.json`` (``features.read_config``).

    Returns
    -------
    str

    Examples
    --------
    >>> set_build_words({"canonical_build_id": None, "unfinished_build_id": "3f2a5b6c7d8e9f00"})
    '3f2a5b6c7d8e (unfinished when this set began)'
    >>> set_build_words({"canonical_build_id": "9c1d2e3f4a5b6c7d"}), set_build_words({})
    ('9c1d2e3f4a5b', 'unknown')
    """
    read = features_io.build_read(config)
    if not read:
        return SET_BUILD_UNKNOWN
    if config.get(features_io.UNFINISHED_BUILD_KEY) == read and config.get("canonical_build_id") != read:
        return f"{short_build_id(read)} ({SET_BUILD_UNFINISHED})"
    return short_build_id(read)


@dataclasses.dataclass(frozen=True)
class StoreSummary:
    """What the dataset's canonical store holds now.

    Attributes
    ----------
    tables : tuple of dataset.TableState
        Every table present, with its state.
    state : str
        The whole store: :data:`STORE_STALE` if any table is stale, else
        :data:`STORE_PARTIAL` if any is partial or some are missing beside
        finished ones, else :data:`STORE_COMPLETE`, or :data:`STORE_ABSENT`
        when there is nothing.
    build : dict or None
        ``wearables/_BUILD.json``; ``None`` for a store built before records.
    feature_sets : tuple of FeatureSet
    problems : tuple of str
    last_build : canonical.LastBuild
        Whether that build finished (``canonical.last_build``): ``state`` is the
        tables', and a build that stopped can leave an earlier build's tables
        complete.
    """

    tables: tuple[dataset_view.TableState, ...]
    state: str
    build: dict | None
    feature_sets: tuple[FeatureSet, ...]
    problems: tuple[str, ...]
    last_build: canonical.LastBuild = dataclasses.field(
        default_factory=lambda: canonical.LastBuild(canonical.BUILD_UNRECORDED))

    @property
    def build_id(self) -> str | None:
        """The id the build record names, finished or not: the build a feature set is compared with
        (:func:`from_earlier_build`); ``canonical.complete_build_id`` names it only once it has finished."""
        return None if self.build is None else self.build.get("build_id")

    def epochs_finished(self, epoch_length_s: int | None) -> bool:
        """Whether the epochs table at this resolution, the one table features are computed from, is finished."""
        return any(t.table == "epochs" and t.epoch_length_s == epoch_length_s and t.state == canonical.STATE_COMPLETE
                   for t in self.tables)

    @property
    def outdated_feature_sets(self) -> tuple[str, ...]:
        return tuple(f.slug for f in self.feature_sets if f.from_earlier_build)

    @property
    def needs_coverage(self) -> tuple[int, ...]:
        """Epoch resolutions whose coverage table is not complete, in a finished store.

        A store whose tables were written without one (brought, rather than
        built by a RISE UP runner): everything computed is there and the derived
        table is not. It is derived from the stored epochs
        (``canonical.derive_coverage_command``), never by rebuilding, so the store
        still reads :data:`STORE_COMPLETE`.
        """
        if self.state != STORE_COMPLETE:
            return ()
        finished = {
            t.epoch_length_s for t in self.tables
            if t.table in canonical.DERIVED_TABLES and t.state == STORE_COMPLETE
        }
        return tuple(sorted(
            t.epoch_length_s for t in self.tables
            if t.table == "epochs" and t.epoch_length_s not in finished
        ))


def _overall_state(tables: t.Sequence[dataset_view.TableState]) -> str:
    states = {s.state for s in tables}
    if not tables:
        return STORE_ABSENT
    if STORE_STALE in states:
        return STORE_STALE
    # A derived table part-way through its backfill does not make the store
    # unfinished either: everything computed is there, and the summary says what
    # is left to derive (StoreSummary.needs_coverage).
    if STORE_PARTIAL in {s.state for s in tables if s.table not in canonical.DERIVED_TABLES}:
        return STORE_PARTIAL
    produced = {s.table for s in tables}
    # Every runner writes all three computed tables; a finished epochs table
    # beside a missing daily one is a run that did not finish, whatever each file
    # says alone. A missing derived table does not make a store unfinished: it is
    # what a store someone brought looks like (StoreSummary.needs_coverage).
    if not set(canonical.COMPUTED_TABLES) <= produced:
        return STORE_PARTIAL
    return STORE_COMPLETE


def store_summary(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> StoreSummary:
    """The canonical store and the feature sets beside it, from listings and three small files.

    The build record and the run marker beside it (``canonical.last_build``),
    and each feature set's ``config.json``. A set is from an earlier build
    against the store's last recorded build, finished or not
    (:func:`from_earlier_build`).
    """
    _, tables, problems = dataset_view.table_states(root, filesystem)
    problems = list(problems)
    try:
        last = canonical.last_build(root, filesystem=filesystem)
    except (ValueError, OSError) as exc:
        last = canonical.LastBuild(canonical.BUILD_UNRECORDED)
        problems.append(f"the build record could not be read: {exc}")
    # The last recorded build, finished or not, as a model reading a set judges it (tabular.check_store).
    current = last.build_id
    build = last.record

    sets: list[FeatureSet] = []
    for slug in dataset_view.feature_configs(root, filesystem):
        try:
            config = features_io.read_config(root, slug, filesystem=filesystem) or {}
        except (ValueError, OSError):
            config = {}
        earlier = from_earlier_build(features_io.build_read(config), current)
        try:
            complete = features_io.is_feature_store_complete(root, slug, filesystem=filesystem)
        except (ValueError, OSError):
            complete = False
        sets.append(FeatureSet(slug, config.get("canonical_build_id"), earlier, config, complete))
    return StoreSummary(tuple(tables), _overall_state(tables), build, tuple(sets), tuple(problems), last)


def optional_tables_of(runner: t.Any) -> tuple[str, ...]:
    """The optional tables ``runner``'s build writes (``canonical.OPTIONAL_TABLES``), as that runner passes them.

    EmbracePlus's sessions table (``datasets.eplus.sessions.OPTIONAL_TABLES``, which ``riseup.run.eplus`` passes),
    read from its pathway, never its runner; none for any other runner.
    """
    if runner != "eplus":
        return ()
    from riseup.preprocessing.datasets.eplus import sessions as eplus_sessions

    return eplus_sessions.OPTIONAL_TABLES


def recorded_resolutions(record: t.Mapping[str, t.Any] | None) -> list[int] | None:
    """The epoch resolutions a recorded build writes, its own first, from the settings its record holds. **Pure**
    but for All of Us's resolution, read from its adapter where it is installed.

    The raw-sensor builds record ``epoch_length_s`` and ``aggregate_to``, which their runners turn into resolutions
    as this does (``epochs.aggregate_seconds``, ``canonical.epoch_resolutions``); an All of Us build writes its
    cache's one resolution (``datasets.aou.adapt.CACHE_EPOCH_LENGTH_S``), which no option sets. ``None`` where the
    record does not say (a build begun before settings were recorded, a value that is not a whole number).
    """
    record = record or {}
    settings = record.get("settings") or {}
    if record.get("runner") == "aou" and "epoch_length_s" not in settings:
        if not AOU_INSTALLED:
            return None
        from riseup.preprocessing.datasets.aou import adapt as aou_adapt

        return [aou_adapt.CACHE_EPOCH_LENGTH_S]
    if "epoch_length_s" not in settings or "aggregate_to" not in settings:
        return None
    try:
        return canonical.epoch_resolutions(int(settings["epoch_length_s"]),
                                           epoch_tables.aggregate_seconds(settings["aggregate_to"]))
    except (TypeError, ValueError):
        return None


@dataclasses.dataclass(frozen=True)
class StoppedNext:
    """What a stopped build's own command, run again without ``--overwrite`` (:func:`resume_argv`), would do, as
    :func:`stopped_next` reads it.

    Attributes
    ----------
    resumes : bool
        Its own tables are not all written, and nothing refuses the resume, so it builds the rest.
    stays_open : canonical.StaysOpen or None
        Otherwise, why it would leave the build recorded as unfinished: its resume refused
        (``canonical.why_resume_refused``, ``datasets.eplus.materialize.index_rebuilt``), or, where its tables are
        all written, its record left open (``canonical.why_build_stays_open``, ``index_rebuilt``). ``None`` where it
        would record it as finished.
    """

    resumes: bool
    stays_open: canonical.StaysOpen | None = None


def _settings_now(record: t.Mapping[str, t.Any]) -> "build_settings.BuildSettings | None":
    """The settings a rerun of the recorded command would be made with, as far as the record says: its own, with the
    software installed now, so a fingerprint that differs is other software (``canonical.why_resume_refused``,
    ``canonical.why_build_stays_open``)."""
    runner, settings = record.get("runner"), record.get("settings")
    if not isinstance(runner, str) or not isinstance(settings, dict):
        return None
    return build_settings.BuildSettings(runner=runner, settings=dict(settings),
                                        unhashed=tuple(record.get("unhashed") or ()), commit=None)


def stopped_next(root: paths.StorePath, last: canonical.LastBuild, *,
                 filesystem: "pyarrow.fs.FileSystem | None" = None) -> StoppedNext | None:
    """What a stopped build's own command would do, run again without ``--overwrite``, by its runner's own tests.

    The tests each runner makes before any work, called here as the runner calls them, on the tables its recorded
    build writes (:func:`recorded_resolutions`, :func:`optional_tables_of`), not on every table the folder holds: a
    build at 300 s that stopped before its first table leaves a folder whose 60 s tables read as finished, and its
    command builds. A raw-sensor runner finds its tables written by ``canonical.store_is_written``, All of Us's by
    ``canonical.tables_marked_complete`` on its computed tables. Where they are not, it resumes the build, unless
    the resume is refused: by ``canonical.why_resume_refused`` (the build was started with other software than is
    installed now), or for EmbracePlus tables made from an index built again since
    (``datasets.eplus.materialize.index_rebuilt``, which the build's fingerprint holds). A raw-sensor build that
    holds nobody (``canonical.holds_nobody``) is started afresh instead, and nothing refuses it. Where they are
    written, the runner refuses EmbracePlus tables made from an index built again since, and otherwise records the
    build as finished unless ``canonical.why_build_stays_open`` finds something in the way. Settings are the
    record's own, with the software installed now (``build_settings.software_versions``: versions only). Reads the
    record, listings and file times; never a table.

    ``None`` where the last build did not stop, or its record does not say which tables it writes, or the folder
    cannot be read: the page then goes by the tables' states.
    """
    if last.state != canonical.BUILD_STOPPED:
        return None
    record = last.record or {}
    runner = record.get("runner")
    resolutions = recorded_resolutions(record)
    if resolutions is None:
        return None
    try:
        optional = optional_tables_of(runner)
        if runner == "aou":
            written = canonical.tables_marked_complete(root, canonical.COMPUTED_TABLES, resolutions[0],
                                                       filesystem=filesystem)
        else:
            written = canonical.store_is_written(root, resolutions, optional, filesystem=filesystem)
        index = None
        if runner == "eplus":
            from riseup.preprocessing.datasets.eplus import materialize as eplus_materialize

            index = eplus_materialize.index_rebuilt((record.get("settings") or {}).get("index_built_at"), root,
                                                    filesystem=filesystem)
        settings = _settings_now(record)
        if not written:
            if runner != "aou" and canonical.holds_nobody(root, resolutions, filesystem=filesystem):
                return StoppedNext(True)
            refused = index or canonical.why_resume_refused(record, settings)
            return StoppedNext(refused is None, refused)
        if index is not None:
            return StoppedNext(False, index)
        return StoppedNext(False, canonical.why_build_stays_open(
            root, last, resolutions, settings=settings, optional_tables=optional, filesystem=filesystem))
    except (ValueError, OSError):
        return None


#: What to do after a build that stopped, where its own tables are not all written (or none is there): the action
#: offered below resumes it (:func:`action_for`, :func:`resume_argv`), since a build run again with its own settings and
#: without ``--overwrite`` continues where it stopped.
BUILD_RESUME_STEP: str = ("Resume it below: it runs again with the same settings, without replacing the tables "
                          "(`--overwrite`), and continues where it stopped.")

#: What to do after a build that stopped, where its own command, run again with its own settings and without
#: ``--overwrite`` (:func:`resume_argv`), would compute nothing and record the build as finished (:func:`stopped_next`):
#: the action offered runs it (:data:`ACTION_RECORD_FINISHED`). It names no place on the page: a folder read as the
#: user's own tables offers no build step.
BUILD_RECORD_STEP: str = ("Every table is written: running its command again, with the settings it was started with "
                          "and without replacing the tables (`--overwrite`), records the build as finished.")

#: What the action that records a build as finished does (:data:`ACTION_RECORD_FINISHED`), said beside its button.
RECORD_FINISHED_WORDS: str = ("Nothing is computed: the command checks that the tables are this build's own and "
                              "records the build as finished, or says why it cannot. No table changes.")

#: What to do after a build that stopped, where its own command would leave the record open for a reason only a
#: rebuild removes (``canonical.OPEN_REBUILD``, :func:`stopped_next`): said after that reason.
BUILD_REBUILD_STEP: str = ("Rebuild them below, replacing these tables (`--overwrite`), so that they are the "
                           "tables of one finished build.")

#: What to do after a build that stopped, where a derived table is left to derive before its record can be closed
#: (``canonical.OPEN_DERIVE``, :func:`stopped_next`): the step that derives it (:data:`COVERAGE_STEP`), then the
#: record. Said after the reason.
BUILD_DERIVE_STEP: str = ("Add which days hold data first, with the step of that name; running the build's command "
                          "again then records it as finished.")


#: What to do after a build that went through every participant and wrote none (:func:`built_nobody`): a resume
#: replays that build's own settings, which would leave every one out again, so the action offered below builds the
#: tables again from the form, starting over (``--overwrite``) from what that run left.
BUILD_AGAIN_STEP: str = ("Change what kept them out, in the settings below or in the folder, and build again: the "
                         "build starts over, replacing what that run left (`--overwrite`).")

#: :data:`BUILD_RESUME_STEP`, for a folder read as the user's own tables (:data:`OWN_TABLES`), whose page checks the
#: tables and offers no build step: it names the command to run again, as :data:`BUILD_RECORD_STEP` does, and no
#: place on the page.
OWN_TABLES_RESUME_STEP: str = ("Running its command again, with the settings it was started with and without "
                               "replacing the tables (`--overwrite`), continues where it stopped.")

#: :data:`BUILD_REBUILD_STEP`, for a folder read as the user's own tables (:data:`OWN_TABLES_RESUME_STEP`).
OWN_TABLES_REBUILD_STEP: str = ("Running its command again with `--overwrite`, which replaces these tables, makes "
                                "them the tables of one finished build.")

#: :data:`BUILD_AGAIN_STEP`, for a folder read as the user's own tables (:data:`OWN_TABLES_RESUME_STEP`).
OWN_TABLES_AGAIN_STEP: str = ("Change what kept them out, in its settings or in the folder, and run its command "
                              "again: the build starts over, replacing what that run left (`--overwrite`).")

#: What the last-run panel says of a table build that wrote nobody (:func:`wrote_nobody`), before the reasons.
NOBODY_WRITTEN_WORDS: str = "Every participant was left out, so no tables were made."


#: How the tab says the state of a table that stands in the way of a stopped build's record
#: (``canonical.WHY_TABLE_UNFINISHED``).
TABLE_STATE_WORDS: dict[str, str] = {canonical.STATE_ABSENT: "missing", canonical.STATE_PARTIAL: "unfinished",
                                     canonical.STATE_STALE: "part-way through a rebuild"}


def _difference_words(item: tuple[str, str, t.Any, t.Any], runner: str) -> str:
    """One difference of ``build_settings.BuildSettings.difference_items`` in the tab's words: a setting by its
    label on the form, a package by the name a reader knows it by (:data:`PACKAGE_WORDS`). **Pure.**"""
    kind, name, started, now = item
    if kind == build_settings.DIFFERENT_SOFTWARE:
        return f"{PACKAGE_WORDS.get(name, name)} {started or 'not recorded'} then, {now or 'not installed'} now"
    if kind == build_settings.DIFFERENT_COMMAND:
        return "another step"
    guide = guide_for(runner, name.removeprefix("index_"))
    label = guide.label if guide is not None else name
    return (f"{label}: {setting_value_words(name, started, guide)} then, "
            f"{setting_value_words(name, now, guide)} now")


def stays_open_words(stays_open: canonical.StaysOpen, runner: str = "") -> str:
    """What stands in the way of a stopped build's record, in the tab's words. **Pure.**

    The reason is the one the build's runner would find (``canonical.StaysOpen.reason``, from
    :func:`stopped_next`), said from its facts for a reader: a setting by its label on the form, software by the
    names a reader knows it by, a table as the page names it (``dataset_view.TableState.label``), a time as the page
    writes it. The command's own words (``StaysOpen.found``) are for the terminal; a reason this does not know is
    said in them. ``runner`` is the build's (``"e4"``, ...), for the settings' labels.
    """
    why = stays_open.reason
    if why == canonical.WHY_OTHER_SETTINGS and not stays_open.differences:
        # The fingerprint's computation changed in between (``canonical.UNEXPLAINED_FINGERPRINT``).
        return ("It was started by another version of RISE UP's code, which computes a build's fingerprint "
                "otherwise, though no setting or version differs, so finishing it would mix two builds in one set "
                "of tables.")
    if why == canonical.WHY_OTHER_SETTINGS:
        changes = "; ".join(_difference_words(item, runner) for item in stays_open.differences)
        return ("It was started with other settings or software than it would run with now"
                + (f" ({changes})" if changes else "") + ", so finishing it would mix two builds in one set of "
                "tables.")
    if why == canonical.WHY_UNDATED:
        return ("Its record does not say which build it is or when it started, so these tables cannot be told "
                "from an earlier build's.")
    if why in (canonical.WHY_TABLE_UNFINISHED, canonical.WHY_TABLE_EARLIER):
        named = dataset_view.TableState(str(stays_open.table), stays_open.epoch_length_s, "").label
        if why == canonical.WHY_TABLE_EARLIER:
            return f"The {named} table was written before it started, by an earlier build."
        return f"The {named} table is {TABLE_STATE_WORDS.get(str(stays_open.state), stays_open.state)}."
    if why == canonical.WHY_INPUT_REBUILT:
        built_from, built_again = (dataset_view.recorded_time_words(when)
                                   for when in (stays_open.built_from, stays_open.built_again))
        return (f"These tables were made from the recordings as indexed {built_from}, and the recordings were "
                f"indexed again {built_again} (**Index the recordings**), so the tables may not hold the recordings "
                "the index now lists.")
    return stays_open.found


def last_build_words(
    summary: StoreSummary, members: "Membership | None" = None, *, live: bool = False, nobody: bool = False,
    rerun: StoppedNext | None = None, pathway: str | None = None,
) -> str | None:
    """What the Preprocess tab says of a store whose last recorded build has not finished; ``None`` otherwise.

    ``dataset_view.unfinished_build_words`` (the words the Dataset tab says too,
    naming the participants ``members`` finds missing), and, for a build that
    stopped, the next step the action below offers (:func:`action_for`). From what
    its own command would do (``rerun``, :func:`stopped_next`): resuming it
    (:data:`BUILD_RESUME_STEP`), recording it as finished (:data:`BUILD_RECORD_STEP`),
    or, after the reason it would leave the build unfinished in the tab's words
    (:func:`stays_open_words`), rebuilding the tables (:data:`BUILD_REBUILD_STEP`) or
    deriving the coverage table first (:data:`BUILD_DERIVE_STEP`). Where the build
    wrote nobody (``nobody``, :func:`built_nobody`), building again
    (:data:`BUILD_AGAIN_STEP`). Without ``rerun`` (a record that does not say which
    tables its build writes), from the tables' states: resuming, or rebuilding where
    every table reads as finished, since nothing tells them from an earlier build's.
    A build still running needs none: the page
    follows it. ``live`` is the page's own reading of whether a run is writing
    the dataset (its marker, a process scan, a run the app started): a run the
    app has just started holds no marker yet, and the words then say a run is
    writing, as the page below them does. ``pathway`` is the key of the pathway
    the page reads the folder by: on the user's own tables (:data:`OWN_TABLES`),
    whose page checks them and offers no build step, resuming, rebuilding and
    building again are said by the command to run again
    (:data:`OWN_TABLES_RESUME_STEP`, :data:`OWN_TABLES_REBUILD_STEP`,
    :data:`OWN_TABLES_AGAIN_STEP`), not by an action below; any other pathway, or
    ``None``, gives the words above. **Pure.**
    """
    last = summary.last_build
    if live and last.state == canonical.BUILD_STOPPED:
        last = dataclasses.replace(last, state=canonical.BUILD_RUNNING)
    said = dataset_view.unfinished_build_words(last, members, tables=bool(summary.tables))
    if said is None or last.state != canonical.BUILD_STOPPED:
        return said
    resume, rebuild, again = (
        (OWN_TABLES_RESUME_STEP, OWN_TABLES_REBUILD_STEP, OWN_TABLES_AGAIN_STEP) if pathway == OWN_TABLES
        else (BUILD_RESUME_STEP, BUILD_REBUILD_STEP, BUILD_AGAIN_STEP))
    if nobody and summary.state in (STORE_ABSENT, STORE_PARTIAL):
        return f"{said} {NOBODY_WRITTEN_WORDS} {again}"
    if rerun is None:
        return f"{said} {resume if summary.state != STORE_COMPLETE else rebuild}"
    if rerun.resumes:
        return f"{said} {resume}"
    if rerun.stays_open is None:
        return f"{said} {BUILD_RECORD_STEP}"
    step = {canonical.OPEN_REBUILD: rebuild, canonical.OPEN_DERIVE: BUILD_DERIVE_STEP}
    reason = stays_open_words(rerun.stays_open, str((last.record or {}).get("runner") or ""))
    return " ".join(filter(None, (said, reason, step.get(rerun.stays_open.kind))))


# --------------------------------------------------------------------------
# How a run ended
# --------------------------------------------------------------------------

#: The exit codes of a run stopped on purpose: Ctrl-C (``_entry.EXIT_INTERRUPTED``, which a run the app started also
#: gets from Ctrl-C in the terminal the app runs in) and a stop request (``_entry.EXIT_STOPPED``, the Stop button).
STOP_EXIT_CODES: frozenset[int] = frozenset({_entry.EXIT_INTERRUPTED, _entry.EXIT_STOPPED})

#: The exit code of a command refused before it started: argparse's for options it refuses
#: (``ArgumentParser.error``), which the runners' own checks of their options use too.
EXIT_BAD_OPTIONS: int = _entry.EXIT_BAD_OPTIONS


def wrote_nobody(outcome: t.Mapping[str, t.Any] | None) -> bool:
    """Whether a table build's outcome says it went through its participants and wrote none. **Pure.**

    The outcome a batched build records (``_entry.report_batches``): nobody written, none of it failed, and the
    tables left unfinished, as a build that holds nobody leaves them (``io.batch_run`` finishes the tables when any
    run of the build wrote someone). Every participant was left out on purpose: by this run, for the reasons under
    ``refused``, or, where a run found every batch already done (``refused`` empty), by a run before it. ``False`` for any other outcome, an outcome with no such record (an earlier ending, a stop, another
    step's) among them.
    """
    if not outcome:
        return False
    return (outcome.get("n_written") == 0 and outcome.get("complete") is False and not outcome.get("failed")
            and not outcome.get(_entry.OUT_OF_MEMORY_KEY) and outcome.get("exit_code") not in STOP_EXIT_CODES)


def _instant(text: t.Any) -> _dt.datetime | None:
    try:
        when = _dt.datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo is not None else when.replace(tzinfo=_dt.timezone.utc)


def built_nobody(outcome: t.Mapping[str, t.Any] | None, last: canonical.LastBuild) -> bool:
    """Whether the store's unfinished build is one that holds nobody, as a run that wrote nobody left it. **Pure.**

    ``outcome`` is the last table run's (:func:`wrote_nobody`), and the store's last recorded build (``last``,
    ``canonical.last_build``) stopped and was open when that run ended: its record began no later than the outcome's
    ``finished_utc``, so the run either began it or resumed it. A run that wrote nobody and left the tables
    unfinished found nobody written before it either (``io.batch_run`` finishes the tables when an earlier run of the
    build wrote someone), so the build holds nobody, and resuming it would leave every participant out again: the
    tab builds again from the form instead (:func:`action_for`). A build begun after the run ended (from a terminal,
    say) is not judged by its outcome.
    """
    if not wrote_nobody(outcome) or last.state != canonical.BUILD_STOPPED:
        return False
    opened, ended = _instant(last.started_utc), _instant(outcome.get("finished_utc"))
    return opened is not None and ended is not None and opened <= ended


def recorded_during(runner: str, started_utc: t.Any, outcome: t.Mapping[str, t.Any] | None,
                    last: canonical.LastBuild) -> bool:
    """Whether a run of ``runner`` recorded the store's last build as finished: a run of a step that builds the
    tables (:data:`BUILD_RUNNERS`) that found them complete (exit 3), during which the record was closed, between
    ``started_utc`` and the outcome's ``finished_utc``. **Pure.**

    A build's runner that finds its tables complete records their stopped build as finished
    (``canonical.close_written_build``) and exits 3, as it does when nothing is left to do; the record's
    ``finished_utc`` falling within that run tells the two apart. Read to the second, as every one of the three
    times is written.
    """
    if (runner not in BUILD_RUNNERS or not outcome or outcome.get("exit_code") != _entry.EXIT_ALREADY_COMPLETE
            or last.state != canonical.BUILD_FINISHED):
        return False
    opened, closed, ended = (_instant(started_utc), _instant((last.record or {}).get("finished_utc")),
                             _instant(outcome.get("finished_utc")))
    if opened is None or closed is None or ended is None:
        return False
    return opened.replace(microsecond=0) <= closed <= ended


def left_open_by(runner: str, outcome: t.Mapping[str, t.Any] | None, last: canonical.LastBuild) -> bool:
    """Whether a run of ``runner``, a step that builds the tables (:data:`BUILD_RUNNERS`), found them complete (exit
    3) and left the store's stopped build recorded as unfinished: the build began no later than the run ended.
    **Pure.**

    What the run printed says why; a build begun after the run ended is not judged by it.
    """
    if (runner not in BUILD_RUNNERS or not outcome or outcome.get("exit_code") != _entry.EXIT_ALREADY_COMPLETE
            or last.state != canonical.BUILD_STOPPED):
        return False
    opened, ended = _instant(last.started_utc), _instant(outcome.get("finished_utc"))
    return opened is not None and ended is not None and opened <= ended


#: What the last-run panel says of a run that recorded its build as finished (:func:`recorded_during`).
BUILD_RECORDED_WORDS: str = ("Done. The build that wrote these tables is now recorded as finished, and no table "
                             "changed. Look at them on the **Explore** tab.")

#: What the last-run panel says of a run that found the tables complete and left their stopped build recorded as
#: unfinished (:func:`left_open_by`): what it printed, shown below the words, says why. Not the summary above, which
#: reads what the build's own command would do now (:func:`stopped_next`): the run may have been another command,
#: and the summary checks software by version only.
LEFT_OPEN_WORDS: str = ("the tables were already complete, but their build is still recorded as unfinished. What "
                        "the run printed, below, says why.")


#: How the participants made without a sensor are said to be missing it (``canonical.WITHOUT_SENSOR_GROUPS``).
WITHOUT_SENSOR_GROUP_WORDS: dict[str, str] = {canonical.IN_EVERY_SESSION: "every session",
                                              canonical.IN_SOME_SESSIONS: "some sessions"}


@dataclasses.dataclass(frozen=True)
class WithoutSensors:
    """The participants a build made without a sensor, as the tab lists them after it (:func:`without_sensors`).

    Attributes
    ----------
    title : str
        How many participants, in a sentence.
    caption : str
        What it means for their tables, and where each participant's sessions are named.
    rows : tuple of dict
        One row a participant and sensor: ``Participant``, ``Sensor`` (the sensor's words on the form,
        ``CHOICE_WORDS["sensors"]``) and ``Missing in`` (:data:`WITHOUT_SENSOR_GROUP_WORDS`).
    """

    title: str
    caption: str
    rows: tuple[dict[str, str], ...]


def without_sensors_words(recorded: t.Mapping[str, t.Mapping[str, t.Sequence[str]]]) -> WithoutSensors | None:
    """The participants made without a sensor, from what the build record keeps of them, in words. **Pure.**

    ``recorded`` is ``canonical.recorded_without_sensors``'s ``{sensor: {group: [participant_id, ...]}}``. ``None``
    when it names nobody: every participant built had every sensor asked for in every session.
    """
    sensors = CHOICE_WORDS["sensors"]
    rows = tuple(
        {"Participant": str(participant), "Sensor": sensors.get(sensor, sensor),
         "Missing in": WITHOUT_SENSOR_GROUP_WORDS[group]}
        for sensor, groups in recorded.items()
        for group in canonical.WITHOUT_SENSOR_GROUPS
        for participant in (groups or {}).get(group) or ()
    )
    if not rows:
        return None
    n = len({row["Participant"] for row in rows})
    return WithoutSensors(
        title=(f"{plural(n, 'participant')} {'was' if n == 1 else 'were'} built without a sensor in some or all of "
               "their sessions"),
        caption=("As the folder's latest build record lists them. Their tables hold every other signal; the "
                 "missing sensor's columns are empty for the sessions that lacked it. Each participant's quality "
                 "record, on the **Explore** tab under **Quality checks**, names those sessions and says why: no "
                 "file, no samples, or no block long enough."),
        rows=rows,
    )


def without_sensors(root: paths.StorePath, *,
                    filesystem: "pyarrow.fs.FileSystem | None" = None) -> WithoutSensors | None:
    """The participants the folder's latest build made without a sensor, from its build record, in words.

    Read from the record's ``participants_without_sensors`` (``canonical.recorded_without_sensors``), which a
    resumed build keeps across its runs, so the list covers the whole build. The record is the folder's latest,
    which may be a build run after the tab's own last run (from a terminal, say); the caption says whose list it
    is. ``None`` when it names nobody, when
    the build never recorded it (a build begun before the key existed, or one that does not run through
    ``io/batch_run``), or when the record cannot be read: the tab says nothing more then.
    """
    try:
        recorded = canonical.recorded_without_sensors(root, filesystem=filesystem)
    except (ValueError, OSError):
        return None
    return without_sensors_words(recorded)


# --------------------------------------------------------------------------
# The action
# --------------------------------------------------------------------------

ACTION_BUILD = "build"
ACTION_RESUME = "resume"
ACTION_FINISH = "finish"
ACTION_REBUILD = "rebuild"
ACTION_BUILD_AGAIN = "build again"
#: A stopped build whose own command would record it as finished (:func:`stopped_next`): that command again, without
#: ``--overwrite`` (:func:`resume_argv`), which computes nothing.
ACTION_RECORD_FINISHED = "record finished"
#: A stopped build whose own command would leave it unfinished until its coverage table is derived
#: (``canonical.OPEN_DERIVE``): the same command, offered once that is done (:data:`COVERAGE_STEP`).
ACTION_DERIVE_FIRST = "derive first"
ACTION_MONITOR = "monitor"


@dataclasses.dataclass(frozen=True)
class Action:
    """What the pane offers for a store in a given state.

    ``overwrite`` says whether launching it passes ``--overwrite``;
    ``reuses_settings`` whether it must repeat the settings of the run that
    started the store (a resume must, or it would blend two configurations).
    """

    kind: str
    button: str | None
    overwrite: bool
    reuses_settings: bool


def action_for(state: str, *, live: bool, build_button: str = "Build tables", stopped: bool = False,
               nobody: bool = False, rerun: StoppedNext | None = None) -> Action:
    """The one action offered for a store in ``state``.

    A live run on the dataset means monitoring only, whatever the state.
    ``stopped`` is a last recorded build that stopped (``canonical.last_build``,
    :data:`canonical.BUILD_STOPPED`), and ``rerun`` what its own command would do
    run again without ``--overwrite`` (:func:`stopped_next`). Where it would build,
    it is resumed with its own settings (:func:`resume_argv`), never built afresh
    from the form's, which would drop the participants it was started for
    (:data:`ACTION_FINISH` where a table is stale: a rebuild stopped part-way).
    Where it would record the build as finished, that is the action
    (:data:`ACTION_RECORD_FINISHED`): its own command again, without
    ``--overwrite``, which computes nothing (``canonical.close_written_build``).
    Where it would leave the record open, the action is what removes the reason
    (``canonical.StaysOpen``): a rebuild (:data:`ACTION_REBUILD`), the coverage
    table derived first (:data:`ACTION_DERIVE_FIRST`). Without ``rerun`` (a record
    that does not say which tables its build writes), from the tables' states:
    resumed, or rebuilt where every table reads as finished, since nothing tells
    them from an earlier build's. ``nobody`` is a
    stopped build that went through every participant and wrote none
    (:func:`built_nobody`): a resume replays its own settings and would leave
    them all out again (the command starts such a build afresh,
    ``canonical.holds_nobody``, but with the settings it is given), so the
    form's settings build the tables again, starting over (``--overwrite``) from
    what it left (:data:`ACTION_BUILD_AGAIN`); nothing of value is replaced, so
    no confirmation is asked.
    """
    if live:
        return Action(ACTION_MONITOR, None, False, False)
    if nobody and state in (STORE_ABSENT, STORE_PARTIAL):
        return Action(ACTION_BUILD_AGAIN, "Build again", True, False)
    if state not in (STORE_ABSENT, STORE_PARTIAL, STORE_STALE, STORE_COMPLETE):
        raise ValueError(f"unknown store state {state!r}")
    if stopped and rerun is not None:
        if rerun.resumes:
            if state == STORE_STALE:
                return Action(ACTION_FINISH, "Finish the rebuild", False, True)
            return Action(ACTION_RESUME, "Resume", False, True)
        if rerun.stays_open is None:
            return Action(ACTION_RECORD_FINISHED, "Record the build as finished", False, True)
        if rerun.stays_open.kind == canonical.OPEN_DERIVE:
            return Action(ACTION_DERIVE_FIRST, "Record the build as finished", False, True)
        return Action(ACTION_REBUILD, "Rebuild…", True, False)
    if state == STORE_ABSENT:
        if stopped:
            return Action(ACTION_RESUME, "Resume", False, True)
        return Action(ACTION_BUILD, build_button, False, False)
    if state == STORE_PARTIAL:
        return Action(ACTION_RESUME, "Resume", False, True)
    if state == STORE_STALE:
        return Action(ACTION_FINISH, "Finish the rebuild", False, True)
    return Action(ACTION_REBUILD, "Rebuild…", True, False)


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------

#: The table progress is counted on. Every runner writes it in every batch,
#: and it has one resolution, so its shard index is unambiguous.
PROGRESS_TABLE: str = "daily"


@dataclasses.dataclass(frozen=True)
class Progress:
    """Batches written out of batches planned, read off the store."""

    n_done: int
    n_total: int

    @property
    def fraction(self) -> float:
        return self.n_done / self.n_total if self.n_total else 0.0


def progress(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> Progress | None:
    """How many of the planned batches are written, or ``None`` if there is no plan yet.

    The plan is the shard index a batched runner writes with its first batch,
    so before the first batch lands -- and after a local store has been folded
    back into single files -- there is nothing to count, and this says so
    rather than reporting 0 of 0.
    """
    try:
        index = canonical.read_shard_index(root, PROGRESS_TABLE, filesystem=filesystem)
    except (ValueError, OSError):
        return None
    if index is None or index.empty:
        return None
    total = int(index["shard_idx"].nunique())
    try:
        pending = canonical.pending_canonical_shards(
            root, PROGRESS_TABLE, shard_index=index, filesystem=filesystem
        )
    except (ValueError, OSError):
        return None
    return Progress(n_done=total - len(pending), n_total=total)


#: Batches a run must finish before its pace is extrapolated. One batch is
#: noise: the first often carries set-up the rest do not.
ETA_MIN_BATCHES: int = 2


def time_left(
    *,
    started: _dt.datetime,
    now: _dt.datetime,
    done_at_start: int,
    done: int,
    total: int,
    estimate_s: float | None = None,
) -> _dt.timedelta | None:
    """This run's pace extrapolated to the batches left, or ``None`` too early to say.

    Counted over the batches *this run* wrote: a resumed run's earlier batches
    took no time in it, and counting them would promise an ending far too soon.
    Until :data:`ETA_MIN_BATCHES` are written, the up-front estimate of the whole
    build (``estimate_s``, from ``build_estimate.estimate_build``) stands in: its
    share for the batches this run has to write, less the time spent so far.
    Once that has run out, or with no estimate, it is too early to say.
    """
    written = done - done_at_start
    if done >= total:
        return None
    if written >= ETA_MIN_BATCHES:
        per_batch = (now - started) / written
        return per_batch * (total - done)
    if estimate_s is None or total <= 0:
        return None
    left = _dt.timedelta(seconds=estimate_s * (total - done_at_start) / total) - (now - started)
    return left if left > _dt.timedelta(0) else None


#: What the live line says before the store counts a batch. The plan of the
#: batches is written with the first one (:func:`progress`), so a build of one
#: batch says this until its tables are finished.
FIRST_BATCH_WORDS: str = "Preparing: the first batch has not been written yet."

#: Why a build can outlast its up-front estimate, said once it has: the estimate
#: is for the fast computer it was timed on (``build_estimate.MEASURED_ON``).
OVER_ESTIMATE_CAUSE: str = ("as it can on a slower computer than the one timed, on battery or with other "
                            "programs running")


def live_progress_words(
    *,
    progress: Progress | None,
    started: _dt.datetime | None,
    now: _dt.datetime,
    done_at_start: int,
    estimate_s: float | None,
) -> str:
    """The live line of a build: the batches written and the time it will take, as far as that is known. **Pure.**

    Before the store counts a batch (``progress`` ``None``): :data:`FIRST_BATCH_WORDS`, then the up-front
    estimate of the whole build (``estimate_s``) while the run is within it, and that it is taking longer once it
    has run past it. A build of one batch never measures its own pace, so this is what it says throughout.

    With batches counted: how many of how many, when this run started (``started``, on the computer's clock) and
    the time left (:func:`time_left`). Where the estimate stood in for the pace (fewer than
    :data:`ETA_MIN_BATCHES` written by this run) and has run out, that it is taking longer than the estimate. With
    every batch written, or no estimate and no pace yet, no time is said: nothing true is known.

    ``started`` is ``None`` for a run this app did not start, which has no record of when it started, and so no
    time is said for it either.
    """
    from riseup.viz.views import build_estimate

    over = f"longer than the estimate of {build_estimate.duration_words(estimate_s or 0)}, {OVER_ESTIMATE_CAUSE}"
    if progress is None:
        if estimate_s is None or started is None:
            return FIRST_BATCH_WORDS
        if now - started <= _dt.timedelta(seconds=estimate_s):
            return f"{FIRST_BATCH_WORDS} The whole build should take {build_estimate.duration_words(estimate_s)}."
        return f"{FIRST_BATCH_WORDS} It is taking {over}."
    text = f"{progress.n_done} of {progress.n_total} batches"
    if started is None:
        return text
    text += f" · started {started.astimezone():%H:%M}"
    left = time_left(started=started, now=now, done_at_start=done_at_start, done=progress.n_done,
                     total=progress.n_total, estimate_s=estimate_s)
    if left is not None:
        return f"{text} · {build_estimate.duration_words(left.total_seconds())} left"
    pace_measured = progress.n_done - done_at_start >= ETA_MIN_BATCHES
    if estimate_s is not None and not pace_measured and progress.n_done < progress.n_total:
        return f"{text} · taking {over}"
    return text


# --------------------------------------------------------------------------
# Which days hold data: deriving the coverage table
# --------------------------------------------------------------------------

#: The runner that derives a finished store's coverage table from its epochs
#: (:attr:`StoreSummary.needs_coverage`). It belongs to no pathway: it reads
#: the tables, never the recordings, so it is offered whichever built them.
COVERAGE_RUNNER: str = canonical.COVERAGE_RUNNER

#: How the tab names that step and its button.
COVERAGE_STEP: Step = Step(COVERAGE_RUNNER, "Add which days hold data", "Add which days hold data")

#: The runners the Canonical tables pane launches, and so the only runs it reports (how the last one ended, and the
#: previous ones): every pathway's steps and :data:`COVERAGE_RUNNER`, derived from :data:`PATHWAYS` so that a new
#: pathway's runner joins it. A label file, a split, an experiment or a comparison run on the same dataset is
#: reported on the tab that started it, never as a build; the Features pane reports its own (:data:`FEATURES_RUNNER`).
TABLES_RUNNERS: frozenset[str] = frozenset(
    {step.runner for pathway in PATHWAYS.values() for step in pathway.steps} | {COVERAGE_RUNNER})

#: The runners that build the tables, each pathway's last step but the user's own tables': those that record a
#: stopped build as finished where they find its tables complete (``canonical.close_written_build``,
#: :func:`left_open_by`).
BUILD_RUNNERS: frozenset[str] = frozenset(
    pathway.steps[-1].runner for key, pathway in PATHWAYS.items() if key != OWN_TABLES)


@dataclasses.dataclass(frozen=True)
class CoverageCost:
    """What deriving the missing coverage reads, and whether the budget allows it.

    ``refusal`` is the budget's own message when the read is over it (or could
    not be priced): the pane never launches such a read, and shows the command
    instead. ``chunked`` says whether the epochs are in shards, so the read can
    be split with ``--shards``; a single file cannot be.
    """

    n_bytes: int | None
    refusal: str | None
    chunked: bool


def coverage_argv(root: paths.StorePath) -> list[str]:
    """The runner's arguments that derive every missing coverage file.

    ``canonical.derive_coverage_argv``, the arguments of the command every
    message names (``canonical.derive_coverage_command``), so the button runs
    exactly what the messages tell a user to type.
    """
    return canonical.derive_coverage_argv(root)


def coverage_cost(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> CoverageCost:
    """Price deriving the missing coverage as ``riseup.run.coverage --apply`` does, before launching it.

    The same plan and price the runner computes, from listings and parquet
    footers only (``canonical.plan_coverage``, ``canonical.coverage_source_bytes``),
    over every resolution the store holds. A store that cannot be priced is
    refused, as the runner refuses it.
    """
    from riseup.preprocessing.io import budget

    n_bytes: int | None = 0
    chunked = False
    try:
        fmt = canonical.resolve_format(root, None, filesystem)
        for length in canonical.available_epoch_lengths(root, filesystem=filesystem):
            tasks = canonical.plan_coverage(root, epoch_length_s=length, filesystem=filesystem)
            chunked = chunked or any(task.shard_idx is not None for task in tasks)
            n_bytes += canonical.coverage_source_bytes(tasks, tabular_format=fmt, filesystem=filesystem)
    except (ValueError, OSError):
        n_bytes = None
    return CoverageCost(n_bytes, budget.refusal(n_bytes, force=False, hint="", root=root), chunked)


def coverage_progress(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> Progress | None:
    """Coverage files written out of those the epochs call for, or ``None`` with no plan to count.

    One coverage shard per epochs shard, at every resolution, off the epochs'
    own shard index. A single-file store has nothing to count: its one file
    appears when the run ends.
    """
    n_done = n_total = 0
    try:
        for length in canonical.available_epoch_lengths(root, filesystem=filesystem):
            index = canonical.read_shard_index(root, "epochs", epoch_length_s=length, filesystem=filesystem)
            if index is None or index.empty:
                continue
            pending = canonical.pending_canonical_shards(
                root, "coverage", shard_index=index, epoch_length_s=length, filesystem=filesystem
            )
            total = int(index["shard_idx"].nunique())
            n_total += total
            n_done += total - len(pending)
    except (ValueError, OSError):
        return None
    return Progress(n_done=n_done, n_total=n_total) if n_total else None


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Guide:
    """A setting in a clinical researcher's words, and where to read more.

    Attributes
    ----------
    label : str
        The control's label, in sentence case.
    plain : str
        What it does, when to change it, and what changing it changes.
    docs : str or None
        The docs page (and section, ``page.md#anchor``) that explains it.
    automatic : str or None
        For a setting whose default is worked out per run (``None``): what
        "Automatic" means, in words.
    """

    label: str
    plain: str
    docs: str | None
    automatic: str | None = None


#: The pages of the documentation site the settings send a reader to (``viz.docs``).
_ACC = "user-guide/sensors/accelerometer.md"
_TEMP = "user-guide/sensors/temperature.md"
_EDA = "user-guide/sensors/skin-conductance.md"
_BVP = "user-guide/sensors/pulse.md"
_TABLES = "user-guide/tables/canonical-tables.md"
_E4 = "user-guide/devices/e4.md"
_EPLUS = "user-guide/devices/eplus.md"
_PREPROCESSING = "user-guide/preprocessing.md"
_FEATURES = "user-guide/features.md"
_WINDOWING = "reference/commands/windowing.md"
#: How much longer than a skin conductance gap tolerance a gap must be to count as a hole
#: (``timebase.GAP_TOLERANCE_MARGIN``), as the guide says it.
_GAP_MARGIN = f"{timebase.GAP_TOLERANCE_MARGIN * 100:g} %"

#: Words for every setting the Canonical tables pane shows, keyed by the
#: option's ``dest``; :data:`RUNNER_GUIDE` holds the few that differ by
#: runner. Written for a clinical researcher who does not code, and checked
#: against the code that reads each value. A test holds every build runner's
#: shown settings to an entry here, so no parser help reaches the page.
SETTINGS_GUIDE: dict[str, Guide] = {
    # --- what the pane asks first ---
    "sensors": Guide(
        "Signals to process",
        "Movement is always processed: it sets the time grid, wear and sleep. Electrodermal "
        "activity (EDA, the skin's conductance) and blood volume pulse (BVP, the wrist's optical "
        "pulse wave, which gives the pulse rate) are optional, and need the `e4` extra. Leaving "
        "both out makes a build many times faster; their columns are then empty, and the quality "
        "report says which signals were processed.",
        _PREPROCESSING + "#which-methods-do-the-work",
    ),
    "epoch_length_s": Guide(
        "Epoch length (seconds)",
        "The time step the movement signal is summarised into: each row of the main epochs table "
        "covers one epoch. 60 seconds is the usual choice; shorter epochs keep more detail and "
        "make larger tables.",
        _ACC + "#movement-in-each-epoch",
    ),
    "aggregate_to": Guide(
        "Also build a coarser table",
        "A second epochs table made by summarising the main one into longer steps, for example "
        "hours, so it lines up with hourly data from other devices. Movement, pulse rate and skin "
        "conductance are averaged over the minutes the device was worn, a step counts as worn at "
        "the worn share for a valid hour, and the table records how many minutes were worn. So an "
        "hourly table gives the circadian features the same hourly values as the main one. It must "
        "be longer than the epoch.",
        _TABLES + "#the-table-at-a-longer-epoch",
    ),
    # --- who to process ---
    "participants": Guide(
        "Only these participants",
        "Leave empty to process everyone. Use the participant ids (for Axivity recordings, the names of the "
        "participants' folders), separated by spaces, not session or visit codes. A rebuild with names replaces "
        "the whole dataset's tables with just these people.",
        None,
        automatic="everyone",
    ),
    "min_session_hours": Guide(
        "Shortest recording to include (hours)",
        "Sessions shorter than this are left out, and a participant with none left is not "
        "processed. 6 hours is the shortest day the sleep detector analyses: a shorter session "
        "would be kept with its movement data and no sleep detected. 0 includes every session.",
        _E4 + "#which-recordings-are-processed",
    ),
    "min_block_s": Guide(
        "Shortest block of data to keep (seconds)",
        "EmbracePlus stores each signal in blocks of about 30 minutes and writes a few very short "
        "blocks when it switches off. Blocks shorter than this are dropped from every signal and "
        "counted in the quality report. Choose a value well below 30 minutes.",
        _EPLUS + "#which-recordings-are-processed",
    ),
    "gap_hours": Guide(
        "Gap that starts a new recording period (hours)",
        "When one device's files stop for longer than this, what follows is treated as a "
        "separate recording period. There is no neutral value: choose it from how your study "
        "handed out and collected devices. Changing it means indexing again and rebuilding the "
        "tables.",
        _EPLUS + "#how-recordings-become-sessions",
    ),
    "join_tolerance_days": Guide(
        "How far a visit may be from its recording (days)",
        "Each recording period is matched to the nearest visit in your participants file with "
        "the same code and device, within this many days; 0 means the visit date must fall inside "
        "the period. A period with no visit in range, or with two equally near visits by "
        "different people, is not used.",
        _EPLUS + "#how-recordings-become-sessions",
    ),
    # --- movement and wear ---
    "calibration_min_hours": Guide(
        "Calibration's first stretch of recording (hours)",
        "The movement sensor is recalibrated from still periods in the recording, starting with "
        "this many hours of data from the start of each recording. The value is rounded up to a whole "
        "multiple of 12 hours, and 12 is the least. The default of 72 is the method's. A recording "
        "holding less than this is fitted on all of it if it holds at least 12 hours, as most "
        "Empatica recordings of about two days do; one holding less than 12 hours is used "
        "uncalibrated. "
        "When no stretch gives a fit that meets the method's target, the last fit, on the whole recording, is "
        "applied if it did not make the error worse, and not applied if it did; the quality report says which. "
        "On Empatica devices the fit leaves out temperature, which they measure on the skin rather "
        "than in the sensor. It changes the movement values.",
        _ACC + "#calibration",
    ),
    # Fixed by the method: a build records them (calibration.BUILD_SETTINGS) and no control sets them.
    "calibration_gravity_band_g": Guide(
        "Size of a still reading for the calibration to use it (g)",
        "A sensor at rest reads gravity, 1 g. The calibration leaves out still periods that read far from it.",
        _ACC + "#calibration",
    ),
    "calibration_max_gain_difference": Guide(
        "Furthest from 1 a calibration fit's scale may be",
        "A fit that would change an axis's scale by more than this is not applied.",
        _ACC + "#calibration",
    ),
    "calibration_min_fit_hours": Guide(
        "Least data a calibration is fitted on (hours)",
        "A recording holding less than this is used uncalibrated. One holding at least this, but less "
        "than the calibration's first stretch, is fitted on all of it.",
        _ACC + "#calibration",
    ),
    "calibration_apply_fit_above_target": Guide(
        "Apply a last calibration fit that missed its target",
        "A calibration fit meets its target when it brings the still periods' error below 0.01 g and below "
        "where it started. When no stretch of a recording gives one, the last fit, on the whole recording, is "
        "applied if it did not make the error worse, as the method does, and the quality report marks it as "
        "missing its target.",
        _ACC + "#calibration",
    ),
    # Recorded by a build from its device (run._entry.device_settings); no control sets them.
    "device": Guide(
        "Device",
        "The device the recordings come from, as the adapter that read them names it.",
        _PREPROCESSING + "#research-grade-devices",
    ),
    "temp_avg_range_c": Guide(
        "Temperatures averaged into each epoch (°C)",
        "An epoch's mean temperature averages only the readings within this range: 25 to 40 °C for a sensor on "
        "the skin, 10 to 45 °C for one reading the device's own temperature.",
        _TEMP + "#how-temp_avg-is-computed",
    ),
    "min_temperature_coverage": Guide(
        "Share of an epoch's readings needed for its temperature",
        "An epoch's mean temperature is kept only if at least this share of its samples lie within the range of "
        "temperatures averaged into each epoch; otherwise it is missing.",
        _TEMP + "#how-temp_avg-is-computed",
    ),
    "raw_signal_temperature_range_c": Guide(
        "Range of the sensor-fault check (°C)",
        "The quality check counts the share of temperature readings outside this range, a sign of a faulty "
        "sensor. It changes no table.",
        _TABLES + "#the-quality-records",
    ),
    "metrics": Guide(
        "Movement measures",
        "Which movement measures each epoch gets: ENMO (movement above gravity, the usual "
        "measure) and MAD (mean amplitude deviation). One left out stays empty. MAD exists only "
        "in the main table: it cannot be summarised into the coarser one.",
        _ACC + "#movement-in-each-epoch",
    ),
    "wear_method": Guide(
        "How non-wear is detected",
        "How RISE UP decides when the device was off the wrist. Movement only (the van Hees "
        "method, with the settings of the library RISE UP uses, which differ from GGIR's) suits "
        "any device. Movement and skin temperature (DETACH, Vert et al. 2022) was built for "
        "devices that measure skin temperature; its thresholds were set on another device and "
        "have not been checked on this one. The choice changes wear, sleep and valid days.",
        _ACC + "#non-wear",
    ),
    "resample_hz": Guide(
        "Even time grid",
        "Before analysis each recording is placed on an evenly spaced clock. Automatic uses the "
        "recording's own rate; a number sets one rate for every recording; Off keeps the "
        "recorded times as they are.",
        _ACC + "#a-regular-clock",
    ),
    "wear_rule": Guide(
        "When an hour counts as worn",
        "Fitbit reports pulse rate (which it calls heart rate) and steps separately, and wear is "
        "judged from how much of each hour pulse rate covers. 'hr_coverage': an hour is worn when "
        "pulse rate covers enough of it, and an hour with no pulse-rate record is left undetermined. 'hr_or_steps': any hour "
        "with a step also counts as worn. The choice changes wear, valid hours and valid days.",
        None,
    ),
    "min_valid_fraction": Guide(
        "Pulse-rate coverage for a worn hour",
        "An hour counts as worn when pulse rate covers at least this share of it. It changes "
        "wear, valid hours and valid days, and is written into each participant's quality report.",
        "user-guide/devices/consumer.md#wear-judged-from-coverage",
        automatic="a third of the hour (20 of 60 minutes)",
    ),
    # --- sleep ---
    "day_window_base": Guide(
        "Hour a sleep-search day starts",
        "Sleep is looked for in 24-hour windows that start at this hour. Noon (12) suits people "
        "who sleep at night; choose an hour in the middle of the usual waking day. It decides "
        "which night a sleep window belongs to: a night is dated by the day its search day starts, "
        "so sleep that begins after midnight carries the previous day's date.",
        _ACC + "#each-nights-sleep-period",
    ),
    "day_window_period": Guide(
        "Length of a sleep-search day (hours)",
        "Sleep is looked for in windows of this length. It is always 24 hours: a shorter window "
        "would leave part of every day outside all windows, so RISE UP does not offer it.",
        _ACC + "#each-nights-sleep-period",
    ),
    # --- skin conductance ---
    "scr_amplitude_min_us": Guide(
        "Smallest response counted (µS)",
        "Skin conductance responses smaller than this are not counted; 0.05 µS is the usual "
        "published threshold. It changes response counts and amplitudes, and tables built with "
        "different values are not comparable.",
        _EDA + "#the-responses",
    ),
    "min_eda_coverage": Guide(
        "Valid share needed for a conductance level",
        "An epoch's average skin conductance level is reported only when at least this share of "
        "its readings passed the quality rules (0.5 is half); otherwise it is left empty.",
        _EDA + "#the-level",
    ),
    "eda_range_us": Guide(
        "Plausible skin conductance (µS)",
        "Quality rule 1 of Kleckner et al. (2018): readings outside this range are invalid. As "
        "in the paper, the rule judges the signal after its despiking filter, which smooths away "
        "one-reading spikes. The defaults are the published values.",
        _EDA + "#which-samples-can-be-trusted",
    ),
    "eda_max_slew": Guide(
        "Fastest plausible change (µS per second)",
        "Quality rule 2: readings changing faster than this are invalid, judged after the "
        "despiking filter. The default is the published value; at a wrist device's low sampling "
        "rate it rarely triggers.",
        _EDA + "#which-samples-can-be-trusted",
    ),
    "eda_temperature_range_c": Guide(
        "Skin temperature of a worn device (°C)",
        "Quality rule 3: skin conductance readings taken while skin temperature is outside this "
        "range are invalid. A session with no temperature reading skips the rule, and the "
        "quality report says so. The same range checks the movement-based wear decision against "
        "skin temperature; that check goes to the quality report and changes nothing in the "
        "tables.",
        _EDA + "#which-samples-can-be-trusted",
    ),
    "eda_dilation_s": Guide(
        "Margin around invalid readings (seconds)",
        "Quality rule 4: this many seconds either side of an invalid stretch are also treated as "
        "invalid.",
        _EDA + "#which-samples-can-be-trusted",
    ),
    "min_eda_segment_s": Guide(
        "Shortest stretch searched for responses (seconds)",
        "Responses are looked for only in unbroken valid stretches at least this long, because "
        "the filter needs time to settle. Epochs not covered get an empty response count, never "
        "a zero.",
        _EDA + "#the-responses",
    ),
    "eda_max_gap_s": Guide(
        "Longest pause treated as continuous (seconds)",
        "A pause in the recording longer than this splits the signal, so neither the quality "
        "rules' smoothing filter nor the response search ever runs across a hole. Automatic "
        "splits at any real pause. A number below one sampling interval is refused. A pause "
        f"counts as a hole only when it is more than {_GAP_MARGIN} longer than the number, which "
        "holds a clock running a little slow; a recording whose clock runs more than "
        f"{_GAP_MARGIN} slow needs a number longer than one interval. An E4 session has no "
        "pauses, so on an E4 this changes nothing.",
        _EDA + "#the-responses",
        automatic="1.5 sampling intervals",
    ),
    # --- pulse ---
    "hr_range_bpm": Guide(
        "Plausible pulse rate (beats per minute)",
        "Beat-to-beat intervals implying a pulse rate outside this range are left out, both of "
        "the average pulse rate and of night-time pulse-rate variability: one range governs "
        "both.",
        _BVP + "#the-pulse-rate-and-the-quality-of-each-epoch",
    ),
    "no_bvp_quality": Guide(
        "Skip pulse-quality scoring",
        "Skips the pulse-quality score, the slow part of pulse processing; it roughly halves a "
        "build with every signal. The pulse-quality column is then empty, and no night-time "
        "pulse-rate variability is produced while its quality check is on.",
        _BVP + "#rating-the-signals-quality",
    ),
    "prv_window_length_s": Guide(
        "Pulse-variability window (seconds)",
        "Night-time pulse-rate variability is measured in back-to-back windows of this length and "
        "averaged over the night; 300 seconds (5 minutes) is the standard short-term length. "
        "Values from different window lengths are different measures, so the length is written "
        "on each row.",
        _BVP + "#each-nights-pulse-rate-variability",
    ),
    "prv_min_window_quality": Guide(
        "Pulse quality needed for variability",
        "A window's pulse-rate variability is kept only when its average pulse-quality score "
        "(1 at best) reaches this value. Lower values keep more windows but let movement artefacts "
        "inflate the variability; 0 turns the check off. Tables built with different values are "
        "not comparable.",
        _BVP + "#each-nights-pulse-rate-variability",
    ),
    "no_prv": Guide(
        "Skip pulse-rate variability (measured only during sleep)",
        "Pulse-rate variability is measured only during sleep, in short windows inside each "
        "night's detected sleep window where the pulse is clean enough: awake, wrist movement "
        "makes it unreliable. Skipping it leaves those columns of the nightly table empty and "
        "saves almost no time; use it only to check the rest of the processing.",
        _BVP + "#each-nights-pulse-rate-variability",
    ),
    # --- valid hours and days ---
    "min_wear_fraction_per_hour": Guide(
        "Worn share for a valid hour",
        "An hour counts as valid when at least this share of it was worn (0.5 is half the hour). "
        "It decides the valid hours in the daily table and which hours the circadian features use, "
        "and it is the share that makes a step of the coarser table count as worn.",
        _TABLES + "#the-daily-table",
    ),
    "min_valid_hours_per_day": Guide(
        "Hours worn for a valid day",
        "A day counts as valid when the device was worn for at least this many hours in it, "
        "adding up every worn minute; 16 is GGIR's usual criterion for a watch worn day and "
        "night, and 10 the usual one when it is worn only while awake. Days with less are kept "
        "and marked not valid.",
        _TABLES + "#the-daily-table",
    ),
    # --- labels on the tables ---
    "source": Guide(
        "Source label",
        "A short label on every row naming the study and the device. Change it only to correct "
        "that label: values are compared only within one source.",
        _TABLES + "#every-row-says-where-it-came-from-source",
        automatic="the study acronym and the device model",
    ),
    "dataset_acronym": Guide(
        "Study acronym",
        "The study name written into every row's source label. Keep it equal to the Acronym in "
        "dataset_description.json; RISE UP does not check that they agree.",
        _TABLES + "#every-row-says-where-it-came-from-source",
    ),
    # --- running the build ---
    "batch_size": Guide(
        "Participants per batch",
        "How many participants are processed before their results are saved. A stopped build "
        "resumes from the last saved batch, so a smaller number loses less work; the values in "
        "the tables are the same whatever you choose. A resume must use the number the build "
        "started with.",
        None,
    ),
    # Set by the effort level (views.effort), never a box: the words say it where a build's settings are listed.
    "workers": Guide(
        "Worked on at once",
        "How many participants (files, when indexing) were processed at the same time, set by the Effort level. "
        "It changes only the speed: the tables are the same whatever it is.",
        None,
    ),
    "no_qc": Guide(
        "Skip quality reports",
        "Skips writing a quality report for each participant. The tables are the same, but the "
        "report is the only record of the wear threshold used, so leave this off.",
        None,
    ),
}

#: Where a runner's setting means something its shared entry does not say.
RUNNER_GUIDE: dict[str, dict[str, Guide]] = {
    "axivity": {
        "wear_method": Guide(
            "How non-wear is detected",
            "How RISE UP decides when the device was off the wrist. Movement only (the van Hees "
            "method, with the settings of the library RISE UP uses, which differ from GGIR's) "
            "suits any device. Movement and temperature (DETACH, Vert et al. 2022) was "
            "built for devices that measure skin temperature; an Axivity reports its own "
            "temperature instead, and DETACH can misjudge wear on such recordings. The choice "
            "changes wear, sleep and valid days.",
            _ACC + "#non-wear",
        ),
        "calibration_min_hours": Guide(
            "Calibration's first stretch of recording (hours)",
            "The movement sensor is recalibrated from still periods in the recording, starting with "
            "this many hours of data from the start of each recording. The value is rounded up to a whole "
            "multiple of 12 hours, and 12 is the least. The default of 72 is the method's. A "
            "recording holding less than this is fitted on all of it if it holds at least 12 hours; "
            "one holding less than 12 hours is used uncalibrated. "
            "When no stretch gives a fit that meets the method's target, the last fit, on the whole recording, "
            "is applied if it did not make the error worse, and not applied if it did; the quality report says "
            "which. On the Axivity the fit also corrects for temperature, which it measures in the sensor. It "
            "changes the movement values.",
            _ACC + "#calibration",
        ),
    },
    "e4": {
        "resample_hz": Guide(
            "Even time grid",
            "Before analysis each recording is placed on an evenly spaced clock. An E4's "
            "recorded times are already evenly spaced at its own rate, so Automatic keeps them, "
            "dropping only a sample with an empty cell; a number sets one rate for every "
            "recording; Off skips the step.",
            _ACC + "#a-regular-clock",
        ),
    },
    "eplus": {
        "min_session_hours": Guide(
            "Shortest recording period to include (hours)",
            "Recording periods shorter than this, from the index's measured duration, are left "
            "out. 6 hours is the shortest day the sleep detector analyses: a shorter period would "
            "be kept with its movement data and no sleep detected. 0 includes every period.",
            _EPLUS + "#which-recordings-are-processed",
        ),
        "resample_hz": Guide(
            "Even time grid",
            "Before analysis each recording period is placed on an evenly spaced clock. Automatic "
            "uses the period's own rate, measured from its blocks (32 or 64 Hz); this step also "
            "resolves the small overlaps where blocks meet. A number sets one rate for every "
            "period; Off skips the step.",
            _ACC + "#a-regular-clock",
        ),
        "eda_max_gap_s": Guide(
            "Longest pause treated as continuous (seconds)",
            "A pause in the recording longer than this splits the signal, so neither the quality "
            "rules' smoothing filter nor the response search ever runs across a hole. Automatic "
            "splits at any real pause. It matters here: an EmbracePlus recording period is "
            "stitched together from many blocks. A number below one sampling interval is refused. "
            f"A pause counts as a hole only when it is more than {_GAP_MARGIN} longer than the "
            "number, which holds a band whose clock runs a little slow; a recording whose clock "
            f"runs more than {_GAP_MARGIN} slow needs a number longer than one interval.",
            _EDA + "#the-responses",
            automatic="1.5 sampling intervals",
        ),
    },
    **({"aou": {
        "batch_size": Guide(
            "Participants per batch",
            "How many participants are processed and saved at once, which sets how much memory "
            "the run needs: the default suits most machines, and much larger batches can run "
            "out of memory. A stopped run resumes from the last saved batch with the same number; "
            "the values in the tables do not depend on it.",
            None,
        ),
    }} if AOU_INSTALLED else {}),
    "windowing": {
        "no_respect_sessions": Guide(
            "Let a window run from one session into the next",
            "A session is one period a device was worn, such as one study visit. By default a "
            "window stays inside one session, even when the next follows with no day between: "
            "two deployments are still two deployments. A dataset whose description says devices "
            "were issued and returned (episodic) refuses this.",
            _FEATURES + "#windows",
        ),
        "batch_size": Guide(
            "Participants per batch",
            "How many participants are computed and saved at once. A stopped run resumes from the "
            "last saved batch; the features are the same whatever you choose. A resume must use the "
            "number the run started with. Not used with a "
            "split, whose run reads the tables one part at a time.",
            _WINDOWING + "#running-in-parts",
        ),
        "split": Guide(
            "Only one set of a split",
            "Computes the features for one set of a frozen split rather than for everyone. "
            "The set is part of the feature set's "
            "name, so it sits beside a feature set of the whole dataset with the same settings.",
            _WINDOWING + "#who-is-computed",
        ),
        "split_set": Guide(
            "Which set",
            "The set of the split to compute. Every study designed here reads only the set "
            "*Held out from pre-training*, and a split drawn on Study design puts everyone in it.",
            _WINDOWING + "#who-is-computed",
        ),
        "shards": Guide(
            "Compute in chunks",
            "Each run computes only part of the dataset, so a very large one can be done in "
            "chunks that each stay under the read budget. The feature set is complete once every "
            "chunk is done, whichever run did it.",
            _WINDOWING + "#running-in-parts",
        ),
        "byte_budget_gib": Guide(
            "Read budget (GiB)",
            "The most a run may read before it refuses: a guard for a platform that monitors "
            "data transfer.",
            _WINDOWING + "#large-reads",
        ),
    },
}


def guide_for(runner: str, dest: str) -> Guide | None:
    """The words for ``runner``'s setting ``dest``: its runner's own, else the shared entry."""
    return RUNNER_GUIDE.get(runner, {}).get(dest) or SETTINGS_GUIDE.get(dest)


#: Where the pane sends a reader for how the preprocessing works: each step's
#: method, its library and its reference, with the page of each signal, and the
#: paragraph to adapt for a paper's methods section that ends the accelerometer's
#: page (every signal's page ends with its own).
METHODS_PAGE: str = _PREPROCESSING + "#which-methods-do-the-work"
REPORTING_PAGE: str = _ACC + "#for-your-methods-section"

#: The advanced settings' sections, in the order the work happens.
SECTION_PEOPLE = "Who to process"
SECTION_MOVEMENT = "Movement and wear"
SECTION_SLEEP = "Sleep"
SECTION_EDA = "Electrodermal activity (EDA) – skin conductance"
SECTION_PULSE = "Blood volume pulse (BVP) – pulse rate"
SECTION_VALIDITY = "Valid hours and days"
SECTION_LABELS = "Labels on the tables"
SECTION_RUNNING = "Running the build"
SECTION_OTHER = "Other settings"
SECTIONS: tuple[str, ...] = (
    SECTION_PEOPLE, SECTION_MOVEMENT, SECTION_SLEEP, SECTION_EDA, SECTION_PULSE,
    SECTION_VALIDITY, SECTION_LABELS, SECTION_RUNNING, SECTION_OTHER,
)

#: Which section each advanced setting is shown in. A setting in none is
#: shown under :data:`SECTION_OTHER`; a test holds every build runner's
#: advanced settings to a named section.
SETTING_SECTIONS: dict[str, str] = {
    **dict.fromkeys(("participants", "min_session_hours"), SECTION_PEOPLE),
    **dict.fromkeys(("calibration_min_hours", "calibration_gravity_band_g",
                     "calibration_max_gain_difference", "calibration_min_fit_hours",
                     "calibration_apply_fit_above_target", "metrics",
                     "wear_method", "resample_hz",
                     "min_valid_fraction", "temp_avg_range_c", "min_temperature_coverage",
                     "raw_signal_temperature_range_c"), SECTION_MOVEMENT),
    **dict.fromkeys(("day_window_base", "day_window_period"), SECTION_SLEEP),
    **dict.fromkeys(("scr_amplitude_min_us", "min_eda_coverage", "eda_range_us", "eda_max_slew",
                     "eda_temperature_range_c", "eda_dilation_s", "min_eda_segment_s",
                     "eda_max_gap_s"), SECTION_EDA),
    **dict.fromkeys(("hr_range_bpm", "no_bvp_quality", "prv_window_length_s",
                     "prv_min_window_quality", "no_prv"), SECTION_PULSE),
    **dict.fromkeys(("min_wear_fraction_per_hour", "min_valid_hours_per_day"), SECTION_VALIDITY),
    **dict.fromkeys(("source", "dataset_acronym"), SECTION_LABELS),
    **dict.fromkeys(("batch_size", "workers", "no_qc"), SECTION_RUNNING),
}

#: The page that explains a section as a whole, linked under its heading.
SECTION_DOCS: dict[str, str] = {
    SECTION_MOVEMENT: _ACC,
    SECTION_SLEEP: _ACC + "#each-nights-sleep-period",
    SECTION_EDA: _EDA,
    SECTION_PULSE: _BVP,
    SECTION_VALIDITY: _TABLES + "#the-daily-table",
}

#: The sensor a section's settings act on: when it is not processed, the
#: section says so rather than offering settings that change nothing.
SECTION_SENSOR: dict[str, str] = {SECTION_EDA: "eda", SECTION_PULSE: "bvp"}

#: Options the pane shows beside the undefaulted ones, per runner, above the
#: advanced sections. A build's operational settings (batch size) are not
#: among them: they change no value in the tables.
COMMON_SETTINGS: dict[str, tuple[str, ...]] = {
    "axivity": ("epoch_length_s", "aggregate_to"),
    "e4": ("sensors", "epoch_length_s", "aggregate_to"),
    "eplus": ("sensors", "epoch_length_s", "aggregate_to"),
    "eplus_materialize": (),
    **({"aou": ("batch_size",)} if AOU_INSTALLED else {}),
    "check_tables": (),
    "windowing": ("epoch_length_s", "window_length", "window_step_size",
                  "min_valid_days_per_window", "min_wear_fraction_per_hour",
                  "min_valid_hours_per_day", "min_populated_profile_bins", "timezone"),
}

#: Options the pane sets itself or never passes, and so never lists. The
#: dataset and the cache are the open root; ``--overwrite`` belongs to the
#: action; ``--with-features`` and the window settings belong to the Features
#: pane; the rest are modes of a terminal session, not settings of a build:
#: EmbracePlus's sessions backfill is a mode of its own, All of Us's resource
#: ids are never read once the pane names the root and the cache, and the
#: sleep-search window's period has one working value
#: (``sleep_window.DAY_WINDOW_PERIOD_H``), which the runner refuses to change.
MANAGED_SETTINGS: frozenset[str] = frozenset({
    "help", "data_root", "cache_root", "overwrite", "dry_run", "limit", "reconcile_only",
    "status", "local", "workbench", "with_features", "force_full_read", "allow_stale_index",
    "backfill_sessions", "canonical_resource_id", "cache_resource_id", "day_window_period",
})

#: The window settings a build runner also accepts (for ``--with-features``),
#: including the column such a sweep reads. Hidden on a build: the Canonical
#: tables pane never sweeps, and the column changes nothing a build writes
#: (``daily`` reads validity from ``wear_flag``). Shown only for
#: :data:`FEATURES_RUNNER`, where they are the content.
WINDOW_SETTINGS: frozenset[str] = frozenset({
    "window_length", "window_step_size", "max_gap_days", "min_valid_days_per_window",
    "min_populated_profile_bins", "cosinor_transform", "signal_column",
})

#: The runner the Features pane launches.
FEATURES_RUNNER: str = "windowing"


def managed_settings(runner: str) -> frozenset[str]:
    """The options the pane sets itself or never passes, for ``runner``: ``--workers`` among them where the
    pane's effort level sets it (``views.effort.EFFORT_RUNNERS``)."""
    managed = MANAGED_SETTINGS if runner == FEATURES_RUNNER else MANAGED_SETTINGS | WINDOW_SETTINGS
    return managed | {"workers"} if runner in effort_view.EFFORT_RUNNERS else managed


#: The sensor every raw-sensor build processes: it sets the epoch grid, wear
#: and sleep (``riseup.run._entry.refuse_unbuildable`` refuses a build without it).
REQUIRED_SENSOR: str = rawsignal.MODALITY_ACCELEROMETER

#: The lowest value of a decimal setting the commands refuse at 0 and accept just above it: one step of a decimal
#: control (Streamlit's step for a decimal number), so the control never offers 0. A control's bounds are closed, so
#: they cannot say "above 0"; and they are one pair per setting, for every device, so a device's own floor (the
#: E4's and EmbracePlus's skin conductance gap tolerance, a sampling interval at the slowest rate the device records
#: skin conductance at, and the shortest stretch searched for responses, too short for NeuroKit2's filter at that
#: rate) is the command's to refuse, which the page says under the command (``dashboard.pane.invalid``).
ABOVE_ZERO: float = 0.01

#: Settings bounded to a range the control enforces, ``(lowest, highest)``;
#: ``None`` leaves that end open.
SETTING_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    **dict.fromkeys(("min_wear_fraction_per_hour", "min_eda_coverage", "prv_min_window_quality",
                     "min_valid_fraction"), (0.0, 1.0)),
    "day_window_base": (0, 23),
    # Above 0, as the commands require (run._entry.min_valid_hours_per_day): at 0 a day with no wear is valid.
    "min_valid_hours_per_day": (1, 24),
    **dict.fromkeys(("batch_size", "prv_window_length_s"), (1, None)),
    **dict.fromkeys(("min_session_hours", "calibration_min_hours", "scr_amplitude_min_us",
                     "eda_dilation_s", "min_eda_segment_s",
                     "min_block_s", "gap_hours", "join_tolerance_days"), (0, None)),
    # Above 0, as the commands require (run._entry.refuse_unbuildable: the skin conductance quality rule's slew limit,
    # and the gap tolerance, ``timebase.check_max_gap_s``).
    **dict.fromkeys(("eda_max_slew", "eda_max_gap_s"), (ABOVE_ZERO, None)),
}

#: Words for a fixed choice's values, per setting.
CHOICE_WORDS: dict[str, dict[str, str]] = {
    "sensors": {"accelerometer": "Movement (accelerometer)", "eda": SECTION_EDA, "bvp": SECTION_PULSE},
    "metrics": {"enmo": "ENMO", "mad": "MAD"},
    "wear_method": {"accel_threshold": "Movement only (van Hees)",
                    "detach": "Movement and skin temperature (DETACH)"},
    "descriptive_gate": {"worn": "Only epochs worn",
                         "observed": "Every epoch not measured as off the body"},
    "hourly_wear_rule": {"flag": "As the tables say",
                         "flag_or_signal": "Also any hour with a reading above zero"},
    "cosinor_transform": {"log_mg_plus_1": "log(movement in mg + 1)", "log1p": "log(value + 1)",
                          "raw": "No transform"},
}

#: ``--resample-hz``'s two words; anything else is a rate in Hz.
RATE_AUTOMATIC = "nominal"
RATE_OFF = "off"

#: How the pane draws a setting.
WIDGET_SWITCH = "switch"
WIDGET_SENSORS = "sensors"
WIDGET_CHOICE = "choice"
WIDGET_CHOICES = "choices"
WIDGET_PAIR = "pair"
WIDGET_IDS = "ids"
WIDGET_NUMBER = "number"
WIDGET_OPTIONAL_NUMBER = "optional number"
WIDGET_RATE = "rate"
WIDGET_TEXT = "text"


def duration_words(seconds: int) -> str:
    """``3600`` as ``"1 hour"``, ``900`` as ``"15 minutes"``, ``30`` as ``"30 seconds"``."""
    for unit, size in (("hour", 3600), ("minute", 60)):
        if seconds >= size and seconds % size == 0:
            n = seconds // size
            return f"{n} {unit}" + ("" if n == 1 else "s")
    return f"{seconds} second" + ("" if seconds == 1 else "s")


def duration_adjective(seconds: int) -> str:
    """:func:`duration_words` as a compound adjective: ``60`` as ``"1-minute"``, ``900`` as ``"15-minute"``.

    So a resolution reads ``at 1-minute resolution`` wherever the page says one.
    """
    count, unit = duration_words(int(seconds)).split(" ", 1)
    return f"{count}-{unit.removesuffix('s')}"


def choice_words(dest: str, value: t.Any) -> str:
    """A fixed choice's value in words: ``aggregate_to="3600"`` as ``"1 hour"``."""
    if dest == "aggregate_to":
        return "Off: only the main table" if value == epoch_tables.NO_AGGREGATE else duration_words(int(value))
    return CHOICE_WORDS.get(dest, {}).get(str(value), str(value))


def aggregate_choices(choices: t.Sequence[str], epoch_length_s: int) -> list[str]:
    """``--aggregate-to``'s values that coarsen ``epoch_length_s``, and Off.

    The rule is the store's own (``tables.epochs.validate_aggregation_lengths``),
    so the control never offers a value the runner refuses.
    """
    out = []
    for value in choices:
        if value == epoch_tables.NO_AGGREGATE:
            out.append(value)
            continue
        try:
            epoch_tables.validate_aggregation_lengths(int(epoch_length_s), int(value))
        except ValueError:
            continue
        out.append(value)
    return out


def with_required_sensor(chosen: t.Iterable[str], choices: t.Sequence[str]) -> list[str]:
    """``--sensors`` from the optional ones ticked: :data:`REQUIRED_SENSOR` first, the rest in choice order."""
    picked = set(chosen) | {REQUIRED_SENSOR}
    return [c for c in choices if c in picked]


# --- who to process: the ids a build can be limited to ---

#: What separates the ids of a pasted list: spaces, commas, semicolons and new
#: lines, so a column copied from a spreadsheet pastes as it is.
_ID_SEPARATORS = re.compile(r"[\s,;]+")

#: How many ids a message names before it says how many more there are.
_IDS_NAMED = 10


@dataclasses.dataclass(frozen=True)
class ParticipantChoices:
    """The participant ids a build can be limited to, and where they were read.

    Attributes
    ----------
    ids : tuple of str
        Sorted. Empty when none could be listed; the pane then takes typed ids.
    source : str
        Where they were read, in words: ``"your participants file"`` or
        ``"the recordings"``.
    """

    ids: tuple[str, ...]
    source: str


def participant_choices(root: paths.StorePath, pathway: str) -> ParticipantChoices:
    """The ids ``pathway``'s build can be limited to (``--participants``).

    The participants file's ``participant_id`` where the dataset has one (E4,
    EmbracePlus), otherwise the participants the recordings belong to
    (``build_estimate.recording_sizes``: an Axivity dataset's participant
    folders). Read from the file or a listing, never a recording. A dataset on
    a bucket, or one whose ids cannot be listed, offers none.
    """
    if is_remote(root):
        return ParticipantChoices((), "")
    from riseup.preprocessing.tables import participants as participants_table
    from riseup.viz.views import build_estimate

    try:
        frame = participants_table.read_participants(root)
    except (FileNotFoundError, ValueError):
        frame = None
    if frame is not None and schema.PARTICIPANT_ID_COLUMN in frame:
        ids = frame[schema.PARTICIPANT_ID_COLUMN].dropna().astype(str).unique()
        return ParticipantChoices(tuple(sorted(ids)), "your participants file")
    try:
        sizes = build_estimate.recording_sizes(root, pathway)
    except (ValueError, OSError):
        return ParticipantChoices((), "")
    ids = sizes["participant_id"].dropna().astype(str).unique()
    return ParticipantChoices(tuple(sorted(ids)), "the recordings")


def split_ids(text: str) -> list[str]:
    """The ids of a typed or pasted list, in the order given, each once."""
    return list(dict.fromkeys(i for i in _ID_SEPARATORS.split(text) if i))


def sort_pasted(text: str, known: t.Iterable[str]) -> tuple[list[str], list[str]]:
    """A pasted list split into the ids in ``known`` and the others, each in the order pasted."""
    offered = set(known)
    ids = split_ids(text)
    return [i for i in ids if i in offered], [i for i in ids if i not in offered]


def _named_ids(ids: t.Sequence[str]) -> str:
    more = len(ids) - _IDS_NAMED
    return ", ".join(ids[:_IDS_NAMED]) + (f" and {more} more" if more > 0 else "")


def unknown_ids_words(unknown: t.Sequence[str], source: str) -> str:
    """The pasted ids that were not added, and why."""
    return f"Not in {source}, so not added: {_named_ids(unknown)}."


def chosen_people_words(n_chosen: int, n_offered: int) -> str:
    """What choosing participants does to the build, said under the picker."""
    return (f"{n_chosen} of {n_offered} participants chosen. The tables built will hold "
            f"{'this participant' if n_chosen == 1 else f'these {n_chosen}'} only.")


def setting_value_words(dest: str, value: t.Any, guide: Guide | None = None) -> str:
    """A recorded setting's value as the pane would show it: in words, in human units."""
    if value is None:
        return f"automatic ({guide.automatic})" if guide is not None and guide.automatic else "automatic"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if dest == "resample_hz" and value == RATE_AUTOMATIC:
        return "automatic (each recording's own rate)"
    if isinstance(value, (list, tuple)):
        if dest not in CHOICE_WORDS and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            return f"{_word(value[0])} to {_word(value[1])}"
        return ", ".join(choice_words(dest, v) for v in value)
    if isinstance(value, float):
        return _word(value)
    return choice_words(dest, value)


#: What the pane says of a build that recorded no settings: what its
#: per-recording quality-check files hold instead (``io/qc_summary``).
SETTINGS_NOT_RECORDED: str = (
    "These tables were built before RISE UP recorded every setting of a build. Each recording's "
    "quality-check file (wearables/qc/) holds some of them: the non-wear method, the sampling rate, "
    "the night checks and, for skin conductance and pulse, every setting those steps used."
)

#: How the build record names the packages it records, as a reader knows them.
PACKAGE_WORDS: dict[str, str] = {"riseup": "RISE UP", "scikit-digital-health": "scikit-digital-health",
                                 "neurokit2": "NeuroKit2", "python": "Python"}


#: How the pane names the sampling rates a finished build records (``sampling_rates_hz``), by sensor, and the
#: section each is shown in.
SAMPLING_RATE_WORDS: dict[str, tuple[str, str]] = {
    "accelerometer": ("Sampling rate of the movement signal (Hz)", SECTION_MOVEMENT),
    "eda": ("Sampling rate of skin conductance (Hz)", SECTION_EDA),
    "bvp": ("Sampling rate of the pulse (Hz)", SECTION_PULSE),
}


def settings_used(build: t.Mapping[str, t.Any] | None) -> list[tuple[str, str]] | None:
    """A build's recorded settings as ``(label, value)`` in the pane's words and order; ``None`` if unrecorded.

    The order is the pane's: the device, the common settings, then each section's, where a finished build's
    sampling rates (one row per sensor, :data:`SAMPLING_RATE_WORDS`) join their sensor's. A setting the build took
    from its index (EmbracePlus's ``index_*``) is labelled as the index step labels it.
    """
    if not build or not isinstance(build.get("settings"), dict):
        return None
    runner = str(build.get("runner") or "")
    common = COMMON_SETTINGS.get(runner, ())
    rows = []
    for recorded, value in build["settings"].items():
        dest = build_settings.RENAMED_SETTINGS.get(recorded, recorded)  # an earlier version's name for it
        guide = guide_for(runner, dest.removeprefix("index_"))
        label = guide.label if guide is not None else dest
        order = (-1, 0, "") if dest == "device" else (0, common.index(dest), "") if dest in common else (
            1, SECTIONS.index(SETTING_SECTIONS.get(dest.removeprefix("index_"), SECTION_OTHER)), label)
        rows.append((order, label, setting_value_words(dest, value, guide)))
    rates = build.get("sampling_rates_hz")
    for sensor, values in (rates.items() if isinstance(rates, dict) else ()):
        label, section = SAMPLING_RATE_WORDS.get(sensor, (f"Sampling rate of {sensor} (Hz)", SECTION_OTHER))
        rows.append(((1, SECTIONS.index(section), label), label, ", ".join(_word(float(v)) for v in values)))
    return [(label, words) for _, label, words in sorted(rows)]


def software_words(build: t.Mapping[str, t.Any] | None) -> str | None:
    """The software a build recorded, as one line: ``RISE UP 0.1 · scikit-digital-health 0.17.15 · ...``."""
    software = (build or {}).get("software")
    if not isinstance(software, dict):
        return None
    return " · ".join(f"{PACKAGE_WORDS.get(name, name)} {version}" for name, version in software.items() if version)


#: Groups :func:`resumed_words` sorts a build's resumes into, in the order the line names them.
_RESUMED_SAME = "same"
_RESUMED_OTHER = "other"
_RESUMED_SAME_DIRTY = "same, with uncommitted changes"
_RESUMED_NAMED = "named"
_RESUMED_UNKNOWN = "unknown"

#: How many characters of a commit's hash the line names, as ``git log --oneline`` shows it.
_SHORT_COMMIT: int = 7

#: The ending ``build_settings.code_version`` gives a commit run with uncommitted changes.
_DIRTY: str = "-dirty"


def _times(n: int) -> str:
    """``once``, ``twice``, then ``3 times``."""
    return {1: "once", 2: "twice"}.get(n, f"{n:,} times")


def _short_commit(commit: str) -> str:
    """A recorded commit by its first seven characters, its ``-dirty`` kept: that is what tells it apart."""
    sha = commit.removesuffix(_DIRTY)
    return sha[:_SHORT_COMMIT] + (_DIRTY if commit.endswith(_DIRTY) else "")


def _resumed_by(group: str, commits: t.Sequence[str | None]) -> str:
    """How :func:`resumed_words` says who made the resumes of one group, each short commit named once: two commits
    with the same first seven characters are named once, as the reader would see one."""
    named = list(dict.fromkeys(_short_commit(c) for c in commits if c))
    shown = ", ".join(f"`{c}`" for c in named)
    if group == _RESUMED_SAME:
        return "by the same version of the code"
    if group == _RESUMED_OTHER:
        return f"by {'another version' if len(named) == 1 else 'other versions'} of the code ({shown})"
    if group == _RESUMED_SAME_DIRTY:
        return "by the same commit, with uncommitted changes"
    if group == _RESUMED_NAMED:
        return f"by the code at {'commit' if len(named) == 1 else 'commits'} {shown}"
    return "by code whose commit is unknown"


def resumed_words(build: t.Mapping[str, t.Any] | None) -> str | None:
    """The line *Settings used* adds for a build that was resumed; ``None`` for one never resumed. **Pure.**

    Read from the build record's ``canonical.RESUMED`` list, one entry per resume (``canonical.start_build``), beside
    the ``commit`` that started the build. It says how many times the build was resumed and, by its short commit
    (the first seven characters, ``-dirty`` kept), each distinct commit among the resumes that differs from the one
    that started it, in the order they first resumed it: *Resumed twice; once by another version of the code
    (`1a2b3c4`).* A commit is compared as written, as ``canonical.resumed_on_another_commit`` compares it, so a run
    with uncommitted changes is another version. Resumes by the starting commit are left to the count, unless every
    resume was. A starting commit with uncommitted changes (``-dirty``) resumed by the same ``-dirty`` commit is never
    called the same version, since the two runs' uncommitted changes are not told apart (the warning says nothing of
    it either): such a resume is said to be *by the same commit, with uncommitted changes*, always. When each resume
    ran is not listed: the record keeps it.

    A commit is unknown (``None``, or absent) where ``build_settings.code_version`` gives none: RISE UP not run from a
    copy of its own repository (an installed wheel, even one inside another project's repository, whose commit is not
    RISE UP's; a copy outside git), or no git on the machine (``build_settings.git_provenance``). It is also unknown
    where the build was started or resumed without settings (``canonical.start_build(settings=None)``): such a start
    records no ``commit`` key and such a resume an entry whose ``commit`` is ``None``. Where no commit is known at
    all, the build's own nor any resume's (RISE UP installed as a package gives ``None`` everywhere), the line gives
    the count alone, *Resumed twice.*, since there is nothing to tell the resumes apart by. Beside a known commit, a
    resume of unknown commit is said to be *by code whose commit is unknown*, neither the same version nor another,
    since nothing tells which; and where the build's own commit is unknown, a resume's known commit is named (*by the
    code at commit ...*), never called another version: unknown is never a mismatch. A ``resumed`` that is not a list
    was not written by RISE UP (a resume of it is refused) and gives no line; an entry in it that is not an object, or
    whose ``commit`` is not text, counts as a resume of unknown commit.

    Parameters
    ----------
    build : mapping or None
        The build record (``canonical.read_build_record``).

    Returns
    -------
    str or None
        One line of Markdown, or ``None`` where the record holds no resume.

    Examples
    --------
    >>> resumed_words({"commit": "a" * 40, "resumed": [{"commit": "a" * 40}, {"commit": "b" * 40}]})
    '**Resumed** twice; once by another version of the code (`bbbbbbb`).'
    >>> resumed_words({"commit": "a" * 40, "resumed": [{"commit": None}]})
    '**Resumed** once, by code whose commit is unknown.'
    >>> resumed_words({"commit": None, "resumed": [{"commit": None}, {"commit": None}]})
    '**Resumed** twice.'
    >>> resumed_words({"commit": "a" * 40}) is None
    True
    """
    resumes = (build or {}).get(canonical.RESUMED)
    if not isinstance(resumes, list) or not resumes:
        return None
    started = (build or {}).get("commit") or None
    groups: dict[str, list[str | None]] = {
        _RESUMED_SAME: [], _RESUMED_OTHER: [], _RESUMED_SAME_DIRTY: [], _RESUMED_NAMED: [], _RESUMED_UNKNOWN: []}
    for entry in resumes:
        commit = entry.get("commit") if isinstance(entry, dict) else None
        commit = commit if isinstance(commit, str) and commit else None
        if commit is None:
            group = _RESUMED_UNKNOWN
        elif started is None:
            group = _RESUMED_NAMED
        else:
            group = _RESUMED_OTHER if commit != started else (
                _RESUMED_SAME_DIRTY if started.endswith(_DIRTY) else _RESUMED_SAME)
        groups[group].append(commit)
    count = f"**Resumed** {_times(len(resumes))}"
    held = {group: commits for group, commits in groups.items() if commits}
    if started is None and set(held) == {_RESUMED_UNKNOWN}:
        return f"{count}."  # no commit known anywhere: nothing to tell the resumes apart by
    if len(held) == 1:
        [(group, commits)] = held.items()
        return f"{count}, {_resumed_by(group, commits)}."
    told = [f"{_times(len(commits))} {_resumed_by(group, commits)}"
            for group, commits in held.items() if group != _RESUMED_SAME]
    return f"{count}; {'; '.join(told)}."


@dataclasses.dataclass(frozen=True)
class Setting:
    """One option of a runner, as the pane shows it.

    Attributes
    ----------
    flag : str
        ``--gap-hours``.
    dest : str
        ``gap_hours``: the key a value is given under.
    group : str
        :data:`GROUP_REQUIRED`, :data:`GROUP_COMMON` or :data:`GROUP_ADVANCED`.
    default : object
    choices : tuple or None
    multiple : bool
        Takes several values (``--sensors accelerometer eda``).
    is_switch : bool
        A flag with no value (``--no-prv``).
    kind : type or None
        ``int``, ``float`` or ``None`` (text).
    label, plain, docs : str
        From :func:`guide_for`, or the parser's own help.
    section : str
        The advanced section it is shown in (:data:`SECTIONS`).
    widget : str
        How the pane draws it (``WIDGET_*``).
    automatic : str or None
        What leaving it to the runner means, for a default worked out per run.
    bounds : tuple or None
        ``(lowest, highest)`` the control enforces (:data:`SETTING_BOUNDS`).
    """

    flag: str
    dest: str
    group: str
    default: t.Any
    choices: tuple | None
    multiple: bool
    is_switch: bool
    kind: type | None
    label: str
    plain: str
    docs: str | None
    section: str = SECTION_OTHER
    widget: str = WIDGET_TEXT
    automatic: str | None = None
    bounds: tuple | None = None


GROUP_REQUIRED = "required"
GROUP_COMMON = "common"
GROUP_ADVANCED = "advanced"


def _kind(action: argparse.Action) -> type | None:
    # A parse function with a rule of its own (run._entry.NUMBER_TYPES) still reads a number, and is drawn as one.
    kind = _entry.NUMBER_TYPES.get(action.type, action.type)
    return kind if kind in (int, float) else None


def _widget_for(action: argparse.Action, kind: type | None) -> str:
    if action.nargs == 0:
        return WIDGET_SWITCH
    if action.dest == "sensors":
        return WIDGET_SENSORS
    if action.dest == "resample_hz":
        return WIDGET_RATE
    if action.choices is not None:
        return WIDGET_CHOICES if action.nargs in ("+", "*") else WIDGET_CHOICE
    if action.nargs == 2 and kind is not None:
        return WIDGET_PAIR
    if action.nargs in ("+", "*"):
        return WIDGET_IDS
    if kind is not None:
        return WIDGET_OPTIONAL_NUMBER if action.default is None and not action.required else WIDGET_NUMBER
    return WIDGET_TEXT


def settings_for(runner: str, parser: argparse.ArgumentParser) -> tuple[Setting, ...]:
    """A runner's options, sorted into the pane's three groups.

    Parameters
    ----------
    runner : str
        ``"e4"``, ``"eplus_materialize"``, ...
    parser : argparse.ArgumentParser
        That runner's ``build_parser()`` -- the one definition of its command
        line, passed in so this module need not import the runners.
    """
    common = COMMON_SETTINGS.get(runner, ())
    managed = managed_settings(runner)
    out: list[Setting] = []
    for action in parser._actions:  # noqa: SLF001 -- argparse exposes no public iterator
        # A hidden option (a retired flag, run._entry.add_retired_flags) is never a setting.
        if action.dest in managed or not action.option_strings or action.help == argparse.SUPPRESS:
            continue
        if action.required:
            group = GROUP_REQUIRED
        elif action.dest in common:
            group = GROUP_COMMON
        else:
            group = GROUP_ADVANCED
        guide = guide_for(runner, action.dest)
        kind = _kind(action)
        out.append(
            Setting(
                flag=action.option_strings[-1],
                dest=action.dest,
                group=group,
                default=action.default,
                choices=tuple(action.choices) if action.choices is not None else None,
                multiple=action.nargs in ("+", "*"),
                is_switch=action.nargs == 0,
                kind=kind,
                label=guide.label if guide else action.option_strings[-1],
                plain=guide.plain if guide else (action.help or ""),
                docs=guide.docs if guide else None,
                section=SETTING_SECTIONS.get(action.dest, SECTION_OTHER),
                widget=_widget_for(action, kind),
                automatic=guide.automatic if guide else None,
                bounds=SETTING_BOUNDS.get(action.dest),
            )
        )
    order = {GROUP_REQUIRED: 0, GROUP_COMMON: 1, GROUP_ADVANCED: 2}
    rank = {d: i for i, d in enumerate(common)}
    return tuple(sorted(out, key=lambda s: (order[s.group], rank.get(s.dest, 0))))


def sections(settings: t.Sequence[Setting]) -> list[tuple[str, list[Setting]]]:
    """The advanced settings by section, in :data:`SECTIONS` order, empty sections left out."""
    advanced = [s for s in settings if s.group == GROUP_ADVANCED]
    return [(name, [s for s in advanced if s.section == name]) for name in SECTIONS
            if any(s.section == name for s in advanced)]


def missing_required(settings: t.Sequence[Setting], values: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The undefaulted settings still without a value, by label."""
    return tuple(
        s.label for s in settings
        if s.group == GROUP_REQUIRED and values.get(s.dest) in (None, "", [], ())
    )


def _normal(value: t.Any) -> t.Any:
    """A value as a comparison sees it: a list a tuple, a whole float an int."""
    if isinstance(value, (list, tuple)):
        return tuple(_normal(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def same_value(a: t.Any, b: t.Any) -> bool:
    """Whether two values of a setting are the same, whatever container or number type holds them."""
    return _normal(a) == _normal(b)


def changed_settings(settings: t.Sequence[Setting], values: t.Mapping[str, t.Any]) -> tuple[Setting, ...]:
    """The defaulted settings given a value other than their default, in pane order."""
    return tuple(
        s for s in settings
        if s.group != GROUP_REQUIRED and s.dest in values and not same_value(values[s.dest], s.default)
    )


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------


def compose_argv(
    runner: str,
    root: paths.StorePath,
    settings: t.Sequence[Setting],
    values: t.Mapping[str, t.Any],
    *,
    overwrite: bool = False,
    cache_root: paths.StorePath | None = None,
) -> list[str]:
    """The runner's arguments: the dataset, every shown setting, and ``--overwrite`` if asked.

    Undefaulted and common settings are always written out, even at their
    default, so the command states what the tables were built with; an
    advanced one only when its value differs from the runner's default
    (:func:`same_value`), so the command shows what was changed and the build
    record holds the rest. For All of Us the cache location is passed, and a
    local root is named local, so the runner never has to detect where it is
    (a runner the pane reaches only through :data:`PATHWAYS`, so only where
    :data:`AOU_INSTALLED`).
    """
    argv = ["--data-root", str(root)]
    if runner == "aou":
        argv += ["--local"] if not is_remote(root) else ["--workbench"]
        if cache_root is not None:
            argv += ["--cache-root", str(cache_root)]
    for setting in settings:
        if setting.group == GROUP_ADVANCED and (
            setting.dest not in values or same_value(values[setting.dest], setting.default)
        ):
            continue
        value = values.get(setting.dest, setting.default)
        if setting.is_switch:
            if value:
                argv.append(setting.flag)
            continue
        if value is None or value == "" or value == [] or value == ():
            continue
        if setting.multiple or isinstance(value, (list, tuple)):
            argv += [setting.flag, *[_word(v) for v in value]]
        else:
            argv += [setting.flag, _word(value)]
    if overwrite:
        argv.append("--overwrite")
    return argv


def _word(value: t.Any) -> str:
    """A value as the command line writes it: a whole float without its ``.0``."""
    return str(_normal(value))


def command_text(runner: str, argv: t.Sequence[str]) -> str:
    """The command as a user types it on this machine (``processes.runner_command``).

    Started by the interpreter this app runs in (``processes.python_word``),
    which is the one RISE UP is installed in, and quoted for this machine's
    shell (``processes.join_for_shell``): ``sh`` on POSIX, PowerShell on Windows.
    """
    return processes.runner_command(runner, argv)


def refused_command_words(problem: str) -> str:
    """What a page says under a command the runner's own parser refuses, before anything runs: the one wording, on
    Preprocess and on the Study design, Models and Results tabs' commands (``dashboard.pane.show_command``). **Pure.**
    """
    return f"RISE UP would refuse this command: {problem}"


#: What marks the line in which a command refused before it started says what is wrong: argparse's
#: ``<program>: error: <message>``, which a runner's own checks of its options print too (``parser.error``).
_ERROR_MARK = "error: "


def command_error(printed: str | t.Sequence[str]) -> str | None:
    """What a command refused before it started (exit 2) says is wrong: the message of its ``error:`` line. **Pure.**

    A refused command prints its usage block, then ``<program>: error: <message>``; the reader acts on the message
    alone, so the usage and the program's name (a file name, which says nothing to the reader) are left out. A
    message running onto further lines is joined into one. ``None`` where nothing printed has such a line.

    Parameters
    ----------
    printed : str or sequence of str
        What the command printed, whole or as its lines (the last lines of a run's output, say).
    """
    lines = printed.splitlines() if isinstance(printed, str) else list(printed)
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if line.startswith(_ERROR_MARK):
            message = line[len(_ERROR_MARK):]
        elif ": " + _ERROR_MARK in line:
            message = line.split(": " + _ERROR_MARK, 1)[1]
        else:
            continue
        return " ".join(s for s in [message, *(rest.strip() for rest in lines[i + 1:])] if s) or None
    return None


def without_overwrite(argv: t.Sequence[str]) -> list[str]:
    """``argv`` with ``--overwrite`` removed: a resume of a run repeats its settings, never its wipe."""
    return [a for a in argv if a != "--overwrite"]


def _names_option(argv: t.Sequence[str], names: t.Collection[str]) -> bool:
    """Whether ``argv`` names one of ``names``, whole, with ``=value``, or abbreviated as argparse reads it."""
    for word in argv:
        given = word.split("=", 1)[0]
        if len(given) > 2 and any(name.startswith(given) for name in names):
            return True
    return False


def with_data_root(argv: t.Sequence[str], root: paths.StorePath, *, add: bool = False) -> list[str] | None:
    """``argv`` with its ``--data-root`` naming ``root``, in the form it was written (``--data-root X`` or
    ``--data-root=X``), or, with ``add``, with ``--data-root root`` added where it names none (All of Us's command
    finds its folder without one). ``None`` where it names none and ``add`` is false, more than one, one without a
    value, or one abbreviated (``--data``), which the command would read as it. **Pure.**"""
    out: list[str] = []
    found = 0
    words = list(argv)
    i = 0
    while i < len(words):
        word = words[i]
        if word == "--data-root":
            if i + 1 >= len(words):
                return None
            out += [word, str(root)]
            found += 1
            i += 2
            continue
        name = word.split("=", 1)[0]
        if name != "--data-root" and len(name) > 2 and "--data-root".startswith(name):
            return None
        if word.startswith("--data-root="):
            out.append(f"--data-root={root}")
            found += 1
        else:
            out.append(word)
        i += 1
    if found == 0:
        return [*out, "--data-root", str(root)] if add else None
    return out if found == 1 else None


def resume_argv(last: canonical.LastBuild, runner: str, root: paths.StorePath) -> list[str] | None:
    """The arguments that resume a build that stopped: its own, from the build record, without ``--overwrite``, on
    ``root``.

    The record's ``command`` is the command the build was started with
    (``python -m riseup.run.<runner> ...``, ``_entry.command_line``), from the
    app or a terminal alike, so a resume repeats exactly its settings, the
    participants it was started for among them (``--participants``), whatever the form or a later refused run says. Its
    ``--data-root`` is replaced by ``root``, the folder the page shows
    (:func:`with_data_root`): a folder copied or moved since keeps the record of
    the folder it was built in, and the resume runs on this one. All of Us's
    command may name no folder, since it finds its own: it is given ``root``, and,
    where ``root`` is local and the command names neither ``--local`` nor
    ``--workbench``, ``--local``, as :func:`compose_argv` names it, so the runner
    never takes a local folder for a bucket. ``None`` where the last build did not
    stop (``canonical.last_build``), or its command is not ``runner``'s, cannot be
    read back, names no option at all (the bare command a runner called in-process
    records, which is not the settings it was started with), names no
    ``--data-root`` (but All of Us's), or more than one.
    """
    if last.state != canonical.BUILD_STOPPED:
        return None
    command = (last.record or {}).get("command")
    if not isinstance(command, str):
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if words[:3] != ["python", "-m", f"riseup.run.{runner}"]:
        return None
    options = without_overwrite(words[3:])
    if not options:
        return None
    argv = with_data_root(options, root, add=runner == "aou")
    if (argv is not None and runner == "aou" and not is_remote(root)
            and not _names_option(argv, ("--local", "--workbench"))):
        argv.append("--local")
    return argv


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

#: Epoch channels that describe the *quality* of a recording rather than the
#: person, so a window's mean or rhythm of them is not a feature of anyone.
#: Not offered as a signal to sweep. ``schema.NON_AGGREGABLE_SIGNALS`` (``mad``)
#: is refused by the sweep itself and not offered either.
QUALITY_CHANNELS: tuple[str, ...] = ("n_valid_minutes", "eda_valid_fraction", "bvp_quality_mean")

#: ``CONFIG_KEYS`` the code sets rather than the runner: recorded and compared
#: by the store, never an option a user chooses.
_NOT_AN_OPTION: frozenset[str] = frozenset({"circadian_definitions"})

#: Maps a feature store's ``config.json`` keys to the windowing runner's
#: option names, where the two differ.
_CONFIG_TO_DEST: dict[str, str] = {
    "length": "window_length",
    "step_size": "window_step_size",
}

#: Gap budgets the preview scores: nothing, a missed day, a long weekend, a week.
GAP_PREVIEW_BUDGETS: tuple[int, ...] = (0, 1, 3, 7)

#: Shards the gap-budget preview reads, spread across the store.
GAP_PREVIEW_SHARDS: int = 10


def sweepable(column: str) -> bool:
    """Whether a channel may ever be offered as a measure to sweep or read, wherever a store carries values in it:
    one of the recording's channels (``recording.CHANNEL_ORDER``), and not ``schema.NON_AGGREGABLE_SIGNALS`` (a
    window would aggregate it) nor :data:`QUALITY_CHANNELS` (they describe the recording, not the person). The one
    rule :func:`sweepable_signals` applies to a store, and the foundation models' words to the measures a model
    reads (``viz.views.foundation``). **Pure.**"""
    from riseup.viz.views import recording as recording_view

    return (column in recording_view.CHANNEL_ORDER and column not in schema.NON_AGGREGABLE_SIGNALS
            and column not in QUALITY_CHANNELS)


def sweepable_signals(
    root: paths.StorePath, *, epoch_length_s: int, filesystem=None
) -> tuple[str, ...]:
    """The channels that can be swept at this resolution: carrying values, and meaningful (:func:`sweepable`).

    Measured, not listed: a channel is offered only when the store's epochs
    carry values in it.
    """
    from riseup.viz.views import recording as recording_view

    populated, _ = dataset_view.epoch_columns(root, filesystem, epoch_length_s=epoch_length_s)
    return tuple(c for c in recording_view.CHANNEL_ORDER if c in populated and sweepable(c))


def cosinor_transforms_for(signal: str) -> tuple[str, ...]:
    """The cosinor transforms the sweep accepts for ``signal`` (``cosinor.TRANSFORM_SIGNALS``)."""
    from riseup.preprocessing.windowing.features.circadian.cosinor import TRANSFORM_SIGNALS

    return tuple(t for t, cols in TRANSFORM_SIGNALS.items() if cols is None or signal in cols)


def hourly_wear_rules_for(signal: str) -> tuple[str, ...]:
    """The hourly wear rules the sweep accepts for ``signal`` (``classical.COUNT_LIKE_SIGNALS``)."""
    from riseup.preprocessing.windowing import classical

    return tuple(
        r for r in classical.HOURLY_WEAR_RULES
        if r != "flag_or_signal" or signal in classical.COUNT_LIKE_SIGNALS
    )


def feature_slug(
    *, epoch_length_s: int, length: int, step_size: int, signal: str,
    split: str | None = None, split_set: str | None = None,
) -> str:
    """The folder a sweep writes, ``features/<this>/``; one set of a split is in the name."""
    population = features_io.population_slug(split, split_set) if split and split_set else None
    return features_io.config_slug(
        epoch_length_s=epoch_length_s, length=length, step_size=step_size, signal_column=signal,
        population=population,
    )


def config_values(config: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A feature store's ``config.json`` as the windowing runner's option values.

    What lets a set be resumed, recomputed or copied from its own record,
    whoever started it: the store compares every one of these on every write,
    so a wrong reconstruction would be refused rather than blended in.
    """
    values: dict[str, t.Any] = {}
    for key in features_io.CONFIG_KEYS:
        if key not in config or key in _NOT_AN_OPTION:
            continue
        value = config[key]
        if key == "respect_sessions":
            values["no_respect_sessions"] = not bool(value)
            continue
        if key == "max_signal_value":
            value = "none" if value is None else value
        values[_CONFIG_TO_DEST.get(key, key)] = value
    if config.get("timezone"):
        values["timezone"] = config["timezone"]
    return values


def wanted_config(
    values: t.Mapping[str, t.Any], settings: t.Sequence[Setting] = ()
) -> dict[str, t.Any]:
    """The windowing runner's option values keyed like a feature store's ``config.json``.

    The inverse of :func:`config_values`, over every ``CONFIG_KEYS`` entry the
    runner sets (all but the code's own, which :func:`feature_target` adds), so
    a key the store starts comparing is compared here too, and the time zone. An
    option missing from ``values`` takes its default from ``settings``, the
    runner's parser: what the runner then runs with. A time zone left empty is
    none, as the command then names none.
    """
    defaults = {s.dest: s.default for s in settings}

    def given(dest: str) -> t.Any:
        return values[dest] if dest in values else defaults.get(dest)

    wanted: dict[str, t.Any] = {}
    for key in features_io.CONFIG_KEYS:
        if key in _NOT_AN_OPTION:
            continue
        if key == "respect_sessions":
            wanted[key] = not bool(given("no_respect_sessions"))
            continue
        value = given(_CONFIG_TO_DEST.get(key, key))
        if key == "max_signal_value":
            value = None if value in ("none", None) else float(value)
        wanted[key] = value
    wanted["timezone"] = given("timezone") or None
    return wanted


@dataclasses.dataclass(frozen=True)
class FeatureTarget:
    """The feature set a sweep would write, and what is there already.

    Attributes
    ----------
    slug : str
    exists, complete : bool
    differs : tuple of (key, stored, wanted)
        The settings on which the stored set disagrees with this run
        (``features.resume_differences``). The runner refuses to mix the two,
        so any difference means recompute.
    from_earlier_build : bool or None
        The stored set read another build of the tables than the last recorded
        one, finished or not (:func:`from_earlier_build`; ``None``: unknown).
    stored : dict
        The stored ``config.json``, empty when there is none.
    last_build : canonical.LastBuild
        Whether the tables' last recorded build finished
        (``canonical.last_build``).
    """

    slug: str
    exists: bool
    complete: bool
    differs: tuple[tuple[str, t.Any, t.Any], ...]
    from_earlier_build: bool | None
    stored: dict
    last_build: canonical.LastBuild = canonical.LastBuild(canonical.BUILD_UNRECORDED)

    @property
    def mixes_builds(self) -> bool:
        """Whether continuing the stored set would mix two builds of the tables: it read another than the last one,
        finished or not (``canonical.is_other_build`` with ``LastBuild.build_id``, as the sweep's resume asks)."""
        return canonical.is_other_build(features_io.build_read(self.stored), self.last_build.build_id)

    @property
    def only_recomputed(self) -> bool:
        """Whether the page says this set read an earlier build of the tables, so it is recomputed and never
        continued: one known to be out of date (:attr:`from_earlier_build`), complete or part-written.

        A part-written set that continuing would mix (:attr:`mixes_builds`) is always one of these: both ask
        ``canonical.is_other_build`` of the same two builds (``features.build_read`` and the last recorded one), and
        :func:`from_earlier_build` is ``None`` only where either is unknown, where that answer is ``False``.
        """
        return bool(self.from_earlier_build)


def feature_target(
    root: paths.StorePath,
    slug: str,
    wanted: t.Mapping[str, t.Any],
    *,
    filesystem=None,
) -> FeatureTarget:
    """What already sits at ``features/<slug>/``, compared with the ``wanted`` config.

    ``wanted`` is keyed like ``config.json`` (:data:`features.CONFIG_KEYS`
    and the time zone; :func:`wanted_config` builds it), and compared as the
    runner compares its own settings (``features.resume_differences``). A
    ``CONFIG_KEYS`` key ``wanted`` lacks is compared as unset, so one the caller
    does not supply reads as a difference rather than passing unchecked.
    """
    # The formulas are the code's and the deployment regime the dataset's, not the user's: a set computed under
    # others differs from this run whatever the controls say.
    wanted = {**wanted, "circadian_definitions": CIRCADIAN_DEFINITIONS,
              "deployment_regime": canonical.dataset_deployment_regime(root, filesystem=filesystem)}
    folder = features_io.config_dir(root, slug)
    exists = paths.is_dir(folder, filesystem)
    stored = (features_io.read_config(root, slug, filesystem=filesystem) or {}) if exists else {}
    complete = exists and features_io.is_feature_store_complete(root, slug, filesystem=filesystem)
    differs = tuple((k, held, now) for k, (held, now) in features_io.resume_differences(stored, wanted).items()
                    ) if stored else ()
    try:
        last = canonical.last_build(root, filesystem=filesystem)
    except (ValueError, OSError):
        last = canonical.LastBuild(canonical.BUILD_UNRECORDED)
    earlier = from_earlier_build(features_io.build_read(stored), last.build_id)
    return FeatureTarget(slug, exists, complete, differs, earlier, dict(stored), last)


ACTION_COMPUTE = "compute"
ACTION_RECOMPUTE = "recompute"

#: What the Features pane says to do while a feature set has to wait for the tables' last build, after saying so.
FEATURES_AFTER_BUILD_STEP: str = ("Features are computed from a finished epochs table: once the build has finished "
                                  "(the **Canonical tables** tab finishes one that stopped), compute them here.")


def feature_action(target: FeatureTarget, *, live: bool) -> Action:
    """The one action for the feature set a sweep would write.

    Resume only an unfinished set with the same settings that read the last
    build of the tables, or an unknown one (:attr:`FeatureTarget.mixes_builds`);
    anything else that exists is recomputed, which the runner does only with
    ``--overwrite``. Whether a set can be computed at all is asked first
    (:func:`feature_build_words`).
    """
    if live:
        return Action(ACTION_MONITOR, None, False, False)
    if not target.exists:
        return Action(ACTION_COMPUTE, "Compute features", False, False)
    if not target.complete and not target.differs and not target.mixes_builds:
        return Action(ACTION_RESUME, "Resume", False, False)
    return Action(ACTION_RECOMPUTE, "Recompute…", True, False)


def feature_build_words(
    root: paths.StorePath, summary: StoreSummary, epoch_length_s: int | None, *, filesystem=None
) -> str | None:
    """What the Features pane says in place of its form while features at this resolution wait for the last build.

    ``dataset_view.unfinished_build_words`` (what the Dataset tab says of the
    build), then :data:`FEATURES_AFTER_BUILD_STEP`; ``None`` where the sweep
    does not wait (``canonical.epochs_await_build``, the rule
    ``riseup.run.windowing`` refuses it by). ``epoch_length_s`` is ``None``
    where the store holds no epochs table to choose a resolution of.
    """
    last = summary.last_build
    try:
        waits = canonical.epochs_await_build(root, last, epoch_length_s=epoch_length_s, filesystem=filesystem)
    except (ValueError, OSError):
        return None
    if not waits:
        return None
    return (f"{dataset_view.unfinished_build_words(last, tables=epoch_length_s is not None)} "
            f"{FEATURES_AFTER_BUILD_STEP}")


def feature_caveat_words(target: FeatureTarget, action: Action) -> str | None:
    """What the Features pane says above its button where the set would record no finished build of the tables
    (``dataset_view.UNFINISHED_BUILD_CAVEAT``, as the Dataset tab says it); ``None`` otherwise. **Pure.**

    Over a build that never recorded itself as finished. A set resumed with a build already recorded keeps it.
    """
    if target.last_build.state != canonical.BUILD_STOPPED:
        return None
    if action.kind == ACTION_RESUME and target.stored.get("canonical_build_id"):
        return None
    return dataset_view.UNFINISHED_BUILD_CAVEAT


@dataclasses.dataclass(frozen=True)
class SweepCost:
    """What a sweep reads, and whether the budget allows it.

    ``refusal`` is the budget's own message when the read is over it: the
    pane never launches such a read, and shows the command instead.
    """

    n_participants: int
    n_bytes: int | None
    refusal: str | None


def sweep_cost(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    filesystem=None,
) -> SweepCost:
    """Price a full sweep the way ``riseup.run.windowing`` does, before it is launched."""
    from riseup.preprocessing.io import budget

    try:
        people = canonical.cohort_participants(
            root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem
        )
        n = int(people["participant_id"].nunique())
    except (ValueError, FileNotFoundError, OSError):
        n = 0
    n_bytes = budget.table_bytes(root, table="epochs", filesystem=filesystem, epoch_length_s=epoch_length_s)
    return SweepCost(n, n_bytes, budget.refusal(n_bytes, force=False, hint="", root=root))


def feature_progress(
    root: paths.StorePath, slug: str, *, filesystem=None
) -> Progress | None:
    """Batches of a sweep written, off the feature store's own plan and shards."""
    try:
        index = features_io.read_shard_index(root, slug, filesystem=filesystem)
    except (ValueError, OSError):
        return None
    if index is None or index.empty:
        return None
    total = int(index["shard_idx"].nunique())
    pending = features_io.pending_feature_shards(root, slug, index, filesystem=filesystem)
    return Progress(n_done=total - len(pending), n_total=total)


@dataclasses.dataclass(frozen=True)
class GapPreview:
    """What each gap budget does to this dataset, measured on a sample.

    Attributes
    ----------
    rows : pandas.DataFrame
        ``max_gap_days``, ``blocks``, ``windows`` -- the windows are exactly the
        rows the sweep would write (``classical.place_windows``) for the
        sampled participants.
    gaps : pandas.Series
        ``segments.gap_histogram``: how often each run of missing days occurs.
    n_sampled, n_participants : int
        Participants read, of those in the store.
    n_bytes : int or None
        What the sample cost to read.
    refusal : str or None
        The budget's message when even the sample was over it; nothing read.
    """

    rows: "t.Any"
    gaps: "t.Any"
    n_sampled: int
    n_participants: int
    n_bytes: int | None
    refusal: str | None


def gap_preview(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    length: int,
    step_size: int,
    respect_sessions: bool = True,
    budgets: t.Sequence[int] = GAP_PREVIEW_BUDGETS,
    shards: int = GAP_PREVIEW_SHARDS,
    filesystem=None,
) -> GapPreview:
    """Blocks and windows for each gap budget, on a spread sample of shards, priced first.

    The one setting whose effect is invisible from its name: the same
    windows appear or vanish as the budget moves, and only the data says how
    many. Read like every cohort-scale read: a spread sample,
    its byte volume stated, and refused over the budget.
    """
    import pandas as pd

    from riseup.preprocessing.io import budget
    from riseup.preprocessing.windowing import classical
    from riseup.preprocessing.windowing import segments

    cohort = canonical.cohort_participants(
        root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    all_shards = sorted(int(i) for i in cohort["shard_idx"].unique())
    chosen = budget.select_shards(all_shards, shards)
    n_bytes = budget.estimate_read_bytes(
        root, n_selected=len(chosen), n_total=len(all_shards), filesystem=filesystem
    )
    refused = budget.refusal(n_bytes, force=False, hint="", root=root)
    empty = pd.DataFrame(columns=["max_gap_days", "blocks", "windows"])
    if refused:
        return GapPreview(empty, pd.Series(dtype="int64"), 0, int(len(cohort)), n_bytes, refused)

    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
    counts = {b: [0, 0] for b in budgets}
    days_all: list[pd.DataFrame] = []
    n_sampled = 0
    for shard in chosen:
        ids = [str(p) for p in cohort.loc[cohort["shard_idx"] == shard, "participant_id"]]
        epochs = canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=epoch_length_s, participant_ids=ids,
            filesystem=filesystem, progress=False,
        )["epochs"]
        days_all.append(segments.recorded_days_from_epochs(epochs))
        for _, person in epochs.groupby("participant_id", sort=False):
            n_sampled += 1
            for b in budgets:
                counts[b][1] += len(classical.place_windows(
                    person, epoch_length_s=epoch_length_s, length=length, step_size=step_size,
                    max_gap_days=b, respect_sessions=respect_sessions, deployment_regime=regime,
                ))
    days = pd.concat(days_all, ignore_index=True) if days_all else pd.DataFrame(
        columns=["participant_id", "date"])
    for b in budgets:
        if len(days):
            counts[b][0] = len(segments.find_coverage_blocks(
                days, max_gap_days=b, respect_sessions=respect_sessions, deployment_regime=regime,
            ))
    rows = pd.DataFrame(
        [{"max_gap_days": b, "blocks": c[0], "windows": c[1]} for b, c in counts.items()]
    )
    gaps = segments.gap_histogram(days) if len(days) else pd.Series(dtype="int64")
    return GapPreview(rows, gaps, n_sampled, int(len(cohort)), n_bytes, None)


#: Where the Features pane sends a reader: what each feature measures, what a
#: gap does to the windows, and the windowing guide.
FEATURES_METHODS_PAGE: str = "user-guide/features/circadian-and-descriptive.md"
GAP_METHODS_PAGE: str = _FEATURES + "#windows"
WINDOWING_PAGE: str = _FEATURES + "#the-six-settings-with-no-default"


@dataclasses.dataclass(frozen=True)
class WindowFit:
    """Where windows of one configuration fit in a dataset, measured from its coverage table.

    Attributes
    ----------
    whole_days : tuple of int
        Each unbroken stretch's whole days (``classical.block_whole_days``):
        the longest window it can hold.
    n_windows : int
        The windows the sweep would write, all participants
        (``classical.place_windows_from_coverage``, the sweep's own placement).
    n_people, n_participants : int
        Participants with at least one window; participants in the table.
    refusal : str or None
        Why nothing was measured: no complete coverage table at this
        resolution, a read over the byte budget, or settings the dataset refuses.
    """

    whole_days: tuple[int, ...]
    n_windows: int
    n_people: int
    n_participants: int
    refusal: str | None = None

    @property
    def measured(self) -> bool:
        return self.refusal is None and bool(self.whole_days)


def window_fit(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    length: int,
    step_size: int,
    max_gap_days: int,
    respect_sessions: bool,
    filesystem=None,
) -> WindowFit:
    """Whether windows of these settings fit the recordings, before anything is computed.

    A window must lie inside one unbroken stretch's whole days, so a dataset
    of short recordings (an E4's two-day battery) can hold no window of a
    week at all, and the sweep would write nothing. Read from the coverage
    table alone, one row per recorded day, priced and refused over the byte
    budget like every read from the page.
    """
    from riseup.preprocessing.io import budget
    from riseup.preprocessing.windowing import classical

    nothing = WindowFit((), 0, 0, 0)
    n_bytes = budget.table_bytes(root, table="coverage", filesystem=filesystem, epoch_length_s=epoch_length_s)
    refused = budget.refusal(n_bytes, force=False, hint="", root=root)
    if refused:
        return dataclasses.replace(nothing, refusal=refused)
    try:
        coverage = canonical.read_canonical_tables(
            root, tables=["coverage"], epoch_length_s=epoch_length_s, require_complete=True,
            filesystem=filesystem, progress=False,
        )["coverage"]
        regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
        shared = dict(max_gap_days=max_gap_days, respect_sessions=respect_sessions,
                      deployment_regime=regime)
        blocks = classical.block_whole_days(coverage, **shared)
        placed = classical.place_windows_from_coverage(coverage, length=length, step_size=step_size,
                                                       **shared)
    except (FileNotFoundError, ValueError, OSError) as error:
        return dataclasses.replace(nothing, refusal=str(error))
    person = schema.PARTICIPANT_ID_COLUMN
    return WindowFit(
        whole_days=tuple(int(d) for d in blocks["whole_days"]),
        n_windows=len(placed),
        n_people=int(placed[person].nunique()),
        n_participants=int(coverage[person].nunique()),
    )


def window_fit_words(fit: WindowFit, *, length: int, gap_chosen: bool) -> str | None:
    """What :func:`window_fit` found, in words; ``None`` when nothing was measured.

    The first paragraph says how long the stretches are (``0 to 2 whole days``),
    the second what ``length``-day windows give: how many, for how many people,
    or that none fits. Preprocess ▸ Features and Study design ③ say it alike.
    """
    import pandas as pd

    if not fit.measured:
        return None
    days = pd.Series(fit.whole_days)
    low, high, most = int(days.min()), int(days.max()), int(days.mode().iloc[0])
    held = f"{high} whole day" + ("" if high == 1 else "s") if low == high else (
        f"{low} to {high} whole days (most: {most})")
    stretches = (f"Each unbroken stretch of your recordings holds {held}, counting the days "
                 "recorded from midnight to midnight"
                 + ("." if gap_chosen else ", before any gap is bridged (② below)."))
    if fit.n_windows == 0:
        longest = (f"the longest any stretch holds is {plural(high, 'day')}" if high
                   else "no stretch holds a whole day")
        return (f"{stretches}\n\n**No {length}-day window fits**, so nothing would be computed: "
                f"a window must lie within one stretch's whole days, and {longest}.")
    short = int((days < length).sum())
    gives = (f"These settings give **{plural(fit.n_windows, 'window')}** for {fit.n_people:,} "
             f"of {fit.n_participants:,} people.")
    if short:
        gives += (f" {short:,} of {plural(len(days), 'stretch')} hold fewer than "
                  f"{plural(length, 'whole day')} and give none.")
    return f"{stretches}\n\n{gives}"


def feature_run_words(outcome: t.Mapping[str, t.Any], values: t.Mapping[str, t.Any]) -> str:
    """How a finished sweep went, in words: its windows, and what its quality check speaks for.

    A window's quality check (``qc_pass``) says only whether its circadian
    features are usable, so a sweep whose windows are all shorter than the
    valid days those features need passes none, by design: read as "0 passing",
    a complete run would look like a failed one. ``values`` are the run's
    settings by ``dest`` (``build_estimate.values_from_argv``); the outcome is
    what the runner recorded (``n_windows``, ``n_windows_passing_qc``).
    """
    from riseup.preprocessing.windowing import classical

    if outcome.get("n_windows") is None:
        return ""
    n, passing = int(outcome["n_windows"]), int(outcome.get("n_windows_passing_qc") or 0)
    length = values.get("window_length")
    lengths = [int(x) for x in (length if isinstance(length, (list, tuple)) else [length]) if x is not None]
    need = values.get("min_valid_days_per_window")
    if lengths and need is not None and not any(classical.circadian_applies(x, int(need)) for x in lengths):
        days = " and ".join(f"{x}-day" for x in lengths)
        return (f"{plural(n, 'window')}, each with the average and variability (mean, sd, cv). The "
                f"circadian features need at least {int(need)} valid days, more than a {days} "
                "window holds, so they were not calculated.")
    return f"{plural(n, 'window')}; the circadian features are usable in {passing:,} of them."


def ceiling_label(signal: str, epoch_length_s: int) -> str:
    """The ceiling's label, naming the signal it bounds and the epoch one value covers."""
    from riseup.viz.views import recording as recording_view

    name = recording_view.CHANNEL_LABELS.get(signal, signal)
    return f"Ceiling on {name[:1].lower()}{name[1:]}, per {duration_words(epoch_length_s)}"


def sessions_bound_windows(root: paths.StorePath, *, filesystem=None) -> bool:
    """Whether a window must stay inside one session here: on an episodic dataset nothing else is allowed.

    ``segments.find_coverage_blocks`` refuses ``respect_sessions=False`` on a
    root whose description declares ``DeploymentRegime`` ``"episodic"``.
    """
    return canonical.dataset_deployment_regime(root, filesystem=filesystem) == "episodic"


def split_choices(summaries: t.Sequence[t.Any]) -> dict[str, tuple[str, ...]]:
    """The frozen splits a sweep can take one set of, each with its sets.

    ``summaries`` are ``viz.views.model.split_summaries``; a split that could
    not be read is left out, as are the rows a split assigns to no set. The sets
    are pre-training's parts by their identifiers, in their own order
    (``splits.PRETRAIN_SETS``), as the runner's ``--split-set`` takes them; a
    page shows each in the glossary's words (``split_use.set_words``).
    """
    return {s.name: tuple(k for k in splits.PRETRAIN_SETS if s.sets.get(k))
            for s in summaries if s.problem is None and s.frozen}


__all__ = [
    "ACTION_BUILD_AGAIN",
    "BUILD_AGAIN_STEP",
    "EXIT_BAD_OPTIONS",
    "NOBODY_WRITTEN_WORDS",
    "STOP_EXIT_CODES",
    "built_nobody",
    "wrote_nobody",
    "ACTION_RECORD_FINISHED",
    "BUILD_RECORD_STEP",
    "RECORD_FINISHED_WORDS",
    "ACTION_DERIVE_FIRST",
    "BUILD_DERIVE_STEP",
    "BUILD_RECORDED_WORDS",
    "LEFT_OPEN_WORDS",
    "BUILD_RUNNERS",
    "left_open_by",
    "optional_tables_of",
    "StoppedNext",
    "TABLE_STATE_WORDS",
    "stays_open_words",
    "recorded_during",
    "recorded_resolutions",
    "stopped_next",
    "WITHOUT_SENSOR_GROUP_WORDS",
    "WithoutSensors",
    "without_sensors",
    "without_sensors_words",
    "BUILD_REBUILD_STEP",
    "BUILD_RESUME_STEP",
    "last_build_words",
    "resume_argv",
    "with_data_root",
    "FEATURES_AFTER_BUILD_STEP",
    "FEATURES_METHODS_PAGE",
    "feature_run_words",
    "GAP_METHODS_PAGE",
    "WINDOWING_PAGE",
    "WindowFit",
    "ceiling_label",
    "duration_adjective",
    "sessions_bound_windows",
    "split_choices",
    "window_fit",
    "window_fit_words",
    "command_error",
    "refused_command_words",
    "ACTION_BUILD",
    "ACTION_COMPUTE",
    "ACTION_RECOMPUTE",
    "FEATURES_RUNNER",
    "FeatureTarget",
    "GAP_PREVIEW_BUDGETS",
    "GapPreview",
    "QUALITY_CHANNELS",
    "SweepCost",
    "WINDOW_SETTINGS",
    "config_values",
    "cosinor_transforms_for",
    "feature_action",
    "feature_build_words",
    "feature_caveat_words",
    "feature_progress",
    "feature_slug",
    "feature_target",
    "gap_preview",
    "hourly_wear_rules_for",
    "managed_settings",
    "sweep_cost",
    "sweepable",
    "sweepable_signals",
    "ACTION_FINISH",
    "ACTION_MONITOR",
    "ACTION_REBUILD",
    "ACTION_RESUME",
    "ABOVE_ZERO",
    "AOU_INSTALLED",
    "Action",
    "COMMON_SETTINGS",
    "ETA_MIN_BATCHES",
    "FIRST_BATCH_WORDS",
    "FeatureSet",
    "GROUP_ADVANCED",
    "GROUP_COMMON",
    "GROUP_REQUIRED",
    "Guide",
    "MANAGED_SETTINGS",
    "OVER_ESTIMATE_CAUSE",
    "OWN_TABLES",
    "OWN_TABLES_AGAIN_STEP",
    "OWN_TABLES_REBUILD_STEP",
    "OWN_TABLES_RESUME_STEP",
    "PATHWAYS",
    "PROGRESS_TABLE",
    "Pathway",
    "Progress",
    "SETTINGS_GUIDE",
    "STORE_ABSENT",
    "STORE_COMPLETE",
    "STORE_PARTIAL",
    "STORE_STALE",
    "SUGGEST_CLOSEST",
    "SUGGEST_NONE",
    "SUGGEST_ONE",
    "SUGGEST_OWN",
    "SUGGEST_SEVERAL",
    "Setting",
    "Step",
    "StoreSummary",
    "Suggestion",
    "TABLES_RUNNERS",
    "NO_SHORT_NAME_WORDS",
    "SOURCE_ASKED_WORDS",
    "SOURCE_SETTING",
    "action_for",
    "asks_for_source",
    "check_pathway",
    "with_source_asked",
    "command_text",
    "compose_argv",
    "is_remote",
    "live_progress_words",
    "missing_required",
    "offered_pathways",
    "own_tables_report",
    "progress",
    "settings_for",
    "store_summary",
    "suggest_pathway",
    "time_left",
    "wanted_config",
    "without_overwrite",
]
