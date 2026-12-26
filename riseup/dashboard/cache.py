"""Streamlit caching, applied here and never inside ``riseup.viz``.

Streamlit re-runs the whole script on every interaction, so an uncached read
against a cohort-scale store re-executes on every widget change. That is not a
theoretical worry: on a governed platform, the egress alert that watches a
session counts bytes, not intent.

The view models are pure functions returning frames, which is exactly what
``st.cache_data`` is built for -- so the purity rule and the caching strategy
are the same rule seen from two sides. Applying the decorator **here** rather
than in the library is what keeps ``riseup.viz`` importable with no streamlit
installed, and what would let a different front end reuse every view model
unchanged.

Three kinds of thing are kept:

- **Reads**. Those that take a ``root`` are all dropped together by
  :func:`forget_root` (a test finds every cached function taking a ``root`` and
  holds it to that).
- **One whole raw recording** (:func:`raw_session_frames`), kept as the one
  object every rerun shares rather than copied out of the cache on each.
- **The images of the slowest figures** (:func:`actigram_png`,
  :func:`windowing_sketch_png`, :func:`split_sketch_png`): encoding a figure
  as ``st.pyplot`` does costs most of a rerun, so the encoded bytes are kept,
  keyed on everything the picture is drawn from, and shown with
  :func:`show_png`.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import typing as t

import streamlit as st

from riseup.dashboard import jobs
from riseup.dashboard import machine as machine_reader
from riseup.preprocessing import datasets
from riseup.preprocessing.tables import participants as participants_table
from riseup.viz.render import mpl
from riseup.viz.views import build_estimate as build_estimate_view
from riseup.viz.views import cohort as cohort_view
from riseup.viz.views import cohort_labels as cohort_labels_view
from riseup.viz.views import cohort_summary as cohort_summary_view
from riseup.viz.views import dataset as dataset_view
from riseup.viz.views import features as features_view
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import qc_record as qc_record_view
from riseup.viz.views import raw as raw_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import split_example as split_example_view
from riseup.viz.views import split_use as split_use_view
from riseup.viz.views import study_design as study_design_view
from riseup.viz.views import windowing_example as windowing_example_view
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths

#: How many roots' participants reads to keep. A user looks at one dataset at a
#: time; a handful covers switching back and forth without growing unbounded.
_MAX_ROOTS: int = 4

#: Per root, the newest outcome of a run this app launched there that its cached
#: reads were already dropped for (:func:`forget_root_after_runs`). Kept at module
#: level, as the cache itself is: ``st.cache_data`` is shared by every session of
#: this process, so a refresh one session makes serves them all.
_RUNS_ENDED: dict[str, float] = {}


@st.cache_data(show_spinner="Looking at this computer...")
def this_machine():
    """Cached :func:`riseup.dashboard.machine.read`, once: a computer does not change while the app runs, and asking
    which engine it has takes a few seconds.

    Returns
    -------
    riseup.viz.views.machine.Machine
    """
    return machine_reader.read()


@st.cache_data(show_spinner="Reading the dataset folder...")
def describe_root(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.dataset.describe_root`.

    Parameters
    ----------
    root : str
        The resolved root, as a string so that it hashes.
    _filesystem : pyarrow.fs.FileSystem, optional
        Leading underscore: Streamlit excludes such arguments from the cache
        key. A filesystem handle is not hashable and is a property of *how* the
        root is reached rather than of what it contains, so the root string is
        the whole key.

    Returns
    -------
    riseup.viz.views.dataset.RootReport
    """
    return dataset_view.describe_root(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the participants file...", max_entries=_MAX_ROOTS)
def read_participants(root: str, _filesystem: t.Any | None = None):
    """Cached ``tables.participants.read_participants`` -- the file as supplied."""
    return participants_table.read_participants(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Profiling the columns...", max_entries=_MAX_ROOTS)
def profile_participants(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort.profile_participants` at the default settings."""
    return cohort_view.profile_participants(read_participants(root, _filesystem))


@st.cache_data(max_entries=64)
def describe_column(root: str, column: str, _filesystem: t.Any | None = None,
                    count: str = cohort_view.COUNT_PEOPLE):
    """Cached :func:`riseup.viz.views.cohort.describe_column`, one column and count at a time."""
    return cohort_view.describe_column(read_participants(root, _filesystem), column, count=count)


@st.cache_data(max_entries=_MAX_ROOTS * 2)
def raw_sessions(root: str, pathway: str, participant_id: str):
    """Cached :func:`riseup.viz.views.raw.sessions`: listings and file headers only."""
    return raw_view.sessions(root, pathway, participant_id)


#: **One raw recording in memory at a time**: an Axivity session
#: can be gigabytes as a frame, so the cache holds exactly one and opening another
#: recording releases it.
@st.cache_resource(show_spinner="Reading the whole recording...", max_entries=1)
def raw_session_frames(root: str, pathway: str, participant_id: str, session_id: str):
    """Cached :func:`riseup.viz.views.raw.read_session` -- the whole-file pathways.

    **The one object, shared, never a copy.** ``st.cache_data`` would hand back
    a fresh unpickled copy of the whole recording on every rerun, and keep a
    pickled one besides: a second recording's worth of memory, and most of a
    second, for each move of the window. So it is a resource, and nothing may
    change it: the page only cuts windows from it with
    :func:`riseup.viz.views.raw.slice_frames`, which copies what it keeps and
    leaves the recording as it was (a test holds it to that).
    """
    return raw_view.read_session(root, pathway, participant_id, session_id)


@st.cache_data(show_spinner="Reading the recording...", max_entries=4)
def raw_window(root: str, pathway: str, participant_id: str, session_id: str,
               start, end, min_block_s: float | None = None):
    """Cached :func:`riseup.viz.views.raw.read_window` -- the pathways that read a window."""
    return raw_view.read_window(root, pathway, participant_id, session_id, start=start, end=end,
                                min_block_s=min_block_s)


@st.cache_data(max_entries=_MAX_ROOTS)
def column_words(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort.dictionary_words` of the root's ``participants.json``.

    A dictionary that cannot be read gives no words: the columns are written
    as the file writes them, and the dictionary check reports why.
    """
    try:
        dictionary = participants_table.read_dictionary(root, filesystem=_filesystem)
    except (ValueError, OSError):
        dictionary = None
    return cohort_view.dictionary_words(dictionary)


@st.cache_data(max_entries=_MAX_ROOTS)
def filter_columns(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort.filter_columns` at the default settings."""
    return cohort_view.filter_columns(read_participants(root, _filesystem))


@st.cache_data(max_entries=16)
def plan_summary(root: str, people: tuple[str, ...], read_all: bool,
                 _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_summary.plan_summary`: listings only."""
    return cohort_summary_view.plan_summary(root, people, read_all=read_all,
                                            filesystem=_filesystem)


@st.cache_data(show_spinner="Measuring the recordings...", max_entries=8)
def summarise(root: str, people: tuple[str, ...], read_all: bool,
              _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_summary.summarise` for that plan: a priced read."""
    plan = plan_summary(root, people, read_all, _filesystem)
    return plan, cohort_summary_view.summarise(root, plan, filesystem=_filesystem)


@st.cache_data(show_spinner="Measuring each session...", max_entries=8)
def summarise_sessions(root: str, people: tuple[str, ...], read_all: bool,
                       _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_summary.summarise` per session, for that plan."""
    plan = plan_summary(root, people, read_all, _filesystem)
    return cohort_summary_view.summarise(root, plan, by_session=True, filesystem=_filesystem)


@st.cache_data(show_spinner="Measuring the longest stretches...", max_entries=16)
def longest_stretches(root: str, people: tuple[str, ...], read_all: bool, max_gap_days: int,
                      by_session: bool = False, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_summary.longest_stretches` for that plan."""
    plan = plan_summary(root, people, read_all, _filesystem)
    return cohort_summary_view.longest_stretches(root, plan, max_gap_days=max_gap_days,
                                                 by_session=by_session, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS * 4)
def session_values(root: str, column: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_summary.session_values`, with the store's sessions table if any."""
    return cohort_summary_view.session_values(
        read_participants(root, _filesystem), column,
        sessions=cohort_summary_view.read_sessions_table(root, filesystem=_filesystem))


@st.cache_data(max_entries=_MAX_ROOTS)
def epoch_lengths(root: str, _filesystem: t.Any | None = None) -> list[int]:
    """The resolutions the store holds, finest first. Listings only."""
    return sorted(canonical.available_epoch_lengths(root, filesystem=_filesystem))


@st.cache_data(show_spinner="Listing participants...", max_entries=_MAX_ROOTS * 2)
def list_participants(root: str, epoch_length_s: int, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.recording.list_participants` (listings only)."""
    return recording_view.list_participants(
        root, epoch_length_s=epoch_length_s, filesystem=_filesystem
    )


@st.cache_data(show_spinner="Finding a recording to open on...", max_entries=_MAX_ROOTS * 2)
def opening_participant(root: str, participants: tuple[str, ...], _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.recording.opening_participant`, asked of ``daily`` a batch at a time."""
    return recording_view.opening_participant(
        participants,
        recording_view.valid_day_lookup(root, participants, filesystem=_filesystem),
    )


@st.cache_data(show_spinner="Reading this participant...", max_entries=8)
def load_recording(root: str, participant_id: str, epoch_length_s: int,
                   _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.recording.load_recording`: one person, 1-4 MB."""
    return recording_view.load_recording(
        root, participant_id, epoch_length_s=epoch_length_s, filesystem=_filesystem
    )


@st.cache_data(max_entries=16)
def read_qc_record(root: str, participant_id: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.qc_record.read_qc_record`: one small JSON."""
    return qc_record_view.read_qc_record(root, participant_id, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def feature_sets(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.features.feature_sets`: listings and ``config.json``."""
    return features_view.feature_sets(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading this participant's windows...", max_entries=16)
def read_person_windows(root: str, participant_id: str, slug: str,
                        _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.features.read_person_windows`: one shard."""
    return features_view.read_person_windows(root, participant_id, slug, filesystem=_filesystem)


@st.cache_data(show_spinner="Checking the folder...", max_entries=32)
def check_pathway(root: str, key: str, cache_root: str | None, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.check_pathway`: listings and headers only.

    Every pathway's check runs when the Preprocess tab opens, to suggest one;
    all but EmbracePlus take a tenth of a second, and that one seconds on a
    large root, so each answer is kept until the user asks to check again.
    """
    return preprocess_view.check_pathway(key, root, cache_root=cache_root, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def has_recordings(root: str, _filesystem: t.Any | None = None) -> bool:
    """Whether the root has a ``sourcedata/`` folder."""
    return paths.is_dir(paths.join(root, "sourcedata"), _filesystem)


@st.cache_data(max_entries=1)
def aou_cache_bucket() -> str | None:
    """The All of Us cache bucket on the Workbench, or ``None`` off it or where All of Us is not installed."""
    if not datasets.pathway_available("aou"):
        return None
    from riseup.preprocessing.datasets.aou import workbench

    try:
        return workbench.resolve_bucket(workbench.DEFAULT_CACHE_RESOURCE_ID)
    except workbench.WorkbenchError:
        return None


@st.cache_data(max_entries=_MAX_ROOTS * 2)
def recording_sizes(root: str, pathway: str):
    """Cached :func:`riseup.viz.views.build_estimate.recording_sizes`, or the reason there are none.

    Returns ``(sizes, None)`` or ``(None, reason)``: listings only, so seconds
    even on a cohort, and kept until a run this app launched drops the root's reads.
    """
    try:
        return build_estimate_view.recording_sizes(root, pathway), None
    except (ValueError, FileNotFoundError, OSError) as error:
        return None, str(error)


@st.cache_data(max_entries=_MAX_ROOTS * 2)
def participant_choices(root: str, pathway: str):
    """Cached :func:`riseup.viz.views.preprocess.participant_choices`: a file or a listing, read once."""
    return preprocess_view.participant_choices(root, pathway)


@st.cache_data(max_entries=_MAX_ROOTS)
def eplus_index_state(root: str) -> tuple[str, str]:
    """``("current" | "absent" | "stale", reason)`` for an EmbracePlus root's index."""
    from riseup.preprocessing.datasets.eplus import materialize

    status, reason = materialize.status(root, check_participants=True)
    return status.value, reason


@st.cache_data(max_entries=_MAX_ROOTS * 2)
def sweepable_signals(root: str, epoch_length_s: int, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.sweepable_signals` (from the epoch files' footers, the whole table)."""
    return preprocess_view.sweepable_signals(root, epoch_length_s=epoch_length_s,
                                             filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS * 2)
def sweep_cost(root: str, epoch_length_s: int, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.sweep_cost` (listings only)."""
    return preprocess_view.sweep_cost(root, epoch_length_s=epoch_length_s, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def coverage_cost(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.coverage_cost` (listings and parquet footers)."""
    return preprocess_view.coverage_cost(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Measuring a sample of participants...", max_entries=16)
def gap_preview(root: str, epoch_length_s: int, length: int, step_size: int,
                respect_sessions: bool = True, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.gap_preview`: a priced, sampled read."""
    return preprocess_view.gap_preview(root, epoch_length_s=epoch_length_s, length=length,
                                       step_size=step_size, respect_sessions=respect_sessions,
                                       filesystem=_filesystem)


@st.cache_data(show_spinner="Measuring the recordings...", max_entries=32)
def window_fit(root: str, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
               respect_sessions: bool, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.preprocess.window_fit`: the coverage table, priced and read."""
    return preprocess_view.window_fit(root, epoch_length_s=epoch_length_s, length=length,
                                      step_size=step_size, max_gap_days=max_gap_days,
                                      respect_sessions=respect_sessions, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the label files...", max_entries=_MAX_ROOTS)
def label_files(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.model.label_files`: every label file, priced reads."""
    return model_view.label_files(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the label file...", max_entries=16)
def label_rows(root: str, name: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.cohort_labels.read_rows`: one label file, through the outcome gate."""
    return cohort_labels_view.read_rows(root, name, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def label_columns(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.model.label_columns`."""
    return model_view.label_columns(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the splits...", max_entries=_MAX_ROOTS)
def split_summaries(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.model.split_summaries`."""
    return model_view.split_summaries(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the split...", max_entries=16)
def split_rows(root: str, name: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.split_use.read_split`: one frozen split, through the outcome gate."""
    return split_use_view.read_split(root, name, filesystem=_filesystem)


@st.cache_data(show_spinner=False, max_entries=16)
def split_record(root: str, name: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.split_use.read_split_record`: one frozen split's freeze record, through the
    outcome gate; ``None`` where it cannot be read."""
    return split_use_view.read_split_record(root, name, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def participant_column_kinds(root: str, _filesystem: t.Any | None = None) -> dict[str, str]:
    """Cached :func:`riseup.viz.views.model.participant_column_kinds`."""
    return model_view.participant_column_kinds(root, filesystem=_filesystem)


@st.cache_data(max_entries=16)
def label_source_columns(root: str, preset: str, labelling: str | None,
                         _filesystem: t.Any | None = None) -> tuple[str, ...]:
    """Cached ``riseup.experiments.design.label_source_columns``."""
    from riseup.experiments import design

    return design.label_source_columns(root, preset, labelling, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def stratify_columns(root: str, _filesystem: t.Any | None = None):
    """Cached :func:`riseup.viz.views.model.stratify_columns`."""
    return model_view.stratify_columns(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading what this dataset can answer...", max_entries=_MAX_ROOTS)
def analyses_for(root: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.compose.analyses_for``: each analysis on each label file, with its words."""
    from riseup.experiments import compose

    return compose.analyses_for(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Counting the people who hold more than one label...", max_entries=16)
def several_labels(root: str, task_json: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.compose.several_labels`` of one task (its spec as sorted JSON, so it hashes)."""
    import json

    from riseup.experiments import compose

    return compose.several_labels(root, json.loads(task_json), filesystem=_filesystem)


@st.cache_data(show_spinner="Finding the people with windows in this study...", max_entries=16)
def people_with_windows(root: str, task_json: str, _filesystem: t.Any | None = None):
    """The people with windows in one task, and the groups their windows are in: the task's units built as an
    experiment's plan builds them (``tasks.support.build_task``, as ``compose.several_labels`` builds them), reduced
    by :func:`riseup.viz.views.split_use.people_with_windows`; keyed by the task's spec as sorted JSON, so it hashes.

    Returns ``(people, None)``, or ``(None, reason)`` where the task cannot be built on this root: its loader refuses
    it (prefixed ``task:``), the library refuses it (``tasks.support.NotSupported``), or a read fails. The reason is
    kept, not shown: Study design ⑤ then counts the people dealt into the split, and the end of the page shows the
    library's refusal once the study is composed.
    """
    built, reason = _built_task(root, task_json, _filesystem)
    if built is None:
        return None, reason
    return split_use_view.people_with_windows(built.units, groups=built.spec.target_kind == "classes"), None


@st.cache_data(show_spinner="Counting the people in each fold...", max_entries=16)
def fold_sizes(root: str, task_json: str, _filesystem: t.Any | None = None):
    """How many people each fold of one task's split holds, of each of its groups: the task's units built as
    :func:`people_with_windows` builds them, counted by :func:`riseup.viz.views.models_view.fold_sizes` (a column per
    class of a task of classes that is not a clustering; one column of people otherwise); keyed by the task's spec as
    sorted JSON. ``None`` where the task cannot be built on this root (the experiment's check then says why) or its
    split has no folds."""
    built, _ = _built_task(root, task_json, _filesystem)
    if built is None:
        return None
    spec = built.spec
    groups = list(spec.class_names) if spec.target_kind == "classes" and not spec.clustering else None
    return models_view.fold_sizes(built.units, groups=groups)


@st.cache_data(show_spinner="Counting the study's results...", max_entries=16)
def results_count(root: str, task_json: str, _filesystem: t.Any | None = None) -> int | None:
    """How many results one task gives at its level: its units built as :func:`people_with_windows` builds them,
    counted by :func:`riseup.viz.views.study_design.results_count`; keyed by the task's spec as sorted JSON. ``None``
    where the task cannot be built on this root (the end of Study design then shows the library's refusal, or
    nothing)."""
    built, _ = _built_task(root, task_json, _filesystem)
    if built is None:
        return None
    return study_design_view.results_count(built.units, level=built.spec.level)


def _built_task(root: str, task_json: str, filesystem: t.Any | None):
    """One task's units, built as an experiment's plan builds them (``tasks.support.build_task``): ``(built, None)``,
    or ``(None, reason)`` where the loader refuses the task (prefixed ``task:``), the library refuses it
    (``tasks.support.NotSupported``) or a read fails."""
    import json

    from riseup.models.tasks import spec as task_spec
    from riseup.models.tasks import support

    try:
        loaded = task_spec.load(json.loads(task_json))
    except task_spec.TaskSpecError as error:
        return None, f"task: {error}"
    try:
        return support.build_task(root, loaded, filesystem=filesystem), None
    except (ValueError, OSError) as error:  # support.NotSupported is a ValueError; a refused or failed read too
        return None, str(error)


@st.cache_data(show_spinner=False, max_entries=64)
def check_experiment(task_json: str, experiment_json: str) -> str | None:
    """Cached ``riseup.experiments.specs.check_specs`` of one task and one experiment: the loaders' check, run on
    every redraw of Models once the experiment composes (it reads no data and takes about a millisecond).

    Parameters
    ----------
    task_json, experiment_json : str
        The two specs as ``json.dumps(..., sort_keys=True)`` writes them, so they hash; the experiment's ``task``
        field is replaced by the task for the check, whatever it says.

    Returns
    -------
    str or None
        The refusal's text, in the loaders' own words (``specs.SpecsRefused``), or ``None`` where both specs pass.
        Every step that shows the check, and the launch, read this one function, so they never disagree.
    """
    import json

    from riseup.experiments import specs

    try:
        specs.check_specs(json.loads(task_json), json.loads(experiment_json))
    except specs.SpecsRefused as error:
        return str(error)
    return None


@st.cache_data(max_entries=_MAX_ROOTS)
def night_root(root: str, _filesystem: t.Any | None = None):
    """What the root says of the nights a model may read (``compose.night_root``): the columns of its table of nights
    it declares unusable, and why none can be read as it stands, if so. Dropped with the root's other reads."""
    from riseup.experiments import compose

    return compose.night_root(root, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def night_columns_without_values(root: str, _filesystem: t.Any | None = None) -> tuple[str, ...]:
    """Cached :func:`riseup.viz.views.model.night_columns_without_values`: the measures of a night that hold no
    value on the root (footers only where they tell). Dropped with the root's other reads."""
    return model_view.night_columns_without_values(root, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS * 4)
def unit_feature_sets(root: str, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
                      _filesystem: t.Any | None = None) -> list[str]:
    """Cached ``riseup.experiments.compose.feature_sets``: the stores whose windows are a task's units."""
    from riseup.experiments import compose

    return compose.feature_sets(root, epoch_length_s=epoch_length_s, length=length, step_size=step_size,
                                max_gap_days=max_gap_days, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS * 4)
def refused_unit_feature_sets(root: str, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
                              _filesystem: t.Any | None = None) -> dict[str, str]:
    """Cached ``riseup.experiments.compose.refused_feature_sets``: the stores whose windows are a task's units but
    which a model refuses, each with why."""
    from riseup.experiments import compose

    return compose.refused_feature_sets(root, epoch_length_s=epoch_length_s, length=length, step_size=step_size,
                                        max_gap_days=max_gap_days, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def recorded_experiments(root: str, _filesystem: t.Any | None = None) -> list[str]:
    """Cached ``analysis.io.results.list_experiments``: the complete experiment records."""
    from riseup.analysis.io import results

    return results.list_experiments(root, filesystem=_filesystem)


@st.cache_data(max_entries=64)
def experiment_record(root: str, analysis_id: str, _filesystem: t.Any | None = None) -> dict:
    """Cached ``analysis.io.results.read_record``: one experiment's ``record.json``, without its tables."""
    from riseup.analysis.io import results

    return results.read_record(root, analysis_id, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the experiment...", max_entries=16)
def read_experiment(root: str, analysis_id: str, _filesystem: t.Any | None = None):
    """Cached ``analysis.io.results.read_experiment``: the record and its tables, gated."""
    from riseup.analysis.io import results

    return results.read_experiment(root, analysis_id, filesystem=_filesystem)


@st.cache_data(max_entries=_MAX_ROOTS)
def task_nodes(root: str, _filesystem: t.Any | None = None):
    """Cached ``analysis.leaderboard.recorded_task_nodes``."""
    from riseup.analysis import leaderboard

    return leaderboard.recorded_task_nodes(root, filesystem=_filesystem)


@st.cache_data(show_spinner="Gathering the experiments on this task...", max_entries=16)
def task_views(root: str, task_node: str, _filesystem: t.Any | None = None):
    """Cached ``analysis.leaderboard.task_view`` and ``experiments_view`` of one task node."""
    from riseup.analysis import leaderboard

    return (leaderboard.task_view(root, task_node, filesystem=_filesystem),
            leaderboard.experiments_view(root, task_node, filesystem=_filesystem))


@st.cache_data(show_spinner="Reading the scored people...", max_entries=8)
def scored_rows(root: str, analysis_id: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.readers.scored_rows``: a recorded experiment's held-out rows, rebuilt."""
    from riseup.experiments import readers

    return readers.scored_rows(root, analysis_id, filesystem=_filesystem)


@st.cache_data(max_entries=16)
def failed_trials(root: str, analysis_id: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.readers.failed_trials``: each failed trial of an experiment's searches, with why."""
    from riseup.analysis.io import results
    from riseup.experiments import readers

    return readers.failed_trials(root, results.read_record(root, analysis_id, filesystem=_filesystem),
                                 filesystem=_filesystem)


@st.cache_data(max_entries=16)
def kept_records(root: str, analysis_id: str, _filesystem: t.Any | None = None) -> dict:
    """Cached ``riseup.experiments.readers.kept_records``: each rung's kept model's ``kept.json``."""
    from riseup.experiments import readers

    return readers.kept_records(root, analysis_id, filesystem=_filesystem)


@st.cache_data(max_entries=16)
def experiment_places(root: str, analysis_id: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.places.experiment_places``: where an experiment's files are, from its writers, the
    explanations on the root read once (:func:`explanations`, shared with the explanation pane)."""
    from riseup.experiments import places

    return places.experiment_places(root, analysis_id, filesystem=_filesystem,
                                    explanations=explanations(root, None, _filesystem))


@st.cache_data(show_spinner="Reading the clusters...", max_entries=8)
def clusters(root: str, analysis_id: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.readers.clusters``: a clustering's assignments on its held-out side, rebuilt."""
    from riseup.experiments import readers

    return readers.clusters(root, analysis_id, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the clusters against this label file...", max_entries=16)
def overlap_with(root: str, analysis_id: str, labelling: str, _filesystem: t.Any | None = None):
    """Cached ``riseup.experiments.readers.overlap_with``: every rung's clusters against one label file."""
    from riseup.experiments import readers

    return readers.overlap_with(root, clusters(root, analysis_id, _filesystem), labelling, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the comparisons kept...", max_entries=16)
def cluster_comparisons(root: str, analysis_id: str, _filesystem: t.Any | None = None) -> list[dict]:
    """Cached ``riseup.experiments.readers.cluster_comparisons``: every comparison of a clustering with a label file
    kept on the dataset, newest first, each with what its label file is now (``label_file``, ``stale``)."""
    from riseup.experiments import readers

    return readers.cluster_comparisons(root, analysis_id, filesystem=_filesystem)


@st.cache_data(max_entries=16)
def explanations(root: str, kept_id: str | None, _filesystem: t.Any | None = None) -> list:
    """Cached ``riseup.experiments.readers.explanations``: a kept model's explanation runs, from their manifests."""
    from riseup.experiments import readers

    return readers.explanations(root, kept_id=kept_id, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading the explanation...", max_entries=8)
def explanation(root: str, run_id: str, _filesystem: t.Any | None = None, written: float | None = None):
    """Cached ``riseup.experiments.readers.explanation``: one complete explanation, its tables gated, and which rows
    its attributions hold (the rows a figure draws are :func:`attribution_slice`'s). ``written`` is
    ``readers.attributions_written``, a key only: the file written again (``--overwrite`` while the app is open),
    the explanation is read again."""
    from riseup.experiments import readers

    return readers.explanation(root, run_id, filesystem=_filesystem)


@st.cache_data(show_spinner="Reading what this figure draws...", max_entries=16)
def attribution_slice(root: str, run_id: str, _filesystem: t.Any | None = None, written: float | None = None, *,
                      columns: tuple[str, ...] | None = None, method: str | None = None, axis: str | None = None,
                      output: str | None = None, input: str | tuple[str, ...] | None = None,
                      participant_id: str | None = None):
    """Cached ``models.io.runs.read_attribution_slice`` of one complete explanation, only what a figure draws: the
    rows whose ``method``, ``axis``, ``output``, ``input`` (one of them, for a tuple) and ``participant_id`` are the
    ones given (any, where ``None``), in the file's order, and of them only ``columns``. A figure drawn from it is the
    figure drawn from the whole table, which it filters the same way; the whole table is never held here.

    ``written`` is the ``Explanation.written`` the slice is paired with (``readers.attributions_written``), a key
    only: a slice of the file as it was is never handed out beside an index of the file written again."""
    from riseup.models.io import runs

    return runs.read_attribution_slice(root, run_id, filesystem=_filesystem, columns=columns, method=method,
                                       axis=axis, output=output, input=input, participant_id=participant_id)


@st.cache_data(max_entries=8)
def explanation_manifest(root: str, run_id: str, _filesystem: t.Any | None = None,
                         written: float | None = None) -> dict:
    """Cached ``models.io.runs.read_manifest`` of one explanation run (``runs/explain-<h16>/manifest.json``), empty
    where it has none: the record whose level its intervals are read at (``experiments.results.record_level``).
    ``written`` is :func:`explanation`'s key, so the two are read again together."""
    from riseup.models.io import runs

    return runs.read_manifest(runs.run_dir(root, run_id), filesystem=_filesystem) or {}


@st.cache_data(max_entries=1)
def foundation_models() -> dict[str, t.Any]:
    """Every foundation model of the catalogue as plain data (``viz.views.foundation.model_from``): its card
    (``catalogue.card_for``), how it reads a window (``base.facts``), its pinned weights (``catalogue.weights_for``)
    and the command installing its library by hand, where it has one (``catalogue.BY_HAND``). Imports no torch and
    no model's package."""
    import dataclasses

    from riseup.models.foundation import base, catalogue
    from riseup.viz.views import foundation as foundation_view

    return {key: foundation_view.model_from(key, dataclasses.asdict(catalogue.card_for(key)), base.facts(key),
                                            dataclasses.asdict(catalogue.weights_for(key)),
                                            by_hand=catalogue.BY_HAND.get(key))
            for key in catalogue.EMBEDDERS.keys()}


@st.cache_data(max_entries=8)
def foundation_too_long(epoch_length_s: int, length: int) -> dict[str, bool]:
    """Each foundation model: whether a study's windows (``length`` days at ``epoch_length_s``) are longer than it
    reads, by the library's one rule (``foundation.base.series_length_problem``)."""
    from riseup.models.foundation import base, catalogue
    from riseup.preprocessing.windowing import dense

    per_day = dense.epochs_per_day(int(epoch_length_s))
    return {key: base.series_length_problem(key, base.max_series_length(key), window_len=int(length),
                                            epochs_per_day=per_day) is not None
            for key in catalogue.EMBEDDERS.keys()}


@st.cache_data(max_entries=8)
def foundation_design_refusals(protocol: str | None, inner: str | None, target_kind: str) -> dict[str, str | None]:
    """Each foundation model: why the experiment's design refuses it, or ``None``, by the loader's one rule
    (``models.experiment.fitted_input_refusal``) on its fitted input step (``foundation.base.facts``) and the search
    the page's readout runs (``compose.readout_body``). Imports no torch."""
    from riseup.experiments import compose
    from riseup.models import experiment
    from riseup.models.foundation import base, catalogue

    return {key: experiment.fitted_input_refusal(
        base.facts(key)["fitted_input"], protocol=protocol, inner=inner,
        search_method=compose.readout_body(target_kind, key)["search"]["method"])
        for key in catalogue.EMBEDDERS.keys()}


@st.cache_data(max_entries=1)
def foundation_library_missing() -> dict[str, bool]:
    """Each foundation model: whether its library (or torch) is missing here (``Registry.availability``)."""
    from riseup.models.foundation import catalogue

    return {key: not catalogue.EMBEDDERS.availability(key)[0] for key in catalogue.EMBEDDERS.keys()}


@st.cache_data(max_entries=1, ttl=60)
def foundation_weights_here() -> dict[str, bool]:
    """Each foundation model: whether its pinned weights are on this machine (``weights.weights_available``; downloads
    nothing). Dropped when a run this app launched ends (:func:`forget_root_after_runs`), as a download is one."""
    from riseup.models.foundation import catalogue, weights

    return {key: weights.weights_available(key) for key in catalogue.EMBEDDERS.keys()}


# --- the images of the slowest figures ----------------------------------------------------------

#: How ``st.pyplot`` encodes a figure: its documented defaults (``bbox_inches="tight"``, ``dpi=200``, PNG). The
#: images below are encoded with exactly these, and :func:`show_png` sends them as ``st.pyplot`` sends its own, so a
#: picture shown from the cache is the one ``st.pyplot`` would have shown.
PYPLOT_SAVEFIG: dict[str, t.Any] = {"bbox_inches": "tight", "dpi": 200, "format": "png"}


def figure_png(fig) -> bytes:
    """``fig`` encoded as ``st.pyplot`` encodes it (:data:`PYPLOT_SAVEFIG`)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, **PYPLOT_SAVEFIG)
    return buffer.getvalue()


def show_png(png: bytes) -> None:
    """Show a figure's image as ``st.pyplot`` shows the figure: the container's width, sent as PNG."""
    st.image(png, width="stretch", output_format="PNG")


def _content_key(view: t.Any) -> str:
    """A digest of a view model's whole content, read through its pickle.

    Every value of the model is in the bytes, so two models that would draw
    differently never share a key; a picture is then kept under what it shows,
    whatever on the page chose it.
    """
    return hashlib.blake2b(pickle.dumps(view, protocol=pickle.HIGHEST_PROTOCOL), digest_size=16).hexdigest()


def actigram_png(gram, *, title: str) -> bytes:
    """The image of :func:`riseup.viz.render.mpl.actigram_figure` for ``gram`` and ``title``, encoded once.

    Keyed on the actigram's view model (``viz.views.actigram.Actigram``) and its title, the figure's only inputs:
    every control that changes the picture (the person, the session, the dates, the channel, the scale, the log
    scale) changes one of them. A year of hourly steps takes most of a second to encode at ``st.pyplot``'s 200 dpi,
    which every rerun on the tab paid.
    """
    return _actigram_png(_content_key(gram), title, gram)


@st.cache_data(show_spinner=False, max_entries=8)
def _actigram_png(content_key: str, title: str, _gram) -> bytes:
    """:func:`actigram_png`'s cache: ``_gram`` is left out of the key, which ``content_key`` stands for."""
    return figure_png(mpl.actigram_figure(_gram, title=title))


@st.cache_data(show_spinner=False, max_entries=16)
def windowing_sketch_png(length: int, step_size: int, max_gap_days: int) -> bytes:
    """The image of Study design ③'s sketch: the example recording cut by these settings
    (:func:`riseup.viz.views.windowing_example.windowing_example`, drawn by
    :func:`riseup.viz.render.mpl.windowing_example_figure`), whose only inputs they are."""
    example = windowing_example_view.windowing_example(length=length, step_size=step_size, max_gap_days=max_gap_days)
    return figure_png(mpl.windowing_example_figure(example))


@st.cache_data(show_spinner=False, max_entries=16)
def split_sketch_png(designs: tuple[str, ...]) -> bytes:
    """The image of Study design ⑤'s sketch of ``designs``
    (:func:`riseup.viz.views.split_example.split_example`, dealt by a fixed seed, drawn by
    :func:`riseup.viz.render.mpl.split_example_figure`), whose only input they are. Keyed on the tuple as given: the
    same designs in another order are drawn again, to the same picture."""
    return figure_png(mpl.split_example_figure(split_example_view.split_example(designs)))


def forget_root_after_runs(root: str) -> None:
    """Drop ``root``'s cached reads once after each run this app launched on it ends.

    A run writes the dataset while the other tabs read it and cache what they
    read, and it may end with no page watching (the page closed, another tab
    open), so a read cached during the run would outlive it: Preprocess would
    say the tables are ready while Explore still showed none. The app calls
    this before it draws a tab. It compares the newest outcome a run wrote
    (``jobs.last_ended``) with the one already accounted for, so an ordinary
    click costs a listing of the run records and clears nothing.
    """
    ended = jobs.last_ended(root)
    if ended is None or ended <= _RUNS_ENDED.get(root, float("-inf")):
        return
    _RUNS_ENDED[root] = ended
    forget_root(root)


def forget_root(root: str) -> None:
    """Drop the cached report for one root, so the next read hits the disk.

    Needed because a store's state changes underneath a running app: a rebuild
    finishes, and a report cached as ``stale`` would keep saying so. The app
    offers this as a refresh rather than guessing when to invalidate. The
    participants reads are dropped with it: the owner may have corrected the
    file, which is exactly when they press refresh.

    **Every cached function taking a ``root`` is dropped here**, and
    ``tests/dashboard/test_cache.py`` finds them by their signature, so a new
    one left out of this list fails a test rather than showing a dataset as it
    was. The figure images go too, though only the actigram's depends on a
    dataset: a refresh redraws every figure from what is on disk now.
    """
    describe_root.clear()
    read_participants.clear()
    profile_participants.clear()
    describe_column.clear()
    filter_columns.clear()
    column_words.clear()
    raw_sessions.clear()
    recording_sizes.clear()
    participant_choices.clear()
    raw_session_frames.clear()
    raw_window.clear()
    plan_summary.clear()
    summarise.clear()
    summarise_sessions.clear()
    longest_stretches.clear()
    session_values.clear()
    epoch_lengths.clear()
    list_participants.clear()
    opening_participant.clear()
    load_recording.clear()
    read_qc_record.clear()
    feature_sets.clear()
    night_root.clear()
    night_columns_without_values.clear()
    read_person_windows.clear()
    check_pathway.clear()
    has_recordings.clear()
    eplus_index_state.clear()
    sweepable_signals.clear()
    sweep_cost.clear()
    coverage_cost.clear()
    gap_preview.clear()
    window_fit.clear()
    label_files.clear()
    label_rows.clear()
    label_columns.clear()
    label_source_columns.clear()
    split_summaries.clear()
    split_rows.clear()
    split_record.clear()
    participant_column_kinds.clear()
    stratify_columns.clear()
    analyses_for.clear()
    several_labels.clear()
    people_with_windows.clear()
    fold_sizes.clear()
    results_count.clear()
    unit_feature_sets.clear()
    refused_unit_feature_sets.clear()
    recorded_experiments.clear()
    experiment_record.clear()
    read_experiment.clear()
    task_nodes.clear()
    task_views.clear()
    scored_rows.clear()
    kept_records.clear()
    failed_trials.clear()
    experiment_places.clear()
    clusters.clear()
    overlap_with.clear()
    cluster_comparisons.clear()
    explanations.clear()
    explanation.clear()
    attribution_slice.clear()
    explanation_manifest.clear()
    foundation_weights_here.clear()
    _actigram_png.clear()
    windowing_sketch_png.clear()
    split_sketch_png.clear()
