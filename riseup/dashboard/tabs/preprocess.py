"""The Preprocess tab: build the canonical tables, and watch the run.

**It renders; it decides nothing.** Which pathway fits, which settings a
runner takes, what a store's state allows and how far a run has got are
answered in :mod:`riseup.viz.views.preprocess`; starting, stopping and
finding a run are :mod:`riseup.dashboard.jobs`. This module lays them out in
the order the work happens: what the dataset
has now, then ① where the data comes from, ② settings, ③ the command, ④ the
button -- or, while a run is writing the dataset, only its progress. A
finished store whose tables do not yet say which days hold data is offered
that step first (:func:`_render_coverage`), whichever pathway built it.

**The reader's choices outlast a visit elsewhere.** Every control that holds a setting is named a choice
(:func:`riseup.dashboard.pane.choice`) and the whole tab, both sub-tabs, is kept by one call to
:func:`riseup.dashboard.pane.keep` before anything is drawn. Streamlit forgets a control's value whenever a page run
does not draw it: while another tab or sub-tab is open, and while a run is writing the dataset (only its progress is
drawn then). Without the keep, a build's form would come back at RISE UP's defaults, not at what the reader chose.

**The long job never runs here.** A run is launched as its own process and
followed by reading the store, so the page can be closed and reopened and
still says where the run is. The one thing run in the page is *Check my
tables*, which reads a sample and takes seconds.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import importlib
import io
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import jobs
from riseup.dashboard import machine as machine_reader
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.io import canonical
from riseup.run import _entry
from riseup.run import status as run_status
from riseup.viz import docs
from riseup.viz.views import build_estimate as be
from riseup.viz.views import dataset as dataset_view
from riseup.viz.views import effort as effort_view
from riseup.viz.views import features as features_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import preprocess as pp
from riseup.viz.words import plural
from riseup.viz.words import size_words

_KEY = "riseup.preprocess"

#: The namespace of the tab's choices (:func:`riseup.dashboard.pane.keep`), shared by both sub-tabs.
PREFIX: str = _KEY

#: Past runs listed.
PREVIOUS_RUNS: int = 5

_STATE_WORDS = {
    pp.STORE_COMPLETE: "✅",
    pp.STORE_PARTIAL: "⚠️ unfinished",
    pp.STORE_STALE: "🛑 part-way through a rebuild",
    dataset_view.STATE_FROM_UNFINISHED_BUILD: "⚠️ perhaps from an earlier build",
}
_MARK = {PASS: "✅", "warn": "⚠️", FAIL: "❌"}


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Preprocess", prefixes=("riseup.preprocess",), key="preprocess")
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="no_dataset")
        return
    # Before any control is drawn, on every run, whichever sub-tab is open (the module docstring).
    pane.keep(PREFIX)
    tables_tab, features_tab = st.tabs(
        ["Canonical tables", "Features"], key=f"{_KEY}.view", on_change="rerun"
    )
    if tables_tab.open:
        with tables_tab:
            _render_tables()
    if features_tab.open:
        with features_tab:
            from riseup.dashboard.tabs import preprocess_features

            preprocess_features.render()


# --- the pane ---------------------------------------------------------------------


def _parser(runner: str) -> argparse.ArgumentParser:
    return importlib.import_module(f"riseup.run.{runner}").build_parser()


def _ours_running(root: str) -> jobs.RunRecord | None:
    for record in jobs.runs_for(root, limit=PREVIOUS_RUNS):
        if jobs.state(record) == jobs.RUNNING:
            return record
    return None


def _is_live(root: str, filesystem) -> tuple[bool, run_status.Status, jobs.RunRecord | None]:
    status = run_status.running_on(root, filesystem=filesystem)
    ours = _ours_running(root)
    return status.busy or ours is not None, status, ours


def _render_tables() -> None:
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(
        "RISE UP turns original recordings into **canonical tables**: one tidy format for "
        "every device, which the rest of the app reads. A build runs on its own, so you can "
        "close this page while it works."
    )
    methods = docs.markdown_link(pp.METHODS_PAGE, "Which methods do the work")
    reporting = docs.markdown_link(pp.REPORTING_PAGE, "the accelerometer's")
    if methods and reporting:
        st.caption(
            f"Each step's method, with its library and reference: {methods}. Writing a paper: each signal's page "
            f"ends with a paragraph to adapt for your methods section, {reporting} for one."
        )
    summary = pp.store_summary(root, filesystem=filesystem)
    live, status, ours = _is_live(root, filesystem)
    nobody = _built_nobody(root, summary)
    rerun = pp.stopped_next(root, summary.last_build, filesystem=filesystem)

    rewrite = _render_summary(root, filesystem, summary, live, status, ours, nobody=nobody, rerun=rerun)
    if live:
        _render_live(root, filesystem, status, ours)
        return
    _render_last_run(root, only=pp.TABLES_RUNNERS)
    if summary.needs_coverage:
        _render_coverage(root, filesystem)

    st.subheader("① Where the data comes from")
    pathway, cache_root, report = _render_pathway(root, filesystem)
    if rewrite is not None and pathway is not None:
        rewrite(pathway.key)
    if pathway is None or (report is not None and not report.ok):
        _render_previous_runs(root, only=pp.TABLES_RUNNERS)
        return
    if pathway.key == pp.OWN_TABLES:
        _render_own_tables(root, filesystem)
    elif pathway.key == "eplus":
        _render_eplus(root, filesystem, summary, report, nobody=nobody, rerun=rerun)
    else:
        step = pathway.steps[0]
        _render_build_step(root, filesystem, step, summary, cache_root=cache_root, report=report, nobody=nobody,
                           rerun=rerun)
    _render_previous_runs(root, only=pp.TABLES_RUNNERS)


# --- what the dataset has now -------------------------------------------------------


def _render_summary(root: str, filesystem, summary: pp.StoreSummary, live: bool, status: run_status.Status,
                    ours: jobs.RunRecord | None, *, nobody: bool = False,
                    rerun: pp.StoppedNext | None = None) -> t.Callable[[str | None], None] | None:
    """What the dataset has now. ``live``, ``status`` and ``ours`` are :func:`_is_live`'s, the one reading of
    whether a run is writing the dataset that the rest of the page reads too; ``nobody`` is :func:`_built_nobody`'s,
    ``rerun`` what a stopped build's own command would do (``pp.stopped_next``).

    Returns what writes a stopped build's warning again for the pathway chosen below it (``pp.last_build_words``'
    ``pathway``), or ``None`` where there is none: its next step depends on that pathway, which is chosen after the
    summary is drawn, so the warning keeps its place and is written first with the build pathways' words."""
    st.subheader("What this dataset has now")
    last = summary.last_build
    rewrite = None
    if not summary.tables:
        st.markdown("**Tables** none yet.")
    else:
        shown = [dataset_view.shown_state(t.state, last) for t in summary.tables]
        parts = [f"{t.label} {_STATE_WORDS.get(s, s)}" for t, s in zip(summary.tables, shown)]
        st.markdown("**Tables** " + " · ".join(parts))
    if last.unfinished:
        # Never "Built": the record says this build did not finish, whatever the tables read as.
        stopped = last.state == canonical.BUILD_STOPPED and not live
        members = dataset_view.store_membership(root, filesystem) if stopped else None
        if not stopped:
            st.info(pp.last_build_words(summary, members, live=live, nobody=nobody, rerun=rerun), icon="⏳")
        else:
            slot = st.empty()

            def write(pathway: str | None) -> None:
                slot.warning(pp.last_build_words(summary, members, live=live, nobody=nobody, rerun=rerun,
                                                 pathway=pathway), icon="⚠️")

            write(None)
            rewrite = write
    elif summary.tables:
        if summary.build is None:
            st.markdown("**Built** build unknown: these tables predate build records.")
        else:
            when = summary.build.get("finished_utc") or summary.build.get("started_utc") or "?"
            st.markdown(f"**Built** {str(when)[:16].replace('T', ' ')} UTC")
            _render_settings_used(summary.build)
    if summary.feature_sets:
        lines = [features_view.set_line(f) for f in summary.feature_sets]
        st.markdown("**Feature sets**\n" + "\n".join(f"- {line}" for line in lines))
        if summary.outdated_feature_sets:
            st.caption("⚠️ A set computed from an earlier build of these tables still opens, but it may not "
                       "match the tables above.")
    st.markdown(_running_line(live, status, ours))
    for problem in summary.problems:
        st.warning(problem)
    return rewrite


#: The "Running" line when no run is writing the dataset.
NOTHING_RUNNING = "**No build running**"


def _writing_and_reading(status: run_status.Status, ours: jobs.RunRecord | None) -> tuple[int, int]:
    """How many runs write the dataset and how many model runs read it: the run this app started, and every other run
    the marker, the registrations or the process scan find (a model run is found by its registration)."""
    def reads(pid) -> bool:
        return any(r.source == "reader" and r.pid == pid for r in status.runs)

    others = [r for r in status.runs if r.blocks_launch and (ours is None or r.pid != ours.pid)]
    reading = sum(r.source == "reader" for r in others) + (ours is not None and reads(ours.pid))
    return len(others) + (ours is not None) - reading, reading


def _running_line(live: bool, status: run_status.Status, ours: jobs.RunRecord | None) -> str:
    """The "Running" line, from the same reading as the live pane below it (:func:`_render_live`): the run this app
    started, and every other run the marker, the registrations or the process scan find on the dataset."""
    if not live:
        return NOTHING_RUNNING
    writing, reading = _writing_and_reading(status, ours)
    said = ([f"{plural(writing, 'run')} writing this dataset"] if writing else []) + (
        [f"{plural(reading, 'model run')} reading " + ("it" if writing else "this dataset")] if reading else [])
    return f"**Running** {' and '.join(said) or plural(0, 'run')} (see below)"


def _render_settings_used(build: t.Mapping[str, t.Any]) -> None:
    rows = pp.settings_used(build)
    resumed = pp.resumed_words(build)
    with st.expander("Settings used"):
        _render_build_identity(build)
        if rows is None:
            st.markdown(pp.SETTINGS_NOT_RECORDED)
        else:
            reporting = docs.markdown_link(pp.REPORTING_PAGE, "the accelerometer page")
            st.caption("Every setting these tables were built with, defaults included, for your methods"
                       + (f"; {reporting} ends with a paragraph to adapt, as each signal's page does"
                          if reporting else "")
                       + ". The settings fingerprint identifies this exact configuration and software: "
                       "tables with the same fingerprint were built the same way.")
            st.table({"Setting": [label for label, _ in rows], "Value": [value for _, value in rows]})
            software = pp.software_words(build)
            if software:
                st.markdown(f"**Software** {software}")
            if build.get("commit"):
                st.markdown(f"**Code** commit `{build['commit']}`")
        if resumed:
            st.markdown(resumed)


def _render_build_identity(build: t.Mapping[str, t.Any]) -> None:
    """The build id and the settings fingerprint, kept out of the "Built" line and here for a methods section."""
    parts = []
    if build.get("build_id"):
        parts.append(f"**Build** `{pp.short_build_id(build['build_id'])}`")
    if build.get("fingerprint"):
        parts.append(f"**Settings fingerprint** `{build['fingerprint']}`")
    if parts:
        st.markdown(" · ".join(parts))


# --- which days hold data --------------------------------------------------------------


def _render_coverage(root: str, filesystem) -> None:
    """Derive the coverage table of a finished store from its own epochs (``riseup.run.coverage``)."""
    step = pp.COVERAGE_STEP
    st.subheader(step.title)
    st.markdown("These canonical tables do not yet say **which days hold data**, and later steps "
                "need that to find the days each participant was recorded. One step adds it "
                "from the tables themselves, without redoing anything.")
    argv = pp.coverage_argv(root)
    refused = _render_command(step.runner, argv, ())
    cost = cache.coverage_cost(root, filesystem)
    if cost.n_bytes is not None:
        st.markdown(f"Reads **{size_words(cost.n_bytes, about=True)}** of your tables.")
    if cost.refusal:
        st.warning("This is more than RISE UP reads from the page. On a platform that monitors "
                   "data transfer, reading this much through the machine is what its monitoring "
                   "counts. **Run it deliberately from a terminal**"
                   + (", in parts:" if cost.chunked else ":"), icon="⚠️")
        if cost.chunked:
            st.code(pp.command_text(step.runner, [*argv, "--shards", "0-79"]), language="bash",
                    wrap_lines=True)
            st.caption("Then `--shards 80-159`, and so on. Each part adds what the earlier ones "
                       "did not reach, and the last one reports the step complete.")
        else:
            st.code(pp.command_text(step.runner, [*argv, "--force-full-read"]), language="bash",
                    wrap_lines=True)
        return
    if st.button(step.button, type="primary", disabled=bool(refused), key=f"{_KEY}.go.{step.runner}"):
        done = pp.coverage_progress(root, filesystem=filesystem)
        _launch(root, step.runner, argv, done_at_start=0 if done is None else done.n_done)


# --- ① the pathway ------------------------------------------------------------------


def _default_cache_root(root: str) -> str:
    """Where the All of Us cache is, until the reader says otherwise: asked only where it is offered."""
    if not pp.is_remote(root):
        return f"{root.rstrip('/')}/cache"
    return cache.aou_cache_bucket() or ""


def _render_pathway(
    root: str, filesystem
) -> tuple[pp.Pathway | None, str | None, ComplianceReport | None]:
    """The pathway chosen, the AoU cache location, and the chosen pathway's report.

    The cache location exists only where All of Us is offered, which is only
    where its package is installed (``pp.PATHWAYS``); elsewhere it is ``None``.
    """
    offered = pp.offered_pathways(root)
    cache_key = f"{_KEY}.cache_root.{root}"
    cache_root = None
    if "aou" in offered:
        pane.start(PREFIX, cache_key, _default_cache_root(root))
        cache_root = st.session_state[cache_key] or None

    reports = {k: cache.check_pathway(root, k, cache_root if k == "aou" else None, filesystem)
               for k in offered}
    has_recordings = cache.has_recordings(root, filesystem)
    suggestion = pp.suggest_pathway(reports, has_recordings=has_recordings)

    words = {
        pp.SUGGEST_ONE: "✅ Your folder matches the **{label}** layout.",
        pp.SUGGEST_SEVERAL: "Your folder matches more than one layout: {labels}. Choose one.",
        pp.SUGGEST_OWN: "This folder has canonical tables and no original recordings, so "
                        "there is nothing to build: RISE UP can **check your tables**.",
        pp.SUGGEST_CLOSEST: "This folder doesn't match any layout RISE UP reads yet. The "
                            "closest is **{label}**; its check below says what is missing.",
        pp.SUGGEST_NONE: "This folder doesn't match any layout RISE UP reads yet, and it has "
                         "no canonical tables to check.",
    }
    label = pp.PATHWAYS[suggestion.key].label if suggestion.key else ""
    labels = ", ".join(f"**{pp.PATHWAYS[k].label}**" for k in suggestion.candidates)
    st.markdown(words[suggestion.kind].format(label=label, labels=labels))

    left, right = st.columns([3, 1])
    with left:
        key = st.selectbox(
            "Device format",
            offered,
            format_func=lambda k: pp.PATHWAYS[k].label,
            placeholder="Choose how this dataset should be read",
            key=pane.start(PREFIX, f"{_KEY}.pathway.{root}",
                           suggestion.key if suggestion.key in offered else None),
        )
    with right:
        st.write("")
        if st.button("Check again", key=f"{_KEY}.recheck",
                     help="Run the checks again, after you have changed something in the folder."):
            cache.forget_root(root)
            st.rerun()
    if key is None:
        return None, cache_root, None
    pathway = pp.PATHWAYS[key]

    if key == "aou":
        st.text_input(
            "Where the All of Us cache is",
            key=cache_key,
            help="The Fitbit data RISE UP extracted from All of Us once, which the tables are "
            "built from. On your computer it is the `cache` folder inside the dataset; on the "
            "Workbench it is the cache bucket.",
        )
    if key != pp.OWN_TABLES:
        _render_report(reports[key])
    if key == "aou" and not reports[key].ok:
        from riseup.preprocessing.datasets.aou import compliance as aou_compliance

        st.markdown("The All of Us cache has to be built first. **Run this once, in a terminal "
                    "on the Workbench.** It reads BigQuery for several hours, so RISE UP does "
                    "not start it from here:")
        st.code(aou_compliance.BUILD_COMMAND, language="bash")
    return pathway, cache_root, None if key == pp.OWN_TABLES else reports[key]


def _render_report(report: ComplianceReport) -> None:
    n_pass = sum(c.status == PASS for c in report.checks)
    n_warn = len(report.warnings)
    n_fail = len(report.failures)
    title = f"Check report: {n_pass} passed" + (f" · {plural(n_warn, 'warning')}" if n_warn else "") + (
        f" · {plural(n_fail, 'problem')}" if n_fail else "")
    with st.expander(title, expanded=not report.ok):
        for check in report.checks:
            st.markdown(f"{_MARK.get(check.status, '')} **{check.name}**: {check.detail}")
            if check.items:
                shown = check.items[:20]
                st.caption(", ".join(f"`{i}`" for i in shown)
                           + (f" … and {len(check.items) - 20} more" if len(check.items) > 20 else ""))
    if not report.ok:
        st.error("RISE UP can't build tables from this folder until the problems above are "
                 "fixed.", icon="❌")


# --- ② ③ ④ one build step ------------------------------------------------------------


def _render_build_step(
    root: str,
    filesystem,
    step: pp.Step,
    summary: pp.StoreSummary,
    *,
    cache_root: str | None = None,
    report: ComplianceReport | None = None,
    nobody: bool = False,
    rerun: pp.StoppedNext | None = None,
) -> None:
    """② to ④ for one build step. ``report`` is step ①'s folder check: where it says the folder gives no short name
    (``pp.asks_for_source``), the rows' source is one of the settings that need the reader's decision. ``nobody`` is
    :func:`_built_nobody`'s: the form then builds again, starting over (``pp.ACTION_BUILD_AGAIN``). ``rerun`` is what
    a stopped build's own command would do (``pp.stopped_next``), which decides the action (``pp.action_for``)."""
    action = pp.action_for(summary.state, live=False, build_button=step.button,
                           stopped=summary.last_build.state == canonical.BUILD_STOPPED, nobody=nobody, rerun=rerun)
    parser = _parser(step.runner)
    settings = pp.settings_for(step.runner, parser)
    if pp.asks_for_source(report):
        settings = pp.with_source_asked(settings)

    if action.reuses_settings:
        _render_resume(root, step, action, summary)
        return

    st.subheader("② Settings")
    values = _render_settings(root, step.runner, settings)
    missing = pp.missing_required(settings, values)
    argv = pp.compose_argv(step.runner, root, settings, values, overwrite=action.overwrite,
                           cache_root=cache_root if step.runner == "aou" else None)

    st.subheader("③ Command")
    # Filled once ④'s effort level is chosen, which the command carries as --workers.
    command_area = st.container()

    st.subheader("④ Run")
    estimate = _estimate(root, step.runner, values) if step.runner in be.UNITS else None
    if step.runner in effort_view.EFFORT_RUNNERS:
        workers = _effort(root, step.runner, values, estimate)
        argv = effort_view.with_workers(argv, workers)
    else:
        workers = 1
    with command_area:
        refused = _render_command(step.runner, argv, missing)
    if step.runner in be.UNITS:
        st.markdown(be.estimate_words(estimate, step.runner, workers=workers,
                                      seconds=_scheduled(root, step.runner, values, workers)))
    if missing or refused:
        st.button(action.button, disabled=True, key=f"{_KEY}.go.{step.runner}")
        st.caption("Choose the settings marked **needs your decision** first." if missing else REFUSED_NEXT_STEP)
        return
    if action.kind == pp.ACTION_REBUILD:
        _render_rebuild(root, step, argv, summary)
        return
    if st.button(action.button, type="primary", key=f"{_KEY}.go.{step.runner}"):
        _launch(root, step.runner, argv, done_at_start=0)


def _estimate(root: str, runner: str, values: t.Mapping[str, t.Any]) -> be.BuildEstimate | None:
    sizes, _ = cache.recording_sizes(root, runner)
    return None if sizes is None else be.estimate_build(sizes, runner, values)


def _effort(root: str, runner: str, values: t.Mapping[str, t.Any] | None,
            estimate: be.BuildEstimate | None = None) -> int:
    """The effort level (``views.effort``): first a quick look at the recordings (each participant's memory,
    estimated from their files, ``build_cost.memory_by_participant``) and the memory free now, with a button to look
    again once other programs are closed; then three buttons, Low, Medium and High (up to 1, 2 and 4 at once: the
    build fits the number to the memory), a level needing more cores than the computer has greyed out with the
    reason. Returns the ``--workers`` the level chosen comes to."""
    cores, free, total = machine_reader.capacity()
    participant_bytes = None
    if values is not None and runner in be.UNITS:
        sizes, _ = cache.recording_sizes(root, runner)
        if sizes is not None:
            participant_bytes = be.memory_by_participant(sizes, runner, values)
        if participant_bytes is not None:
            st.caption(effort_view.sizes_words(participant_bytes, runner))
    left, right = st.columns([4, 1])
    left.markdown(effort_view.free_memory_words(free, total))
    right.button("Check free memory again", key=f"{_KEY}.recheck_memory.{runner}", width="stretch")
    warning = effort_view.low_warning(participant_bytes, free, runner)
    if warning:
        st.warning(warning, icon="⚠️")
    choices = effort_view.levels(runner, cores=cores)
    key = f"{_KEY}.effort.{runner}"
    chosen = effort_view.chosen_level(choices, st.session_state.get(key))
    st.markdown(f"**{effort_view.EFFORT_QUESTION}**")
    for column, choice in zip(st.columns(len(choices)), choices):
        column.button(choice.level, key=f"{key}.{choice.level}", width="stretch",
                      type="primary" if choice.level == chosen.level else "secondary",
                      disabled=not choice.available, help=choice.why_not,
                      on_click=_choose_effort, args=(key, choice.level))
    people = None if estimate is None else (estimate.n_participants or estimate.n_recordings)
    st.markdown(effort_view.EFFORT_WORDS[chosen.level])
    greyed = [c for c in choices if not c.available]
    detail = effort_view.effort_detail(chosen, runner, people)
    if chosen.workers > 1 and runner in be.UNITS:
        detail += " " + (effort_view.MEMORY_MANAGED if participant_bytes is not None
                         else effort_view.MEMORY_NOT_MEASURED)
    st.caption(detail + (f" {greyed[0].level} is not available: {greyed[0].why_not}" if greyed else ""))
    return chosen.workers


def _scheduled(root: str, runner: str, values: t.Mapping[str, t.Any], workers: int) -> float | None:
    """The build's time with ``workers`` at once and its waits for memory (``build_estimate.scheduled_build_seconds``),
    in the memory free now less the build's coordinating process; ``None`` where it cannot be worked out."""
    sizes, _ = cache.recording_sizes(root, runner)
    if sizes is None or workers <= 1:
        return None
    _, free, _ = machine_reader.capacity()
    budget = None if free is None else max(0, free - be.COORDINATOR_BYTES)
    return be.scheduled_build_seconds(sizes, runner, values, workers=workers, budget_bytes=budget)


def _choose_effort(key: str, level: str) -> None:
    st.session_state[key] = level


def _render_settings(root: str, runner: str, settings: t.Sequence[pp.Setting]) -> dict:
    values: dict[str, t.Any] = {}
    required = [s for s in settings if s.group == pp.GROUP_REQUIRED]
    common = [s for s in settings if s.group == pp.GROUP_COMMON]
    advanced = [s for s in settings if s.group == pp.GROUP_ADVANCED]
    if required:
        st.markdown("**Needs your decision**: there is no default, because each of these "
                    "changes what the tables contain.")
        if any(s.dest == pp.SOURCE_SETTING for s in required):
            st.caption(pp.SOURCE_ASKED_WORDS)
        for setting in required:
            values[setting.dest] = _widget(root, runner, setting, values)
    if common:
        st.markdown("**Common**")
        # The signals' names are long, so their column is twice as wide.
        cols = st.columns([2 if s.widget == pp.WIDGET_SENSORS else 1 for s in common[:4]])
        for col, setting in zip(cols * 2, common):
            with col:
                values[setting.dest] = _widget(root, runner, setting, values)
    if not required and not common:
        st.caption("This step has no settings to choose.")
    if advanced:
        st.markdown("**Advanced**")
        st.caption("Each starts at RISE UP's default. A setting you change is written into the "
                   "command below; every setting used is recorded with the tables.")
        summary = st.container()
        processed = set(values.get("sensors") or ())
        for name, members in pp.sections(settings):
            with st.expander(name):
                page = pp.SECTION_DOCS.get(name)
                link = docs.markdown_link(page, name + " in the documentation") if page else None
                if link:
                    st.caption(f"How this step works: {link}")
                sensor = pp.SECTION_SENSOR.get(name)
                if "sensors" in values and sensor and sensor not in processed:
                    st.caption(f"{pp.choice_words('sensors', sensor)} is not processed (Signals to "
                               "process, above), so these settings change nothing.")
                    continue
                cols = st.columns(2)
                for i, setting in enumerate(members):
                    with cols[i % 2]:
                        values[setting.dest] = _widget(root, runner, setting, values)
        changed = pp.changed_settings(advanced, values)
        with summary:
            if changed:
                left, right = st.columns([4, 1])
                left.markdown("**Changed from the defaults:** "
                              + ", ".join(s.label for s in changed))
                right.button("Restore defaults", key=f"{_KEY}.restore.{runner}.{root}",
                             on_click=_restore_defaults, args=(runner, root))
    return values


def _restore_defaults(runner: str, root: str) -> None:
    """Forget every control of ``runner``'s settings on ``root``, so each is drawn at its default.

    Forgotten as choices too (``pane.forget``), or :func:`riseup.dashboard.pane.keep` would bring them back.
    """
    prefix = f"{_KEY}.{runner}."
    keys = {k for k in [*st.session_state, *pane.choices(PREFIX)]
            if isinstance(k, str) and k.startswith(prefix) and f".{root}" in k}
    pane.forget(PREFIX, *keys)


def _help(setting: pp.Setting) -> str:
    link = docs.docs_link(setting.docs)
    automatic = f"\n\nAutomatic: {setting.automatic}." if setting.automatic else ""
    return setting.plain + automatic + (f"\n\nMore: {link}" if link else "")


def _bound(setting: pp.Setting, i: int) -> t.Any:
    if setting.bounds is None or setting.bounds[i] is None:
        return None
    return setting.kind(setting.bounds[i]) if setting.kind else setting.bounds[i]


def _choice(key: str, start: t.Any) -> str:
    """Name ``key`` as one of the reader's choices, starting at ``start`` (``pane.start``): its control is drawn with
    no default of its own, since Streamlit warns of a control given both."""
    return pane.start(PREFIX, key, start)


def _number(label: str, setting: pp.Setting, key: str, value: t.Any, **kwargs) -> t.Any:
    """A number control kept as a choice, starting at ``value``; one starting empty (``None``) says so itself."""
    if value is None:
        kwargs["value"] = None
        key = pane.choice(PREFIX, key)
    else:
        key = _choice(key, value)
    return st.number_input(
        label, key=key, min_value=_bound(setting, 0), max_value=_bound(setting, 1),
        step=1 if setting.kind is int else None, format=None if setting.kind is int else "%g",
        **kwargs,
    )


def _widget(root: str, runner: str, setting: pp.Setting, values: t.Mapping[str, t.Any]) -> t.Any:
    """Draw ``setting``'s control and return its value as the runner takes it.

    ``values`` holds the settings drawn before it: the coarser table's choices
    follow the epoch length chosen above it. Every control that holds a value is
    a choice the tab keeps (the module docstring), started at the setting's
    default.
    """
    key = f"{_KEY}.{runner}.{setting.dest}.{root}"
    label = setting.label
    required = setting.group == pp.GROUP_REQUIRED
    words = (lambda v: pp.choice_words(setting.dest, v))
    if setting.widget == pp.WIDGET_SWITCH:
        return st.checkbox(label, key=_choice(key, bool(setting.default)), help=_help(setting))
    if setting.widget == pp.WIDGET_SENSORS:
        st.markdown(f":small[{label}]", help=_help(setting))
        st.checkbox(words(pp.REQUIRED_SENSOR), value=True, disabled=True, key=f"{key}.{pp.REQUIRED_SENSOR}")
        chosen = [c for c in setting.choices if c != pp.REQUIRED_SENSOR
                  and st.checkbox(words(c), key=_choice(f"{key}.{c}", c in (setting.default or ())))]
        return pp.with_required_sensor(chosen, setting.choices)
    if setting.widget == pp.WIDGET_CHOICES:
        return st.multiselect(label, list(setting.choices), format_func=words, help=_help(setting),
                              key=_choice(key, list(setting.default or [])))
    if setting.widget == pp.WIDGET_CHOICE:
        options = list(setting.choices)
        if setting.dest == "aggregate_to" and "epoch_length_s" in values:
            options = pp.aggregate_choices(options, values["epoch_length_s"])
            if st.session_state.get(key) not in (None, *options):
                pane.forget(PREFIX, key)
        start = None if required or setting.default not in options else setting.default
        return st.selectbox(label, options, key=_choice(key, start), help=_help(setting), format_func=words,
                            placeholder="needs your decision" if required else "Choose")
    if setting.widget == pp.WIDGET_PAIR:
        st.markdown(f":small[{label}]", help=_help(setting))
        low, high = st.columns(2)
        with low:
            a = _number("From", setting, f"{key}.low", setting.default[0])
        with high:
            b = _number("To", setting, f"{key}.high", setting.default[1])
        return [a, b]
    if setting.widget == pp.WIDGET_IDS:
        return _people(root, runner, setting, key)
    if setting.widget == pp.WIDGET_RATE:
        modes = {pp.RATE_AUTOMATIC: "Automatic: each recording's own rate", pp.RATE_OFF: "Off",
                 "fixed": "A fixed rate (Hz)"}
        mode = st.selectbox(label, list(modes), format_func=modes.get,
                            key=_choice(f"{key}.mode", pp.RATE_AUTOMATIC), help=_help(setting))
        if mode != "fixed":
            return mode
        hz = st.number_input("Rate (Hz)", min_value=1.0, value=None, format="%g",
                             key=pane.choice(PREFIX, f"{key}.hz"), placeholder="needs a value")
        return pp.RATE_AUTOMATIC if hz is None else f"{hz:g}"
    if setting.widget == pp.WIDGET_OPTIONAL_NUMBER:
        automatic = st.checkbox(f"{label}: automatic", key=_choice(f"{key}.auto", True),
                                help=_help(setting))
        number = _number(label, setting, key, None, disabled=automatic,
                         placeholder=f"Automatic: {setting.automatic}" if setting.automatic else None,
                         label_visibility="collapsed")
        return None if automatic else number
    if setting.widget == pp.WIDGET_NUMBER:
        return _number(label, setting, key, None if required else setting.default, help=_help(setting),
                       placeholder="needs your decision" if required else None)
    placeholder = ("needs your decision" if required
                   else f"Automatic: {setting.automatic}" if setting.automatic else None)
    text = st.text_input(label, key=_choice(key, "" if setting.default is None else str(setting.default)),
                         help=_help(setting), placeholder=placeholder)
    return text or None


def _people(root: str, runner: str, setting: pp.Setting, key: str) -> list[str] | None:
    """Who to process: picked from the ids the dataset lists, or pasted and checked against them.

    Where no ids can be listed (a dataset on a bucket), they are typed, as the
    runner takes them.
    """
    choices = cache.participant_choices(root, runner)
    key = pane.choice(PREFIX, key)
    if not choices.ids:
        text = st.text_input(setting.label, key=key, help=_help(setting),
                             placeholder=f"Automatic: {setting.automatic or 'everyone'}")
        return pp.split_ids(text) or None
    chosen = st.multiselect(setting.label, list(choices.ids), key=key, help=_help(setting),
                            placeholder="Everyone")
    with st.popover("Paste a list"):
        st.text_area("Participant ids", key=f"{key}.paste",
                     help="Separated by spaces, commas or new lines, as a column copied from a "
                          f"spreadsheet. Only ids in {choices.source} are added.")
        st.button("Add them", key=f"{key}.add", on_click=_add_pasted, args=(key, choices))
    unknown = st.session_state.get(f"{key}.unknown")
    if unknown:
        st.warning(unknown)
    if chosen:
        st.caption(pp.chosen_people_words(len(chosen), len(choices.ids)))
    return chosen or None


def _add_pasted(key: str, choices: pp.ParticipantChoices) -> None:
    """Add the pasted ids the dataset lists to the picker, and say which were not added."""
    known, unknown = pp.sort_pasted(st.session_state.get(f"{key}.paste", ""), choices.ids)
    chosen = list(st.session_state.get(key) or [])
    st.session_state[key] = chosen + [i for i in known if i not in chosen]
    st.session_state[f"{key}.paste"] = ""
    st.session_state[f"{key}.unknown"] = pp.unknown_ids_words(unknown, choices.source) if unknown else None


#: Where a build's settings are shown once it has run, as the command's caption says it.
RECORDED_WITH_TABLES: str = "with the tables, under **Settings used** once they are built"


def _render_command(runner: str, argv: list[str], missing: t.Sequence[str], *,
                    recorded: str = RECORDED_WITH_TABLES) -> str | None:
    """The command, exactly as it will run; ``recorded`` says where its settings are shown once it has run, in the
    words of the pane that shows them. Returns what the runner refuses in it before reading anything
    (``pane.invalid``), said under it, so the caller's button waits for the setting it names."""
    pane.command_box(pp.command_text(runner, argv),
                     caption="This is exactly what RISE UP will run: the common settings, and each other setting "
                             f"you changed; the rest are RISE UP's defaults. Every setting used is recorded "
                             f"{recorded}. You can copy the command, or run it yourself in a terminal.")
    if missing:
        return None
    problem = pane.invalid(runner, argv)
    if problem:
        st.error(pp.refused_command_words(problem))
    return problem


#: Under a button that waits because the command above it would be refused.
REFUSED_NEXT_STEP: str = "Change the setting the message above names first."


def _launch(root: str, runner: str, argv: list[str], *, done_at_start: int) -> None:
    problem = pane.invalid(runner, argv)
    if problem:
        st.error(f"Not started: {problem}")
        return
    live, _, _ = _is_live(root, state.filesystem())
    if live:
        st.warning("Another run started writing this dataset in the meantime; not started.")
        return
    jobs.launch(runner, argv, root=root, command=pp.command_text(runner, argv),
                done_at_start=done_at_start)
    cache.forget_root(root)
    st.rerun()


def _render_rebuild(root, step, argv, summary: pp.StoreSummary) -> None:
    sure = st.checkbox("Replace the existing tables", key=f"{_KEY}.replace.{step.runner}")
    if st.button("Rebuild…", disabled=not sure, key=f"{_KEY}.go.{step.runner}"):
        _confirm_rebuild(root, step.runner, argv, [t.label for t in summary.tables],
                         [f.slug for f in summary.feature_sets])


@st.dialog("Rebuild the tables?")
def _confirm_rebuild(root: str, runner: str, argv: list[str], tables: list[str],
                     feature_sets: list[str]) -> None:
    st.markdown("These tables will be **deleted and built again** from the original data:")
    st.markdown("\n".join(f"- {t}" for t in tables))
    if feature_sets:
        st.markdown("These feature sets are kept, but they were computed from the current "
                    "tables, so afterwards they will be **from an earlier build**:")
        st.markdown("\n".join(f"- `{f}`" for f in feature_sets))
    st.markdown("A rebuild takes as long as the first build. Until it finishes, the other "
                "pages show the current tables.")
    left, right = st.columns(2)
    if left.button("Rebuild", type="primary", key=f"{_KEY}.confirm_rebuild"):
        _launch(root, runner, argv, done_at_start=0)
    if right.button("Cancel", key=f"{_KEY}.cancel_rebuild"):
        st.rerun()


def _render_resume(root: str, step: pp.Step, action: pp.Action, summary: pp.StoreSummary) -> None:
    """④ for a store a build left unfinished: the command that resumes it, with the settings it was started with.

    The build's own, from its build record (``pp.resume_argv``), wherever it was started; else those of the last run
    of this step the app started (a store from before build records named their command). The same command records
    as finished a build that wrote every table (``pp.ACTION_RECORD_FINISHED``): it computes nothing, so no effort
    level is asked; where the coverage table is to be derived first (``pp.ACTION_DERIVE_FIRST``), it is shown and
    offered once that is done.
    """
    st.subheader("④ Run")
    done = pp.progress(root, filesystem=state.filesystem())
    waiting = action.kind == pp.ACTION_DERIVE_FIRST
    recording = action.kind == pp.ACTION_RECORD_FINISHED or waiting
    if recording:
        st.info(pp.RECORD_FINISHED_WORDS)
    elif action.kind == pp.ACTION_FINISH:
        st.warning("A rebuild stopped part-way. The other pages show the previous tables until "
                   "it finishes.", icon="🛑")
    elif done is not None:
        st.info(f"{done.n_done} of {done.n_total} batches are already written; resuming "
                "continues from there.")
    else:
        st.info("A build was started and did not finish; resuming continues from where it "
                "stopped.")
    argv = pp.resume_argv(summary.last_build, step.runner, root)
    verb = "Runs" if recording else "Resumes"
    again = " again" if recording else ""
    if argv is not None:
        when = (summary.last_build.started_utc or "")[:16].replace("T", " ")
        st.caption(f"{verb} the build started {when} UTC{again}, with the settings it was started with:"
                   if when else f"{verb} the build{again} with the settings it was started with:")
    else:
        record = jobs.latest_for(root, step.runner)
        if record is None:
            st.markdown("This run was started outside RISE UP. **"
                        + ("Run the command you used again, without `--overwrite`" if recording
                           else "Resume it with the command you used")
                        + "**, in a terminal. RISE UP doesn't know its settings, and a run "
                        "with different ones would mix two builds.")
            return
        argv = pp.without_overwrite(record.argv)
        st.caption(f"{verb}{again} with the settings of the run started "
                   f"{record.started_utc[:16].replace('T', ' ')} UTC:")
    if step.runner in effort_view.EFFORT_RUNNERS and not recording:
        # The count changes only the speed, so a build started at one effort may be resumed at another.
        command_area = st.container()
        # Sized by the build's own settings, read back from its command.
        resumed = be.values_from_argv(_parser(step.runner), argv)
        argv = effort_view.with_workers(argv, _effort(root, step.runner, resumed))
        with command_area:
            pane.command_box(pp.command_text(step.runner, argv))
    else:
        pane.command_box(pp.command_text(step.runner, argv))
    if waiting:
        st.button(action.button, disabled=True, key=f"{_KEY}.go.{step.runner}")
        st.caption(f"**{pp.COVERAGE_STEP.title}** first.")
        return
    if st.button(action.button, type="primary", key=f"{_KEY}.go.{step.runner}"):
        _launch(root, step.runner, argv, done_at_start=0 if done is None else done.n_done)


# --- EmbracePlus: two steps -------------------------------------------------------------


def _render_eplus(root: str, filesystem, summary: pp.StoreSummary, report: ComplianceReport | None, *,
                  nobody: bool = False, rerun: pp.StoppedNext | None = None) -> None:
    index_step, tables_step = pp.PATHWAYS["eplus"].steps
    index_state, reason = cache.eplus_index_state(root)

    st.subheader(f"Step 1 · {index_step.title}")
    st.caption("EmbracePlus data arrives as thousands of short files. RISE UP first indexes "
               "them into recording periods, matched to the visits in your participants file "
               "(a few minutes).")
    if index_state == "current":
        st.success("The recordings are indexed.", icon="✅")
        with st.expander("Index again with different settings"):
            _render_index_step(root, index_step, overwrite=True)
    else:
        if index_state == "stale":
            st.warning(f"The index no longer matches this folder ({reason}). Index again.",
                       icon="⚠️")
        _render_index_step(root, index_step, overwrite=index_state == "stale")

    st.subheader(f"Step 2 · {tables_step.title}")
    if index_state != "current":
        st.info("Index the recordings first. The tables are built from that index.")
        return
    _render_build_step(root, filesystem, tables_step, summary, report=report, nobody=nobody, rerun=rerun)


def _render_index_step(root: str, step: pp.Step, *, overwrite: bool) -> None:
    parser = _parser(step.runner)
    settings = pp.settings_for(step.runner, parser)
    values = _render_settings(root, step.runner, settings)
    missing = pp.missing_required(settings, values)
    argv = pp.compose_argv(step.runner, root, settings, values, overwrite=overwrite)
    command_area = st.container()
    argv = effort_view.with_workers(argv, _effort(root, step.runner, None))
    with command_area:
        refused = _render_command(step.runner, argv, missing)
    if st.button(step.button if not overwrite else "Index again", type="primary",
                 disabled=bool(missing or refused), key=f"{_KEY}.go.{step.runner}.{overwrite}"):
        _launch(root, step.runner, argv, done_at_start=0)
    if missing:
        st.caption("Choose the settings marked **needs your decision** first.")
    elif refused:
        st.caption(REFUSED_NEXT_STEP)


# --- bring your own tables ---------------------------------------------------------------


def _render_own_tables(root: str, filesystem) -> None:
    st.subheader("Check my tables")
    st.caption("RISE UP reads a sample of your tables and checks them against the same "
               "standard its own output meets. Nothing is changed.")
    if st.button("Check my tables", type="primary", key=f"{_KEY}.check_tables"):
        from riseup.run import check_tables

        with st.spinner("Reading a sample of the tables..."):
            with contextlib.redirect_stdout(io.StringIO()):
                report, refused = check_tables.check_store(root, filesystem=filesystem)
        if refused:
            st.warning(refused)
        else:
            _render_report(report)
            if report.ok:
                st.success("Your tables meet the standard. Look at them on the **Explore** tab.",
                           icon="✅")
                navigation.go_to("Explore", where="tables_checked")
    st.caption("To check every part of a large dataset, run this in a terminal:")
    st.code(pp.command_text("check_tables", ["--data-root", root, "--shards", "0"]),
            language="bash", wrap_lines=True)


# --- a live run ----------------------------------------------------------------------------


def _render_live(root: str, filesystem, status: run_status.Status,
                 ours: jobs.RunRecord | None) -> None:
    writing, reading = _writing_and_reading(status, ours)
    st.subheader("A model run is reading this dataset" if reading and not writing
                 else "Runs are writing and reading this dataset" if reading else "A run is writing this dataset")
    st.fragment(run_every=pane.REFRESH_SECONDS)(_live_panel)(root, filesystem, ours)
    for run in status.runs:
        if not run.blocks_launch or (ours is not None and run.pid == ours.pid):
            continue
        when = (run.started_utc or "")[:16].replace("T", " ")
        st.info(
            "Started outside RISE UP" + (f" at {when} UTC" if when else "")
            + (f" on {run.host}" if run.host else "") + ". Its progress is shown above; to stop "
            "it, stop it where it was started.",
            icon="ℹ️",
        )
        st.code(run.command, language="bash", wrap_lines=True)


def _live_panel(root: str, filesystem, ours: jobs.RunRecord | None) -> None:
    live, _, current = _is_live(root, filesystem)
    if not live:
        cache.forget_root(root)
        st.rerun(scope="app")
    record = current or ours
    done = _run_progress(root, filesystem, record)
    now = _dt.datetime.now(_dt.timezone.utc)
    estimate = None
    if record is not None and record.runner in be.UNITS:
        estimate = _estimate(root, record.runner, be.values_from_argv(_parser(record.runner), record.argv))
    text = pp.live_progress_words(progress=done, started=None if record is None else record.started, now=now,
                                  done_at_start=0 if record is None else record.done_at_start,
                                  estimate_s=None if estimate is None else estimate.seconds)
    style.progress(None if done is None else done.fraction, text)
    if record is None:
        return
    st.caption("You can close this page; the run carries on.")
    if st.button("Stop", key=f"{_KEY}.stop"):
        jobs.stop(record)
        st.toast("Stopping… the current batch is abandoned; everything already written is kept.")
    pane.run_details(record.command, jobs.tail(record, pane.LOG_LINES))


def _run_progress(root: str, filesystem, record: jobs.RunRecord | None) -> pp.Progress | None:
    """Progress of the run writing the dataset: a feature sweep's own shards, or the tables'."""
    if record is not None:
        runner, argv = record.runner, list(record.argv)
    else:
        runner, argv = _outside_run(root, filesystem)
    if runner == pp.FEATURES_RUNNER:
        try:
            args, _ = _parser(runner).parse_known_args(argv)
            # The runner names its own stores: a run may write several (one read per
            # shard serves them all, so the first one's progress is the run's) and
            # over one set of a split, whose name is in the slug.
            slug = importlib.import_module(f"riseup.run.{runner}").feature_slugs(args)[0]
        except (SystemExit, ValueError):
            return None
        return pp.feature_progress(root, slug, filesystem=filesystem)
    if runner == pp.COVERAGE_RUNNER:
        return pp.coverage_progress(root, filesystem=filesystem)
    return pp.progress(root, filesystem=filesystem)


def _outside_run(root: str, filesystem) -> tuple[str | None, list[str]]:
    """The runner and arguments of a run this app did not start, from its marker or process."""
    import shlex

    for run in run_status.running_on(root, filesystem=filesystem).runs:
        words = shlex.split(run.command) if run.command else []
        for i, word in enumerate(words):
            if word.startswith("riseup.run."):
                return word.removeprefix("riseup.run."), words[i + 1:]
    return None, []


def _duration_label(seconds: int) -> str:
    """An epoch length in words: ``60`` -> ``"1 min"``, ``3600`` -> ``"1 h"``."""
    if seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds % 60 == 0:
        return f"{seconds // 60} min"
    return f"{seconds} s"


# --- how the last run ended ------------------------------------------------------------------


def _latest(root: str, *, only: t.Collection[str]):
    for record in jobs.runs_for(root):
        if record.runner in only:
            return record
    return None


def _built_nobody(root: str, summary: pp.StoreSummary) -> bool:
    """Whether the store's unfinished build is the last table run this app started, and it wrote nobody
    (``pp.built_nobody``)."""
    record = _latest(root, only=pp.TABLES_RUNNERS)
    if record is None or jobs.state(record) == jobs.RUNNING:
        return False
    return pp.built_nobody(jobs.outcome(record), summary.last_build)


#: What to do after a run that ran out of memory, or most likely did: free memory, or ask for less. A resume keeps
#: the build's batches and participants (a resume with others is refused), but may run at another effort level, so
#: fewer participants at a time is a lower **Effort level** (``views.effort``), as the commands' own advice says
#: (``run._entry.out_of_memory_words``).
MEMORY_NEXT_STEP: str = ("Close other programs and resume it, or resume it at a lower **Effort level**, which "
                         "processes fewer participants at a time.")


def _render_last_run(root: str, *, only: t.Collection[str]) -> None:
    """How the last run of the runners ``only`` on ``root`` ended: a pane reports its own runs, never another tab's
    (``pp.TABLES_RUNNERS``, ``pp.FEATURES_RUNNER``)."""
    record = _latest(root, only=only)
    if record is None:
        return
    when = record.started_utc[:16].replace("T", " ")
    outcome = jobs.outcome(record)
    step = _step_title(record.runner)
    if outcome is None:
        st.warning(f"The last run ({step}, started {when} UTC) ended without reporting how. "
                   f"{machine_view.NO_OUTCOME_CAUSES} Everything it wrote is kept. {MEMORY_NEXT_STEP}",
                   icon="⚠️")
        return
    code = outcome.get("exit_code")
    tables_built = False
    last = _last_build(root)
    if outcome.get(_entry.OUT_OF_MEMORY_KEY):
        st.error(f"Last run ({step}, {when} UTC) stopped: {machine_view.OUT_OF_MEMORY} Everything it wrote is "
                 f"kept. {MEMORY_NEXT_STEP}", icon="❌")
        with st.expander("What the run printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text")
    elif code == 0:
        next_tab = None
        if record.runner == "eplus_materialize":
            text = "Done. The recordings are indexed."
        elif record.runner == pp.COVERAGE_RUNNER:
            text = "Done. The tables now say which days hold data."
        elif record.runner == pp.FEATURES_RUNNER:
            words = pp.feature_run_words(outcome, be.values_from_argv(_parser(record.runner), record.argv))
            text = f"Done. The features are in `features/{outcome.get('feature_set', '')}/`. {words}"
        else:
            text = "Done. The tables are ready. Look at them on the **Explore** tab."
            next_tab = "Explore"
            tables_built = True
        st.success(f"Last run ({step}, {when} UTC): {text}", icon="✅")
        if next_tab is not None:
            navigation.go_to(next_tab, where="tables_built")
    elif code in pp.STOP_EXIT_CODES:
        st.info(f"Last run ({step}, {when} UTC): stopped. Everything written so far is kept; "
                "**Resume** continues from there.", icon="⏹️")
    elif pp.recorded_during(record.runner, record.started_utc, outcome, last):
        st.success(f"Last run ({step}, {when} UTC): {pp.BUILD_RECORDED_WORDS}", icon="✅")
        navigation.go_to("Explore", where="tables_built")
        tables_built = True
    elif pp.left_open_by(record.runner, outcome, last):
        st.warning(f"Last run ({step}, {when} UTC): {pp.LEFT_OPEN_WORDS}", icon="⚠️")
        with st.expander("What the run printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        if record.runner == "eplus_materialize":  # the index, not the tables: they are the next step
            what = "the recordings were already indexed, and the index is up to date"
        elif record.runner == pp.FEATURES_RUNNER:
            what = "every feature set it was asked for was already complete"
        else:
            what = "the tables were already complete"
        st.info(f"Last run ({step}, {when} UTC): nothing to do: {what}.")
    elif code == _entry.EXIT_RUN_IN_PROGRESS:
        st.warning(f"Last run ({step}, {when} UTC) did not start: another run was already "
                   "writing this dataset, or a model run was reading it.")
        with st.expander("What the run printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text")
    elif pp.wrote_nobody(outcome):
        st.warning(f"Last run ({step}, {when} UTC): {pp.NOBODY_WRITTEN_WORDS} {pp.BUILD_AGAIN_STEP}", icon="⚠️")
    elif code == pp.EXIT_BAD_OPTIONS and (problem := pp.command_error(jobs.tail(record, pane.LOG_LINES))):
        st.error(f"Last run ({step}, {when} UTC) did not start: RISE UP refused the command: {problem}", icon="❌")
    else:
        st.error(f"Last run ({step}, {when} UTC) stopped with an error.", icon="❌")
        st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text")
    refused = outcome.get("refused") or []
    if refused:
        with st.expander(f"{plural(len(refused), 'participant')} {'was' if len(refused) == 1 else 'were'} "
                         "left out on purpose", expanded=pp.wrote_nobody(outcome)):
            st.caption("RISE UP declined these recordings for a recorded reason; the rest of the tables are "
                       "complete without them." if outcome.get("complete") else
                       "RISE UP declined these recordings for the reason given, so the tables leave them out.")
            st.dataframe(refused, hide_index=True, width="stretch")
    # Who the finished build made without a sensor, from its record (the whole build, an earlier run's included).
    without = pp.without_sensors(root, filesystem=state.filesystem()) if tables_built else None
    if without is not None:
        with st.expander(without.title):
            st.caption(without.caption)
            st.dataframe(list(without.rows), hide_index=True, width="stretch")
    failed = outcome.get("failed") or []
    if failed:
        with st.expander(f"{plural(len(failed), 'participant')} failed", expanded=True):
            st.caption("Their batches were not written. Resume retries them.")
            st.dataframe(failed, hide_index=True, width="stretch")


def _last_build(root: str) -> canonical.LastBuild:
    """The store's last build (``canonical.last_build``), unrecorded where its record cannot be read."""
    try:
        return canonical.last_build(root, filesystem=state.filesystem())
    except (ValueError, OSError):
        return canonical.LastBuild(canonical.BUILD_UNRECORDED)


def _step_title(runner: str) -> str:
    if runner == pp.FEATURES_RUNNER:
        return "features"
    if runner == pp.COVERAGE_RUNNER:
        return pp.COVERAGE_STEP.title.lower()
    for pathway in pp.PATHWAYS.values():
        for step in pathway.steps:
            if step.runner == runner:
                return f"{pathway.label}: {step.title.lower()}"
    return runner


def _render_previous_runs(root: str, *, only: t.Collection[str]) -> None:
    records = [r for r in jobs.runs_for(root) if r.runner in only][:PREVIOUS_RUNS]
    if not records:
        return
    with st.expander(f"Previous runs on this dataset ({len(records)})"):
        last = _last_build(root)
        rows = []
        for record in records:
            outcome = jobs.outcome(record)
            run_state = jobs.state(record)
            if run_state == jobs.RUNNING:
                ended = "running"
            elif outcome is None:
                ended = "ended without a report"
            elif outcome.get(_entry.OUT_OF_MEMORY_KEY):
                ended = "out of memory"
            else:
                code = outcome.get("exit_code")
                ended = ("stopped" if code in pp.STOP_EXIT_CODES
                         else "everyone left out" if pp.wrote_nobody(outcome)
                         else "recorded as finished" if pp.recorded_during(record.runner, record.started_utc,
                                                                           outcome, last)
                         else {0: "done", _entry.EXIT_ALREADY_COMPLETE: "nothing to do",
                               _entry.EXIT_RUN_IN_PROGRESS: "did not start",
                               pp.EXIT_BAD_OPTIONS: "command refused"}.get(code, "error"))
            rows.append({"started (UTC)": record.started_utc[:16].replace("T", " "),
                         "step": _step_title(record.runner), "outcome": ended,
                         "command": record.command})
        st.dataframe(rows, hide_index=True, width="stretch")
