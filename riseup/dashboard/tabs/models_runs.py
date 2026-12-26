"""Models ▸ runs: the experiments recorded on the dataset, and the runs this app started from every tab.

**It renders; it decides nothing.** The records are ``analysis/<analysis_id>/record.json``,
read by ``riseup.analysis.io.results``; the runs are :mod:`riseup.dashboard.jobs`'s records,
each with its state, its command, the recipe it ran (the page's word for a spec: the experiment's file, as
``viz.views.experiment_files`` calls it) and the end of its output. Reading what an
experiment found is the **Results** tab's. A recorded experiment can be the start of a new one:
**Start a new experiment from this one** puts its spec, as it ran, into the Study design and
Models forms (``study_design.open_recorded``), where its label file, classes, groupings or
models are changed and it is saved under a new name. An experiment applying kept models, which the
Results tab does not list, says beside its recipe whom each model was scored on
(``viz.views.results.applied_scoring_words``, from its record's ``scored_on``).
"""

from __future__ import annotations

import json
import pathlib

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import jobs
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.experiments import places
from riseup.run import _entry
from riseup.run import experiment as experiment_runner
from riseup.viz.views import experiment_files as files_view
from riseup.viz.views import models_view
from riseup.viz.views import results as results_view

PREFIX = "riseup.models"
_KEY = f"{PREFIX}.runs"

#: The runners the Study design, Models and Results tabs start (the Preprocess tab lists its own).
RUNNERS: tuple[str, ...] = tuple(models_view.STEP_WORDS)

#: How a finished run ended, by exit code (the runners' own named codes), in words.
_ENDED = {0: models_view.ENDED_WORDS["done"], 1: models_view.ENDED_WORDS["refused"],
          2: models_view.ENDED_WORDS["bad_arguments"],
          _entry.EXIT_ALREADY_COMPLETE: models_view.ENDED_WORDS["already_complete"],
          _entry.EXIT_RUN_IN_PROGRESS: models_view.ENDED_WORDS["in_progress"],
          experiment_runner.EXIT_PAUSED: models_view.ENDED_WORDS["paused"],
          _entry.EXIT_STOPPED: models_view.ENDED_WORDS["stopped"]}


def render(root: str, filesystem) -> None:
    """The recorded experiments, and the runs started from these tabs."""
    st.markdown("**Experiments recorded on this dataset**")
    _render_recorded(root, filesystem)
    st.markdown("**Runs started from the Study design, Models and Results tabs**")
    _render_started(root)


def _outcome_key(root: str) -> str:
    return f"{PREFIX}::reuse_outcome.{root}"


def _reuse(root: str, analysis_id: str, filesystem) -> None:
    from riseup.dashboard.tabs import study_design

    st.session_state[_outcome_key(root)] = study_design.open_recorded(root, analysis_id, filesystem)


def _render_recorded(root: str, filesystem) -> None:
    ids = cache.recorded_experiments(root, filesystem)
    if not ids:
        st.markdown("None yet. An experiment is recorded here when it finishes.")
        return
    records = {analysis_id: cache.experiment_record(root, analysis_id, filesystem) for analysis_id in ids}
    st.dataframe([models_view.recorded_row(record) for record in records.values()], hide_index=True,
                 width="stretch")
    options = results_view.recorded_options(records)
    picked = st.selectbox("Its recipe, as it ran", ids, index=None, key=f"{_KEY}.record.{root}",
                          format_func=options.get, placeholder="Choose an experiment")
    if picked:
        record = cache.experiment_record(root, picked, filesystem)
        st.code(json.dumps(record.get("spec"), indent=2), language="json")
        scored = results_view.applied_scoring_words(record)
        if scored:
            st.markdown(results_view.APPLIED_SCORING_HEADING + "\n\n" + "\n".join(f"- {line}" for line in scored))
        st.button("Start a new experiment from this one", key=f"{_KEY}.do.reuse.{root}", type="primary",
                  on_click=_reuse, args=(root, picked, filesystem),
                  help="Opens it on Study design and Models as it ran: change its labels, groups or models, save "
                       "it under a new name and launch it.")
        outcome = st.session_state.get(_outcome_key(root))
        if outcome is not None:
            opened, words = outcome
            (st.success if opened else st.error)(words, icon="✅" if opened else "❌")
    st.caption("Read what each found on the **Results** tab.")
    navigation.go_to("Results", where="recorded_experiments")


def _render_started(root: str) -> None:
    records = [r for r in jobs.runs_for(root) if r.runner in RUNNERS]
    if not records:
        st.markdown("None yet.")
        return
    for record in records:
        run_state = jobs.state(record)
        outcome = jobs.outcome(record)
        if run_state == jobs.RUNNING:
            ended = "running"
        elif outcome is None:
            ended = "ended without a report"
        else:
            ended = _ENDED.get(outcome.get("exit_code"), "error")
        when = record.started_utc[:16].replace("T", " ")
        with st.expander(f"{when} UTC · {models_view.STEP_WORDS[record.runner]} · {ended}"):
            st.code(record.command, language="bash", wrap_lines=True)
            if outcome and outcome.get("analysis_id"):
                st.markdown(f"Recorded as `{outcome['analysis_id']}`.")
            if outcome and record.runner == "explain" and outcome.get("run_id") \
                    and outcome.get("exit_code") == 0:
                st.markdown(files_view.run_written_words(record.root, places.run_folder(record.root,
                                                                                       outcome["run_id"])))
            spec = _spec_path(record)
            if spec is not None and spec.exists():
                st.markdown(f"Its recipe: `{spec}`")
                st.code(spec.read_text(encoding="utf-8"), language="json")
            st.markdown("End of its output:")
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)) or "(nothing)", language="text")


def _spec_path(record: jobs.RunRecord) -> pathlib.Path | None:
    argv = list(record.argv)
    if "--experiment" in argv and argv.index("--experiment") + 1 < len(argv):
        return pathlib.Path(argv[argv.index("--experiment") + 1])
    return None


__all__ = ["render"]
