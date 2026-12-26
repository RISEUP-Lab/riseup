"""The Results tab: what an experiment found, and the evidence behind each number.

The third of the three modelling tabs: **Study design** asks the
question, **Models** chooses and fits the models that answer it, and **Results** reads what they found.

**It renders; it decides nothing.** Every number on the page comes from the records or
from ``riseup.analysis``: the task view and the experiments on a task
(``analysis.leaderboard.task_view``, ``experiments_view``), the overall choice and the
permutation controls' readings (the experiment record), leaderboard (b)'s headline
(``analysis.leaderboard.headline``) and, where a model's scores are the mean over held-out parts, the
corrected interval of each beside the people interval (``riseup.experiments.results.corrected_intervals``,
computed from the parts' rows when the record is read), the curves (``analysis.curves``) over a rung's
scored rows (rebuilt from its rounds by ``riseup.experiments.readers``), and each kept
model's record of purpose (``kept.json``). Every figure is drawn by ``viz.render`` from a
frame and can be saved through ``viz.figures`` (``figures/analyse/``, the folder's name kept
from the tab's old one so figures saved before the move stay together). Nothing is computed
here.

It shows experiments only: testing a kept model on another dataset is ``riseup.run.apply``'s, on
the command line, not the dashboard's. The reader picks a **task node** --
one question asked of one split's people, the place every experiment asking it is gathered -- then
an experiment on it, and reads three things, each with one sentence on how to read it: (a) every
model tried on the question, (b) what the experiment found -- every threshold-free metric it
reports (``riseup.experiments.results.reported``), and where its spec states a threshold policy
the metrics computed at that cut-off too, with where the cut-off
came from (``viz.views.results.cutoff_words``, ``cutoff_table``), never one picked for the reader,
and beside them the people holding more than one label, as the record counts them --
(c) each model in detail. For a clustering experiment (c) is its clusters
instead (``results_clusters``): their sizes, how well they separate, and their overlap with any
label file on the dataset.

**What a kept model relies on is the Explain tab's** (``tabs/explain``): under each kept model a
line says so, with a button to it, where that tab explains it; where it does not (a readout of
frozen foundation models, a novelty experiment's detector), the line says why instead
(``viz.views.explain.not_explained_words``, the rule the Explain tab refuses on). Where the app does
not show that tab (``viz.views.model.explain_shown``), neither line is drawn.

**A readout of frozen foundation models** is a row of the same tables:
which rungs are readouts, with their models' names and the people each gave no score, is
``riseup.experiments.results.readouts``' answer from the record (never a rung's name), and its
words are ``riseup.viz.views.readouts``': its name wherever a model is named, and the people it gave no
score under the results (and under it in detail).

Its words and layouts are ``riseup.viz.views.results``; what needs ``models`` or ``analysis``
to say is ``riseup.experiments.results``.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from riseup.analysis import curves
from riseup.analysis import experiment as analysis_experiment
from riseup.analysis.io import results as results_io
from riseup.dashboard import cache
from riseup.dashboard import extras
from riseup.dashboard import navigation
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.experiments import readers
from riseup.experiments import results as experiment_results
from riseup.models import schema as models_schema
from riseup.preprocessing.io import paths
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import experiment_files as files_view
from riseup.viz.views import explain as explain_view
from riseup.viz.views import model as model_view
from riseup.viz.views import readouts as readouts_view
from riseup.viz.views import results as results_view

_KEY = "riseup.results"

def _k(name: str, root: str) -> str:
    return f"{_KEY}.{name}.{root}"


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Results", prefixes=("riseup.results",), key="results")
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="no_dataset")
        return
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(results_view.INTRO)
    _render_experiments(root, filesystem)


def _render_experiments(root: str, filesystem) -> None:
    nodes = cache.task_nodes(root, filesystem)
    if not len(nodes):
        st.info(results_view.NO_EXPERIMENT, icon="ℹ️")
        navigation.go_to("Study design", where="no_experiment")
        return
    labels = model_view.question_labels(nodes)
    node = st.selectbox("Question", list(labels), key=_k("node", root), format_func=lambda n: labels[n],
                        help="One question asked of one split's people: every experiment asking it is gathered here.")
    task, experiments_on = cache.task_views(root, node, filesystem)
    records = _node_records(root, filesystem, task, experiments_on)
    across = {a: label for a, label in ((a, _across_detectors(r)) for a, r in records.items()) if label}
    _render_task_view(task, _task_names(records), results_view.tried_as(records),
                      results_view.recorded_options(records), across)
    if not len(experiments_on):
        st.info("No experiment on this question records an overall choice yet.")
        return
    ids = list(experiments_on["analysis_id"])
    names = results_view.recorded_options(records)
    analysis_id = st.selectbox("Experiment", ids, index=len(ids) - 1, key=_k("experiment", root),
                               format_func=lambda a: results_view.experiment_label(
                                   experiments_on, a, name=names.get(a),
                                   across_detectors=_across_detectors(records.get(a))))
    try:
        experiment = cache.read_experiment(root, analysis_id, filesystem)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"This experiment's record cannot be read as it stands: {error}")
        return
    readouts = experiment_results.readouts(experiment.record, experiment.results)
    _render_found(root, filesystem, analysis_id, experiment, readouts)
    _render_several_states(experiment.record)
    if readers.is_clustering(experiment.record):
        from riseup.dashboard.tabs import results_clusters

        with extras.needs_models("Reading the clusters"):
            results_clusters.render(root, filesystem, analysis_id, experiment)
    else:
        with extras.needs_models("Reading each model in detail"):
            _render_detail(root, filesystem, analysis_id, experiment, readouts)
    with extras.needs_models("Listing this experiment's files"):
        _render_files(root, filesystem, analysis_id)


# --- (a) every model tried on the question -------------------------------------------------------


def _node_records(root: str, filesystem, task: pd.DataFrame, experiments_on: pd.DataFrame) -> dict[str, dict]:
    """The records of every experiment on the question, by id: those the task view's rows come from and those the
    experiments view lists. One that cannot be read is left out: its rows are named as recorded, and the
    experiment's own section says what is wrong."""
    ids = [*(task["analysis_id"].dropna().astype(str) if len(task) else ()),
           *(experiments_on["analysis_id"].dropna().astype(str) if len(experiments_on) else ())]
    out: dict[str, dict] = {}
    for analysis_id in dict.fromkeys(ids):
        try:
            out[analysis_id] = cache.experiment_record(root, analysis_id, filesystem)
        except (FileNotFoundError, ValueError):
            continue
    return out


def _across_detectors(record: dict | None) -> str | None:
    """The label of a novelty record's overall choice, one rung across detectors, while each detector is read on
    its own choice (``models.novelty.experiment.ACROSS_DETECTORS``), or ``None`` for any other record or none."""
    if record is None or not readers.is_novelty(record):
        return None
    from riseup.models.novelty.experiment import ACROSS_DETECTORS

    return ACROSS_DETECTORS


def _choice_rule(record: dict) -> str | None:
    """The rule a novelty record's settings were chosen by, said beside its trials, among which the chosen one's
    improvement need not be the largest (``experiments.novelty.CHOICE_WORDS``); ``None`` for any other record, whose
    choice is the best score."""
    if not readers.is_novelty(record):
        return None
    from riseup.experiments.novelty import CHOICE_WORDS

    return CHOICE_WORDS


def _task_names(records: dict[str, dict]) -> dict[tuple[str, str], str]:
    """The readouts among the rows of every model tried, by ``(analysis_id, rung)``: each experiment's record says
    what its rungs read (``experiments.results.readouts``)."""
    return {(analysis_id, rung): name for analysis_id, record in records.items()
            for rung, name in readouts_view.names(experiment_results.readouts(record)).items()}


def _render_task_view(task: pd.DataFrame, names: dict[tuple[str, str], str],
                      tried: dict[str, list[tuple[str, str]]], experiments: dict[str, str],
                      across_detectors: dict[str, str]) -> None:
    st.subheader("Every model tried on this question")
    st.caption("Each row is one model's best score on the model-selection set, across every experiment that asked "
               "this question. The more settings a model has tried, the more its best is flattered by luck: the "
               "held-out results below are the honest ones.")
    if not len(task):
        st.markdown("No experiment on this question records a choice yet.")
        return
    table, common = results_view.task_shown(results_view.task_table(task, names=names, tried=tried,
                                                                              experiments=experiments,
                                                                              across_detectors=across_detectors))
    if common:
        st.caption(common)
    st.dataframe(table, hide_index=True, width="stretch", placeholder="",
                 column_config={"best score": st.column_config.NumberColumn(format=style.SCORE_FORMAT)})
    st.caption(results_view.TASK_TABLE_WORDS)


# --- (b) what the experiment found ----------------------------------------------------------------


def _render_found(root: str, filesystem, analysis_id: str, experiment: results_io.Experiment,
                  readouts: dict[str, dict]) -> None:
    record, results = experiment.record, experiment.results
    names = readouts_view.names(readouts)
    clustering = readers.is_clustering(record)
    reported_all = list(experiment_results.reported(record, results))
    # Over held-out parts, the corrected interval of every pooled row, computed from the parts' rows the results hold.
    corrected = (experiment_results.corrected_intervals(
        results, by=list(results_view.ACROSS_PARTS_KEY), round_column="fold", pooled=models_schema.FOLD_ALL,
        alpha=experiment_results.record_level(record))
        if results_view.shows_across_parts(record) else None)
    # Each reported metric's table as shown, worked out first: what the captions above them say depends on it.
    shown = []
    for reported in reported_all:
        rows = results_view.without_draws(reported.rows).reset_index(drop=True)
        table, where = (results_view.one_set(results_view.headline_table(
            rows, reported.metric, names=names, greater_is_better=reported.greater_is_better))
            if len(rows) else (None, None))
        if table is not None:
            table = results_view.with_across_parts(results_view.without_empty_intervals(table), rows, corrected,
                                                   metric=reported.metric, on_everyone=reported.on_everyone)
        shown.append((reported, rows, table, where))
    tables = [table for _, _, table, _ in shown if table is not None]
    intervals = results_view.has_intervals(tables)
    baseline = any(results_view.baseline_rows(rows).any() for _, rows, table, _ in shown if table is not None)
    st.subheader("What this experiment found")
    unscored = results_view.unscored_banner(record, names=names)
    if unscored:
        st.warning(unscored, icon=":material/block:")
    choice = record.get("overall_choice") or {}
    if choice:
        st.markdown(results_view.choice_words(choice, names=names, across_detectors=_across_detectors(record)))
        procedure = results_view.overall_row_words(
            {r.metric: results_view.without_draws(r.rows)["rung"] for r in reported_all if len(r.rows)})
        if procedure:
            st.markdown(procedure)
        for line in results_view.choice_says(choice, names=names):
            st.caption(line)
    for line in results_view.search_words(record, names=names, rule=_choice_rule(record)):
        st.markdown(line)
    if choice:
        st.caption(model_view.GLOSSARY["model selection"])
    st.caption(results_view.found_caption(record, clustering=clustering, intervals=intervals, baseline=baseline,
                                          across_parts=results_view.has_across_parts(tables)))
    if intervals:
        st.caption(model_view.GLOSSARY["interval"])
    cutoff = results_view.cutoff_words(record)
    if cutoff:
        st.markdown(cutoff)
        table = results_view.cutoff_table(record)
        if table is not None:
            with st.expander("The cut-off each model was scored at"):
                st.dataframe(table, hide_index=True, width="stretch")
    several = results_view.several_labels_words(record)
    if several:
        st.markdown(several)
    if reported_all:
        st.caption(results_view.marks_words(clustering=clustering, baseline=baseline))
        if any(len(results_view.without_draws(r.rows)) < len(r.rows) for r in reported_all):
            st.caption(results_view.DRAWS_WORDS)
    for reported, rows, table, where in shown:
        st.markdown(results_view.metric_heading(reported.metric, on_everyone=reported.on_everyone,
                                                greater_is_better=reported.greater_is_better,
                                                is_selection=reported.is_selection))
        undefined = results_view.undefined_words(reported.undefined)
        if undefined:
            st.caption(undefined)
        scale = results_view.scale_words(reported.metric)
        if scale:
            st.caption(scale)
        if table is not None:
            if where:
                st.caption(where)
            st.dataframe(style.marked_table(table, best=results_view.best_rows(
                rows, greater_is_better=reported.greater_is_better), baseline=results_view.baseline_rows(rows)),
                hide_index=True, width="stretch", placeholder="",
                column_config=style.results_columns(results_view.metric_name(reported.metric), columns=table.columns))
    level = (record.get("units") or {}).get("task_spec", {}).get("level")
    for rung, readout in readouts.items():
        if readout.get("control"):
            continue  # a permutation control's draws are named in the tables; the line is said for the model
        unscored = readouts_view.unscored_words(rung, readout, level=level)
        if unscored:
            st.caption(unscored)
    _render_controls(record)
    if experiment.trials is not None and len(experiment.trials):
        with st.expander("Every setting each model tried, on the model-selection set"):
            failed = (cache.failed_trials(root, analysis_id, filesystem)
                      if (experiment.trials["status"] == "failed").any() else None)
            st.dataframe(results_view.trials_rows(experiment.trials, record, names=names, reasons=failed),
                         hide_index=True, width="stretch")


def _render_several_states(record: dict) -> None:
    """The people kept with more than one label, with the warning, all of them.

    Read from the record (``several_states``, written by ``models.experiment``, whose warning is the run's own
    words); a record without it holds nobody with more than one label.
    """
    several = record.get("several_states")
    if not several:
        return
    st.markdown("**People with more than one number**" if several.get("target_kind") == "value"
                else "**People with more than one label**")
    st.warning(several["warning"], icon=":material/group:")
    st.dataframe(model_view.several_states_table(several), hide_index=True, width="stretch")


def _render_controls(record: dict) -> None:
    readings = record.get("control_readings") or []
    if not readings:
        st.caption("No permutation control was run in this experiment.")
        return
    st.markdown("**Permutation controls**")
    st.caption(model_view.GLOSSARY["permutation control"])
    st.dataframe(results_view.controls_table(readings), hide_index=True, width="stretch")
    if record.get("several_states"):
        st.caption("Some people here hold more than one label, so in each draw every person takes all the labels "
                   "of one other person of their part, in a random order.")
    p_values = record.get("permutation_p_values") or []
    if p_values:
        st.caption(results_view.p_value_words(p_values))


# --- (c) each model in detail ---------------------------------------------------------------------


def _render_detail(root: str, filesystem, analysis_id: str, experiment: results_io.Experiment,
                   readouts: dict[str, dict]) -> None:
    record = experiment.record
    names = readouts_view.names(readouts)
    st.subheader("Each model in detail")
    rungs = [r for r, role in experiment.results[["rung", "role"]].drop_duplicates().itertuples(index=False)
             if role != "control" and analysis_experiment.SEED_SUMMARY_SUFFIX not in r]
    # Opened on the experiment's choice: the model a reader came to see.
    rung = st.selectbox("Model", rungs, index=results_view.detail_first(rungs, record),
                        key=_k(f"rung.{analysis_id}", root), format_func=lambda r: names.get(r, r))
    absent = results_view.absent_words(record, rungs, names=names)
    if absent:
        st.caption(absent)
    readout = readouts.get(rung)
    unscored = None if readout is None else readouts_view.unscored_words(
        rung, readout, level=(record.get("units") or {}).get("task_spec", {}).get("level"))
    if unscored:
        st.caption(unscored)
    try:
        rows = cache.scored_rows(root, analysis_id, filesystem)
    except readers.RecordMoved as error:
        st.warning(str(error), icon="⚠️")
        rows = None
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"The scored people cannot be read back: {error}", icon="⚠️")
        rows = None
    if rows is not None:
        mine = rows.loc[(rows["rung"] == rung).to_numpy(dtype=bool)]
        if results_io.record_target_kind(record) == "value":
            _render_value(root, analysis_id, rung, mine, record)
        else:
            _render_classes(root, analysis_id, rung, mine, record)
    kept = cache.kept_records(root, analysis_id, filesystem).get(rung)
    _render_kept(kept, record, rung, not_explained=explain_view.not_explained_words(
        readout, later_version=readers.is_novelty(record) or readers.is_clustering(record)))


def _provenance(root: str, analysis_id: str, rung: str, figure: str, **inputs) -> dict:
    record = paths.join(results_io.analysis_dir(root, analysis_id), results_io.RECORD)
    return {"figure": figure, "inputs": {"analysis_id": analysis_id, "rung": rung, **inputs},
            "source": {"record": figures.relative_to_root(root, record)}}


def _render_classes(root: str, analysis_id: str, rung: str, rows: pd.DataFrame, record: dict) -> None:
    positive = results_view.positive_class(record)
    classes = results_view.roc_classes(record)
    level = (record.get("units") or {}).get("task_spec", {}).get("level")
    left, right = st.columns(2)
    with left:
        st.markdown("**ROC curve**")
        st.caption(results_view.roc_words(level, rows))
        roc = curves.roc_curve(rows, classes=classes)
        fig = mpl.roc_figure(roc, title=f"{rung}: ROC")
        st.pyplot(fig)
        save_form.render(fig, key=_k(f"save_roc.{analysis_id}.{rung}", root), tab=figures.TAB_ANALYSE,
                         suggested_name=figures.suggest_name(results_view.recorded_name(record), rung, "roc"),
                         provenance=lambda: _provenance(root, analysis_id, rung, "roc_figure", classes=classes))
    if positive is None:
        return
    with right:
        st.markdown("**Calibration**")
        representative = results_view.task_representative(record)
        voted = results_view.vote_calibration_words(record, positive)
        if voted:
            st.caption(voted)
            return
        st.caption(results_view.calibration_words(level, representative))
        if not experiment_results.calibration_applies(rows):
            st.caption("This model gives scores, not probabilities, so it has no calibration to draw.")
            return
        if analysis_experiment.prevalence_rows(rows, representative) is None:
            st.caption(results_view.calibration_not_drawn_words(representative, positive))
            return
        low, high = results_view.CALIBRATION_BIN_RANGE
        bins = st.slider("Bins", min_value=low, max_value=high, value=results_view.CALIBRATION_BINS,
                         key=_k(f"bins.{analysis_id}.{rung}", root))
        strategy = results_view.CALIBRATION_STRATEGY
        calibration = curves.calibration_curve(rows, positive_class=positive, representative=representative,
                                               n_bins=bins, strategy=strategy)
        fig = mpl.calibration_figure(calibration, title=f"{rung}: calibration",
                                     units=results_view.level_plural(level))
        st.pyplot(fig)
        save_form.render(fig, key=_k(f"save_cal.{analysis_id}.{rung}", root), tab=figures.TAB_ANALYSE,
                         suggested_name=figures.suggest_name(results_view.recorded_name(record), rung, "calibration"),
                         provenance=lambda: _provenance(root, analysis_id, rung, "calibration_figure",
                                                        n_bins=bins, strategy=strategy))


def _render_value(root: str, analysis_id: str, rung: str, rows: pd.DataFrame, record: dict) -> None:
    st.markdown("**Predicted against observed**")
    level = record["units"]["task_spec"].get("level")
    st.caption(results_view.point_words(level))
    pairs = curves.predicted_observed(rows)
    fig = mpl.predicted_observed_figure(pairs, title=f"{rung}: predicted against observed",
                                        units=results_view.level_plural(level))
    st.pyplot(fig)
    save_form.render(fig, key=_k(f"save_po.{analysis_id}.{rung}", root), tab=figures.TAB_ANALYSE,
                     suggested_name=figures.suggest_name(results_view.recorded_name(record), rung, "predicted"),
                     provenance=lambda: _provenance(root, analysis_id, rung, "predicted_observed_figure"))


# --- where its files are -------------------------------------------------------------------------


def _render_files(root: str, filesystem, analysis_id: str) -> None:
    """Where this experiment's files are (``riseup.experiments.places``), in ``viz.views.experiment_files``' words:
    the main lines, then the folder names and their codes in an expander."""
    st.subheader(files_view.FILES_HEADING)
    try:
        found = cache.experiment_places(root, analysis_id, filesystem)
    except (OSError, ValueError, KeyError, TypeError) as error:  # a record or folder missing, moved or unreadable
        st.warning(f"Where its files are cannot be read: {error}", icon="⚠️")
        return
    for line in files_view.results_lines(found):
        st.markdown(line)
    with st.expander(files_view.CODES_LABEL):
        st.markdown(files_view.CODE_WORDS)
        st.markdown(files_view.CODE_CAVEAT)
        st.dataframe(files_view.results_table(found), hide_index=True, width="stretch")
        with st.expander(files_view.trainings_label(found)):
            st.dataframe(files_view.trainings_table(found), hide_index=True, width="stretch")


def _render_kept(kept: dict | None, record: dict, rung: str, *, not_explained: str | None) -> None:
    """The kept model's record of purpose, and where what it relies on is read: the Explain tab, with a button to
    it, only where that tab explains it (``not_explained`` is ``viz.views.explain.not_explained_words``, the rule the
    Explain tab refuses on); otherwise why it is not explained. Neither where the app does not show that tab
    (``viz.views.model.explain_shown``)."""
    st.markdown("**The kept model**")
    if kept is None:
        st.caption("The experiment kept no trained copy of this model.")
        return
    st.markdown(results_view.kept_words(kept, positive=results_view.positive_class(record)))
    evaluation = results_view.kept_evaluation_words(
        kept, setting_chosen=results_view.setting_chosen(record, rung, kept))
    if evaluation:
        st.caption(evaluation)
    with st.expander("Its record of purpose (kept.json)"):
        st.code(json.dumps(kept, indent=2, default=str), language="json")
    if not model_view.explain_shown():
        return
    if not_explained:
        st.caption(not_explained)
        return
    st.caption("What this model relies on is on the **Explain** tab.")
    navigation.go_to(navigation.EXPLAIN, where=f"results_kept_{rung}")


__all__ = ["render"]
