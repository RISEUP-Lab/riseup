"""Results ▸ a clustering experiment: its clusters, how well they separate, and their overlap with any label file.

**It renders; it
decides nothing.** The clusters are rebuilt from the experiment's rounds by
``riseup.experiments.readers.clusters`` (on the people the models never saw, or on everyone
for a descriptive experiment); their sizes are ``riseup.analysis.clustering.cluster_sizes``;
the label-free criteria are each fitted model's own, from the record
(``readers.clustering_criteria``), laid out by ``viz.views.results.criteria_reading`` (under Describe,
with each model's number of clusters, so several typed numbers are compared side by side); the overlap
with a label file is
``readers.overlap_with``, which places the file on the experiment's units and calls
``analysis.clustering.grouping_readings``, refitting nothing. The reader picks **any**
label file of categories on the dataset (a *grouping*, in the code's word; the page says the clusters are
compared with a label): those the experiment read come first
(``readers.grouping_order``), and nothing here names one. Every count is exact: the app
shows its user every number. The contingency figure is drawn by
``viz.render.mpl.contingency_figure`` and saved through ``viz.figures`` (``figures/analyse/``).
A model with no results over the rounds (one that could not be scored on the model-selection data in some round,
``viz.views.results.left_out``) is left out of every reading here, as leaderboard (b) leaves it out, and the pane
says so (``absent_words``).

The tables' layouts and words are ``riseup.viz.views.results``; which agreement rows are shown
(the pooled reading, or every part's under ``nested_cv``) is ``riseup.experiments.results.agreement_rows``, and
under ``nested_cv`` the interval across the parts beside each reading over every part is
``riseup.experiments.results.corrected_intervals``' of the parts' values, computed when it is read.
Where the instant reading holds no AMI and ARI, the reader's note says why (a label file the experiment did not name
gets none), worded by ``viz.views.results.agreement_withheld_words``.

**Compare these clusters with this label file, and keep the result**: the page
asks ⑥ of the file picked (``viz.views.split_use.comparison_recruitment_question``, ⑥'s answers; *a marked part*
only where the experiment's split has columns; the category the others are set against only under case-control with
three or more categories), composes ``riseup.run.compare_clusters``' command (``viz.views.model.compare_argv``, the
answer as ``experiments.cluster_comparisons.sampling_arguments`` writes it), checks it with the runner's own
``--dry-run``, then launches it detached through ``dashboard.jobs``, as Explain does. **On a governed (``gs://``) root
the page shows the command only.** The comparisons kept are read through ``cache.cluster_comparisons`` and said
by ``viz.views.results``: who could be read, AMI and ARI with the experiment's own choice first, the tables, and the
notes; nothing here chooses or computes.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from riseup.analysis import clustering
from riseup.analysis.io import results as results_io
from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import pane
from riseup.dashboard import save_form
from riseup.dashboard import style
from riseup.experiments import readers
from riseup.experiments import results as experiment_results
from riseup.models import schema as models_schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import labels
from riseup.run import _entry
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import results as results_view
from riseup.viz.views import split_use

_KEY = "riseup.results.clusters"
RUNNER = model_view.COMPARE_RUNNER


def _k(name: str, root: str) -> str:
    return f"{_KEY}.{name}.{root}"


def _term(name: str) -> None:
    st.caption(model_view.GLOSSARY[name])


def render(root: str, filesystem, analysis_id: str, experiment: results_io.Experiment) -> None:
    """Draw the clustering pane of one recorded experiment (in place of a supervised one's "each model")."""
    record = experiment.record
    st.subheader("The clusters")
    _term("cluster")
    info = record.get("clustering") or {}
    if info.get("descriptive"):
        st.info("Everything here was fitted and read on the same people: nothing was held out, so these clusters "
                "describe these people and say nothing yet about new ones.", icon=":material/info:")
    if info.get("validated") is False:
        st.warning("This clustering was made without a label file, so nothing checks its clusters against a known "
                   "label. No label was used to find them either way: below, you can see how they line up with a "
                   "label you choose, which describes the clusters but does not change them, and is not evidence "
                   "that they mean something clinically.", icon=":material/warning:")
    try:
        found = cache.clusters(root, analysis_id, filesystem)
    except readers.RecordMoved as error:
        st.warning(str(error), icon="⚠️")
        return
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"The clusters cannot be read back: {error}", icon="⚠️")
        return
    st.caption("Read " + results_view.SCORED_ON_WORDS.get(found.scored_on, results_view.SCORED_ON_WORDS[None])
               + ".")
    # A model with no results over the rounds is left out of every reading here, as from the tables above.
    found = dataclasses.replace(found, rows=results_view.listed(found.rows, record))
    absent = results_view.absent_words(record, found.rows["rung"].astype(str).unique() if len(found.rows) else [])
    if absent:
        st.caption(absent)
    _render_sizes(found)
    _render_criteria(record)
    _render_grouping(root, filesystem, analysis_id, found)
    _render_kept(root, filesystem, analysis_id, record)


def _render_sizes(found: readers.Clusters) -> None:
    st.markdown("**How many people each model put in each cluster**")
    sizes = clustering.cluster_sizes(found.rows, level=found.level)
    if not len(sizes):
        st.caption("No model assigned anyone here.")
        return
    st.dataframe(results_view.sizes_table(sizes, per_part=found.scored_on is None), hide_index=True, width="stretch")
    st.caption(results_view.sizes_caption(found.level))


def _render_criteria(record: dict) -> None:
    st.markdown("**How well separated the clusters are**")
    _term("label-free criteria")
    criteria = results_view.listed(readers.clustering_criteria(record), record)
    if not len(criteria):
        st.caption("No model here reports one (a trivial baseline reads no recording, so it has nothing to "
                   "separate).")
        return
    table, caption = results_view.criteria_reading(criteria, record)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(caption)


def _render_grouping(root: str, filesystem, analysis_id: str, found: readers.Clusters) -> None:
    st.markdown("**The clusters compared with a label**")
    _term("comparing labels")
    files = [f for f in cache.label_files(root, filesystem) if f.problem is None]
    states = [f.name for f in files if f.kind == "state"]
    values = [f.name for f in files if f.kind == "value"]
    if values:
        st.caption("A label file of numbers (" + ", ".join(f"`{v}`" for v in values) + ") can be compared with the "
                   "clusters once cut into ranges, each a category: make one on **Study design**.")
    if not states:
        st.info("This dataset has no label file of categories to compare the clusters with. Make one from any "
                "participants column on **Study design** (sex, an age band, a symptom state).",
                icon=":material/label:")
        return
    record = cache.experiment_record(root, analysis_id, filesystem)
    order = readers.grouping_order(record, states)
    read = set(found.groupings)
    labelling = st.selectbox(
        "Label file", order, key=_k(f"grouping.{analysis_id}", root),
        format_func=lambda n: f"{n} (compared by this experiment)" if n in read else n,
        help="Any label file of categories on this dataset; those the experiment compared come first.")
    try:
        reading = cache.overlap_with(root, analysis_id, labelling, filesystem)
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"`{labelling}` can't be read against the clusters: {error}", icon="⚠️")
        return
    gone = results_view.left_out(record)
    if gone:
        reading = dataclasses.replace(
            reading, overlaps={key: o for key, o in reading.overlaps.items() if results_view.is_listed(key[0], gone)},
            scores=results_view.listed(reading.scores, record))
    own = labelling == results_view.own_labelling(record)
    _render_agreement(reading, found, own=own, record=record)
    _render_tables(root, analysis_id, labelling, reading, found, record)
    _render_compare(root, filesystem, analysis_id, labelling, record, next(f for f in files if f.name == labelling),
                    own=own)


def _render_agreement(reading: clustering.GroupingReading, found: readers.Clusters, *, own: bool,
                      record: dict) -> None:
    _term("agreement")
    scores = reading.scores
    if not len(scores):
        st.caption(results_view.agreement_withheld_words((o.note for o in reading.overlaps.values()), own=own))
        return
    per_part = found.scored_on is None
    rows = experiment_results.agreement_rows(scores, per_part=per_part)
    corrected = _across_parts(scores, per_part=per_part, level=experiment_results.record_level(record))
    table = results_view.agreement_table(rows, per_part=per_part, corrected=corrected)
    st.dataframe(table, hide_index=True, width="stretch", column_config=_columns(table))
    st.caption(model_view.GLOSSARY["interval"])
    _caption_across_parts(table)


def _across_parts(scores: pd.DataFrame, *, per_part: bool, level: float) -> pd.DataFrame | None:
    """The one gate of the interval across the parts beside an agreement table: read part by part (nested
    cross-validation's held-out parts), ``experiments.results.corrected_intervals`` of the scores by model and metric,
    from the parts' own values, at ``level``, that of the people interval beside it; read on one side, ``None``."""
    if not per_part:
        return None
    return experiment_results.corrected_intervals(scores, by=["rung", "metric"], round_column="fold",
                                                  pooled=models_schema.FOLD_ALL, alpha=level)


def _caption_across_parts(table: pd.DataFrame) -> None:
    """What the interval across the parts counts, under an agreement table holding it."""
    words = results_view.agreement_across_parts_words(table)
    if words:
        st.caption(words)


def _render_tables(root: str, analysis_id: str, labelling: str, reading: clustering.GroupingReading,
                   found: readers.Clusters, record: dict) -> None:
    st.markdown(f"**{results_view.WHO_IS_WHERE_HEADING}**")
    split = (f" **{clustering.SPLIT}**: people whose recordings fall as often in one cluster as in another, so "
             "they have no one cluster." if found.level != clustering.AGREEMENT_LEVEL else "")
    st.caption(f"Each cell counts people, exactly: a person is counted once, in the cluster most of their "
               f"recordings fall in, and holding one category of `{labelling}`. **{clustering.MIXED}**: people "
               f"whose windows carry two categories; **{clustering.UNLABELLED}**: people with a window carrying "
               f"none.{split} "
               "None of these is read by AMI or ARI.")
    keys = list(reading.overlaps)
    if not keys:
        st.caption("No model listed here has clusters to compare.")
        return
    rungs = list(dict.fromkeys(rung for rung, _ in keys))
    left, right = st.columns(2)
    with left:
        rung = st.selectbox("Model", rungs, index=results_view.detail_first(rungs, record),
                            key=_k(f"table_rung.{analysis_id}", root))
    folds = [fold for r, fold in keys if r == rung]
    fold = folds[0]
    if found.scored_on is None and len(folds) > 1:
        with right:
            fold = st.selectbox("Held-out part", folds, key=_k(f"table_part.{analysis_id}", root))
    overlap = reading.overlaps[(rung, fold)]
    table = clustering.contingency_table(overlap)
    shown = table.copy()
    shown.index = [clustering.row_label(c) for c in shown.index]
    st.dataframe(shown, width="stretch")
    mix = results_view.class_mix_words(overlap.record())
    if mix:
        st.caption(mix)
    where = "" if found.scored_on is not None else f", part {fold}"
    keys = "" if found.level == clustering.AGREEMENT_LEVEL else f" ({overlap.n_keys:,} recordings)"
    fig = mpl.contingency_figure(table, title=f"{rung} against {labelling}",
                                 subtitle=f"{overlap.n_people:,} people{keys}{where}; exact counts")
    st.pyplot(fig)
    save_form.render(
        fig, key=_k(f"save_table.{analysis_id}.{rung}.{fold}.{labelling}", root), tab=figures.TAB_ANALYSE,
        suggested_name=figures.suggest_name(results_view.recorded_name(record), rung, labelling, "clusters"),
        provenance=lambda: {"figure": "contingency_figure",
                            "inputs": {"analysis_id": analysis_id, "rung": rung, "fold": int(fold),
                                       "grouping": labelling, "scored_on": found.scored_on},
                            "source": {"record": figures.relative_to_root(root, paths.join(
                                           results_io.analysis_dir(root, analysis_id), results_io.RECORD)),
                                       "label_file": f"{labels.LABELS_DIRNAME}/{labelling}.parquet"}})
    # Where AMI and ARI are not read, the reader reads the case-control spread and odds ratios instead: shown here.
    _render_beside(overlap.record(), enrichment=False)


def _render_beside(overlap: dict, *, enrichment: bool) -> None:
    for heading, frame, words in results_view.beside_tables(overlap, enrichment=enrichment):
        st.markdown(f"**{heading}**")
        st.dataframe(frame, hide_index=heading != results_view.SHARES_HEADING, width="stretch",
                     column_config=_columns(frame))
        st.caption(words)


def _columns(frame: pd.DataFrame) -> dict:
    """How a reading's table looks (``style``): its numbers written as text aligned right, as its counts are
    (``viz.views.results.NUMBERS_AS_TEXT``), and its held-out part column wide enough for *mean over the parts*."""
    config = style.numbers_right(c for c in frame.columns if c in results_view.NUMBERS_AS_TEXT)
    if results_view.PART_COLUMN in frame.columns:
        config.update(style.part_column(results_view.PART_COLUMN))
    return config


# --- Compare these clusters with this label file, and keep the result ----------------------------------------


def _render_compare(root: str, filesystem, analysis_id: str, labelling: str, record: dict, file, *,
                    own: bool) -> None:
    """The form: ⑥ for the file picked, then the command, checked, then launched; the command only on a governed
    root. The study's own label file is read above under its own answer, so no form is drawn for it."""
    last = jobs.latest_for(root, RUNNER)
    ours = last is not None and _argument(last.argv, "--experiment-id") == analysis_id
    if ours and jobs.state(last) == jobs.RUNNING:
        _render_live(root, last)
        return
    _render_last(last, analysis_id)  # whichever label file is picked now
    if own:
        st.caption(results_view.OWN_LABELLING_WORDS.format(file=labelling))
        return
    with st.container(border=True):
        st.markdown(f"**{results_view.COMPARE_HEADING}**")
        st.caption(results_view.COMPARE_WORDS.format(file=labelling))
        argv = _answer(root, filesystem, analysis_id, labelling, record, file)
        if argv is None:
            st.caption(results_view.ANSWER_FIRST_WORDS)
            return
        if guards.is_governed_root(root):
            st.code(model_view.command_text(RUNNER, argv), language="bash", wrap_lines=True)
            pane.governed_or(root)
            return
        if pane.show_command(RUNNER, argv):
            return
        check_key = _k(f"compare.checked.{analysis_id}", root)
        if st.button(results_view.CHECK_LABEL, key=_k(f"compare.check.{analysis_id}", root),
                     help=results_view.CHECK_HELP):
            pane.check(RUNNER, argv, check_key)
        done = pane.checked(argv, check_key)
        if done is None:
            st.caption(results_view.CHECK_FIRST_WORDS)
            return
        if done.exit_code != 0:
            pane.refusal(done)
            return
        outcome = done.outcome or {}
        st.caption(results_view.plan_words(outcome, labelling))
        with st.expander("What the check printed"):
            st.code(done.output.strip() or "(nothing)", language="text")
        if outcome.get("state") == "complete":
            st.info(results_view.ALREADY_KEPT_WORDS, icon=":material/info:")
            return
        if pane.is_live(root):
            st.warning(results_view.BUSY_WORDS)
            return
        if st.button(results_view.COMPARE_BUTTON, type="primary", key=_k(f"compare.launch.{analysis_id}", root)):
            if pane.invalid(RUNNER, argv):
                st.error("Not started: RISE UP's check refuses this command.")
                return
            jobs.launch(RUNNER, argv, root=root, command=model_view.command_text(RUNNER, argv))
            st.rerun()


def _answer(root: str, filesystem, analysis_id: str, labelling: str, record: dict, file) -> list[str] | None:
    """⑥ asked of ``labelling``, and the command it gives; ``None`` while anything is still to answer. The answer is
    written as the runner's arguments by the engine's one definition (``sampling_arguments``)."""
    from riseup.experiments import cluster_comparisons

    name = ((record.get("spec") or {}).get("task_spec") or {}).get("split")
    split = next((s for s in cache.split_summaries(root, filesystem) if s.name == name), None) if name else None
    columns = dict(split.columns) if split is not None and split.columns else {}
    key = f"{analysis_id}.{labelling}"
    choice = st.radio(split_use.comparison_recruitment_question(labelling),
                      split_use.recruitment_options(columns=bool(columns)), index=None,
                      key=_k(f"compare.sampling.{key}", root),
                      format_func=split_use.recruitment_answers("clustering").get)
    st.caption(split_use.COMPARISON_RECRUITMENT_WORDS)
    column, values, reference = None, [], None
    if choice == "column":
        left, right = st.columns(2)
        with left:
            column = st.selectbox(split_use.RECRUITMENT_COLUMN_LABEL, list(columns),
                                  key=_k(f"compare.column.{key}", root))
        with right:
            values = st.multiselect(split_use.RECRUITMENT_VALUES_LABEL, list(columns.get(column, ())),
                                    key=_k(f"compare.values.{key}", root))
    categories = list(file.category_order)  # the file's own order, whose first is the engine's default reference
    if choice == "none" and len(categories) >= 3:
        reference = st.selectbox(results_view.REFERENCE_LABEL, categories, index=0, help=results_view.REFERENCE_HELP,
                                 key=_k(f"compare.reference.{key}", root))
    recruited, representative = split_use.representative_of(choice, column, values)
    if not recruited:
        return None
    return model_view.compare_argv(root, analysis_id=analysis_id, labelling=labelling,
                                   sampling=cluster_comparisons.sampling_arguments(representative),
                                   reference=reference)


def _argument(argv, flag: str) -> str | None:
    """The value of ``flag`` in a launched command's arguments, or ``None``."""
    argv = list(argv)
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _render_last(record: jobs.RunRecord | None, analysis_id: str) -> None:
    """How the last comparison this app started for this experiment ended (``viz.views.results.LAST_RUN_WORDS``)."""
    if record is None or _argument(record.argv, "--experiment-id") != analysis_id:
        return
    said = {"when": record.started_utc[:16].replace("T", " "), "file": _argument(record.argv, "--labelling")}
    outcome = jobs.outcome(record)
    if outcome is None:
        st.warning(f"{results_view.LAST_RUN_WORDS['no_outcome'].format(**said)} {machine_view.NO_OUTCOME_CAUSES}",
                   icon="⚠️")
        return
    code = outcome.get("exit_code")
    if code == 0:
        st.success(results_view.LAST_RUN_WORDS["finished"].format(**said), icon="✅")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        st.info(results_view.LAST_RUN_WORDS["already"].format(**said), icon="ℹ️")
    elif code == _entry.EXIT_STOPPED:
        st.info(results_view.LAST_RUN_WORDS["stopped"].format(**said), icon="⏹️")
    else:
        st.error(results_view.LAST_RUN_WORDS["failed"].format(**said), icon="❌")
        st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)


def _render_live(root: str, record: jobs.RunRecord) -> None:
    st.markdown(f"**{results_view.RUNNING_HEADING}**")
    st.caption(results_view.RUNNING_WORDS)
    pane.follow(root, record, stop_words=results_view.STOP_WORDS, key=f"{_KEY}.compare.stop")


# --- the comparisons kept ---------------------------------------------------------------------------------------


def _render_kept(root: str, filesystem, analysis_id: str, record: dict) -> None:
    """Every comparison kept for this experiment (``readers.cluster_comparisons``), newest first, one shown at a
    time."""
    st.markdown(f"**{results_view.KEPT_HEADING}**")
    st.caption(results_view.CHOOSES_NOTHING_WORDS)
    try:
        kept = cache.cluster_comparisons(root, analysis_id, filesystem)
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"The comparisons kept cannot be read: {error}", icon="⚠️")
        return
    if not kept:
        st.caption(results_view.NO_COMPARISONS_WORDS)
        return
    by_id = {c["comparison_id"]: c for c in kept}
    chosen = st.selectbox(results_view.KEPT_LABEL, list(by_id), key=_k(f"kept.{analysis_id}", root),
                          format_func=lambda i: results_view.comparison_label(by_id[i]))
    _render_comparison(root, analysis_id, by_id[chosen], record)


def _render_comparison(root: str, analysis_id: str, comparison: dict, record: dict) -> None:
    moved = results_view.label_file_words(comparison)
    if moved:
        st.warning(moved, icon=":material/history:")
    st.caption(f"{results_view.side_words(comparison)} {results_view.funnel_words(comparison)}")
    _render_comparison_agreement(comparison, record)
    readings = results_view.readings_of(comparison, record)
    if readings:
        _render_reading(root, analysis_id, comparison, readings, record)
    for note in results_view.comparison_notes(comparison, record):
        st.caption(note)


def _render_comparison_agreement(comparison: dict, record: dict) -> None:
    case_control = results_view.case_control_words(comparison)
    if case_control:
        st.info(case_control, icon=":material/info:")
        return
    scores = results_view.listed(pd.DataFrame(comparison.get("scores") or []), record)
    if not len(scores):
        notes = (r["overlap"].get("note") for r in comparison.get("readings") or [])
        st.caption(results_view.agreement_withheld_words(notes, own=False))
        return
    per_part = results_view.read_per_part(comparison)
    rows = experiment_results.agreement_rows(scores, per_part=per_part)
    # At the level the comparison kept for its people interval, not the experiment's.
    corrected = _across_parts(scores, per_part=per_part, level=experiment_results.record_level(comparison))
    table = results_view.comparison_table(results_view.agreement_table(rows, per_part=per_part, corrected=corrected),
                                          record)
    st.dataframe(table, hide_index=True, width="stretch", column_config=_columns(table))
    st.caption(model_view.GLOSSARY["interval"])
    _caption_across_parts(table)
    why = results_view.no_interval_words(comparison, table)
    if why:
        st.caption(why)


def _render_reading(root: str, analysis_id: str, comparison: dict, readings: list, record: dict) -> None:
    """One model's (and part's) reading of a kept comparison: who it read, the table, and what is shown beside it.
    Opened as the instant table is (``detail_first``): on the experiment's choice, or with none, on the first model
    that is not the trivial baseline."""
    key = comparison["comparison_id"]
    rungs = list(dict.fromkeys(str(r["rung"]) for r in readings))
    left, right = st.columns(2)
    with left:
        rung = st.selectbox("Model", rungs, index=results_view.detail_first(rungs, record),
                            key=_k(f"kept_rung.{analysis_id}.{key}", root))
    folds = [r["fold"] for r in readings if str(r["rung"]) == rung]
    fold = folds[0]
    if results_view.read_per_part(comparison) and len(folds) > 1:
        with right:
            fold = st.selectbox("Held-out part", folds, key=_k(f"kept_part.{analysis_id}.{key}", root))
    overlap = next(r for r in readings if str(r["rung"]) == rung and r["fold"] == fold)["overlap"]
    st.markdown(f"**{results_view.WHO_IS_WHERE_HEADING}**")
    st.caption(results_view.reading_words(overlap, representative=comparison.get("representative")))
    table = clustering.contingency_table(overlap)
    table.index = [clustering.row_label(c) for c in table.index]
    st.dataframe(table, width="stretch")
    mix = results_view.class_mix_words(overlap)
    if mix:
        st.caption(mix)
    _render_beside(overlap, enrichment=True)


__all__ = ["render"]
