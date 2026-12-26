"""The Explain tab: what a kept model relies on, read on the people its rounds held out, with the checks beside it.

The last of the modelling tabs, after **Results**, marked experimental (``viz.views.explain.EXPERIMENTAL_WORDS``).

**It renders; it decides nothing.** The explanation runs (``runs/explain-<h16>/``) are listed and read by
``riseup.experiments.readers`` (``explanations``, ``explanation``: the importance and effects tables gated, which rows
the attributions hold, the manifest's checks, each person's round); each figure of local attributions is drawn from
only the rows it shows and the columns it reads (``viz.render.explain.ATTRIBUTION_COLUMNS_READ``), read through
``cache.attribution_slice``, so the page never holds the whole table; each method's heatmap of people reads every row
of its method and output, since it ranks the inputs over every window. The explanation and its slices are keyed on
when its attributions were written (``readers.attributions_written``), so one written again while the app is open is
read again, never an index of one file beside rows of the other. What each view shows and says, a control's pairing,
how far its attributions agree with the model's and the evidence each input is relied on are
``riseup.viz.views.explain``'s; the figures are ``riseup.viz.render.explain``'s. For an explanation pooled over
rounds, the corrected interval of each pooled importance (``riseup.experiments.results.corrected_intervals``, at the
level ``record_level`` reads from its manifest), and of its own pooled score (``score_corrected_interval``, from the
rounds' scores its ``metrics.json`` holds), is computed when it is read and handed to the view. Nothing here computes a
statistic.

**The top of the page, always in view**: an experiment on the dataset, then a model of it with a kept model, then
its explanations, newest first (the model's own; its permutation control's are read beside them), and a summary of
the one picked (``viz.views.explain.summary_lines``: the task, the study design, the model, what is explained and on
whom, what the prediction is and which way is up, the score, and the sample where some people were left out), with
the scope sentence said once and the rest behind an expander. A novelty experiment or a
clustering is explained in a later version, and a readout of frozen foundation models says why it is not explained:
one rule, ``viz.views.explain.not_explained_words``, which Results reads too before pointing here. An explanation an
earlier version wrote is listed as such and never read. A running explanation is followed here, above everything
else, and how the last one ended is said.

**The views, one sub-tab each** (``st.tabs``, drawn only when open), by the reader's question, the views over
everyone before one person (``viz.views.explain.sections``, ``SECTION_TITLES``), each only where its explanation
holds rows: **What it relies on** (the answer in one line, ``viz.views.explain.reading_line``; permutation importance,
then the model's own attributions, in one neutral colour since they carry no interval, each input or each set of
inputs by a short name, ``set_labels``; each permutation bar coloured by the evidence it is relied on,
``viz.views.explain.evidence``, in three states where the interval across the parts is shown, as a thin dashed line, two
otherwise; the permutation control's marks beside; the numbers, rounded, behind an expander); **Which way inputs
push** (a linear model's coefficients, ALE, ICE, SHAP dependence); **Hour and day**, for a network (the hour of the day, then the day of
the window, each with integrated gradients' grid above occlusion's, the two on one colour scale where their scales
agree); **One person**; **How far to trust it**
(each check with its verdict). Each technique is said in a sentence or three
(``viz.views.explain.TECHNIQUE_WORDS``), and what a careful reader may want besides is behind an expander under its
figure. Each figure is saved from a small popover under it (``dashboard.save_form``, beside the run's own figures).

**Making one**, in the last sub-tab (or in the page's place where the model has no explanation yet): **Check** runs
``riseup.run.explain --dry-run`` in its own process for the default people (the models the experiment scored, where
it kept them), for everyone in sample, and, where the plan says the control's scoring models are kept, for the
control (``--control``); each plan is read from its outcome record (``riseup.run.explain.plan_record``) and said in
words, the work counted behind **What the check printed**, and each button is worded from its own dry run's explanandum, never a fixed label
(``viz.views.explain.button_words``). The button launches the runner detached through ``dashboard.jobs``, followed
with **Stop** as the Models tab follows an experiment. **On a governed (``gs://``) root the page shows the commands
only**, each after what it explains by the kept model's protocol (``viz.views.explain.governed_words``): an
explanation there is started from a terminal, after a check.
"""

from __future__ import annotations

import typing as t

import pandas as pd
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.experiments import design
from riseup.experiments import places
from riseup.experiments import readers
from riseup.experiments import results as experiment_results
from riseup.models.explain import tables
from riseup.run import _entry
from riseup.viz import figures
from riseup.viz.render import explain as drawing
from riseup.viz.views import experiment_files as files_view
from riseup.viz.views import explain as view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import readouts as readouts_view
from riseup.viz.views import results as results_view

_KEY = "riseup.explain"
RUNNER = model_view.EXPLAIN_RUNNER

#: The dry runs a kept model is checked with, each a way of explaining it: the default people (the models the
#: experiment scored, where it kept them), everyone in sample, and the permutation control.
PLANS: tuple[str, ...] = view.PLANS

#: What a stopped explanation keeps. One over several rounds keeps each round as it finishes it, so starting it
#: again with the same choices continues from the first round not finished; one of a single model has no finished
#: round to keep until it finishes, and starts again.
STOP_KEEPS: str = ("An explanation over several rounds keeps each round it finished, and starting it again with the "
                   "same choices continues it; one of a single model keeps nothing until it finishes, and starts "
                   "again.")

#: What to do after an explanation that ran out of memory, or most likely did (:data:`STOP_KEEPS` says what is kept).
MEMORY_NEXT_STEP: str = f"Close other programs and start it again with the same choices. {STOP_KEEPS}"

#: Under the title, before anything is picked: what the tab is for, and the next step.
INTRO: str = ("See what a trained model relies on to make its predictions, and how far to trust that reading. Pick "
              "an experiment and one of its models, then read its explanation view by view, or make one if it has "
              "none yet.")

#: Where a model has no explanation yet, above the maker.
NONE_YET: str = ("This model has no explanation on this dataset yet. **Check** says what explaining it involves, and "
                 "how much work it is, before anything starts.")

#: The segmented control choosing single inputs or sets of inputs in the importance view, where both are drawn.
KIND_LABEL: str = "Show"


def _k(name: str, root: str) -> str:
    return f"{_KEY}.{name}.{root}"


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Explain", prefixes=(_KEY,), key="explain")
    st.caption(view.EXPERIMENTAL_WORDS)
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="explain_no_dataset")
        return
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(INTRO)
    picked = _pick(root, filesystem)
    if picked is None:
        return
    analysis_id, rung, kept, record = picked
    reference = f"{analysis_id}/{rung}"
    job = jobs.latest_for(root, RUNNER)
    live = job is not None and jobs.state(job) == jobs.RUNNING
    if live:
        _render_live(root, job)
    else:
        _render_last(root, job, reference)
    every = cache.explanations(root, kept.get("kept_id"), filesystem)

    def maker() -> None:
        if live:
            st.info("An explanation is running: it is followed at the top of the page.", icon="ℹ️")
        else:
            _render_maker(root, analysis_id, rung, kept)

    if not _render_explanation(root, filesystem, kept, every, record, maker=maker) and not live:
        with st.container(border=True):
            st.markdown("**Explain this model**")
            _render_maker(root, analysis_id, rung, kept)


def _render_explanation(root: str, filesystem, kept: dict, every: list, record: dict | None, *,
                        maker: t.Callable[[], None] | None = None) -> bool:
    """The picker of explanations, the summary of the one picked, and its views, one sub-tab each, with the maker in
    the last (where given); ``False`` where there is no explanation to read (said)."""
    context = _pick_explanation(root, filesystem, kept, every)
    if context is None:
        return False
    _render_summary(context, record)
    shown = view.sections(context.found.importance, context.found.attribution_index, context.found.effects)
    labels = [view.SECTION_TITLES[s] for s in shown] + ([view.NEW_TITLE] if maker is not None else [])
    tabs = st.tabs(labels, key=_k("view", root), on_change="rerun")
    drawers = {"relies_on": _view_relies_on, "direction": _view_direction, "person": _view_person,
               "day_week": _view_day_week, "checks": _view_checks}
    for section, tab in zip(shown, tabs):
        if tab.open:
            with tab:
                drawers[section](context)
    if maker is not None and tabs[-1].open:
        with tabs[-1]:
            maker()
    return True


# --- picking --------------------------------------------------------------------------------------


def _pick(root: str, filesystem) -> tuple[str, str, dict, dict] | None:
    """The experiment, then the model with a kept model; ``None`` where there is nothing to explain (said)."""
    ids = list(cache.recorded_experiments(root, filesystem))
    records: dict[str, dict] = {}
    for analysis_id in ids:
        try:
            records[analysis_id] = cache.experiment_record(root, analysis_id, filesystem)
        except (FileNotFoundError, ValueError):
            continue
    if not records:
        st.info(results_view.NO_EXPERIMENT, icon="ℹ️")
        navigation.go_to("Study design", where="explain_no_experiment")
        return None
    names = results_view.recorded_options(records)
    left, right = st.columns([3, 2])
    with left:
        analysis_id = st.selectbox("Experiment", list(records), index=len(records) - 1, key=_k("experiment", root),
                                   format_func=lambda a: names.get(a, a))
    record = records[analysis_id]
    later = readers.is_novelty(record) or readers.is_clustering(record)
    refused = view.not_explained_words(None, later_version=later)
    if refused:
        st.info(refused, icon=":material/schedule:")
        return None
    kept = cache.kept_records(root, analysis_id, filesystem)
    if not kept:
        st.info("This experiment kept no trained model, so there is nothing of it to explain.", icon="ℹ️")
        return None
    readouts = experiment_results.readouts(record)
    labels = readouts_view.names(readouts)
    with right:
        rung = st.selectbox("Model", list(kept), index=results_view.detail_first(list(kept), record),
                            key=_k(f"rung.{analysis_id}", root), format_func=lambda r: labels.get(r, r))
    refused = view.not_explained_words(readouts.get(rung), later_version=later)
    if refused:
        st.info(refused, icon=":material/info:")
        return None
    return analysis_id, rung, kept[rung], record


#: The columns each figure of local attributions reads (``viz.render.explain``): the most of the file a slice reads.
_READS: dict[str, tuple[str, ...]] = drawing.ATTRIBUTION_COLUMNS_READ


class _Context(t.NamedTuple):
    root: str
    kept: dict
    run: readers.ExplanationRun
    found: readers.Explanation
    control: readers.Explanation | None
    output: str
    corrected: pd.DataFrame | None = None
    output_kind: str | None = None
    score_across: tuple[float, float] | None = None
    filesystem: t.Any = None


def _rows(context: _Context, columns: t.Sequence[str], **equal: str | t.Sequence[str]) -> pd.DataFrame:
    """The explanation's attributions a figure draws, and only those (``cache.attribution_slice``): the rows whose
    columns hold the values given (one of them, for a list), as the figure itself selects them, and of them the
    ``columns`` it reads (``viz.render.explain.ATTRIBUTION_COLUMNS_READ``). Keyed on when the file was written
    (``Explanation.written``), so a slice always pairs with the index it was read beside."""
    return _slice(context, context.found, columns, **equal)


def _slice(context: _Context, found: readers.Explanation, columns: t.Sequence[str] | None,
           **equal: str | t.Sequence[str]) -> pd.DataFrame:
    asked = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in equal.items()}
    return cache.attribution_slice(context.root, found.run.run_id, context.filesystem, found.written,
                                   columns=None if columns is None else tuple(columns), **asked)


def _reader(context: _Context) -> view.RowsReader:
    """How the control's agreement reads a network's hour rows, of the model's explanation or its control's: their
    cached slices (``cache.attribution_slice``)."""
    def rows(found: readers.Explanation, *, columns: t.Sequence[str] | None = None, **equal: str) -> pd.DataFrame:
        return _slice(context, found, columns, **equal)
    return rows


def _pick_explanation(root: str, filesystem, kept: dict, every: list) -> _Context | None:
    """The model's complete explanations, newest first, one picked and read with its paired control; ``None`` where
    there is none to read (said). Those another version made, and those that did not finish, are counted."""
    own = [r for r in every if not r.control]
    complete = [r for r in own if r.status == "complete" and not r.earlier]
    earlier = [r for r in own if r.earlier]
    unfinished = [r for r in own if r.status != "complete" and not r.earlier]
    if not complete:
        st.caption(NONE_YET)
    else:
        by_id = {r.run_id: r for r in complete}
        run_id = st.selectbox("Explanation", list(by_id), key=_k(f"run.{kept.get('kept_id')}", root),
                              format_func=lambda r: view.run_label(by_id[r]))
    if earlier:
        st.caption(view.earlier_words(len(earlier)))
    if unfinished:
        st.caption(f"{len(unfinished)} more not finished (still running, or stopped or failed); one that stopped "
                   "continues where it stopped when explained again with the same choices.")
    if not complete:
        return None
    run = by_id[run_id]
    # Keyed on when its attributions were written, read each time: one written again while the app is open
    # (--overwrite) is read again, its index and its slices together.
    try:
        found = cache.explanation(root, run_id, filesystem,
                                  readers.attributions_written(root, run_id, filesystem=filesystem))
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"This explanation can't be read: {error}", icon="⚠️")
        return None
    paired = view.pair_control(run, [r for r in every if r.control])
    control = None
    if paired is not None:
        try:
            control = cache.explanation(root, paired.run_id, filesystem,
                                        readers.attributions_written(root, paired.run_id, filesystem=filesystem))
        except (FileNotFoundError, ValueError):
            control = None
    outputs = view.outputs(found.importance, found.attribution_index)
    output = outputs[0] if outputs else view.ALL_OUTPUTS
    if len(outputs) > 1:
        output = st.selectbox("Output", outputs, key=_k(f"output.{run_id}", root),
                              help="The group whose probability, or the number, the views are about.")
    # Pooled over rounds, the corrected interval of every pooled importance, computed from the rounds' rows the
    # explanation holds, at the level of its people interval.
    manifest = cache.explanation_manifest(root, run_id, filesystem, found.written)
    across_rounds = view.shows_across_rounds(run.pieces, explanandum=run.explanandum)
    alpha = experiment_results.record_level(manifest)
    corrected = (experiment_results.corrected_intervals(
        found.importance, by=list(view.IMPORTANCE_POOLED_KEY), round_column="round", pooled=tables.ROUND_ALL,
        alpha=alpha) if across_rounds else None)
    # The same interval of the explanation's own pooled score, from the rounds' scores its metrics.json holds.
    score_across = experiment_results.score_corrected_interval(found.metrics, alpha=alpha) if across_rounds else None
    return _Context(root=root, kept=kept, run=run, found=found, control=control, output=output,
                    corrected=corrected, output_kind=manifest.get("output_kind"), score_across=score_across,
                    filesystem=filesystem)


def _render_summary(context: _Context, record: dict | None) -> None:
    """What is explained, always in view: the summary's lines, a warning where the models read are not the scored ones
    or the people were fitted, the scope sentence once, and the rest behind an expander."""
    run, found = context.run, context.found
    with st.container(border=True):
        st.markdown(f"**{view.SUMMARY_HEADING}**")
        for line in view.summary_lines(run, record=record, metrics=found.metrics, output_kind=context.output_kind,
                                       output=context.output, across=context.score_across):
            st.markdown(line)
        if run.reproduced is False:
            st.warning(view.reproduction_words(
                False, max_error=(found.checks or {}).get("reproduction_max_error"),
                fitted_again=any(p.get("model_fitted_again") for p in found.pieces)), icon=":material/warning:")
        if run.in_sample:
            why = (view.SCORING_NOT_KEPT_WORDS if view.scoring_not_kept(
                run.explanandum, subset=run.subset, protocol=model_view.kept_protocol(context.kept))
                else model_view.in_sample_words(run.subset, kept=context.kept))
            st.warning(f"**{run.mark}.** {why}", icon=":material/warning:")
        st.markdown(view.SCOPE_WORDS)
        with st.expander(view.ABOUT_LABEL):
            for line in view.about_lines(run, found):
                st.caption(line)
            st.caption(files_view.explanation_words(context.root, places.run_folder(context.root, run.run_id),
                                                    run.run_id))


# --- making one -----------------------------------------------------------------------------------


def _argvs(root: str, reference: str) -> dict[str, list[str]]:
    return {"scored": model_view.explain_argv(root, kept=reference),
            "everyone": model_view.explain_argv(root, kept=reference, subset="all"),
            "control": model_view.explain_argv(root, kept=reference, control=True)}


def _render_maker(root: str, analysis_id: str, rung: str, kept: dict) -> None:
    reference = f"{analysis_id}/{rung}"
    offered = [view.METHOD_WORDS.get(m, m) for m in readers.explain_methods(kept)]
    st.markdown(view.maker_words(offered))
    st.caption(view.KEPT_IN_SAMPLE_WORDS)
    argvs = _argvs(root, reference)
    if guards.is_governed_root(root):
        _render_governed(argvs, protocol=model_view.kept_protocol(kept))
        return
    keys = {name: _k(f"checked.{name}.{analysis_id}.{rung}", root) for name in PLANS}
    if st.button("Check", key=_k(f"check.{analysis_id}.{rung}", root),
                 help="Finds the models and the people, and counts the work. Explains nothing, writes nothing."):
        _check(argvs, keys)
    done = {name: pane.checked(argvs[name], keys[name]) for name in PLANS}
    if done["scored"] is None:
        st.caption("Check first: what is explained, on whom, and how much work it is, are shown before it starts.")
        return
    if done["scored"].exit_code != 0:
        pane.refusal(done["scored"])
        return
    shown = ["scored"]
    if (done["scored"].outcome or {}).get("explanandum") != "in_sample" and done["everyone"] is not None:
        shown.append("everyone")
    if done["control"] is not None:
        shown.append("control")
    for name in shown:
        _render_plan(root, name, argvs[name], done[name], kept, key=_k(f"launch.{name}.{analysis_id}.{rung}", root))


def _check(argvs: dict[str, list[str]], keys: dict[str, str]) -> None:
    """The dry runs: the default people and everyone; the control's where the default plan says its scoring models
    are kept."""
    scored = pane.check(RUNNER, argvs["scored"], keys["scored"])
    if scored is None or scored.exit_code != 0:
        return
    if (scored.outcome or {}).get("explanandum") != "in_sample":
        pane.check(RUNNER, argvs["everyone"], keys["everyone"])
    if (scored.outcome or {}).get("control_kept"):
        pane.check(RUNNER, argvs["control"], keys["control"])


def _render_plan(root: str, name: str, argv: list[str], done: jobs.Finished, kept: dict, *, key: str) -> None:
    if done.exit_code != 0:
        pane.refusal(done)
        return
    outcome = done.outcome or {}
    label = view.button_words(outcome, control=name == "control")
    st.markdown(f"**{label}**")
    for line in view.plan_words(outcome):
        st.caption(line)
    if outcome.get("in_sample"):
        if view.scoring_not_kept(outcome.get("explanandum"), subset=outcome.get("subset"),
                                 protocol=model_view.kept_protocol(kept)):
            st.warning(f"**{readers.in_sample_mark()}.** {view.SCORING_NOT_KEPT_WORDS}", icon=":material/warning:")
        else:
            st.warning(f"**{readers.in_sample_mark()}.** {model_view.in_sample_words(outcome.get('subset'), kept=kept)}",
                       icon=":material/warning:")
    for warning in outcome.get("warnings") or []:
        st.warning(warning, icon="⚠️")
    with st.expander("What the check printed"):
        for line in view.plan_details(outcome):
            st.caption(line)
        st.code(done.output.strip() or "(nothing)", language="text")
    pane.command_box(model_view.command_text(RUNNER, argv))
    if outcome.get("state") == "complete":
        st.info("This exact explanation is already on the dataset: pick it under **Explanation** above.", icon="ℹ️")
        return
    live, _, _ = tables_pane._is_live(root, state.filesystem())
    if live:
        st.warning("Another run is writing this dataset; start the explanation once it has finished.")
        return
    if st.button(label, type="primary", key=key):
        if pane.invalid(RUNNER, argv):
            st.error("Not started: RISE UP's check refuses this command.")
            return
        jobs.launch(RUNNER, argv, root=root, command=model_view.command_text(RUNNER, argv))
        st.rerun()


def _render_governed(argvs: dict[str, list[str]], *, protocol: str | None) -> None:
    """The three commands, each after what it explains (``viz.views.explain.governed_words``, by the kept model's
    protocol: there is no dry run to word it from)."""
    words = view.governed_words(protocol)
    for name in PLANS:
        st.caption(words[name])
        st.code(model_view.command_text(RUNNER, argvs[name]), language="bash", wrap_lines=True)
    st.info("For a dataset in cloud storage, an explanation is started from a terminal, after a check: run a "
            "command above there.", icon="ℹ️")


def _render_last(root: str, record: jobs.RunRecord | None, reference: str) -> None:
    """How the last explanation this app started for this model ended.

    One that left no outcome names memory as the likeliest cause
    (``viz.views.machine.NO_OUTCOME_CAUSES``), and one whose outcome records
    ``out_of_memory`` (``_entry.OUT_OF_MEMORY_KEY``) says so plainly
    (``viz.views.machine.OUT_OF_MEMORY``), each with :data:`MEMORY_NEXT_STEP`.
    """
    if record is None or "--kept" not in record.argv:
        return
    if record.argv[record.argv.index("--kept") + 1] != reference:
        return
    outcome = jobs.outcome(record)
    when = record.started_utc[:16].replace("T", " ")
    if outcome is None:
        st.warning(f"The last explanation (started {when} UTC) ended without reporting how. "
                   f"{machine_view.NO_OUTCOME_CAUSES} {MEMORY_NEXT_STEP}", icon="⚠️")
        return
    code = outcome.get("exit_code")
    if outcome.get(_entry.OUT_OF_MEMORY_KEY):
        st.error(f"The last explanation ({when} UTC) stopped: {machine_view.OUT_OF_MEMORY} {MEMORY_NEXT_STEP}",
                 icon="❌")
        with st.expander("What the explanation printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)
    elif code == 0:
        st.success(f"The last explanation ({when} UTC) finished: pick it under **Explanation** below.", icon="✅")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        st.info(f"The last explanation ({when} UTC) was already on the dataset.", icon="ℹ️")
    elif code == _entry.EXIT_STOPPED:
        st.info(f"The last explanation ({when} UTC) was stopped. {STOP_KEEPS}", icon="⏹️")
    else:
        st.error(f"The last explanation ({when} UTC) stopped without finishing, and said why:", icon="❌")
        st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)


def _render_live(root: str, record: jobs.RunRecord) -> None:
    with st.container(border=True):
        st.markdown("**An explanation is running**")
        st.caption(f"You can close this page; it carries on. Stop ends it cleanly. {STOP_KEEPS}")
        pane.follow(root, record, stop_words="Stopping… what is being explained now is abandoned; rounds already "
                    "finished, if any, are kept.", key=f"{_KEY}.stop")


# --- drawing --------------------------------------------------------------------------------------


def _name(method: str) -> str:
    """A method's name as a heading starts it: ``SHAP``, ``Permutation importance``."""
    words = view.METHOD_WORDS.get(method, method)
    return words[:1].upper() + words[1:]


def _show(context: _Context, fig, name: str, provenance: dict) -> None:
    """Draw a figure, with a small popover under it holding the form that saves it beside the run's own
    (``figures/explain/<run id>/``)."""
    run = context.run
    st.pyplot(fig)
    with st.popover(view.SAVE_LABEL, icon=":material/save:"):
        save_form.render(
            fig, key=_k(f"save.{run.run_id}.{name}", context.root), tab=figures.TAB_EXPLAIN, run_id=run.run_id,
            suggested_name=figures.suggest_name(name),
            provenance=lambda: {"model": run.model, "rung": run.rung, "kept": run.kept, "kept_id": run.kept_id,
                                "subset": run.subset, "explanandum": run.explanandum, "control": run.control,
                                "in_sample": bool(run.in_sample), "in_sample_mark": run.mark, **provenance})


def _details(lines: t.Sequence[str | None], label: str = view.DETAILS_LABEL) -> None:
    """What a careful reader may want, behind an expander; nothing where there is nothing to say."""
    said = [line for line in lines if line]
    if said:
        with st.expander(label):
            for line in said:
                st.caption(line)


def _n_rounds(run: readers.ExplanationRun) -> int:
    return max(len(run.pieces), 1)


def _is_network(run: readers.ExplanationRun) -> bool:
    return any(m in run.methods for m in ("integrated_gradients", "occlusion"))


# --- what it relies on ------------------------------------------------------------------------------


def _set_labels(names: t.Iterable[str]) -> dict[str, str]:
    """Short names for the sets of inputs a chart draws (``viz.views.explain.set_labels``), each source read by the
    source grammar's own parser."""
    return view.set_labels({name: design.source_parts(name) for name in names})


def _view_relies_on(context: _Context) -> None:
    found, run = context.found, context.run
    st.markdown(view.RELIES_ON_WORDS)
    choices = [c for c in view.importance_choices(found.importance)
               if c["output"] in (context.output, view.ALL_OUTPUTS)]
    kinds = list(dict.fromkeys(c["kind"] for c in choices))
    network = _is_network(run)
    kind = kinds[0] if kinds else "input"
    if len(kinds) > 1:
        order = [k for k in ("input", "group") if k in kinds]
        kind = st.segmented_control(KIND_LABEL, order, default=order[0], required=True,
                                    key=_k(f"kind.{run.run_id}", context.root),
                                    format_func=lambda k: view.kind_words(k, network=network).capitalize())
    mine = [c for c in choices if c["kind"] == kind]
    labels = _set_labels(found.importance.loc[found.importance["kind"] == "group", "input"].astype(str).unique()) \
        if kind == "group" and not network else {}
    for choice in mine:
        if choice["method"] == "permutation":
            pooled, _, _ = view.importance_view(found.importance, corrected=context.corrected,
                                                top_n=None if kind == "group" else view.TOP_INPUTS, **choice)
            reading = view.reading_line(pooled, labels, noun=view.item_words(kind, network=network, many=True))
            if reading:
                st.markdown(reading)
    told = False
    for choice in mine:
        if choice["method"] != "permutation" and not told:
            st.markdown(f"**{view.ATTRIBUTION_HEADING}**")
            st.markdown(view.ATTRIBUTION_WORDS.format(item=view.item_words(kind, network=network)))
            told = True
        _importance_block(context, choice, network=network, labels=labels)


def _importance_block(context: _Context, choice: dict, *, network: bool, labels: t.Mapping[str, str]) -> None:
    """One importance chart: the technique in words, the chart (a set of inputs by its short name), the save
    popover, and, for permutation importance, its numbers (full names) and how to read its intervals behind
    expanders."""
    found, run = context.found, context.run
    method, kind = choice["method"], choice["kind"]
    top_n = None if kind == "group" else view.TOP_INPUTS
    control = context.control.importance if (context.control is not None and method == "permutation") else None
    pooled, rounds, chance = view.importance_view(found.importance, top_n=top_n, control=control,
                                                  corrected=context.corrected, **choice)
    numbers = view.importance_numbers(pooled, rounds, context.corrected, network=network, **choice)
    across = numbers is not None
    what = view.kind_words(kind, network=network)
    st.markdown(f"**{_name(method)}**")
    scale = str(pooled["scale"].iloc[0]) if len(pooled) else ""
    if method == "permutation":
        st.markdown(view.permutation_words(found.scoring, n_rounds=_n_rounds(run), across_rounds=across, kind=kind,
                                           network=network) or "")
        if chance is not None and len(chance):
            st.caption(view.TECHNIQUE_WORDS["control_marks"])
    else:
        st.markdown(view.TECHNIQUE_WORDS.get(method, ""))
    n_more = 0 if top_n is None else view.n_more(found.importance, top_n=top_n, **choice)
    axis = view.axis_words(method=method, statistic=choice["statistic"], scale=scale, scoring=found.scoring,
                           output=context.output)

    def short(frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if frame is None or not labels:
            return frame
        return frame.assign(input=frame["input"].astype(str).map(lambda name: labels.get(name, name)))

    fig = drawing.importance_rounds(
        short(pooled), short(rounds), chance=short(chance), axis=axis, n_more=n_more, mark=run.mark,
        evidence_words=view.evidence_words(across_rounds=across) if method == "permutation" else None,
        title=f"{_name(method)}: {what}",
        subtitle="\n".join(p for p in (
            view.explanandum_words(run.explanandum, n_rounds=_n_rounds(run), n_people=run.n_people,
                                   n_units=run.n_units, control=run.control),
            None if method == "permutation" else view.ATTRIBUTION_SUBTITLE) if p))
    _show(context, fig, f"{method}_{kind}_{choice['output']}", {"figure": "riseup.viz.render.explain."
                                                                "importance_rounds", **choice})
    if method == "permutation":
        if numbers is not None:
            with st.expander(view.NUMBERS_LABEL):
                st.dataframe(numbers, hide_index=True, width="stretch",
                             column_config={**style.numbers_right([view.NUMBERS_INTERVAL, view.NUMBERS_ACROSS_PARTS]),
                                            **{c: st.column_config.NumberColumn(format=style.SCORE_FORMAT)
                                               for c in numbers.columns
                                               if pd.api.types.is_float_dtype(numbers[c])}})
        lines = view.interval_details(found.scoring, explanandum=run.explanandum, n_rounds=_n_rounds(run),
                                      across_rounds=across)
        if chance is not None and len(chance):
            lines.append(view.CONTROL_CHANCE_WORDS)
        _details(lines, view.INTERVALS_LABEL)
    else:
        _details(view.technique_details(method, scale=scale))


# --- which way inputs push ------------------------------------------------------------------------------


def _n_inputs(importance: pd.DataFrame, output: str) -> int:
    """How many single inputs the explanation measured, for the effects' count."""
    rows = importance.loc[(importance["kind"] == "input") & (importance["statistic"] != "coefficient")
                          & importance["output"].astype(str).isin([output, view.ALL_OUTPUTS])]
    return int(rows["input"].nunique())


def _view_direction(context: _Context) -> None:
    """A linear model's coefficients first, its own answer; then the effects (ALE, then ICE) and SHAP's
    dependence."""
    found, run, output = context.found, context.run, context.output
    st.markdown(view.DIRECTION_WORDS)
    _coefficients_block(context)
    effects = found.effects
    inputs = view.effect_inputs(effects, output=output)
    if inputs:
        scale = str(effects.loc[effects["method"] == "ale", "scale"].iloc[0])
        axis = view.axis_words(method="ale", statistic="", scale=scale, output=output)
        st.markdown("**Input effects (ALE)**")
        st.markdown(view.TECHNIQUE_WORDS["ale"])
        count = view.effects_count_words(len(inputs), _n_inputs(found.importance, output), found.effects_record)
        if count:
            st.caption(count)
        deciles, points = view.ale_ticks(effects, inputs=inputs, output=output,
                                         attributions=_rows(context, view.ALE_TICK_COLUMNS, axis="input",
                                                            input=inputs))
        if points:
            st.caption(view.ALE_POINTS_WORDS)
        fig = drawing.ale_curves(effects, inputs=inputs, output=output, axis=axis, deciles=deciles, points=points,
                                 mark=run.mark)
        _show(context, fig, f"ale_{output}", {"figure": "riseup.viz.render.explain.ale_curves", "output": output,
                                              "inputs": inputs})
        _details([view.effects_words(found.effects_record), *view.effects_gaps_words(found.effects_record)])
        lines = view.effect_inputs(effects, output=output, method="ice")
        if lines:
            st.markdown("**One line per window (ICE)**")
            st.markdown(view.TECHNIQUE_WORDS["ice"])
            name = st.selectbox("Input", lines, key=_k(f"ice.{run.run_id}", context.root))
            fig = drawing.ice_panel(effects, input=name, output=output, axis=axis, mark=run.mark)
            _show(context, fig, f"ice_{output}_{name}", {"figure": "riseup.viz.render.explain.ice_panel",
                                                         "output": output, "input": name})
            _details([*view.technique_details("ice"),
                      view.ice_sample_words(run.settings, n_rounds=_n_rounds(run))])
    shap = found.importance.loc[(found.importance["method"] == "shap") & (found.importance["statistic"] == "mean_abs")
                                & (found.importance["kind"] == "input") & (found.importance["output"] == output)]
    if len(shap):
        pooled, _, _ = view.importance_view(found.importance, method="shap", kind="input", statistic="mean_abs",
                                            output=output)
        scale = str(pooled["scale"].iloc[0])
        st.markdown("**An input's value against its push (SHAP)**")
        st.markdown(view.TECHNIQUE_WORDS["shap_dependence"])
        name = st.selectbox("Input", list(pooled["input"]), key=_k(f"dependence.{run.run_id}", context.root))
        axis = view.axis_words(method="shap", statistic="local", scale=scale, output=output)
        fig = drawing.shap_dependence(_rows(context, _READS["shap_dependence"], method="shap", axis="input",
                                            input=name, output=output),
                                     input=name, output=output, axis=axis, rounds=found.people_rounds, mark=run.mark)
        _show(context, fig, f"dependence_{output}_{name}", {"figure": "riseup.viz.render.explain.shap_dependence",
                                                            "output": output, "input": name})
        _details(view.technique_details("shap_dependence", scale=scale))


def _coefficients_block(context: _Context) -> None:
    """A linear model's coefficients, for the output picked (else the first)."""
    found, run, output = context.found, context.run, context.output
    coefficients = found.importance.loc[found.importance["statistic"] == "coefficient"]
    if len(coefficients):
        outputs = sorted(set(coefficients["output"]))
        mine = output if output in outputs else outputs[0]
        pooled, rounds, _ = view.importance_view(found.importance, method="linear", kind="input",
                                                 statistic="coefficient", output=mine, top_n=view.TOP_INPUTS)
        scale = found.importance.loc[(found.importance["method"] == "linear")
                                     & (found.importance["statistic"] == "mean_abs"), "scale"]
        axis = view.axis_words(method="linear", statistic="coefficient", scale="standardised_input",
                               output_scale=str(scale.iloc[0]) if len(scale) else None, output=mine)
        st.markdown("**The coefficients**")
        st.markdown(view.TECHNIQUE_WORDS["coefficients"])
        fig = drawing.importance_rounds(
            pooled, rounds, axis=axis, mark=run.mark, title="Linear terms: the coefficients",
            n_more=view.n_more(found.importance, method="linear", kind="input", statistic="coefficient", output=mine,
                               top_n=view.TOP_INPUTS),
            subtitle=view.towards_words(mine, markdown=False))
        _show(context, fig, f"coefficients_{mine}", {"figure": "riseup.viz.render.explain.importance_rounds",
                                                    "method": "linear", "statistic": "coefficient", "output": mine})


# --- the hour and the day --------------------------------------------------------------------------------


#: Each axis of the hour-and-day view, as its heading names it.
_DAY_WEEK_AXES: dict[str, str] = {"hour": "Hour of the day", "day": "Day of the window"}


def _view_day_week(context: _Context) -> None:
    """Each axis in turn, its grids stacked at full width, both methods on one colour scale where they measure the
    same scale (``viz.render.explain.channel_limit``)."""
    found, run, output = context.found, context.run, context.output
    st.markdown(view.DAY_WEEK_WORDS.format(output=view.towards_words(output)))
    index = found.attribution_index
    methods = [m for m in ("integrated_gradients", "occlusion") if (index["method"] == m).any()]
    scales = {str(sc) for m, sc, stat in zip(found.importance["method"], found.importance["scale"],
                                              found.importance["statistic"]) if m in methods and stat == "mean_abs"}
    for axis, heading in _DAY_WEEK_AXES.items():
        drawn = [m for m in methods if ((index["method"] == m) & (index["axis"] == axis)).any()]
        if not drawn:
            continue
        st.markdown(f"**{heading}**")
        if len(drawn) > 1:
            st.caption(view.DAY_WEEK_PAIR_WORDS)
        grids = {m: _rows(context, _READS["channel_heatmap"], method=m, axis=axis, output=output) for m in drawn}
        limit = (max(drawing.channel_limit(grids[m], method=m, axis=axis, output=output) for m in drawn)
                 if len(drawn) > 1 and len(scales) == 1 else None)
        for method in drawn:
            fig = drawing.channel_heatmap(grids[method], method=method, axis=axis, output=output, mark=run.mark,
                                         limit=limit or None)
            _show(context, fig, f"{method}_{axis}_{output}", {"figure": "riseup.viz.render.explain.channel_heatmap",
                                                              "method": method, "axis": axis, "output": output})
    _details([line for method in methods for line in view.technique_details(method)])


# --- one person ------------------------------------------------------------------------------------------


def _view_person(context: _Context) -> None:
    found, run, output = context.found, context.run, context.output
    network = _is_network(run)
    st.markdown(view.PERSON_WORDS.format(items=view.item_words("group" if network else "input", network=network,
                                                                many=True),
                                         item=view.item_words("group" if network else "input", network=network)))
    index = found.attribution_index
    people = view.people(index)
    if not people:
        return
    scale_of = {m: s for m, s, st_ in zip(found.importance["method"], found.importance["scale"],
                                          found.importance["statistic"]) if st_ == "mean_abs"}
    first: list[str] = []
    # Each method's heatmap reads every row of its method and output (it ranks the inputs by their mean push over
    # every window, then averages each person's), and only the columns it draws from.
    for method in sorted(set(index.loc[index["axis"] == "input", "method"].astype(str))):
        st.markdown(f"**{_name(method)}: each person's mean push**")
        st.markdown(view.TECHNIQUE_WORDS["person_heatmap"])
        grid = _rows(context, _READS["person_heatmap"], method=method, axis="input", output=output)
        fig = drawing.person_heatmap(grid, method=method, output=output, scale=scale_of.get(method), mark=run.mark)
        _show(context, fig, f"people_{method}_{output}", {"figure": "riseup.viz.render.explain.person_heatmap",
                                                          "method": method, "output": output})
        first = first or [str(p) for p in drawing.heatmap_people(grid, method=method, output=output)]
        del grid
    # The picker opens on the heatmap's first row: its people in its order, then everyone else.
    people = [p for p in first if p in people] + [p for p in people if p not in first]
    person = st.selectbox("Person", people, key=_k(f"person.{run.run_id}", context.root),
                          format_func=lambda p: view.person_label(p, found.people_rounds))
    theirs = index.loc[index["participant_id"].eq(person).fillna(False)]
    if (theirs["axis"] == "input").any():
        local = _rows(context, _READS["beeswarm"], participant_id=person, axis="input", output=output)
        for method in sorted(set(theirs.loc[theirs["axis"] == "input", "method"].astype(str))):
            scale = scale_of.get(method)
            st.markdown(f"**{_name(method)}: their windows**")
            st.markdown(view.TECHNIQUE_WORDS["beeswarm"])
            fig = drawing.beeswarm(local, method=method, output=output, scale=scale, mark=run.mark)
            _show(context, fig, f"person_{method}_{output}", {"figure": "riseup.viz.render.explain.beeswarm",
                                                              "method": method, "output": output, "person": person})
            _details(view.technique_details(method, scale=scale))
    maps = theirs.loc[theirs["axis"] == "person_day_hour"]
    if len(maps):
        st.markdown("**Their days and hours (integrated gradients)**")
        st.markdown(view.TECHNIQUE_WORDS["person_map"])
        channels = view.by_push(sorted(set(maps["input"].astype(str))), found.importance,
                                method="integrated_gradients", output=output)
        channel = st.selectbox("Channel", channels, key=_k(f"channel.{run.run_id}", context.root))
        mine = _rows(context, _READS["person_map"], method="integrated_gradients", axis="person_day_hour",
                     participant_id=person, input=channel, output=output)
        fig = drawing.person_map(mine, participant_id=person, channel=channel, output=output, mark=run.mark)
        _show(context, fig, f"person_map_{output}_{channel}", {"figure": "riseup.viz.render.explain.person_map",
                                                               "output": output, "person": person,
                                                               "channel": channel})
        _details(view.technique_details("integrated_gradients"))


# --- how far to trust it ---------------------------------------------------------------------------------


def _view_checks(context: _Context) -> None:
    """The trivial baseline's verdict first on its own page (then no control and no ranking: it uses no input);
    otherwise the permutation control, then reproduction, each round's score and each round's ranks."""
    found, run, output = context.found, context.run, context.output
    st.markdown(view.CHECKS_WORDS)
    if run.inputs_of:
        floor = view.floor_words(found.importance)
        if floor:
            st.markdown("**The trivial baseline**")
            st.markdown(f"{view.TECHNIQUE_WORDS['floor']} {floor}")
    else:
        st.markdown("**The permutation control**")
        if context.control is None or run.control:
            st.markdown(view.TECHNIQUE_WORDS["control"])
        if run.control:
            st.markdown(view.CONTROL_OWN_WORDS)
        elif context.control is None:
            st.caption(f"No explanation of this model's permutation control, made the same way, is on the dataset. "
                       f"Where the experiment kept the control's models, **{view.NEW_TITLE}** offers to explain it.")
        else:
            lines, given, rows = [], False, _reader(context)
            for method in ("shap", "linear", "integrated_gradients", "occlusion"):
                if method in run.methods:
                    reading = view.control_agreement(found, context.control, method=method, output=output, rows=rows)
                    unread = view.agreement_unread(found, context.control, method=method)
                    items = None if (reading is not None or unread) else view.agreement_items(
                        found, context.control, method=method, output=output, rows=rows)
                    lines.append(view.agreement_words(reading, method=method, rounds_unread=unread, n_items=items))
                    given = given or reading is not None
            if given:
                st.markdown(view.TECHNIQUE_WORDS["control"])
            for line in lines:
                st.markdown(line)
            if not given:
                _details([view.TECHNIQUE_WORDS["control"]], "How this check works")
    reproduction = view.reproduction_words(
        run.reproduced, max_error=(found.checks or {}).get("reproduction_max_error"),
        fitted_again=any(p.get("model_fitted_again") for p in found.pieces))
    st.markdown("**Reproduction**")
    st.markdown(view.TECHNIQUE_WORDS["reproduction"])
    st.markdown(reproduction or view.REPRODUCED_WORDS)
    table = view.checks_table(found.checks, found.pieces, methods=run.methods or ())
    if len(table):
        with st.expander(view.NUMBERS_LABEL):
            st.dataframe(table, hide_index=True, width="stretch")
    scores = view.round_scores(found.metrics, across=context.score_across)
    if scores is not None:
        st.markdown("**Each round's score**")
        st.caption(view.round_scores_words(str(found.metrics["metric"]), control=bool(run.control)))
        st.dataframe(scores, hide_index=True, width="stretch",
                     column_config={"score": st.column_config.NumberColumn(format=style.SCORE_FORMAT),
                                    **{c: st.column_config.NumberColumn(format="localized")
                                       for c in ("people", "windows")}})
    choices = [c for c in view.importance_choices(found.importance) if c["kind"] == "input"]
    if choices and not run.inputs_of:
        choice = choices[0]
        pooled, _, _ = view.importance_view(found.importance, corrected=context.corrected, **choice)
        inputs = view.ranked_inputs(pooled)
        evidence = (dict(zip(pooled["input"].astype(str), pooled["evidence"].astype(str)))
                    if inputs is not None else None)
        ranks = view.round_ranks(found.importance, inputs=inputs, evidence=evidence, **choice)
        if len(ranks) or inputs == []:
            heading = "Each round's rank of the top inputs" if inputs is None else \
                "Each round's rank of the inputs with evidence"
            st.markdown(f"**{heading}**")
        if inputs == []:
            st.markdown(view.NO_RANKS_WORDS)
        elif len(ranks):
            unlisted = ("" if inputs is None else " Inputs with no evidence are ranked but not listed, so a 2 can mean "
                        "that one of them came first in that round.")
            st.caption(f"Ranked by {view.METHOD_WORDS.get(choice['method'], choice['method'])}, among every input; "
                       f"1 is the input relied on most.{unlisted} {view.TECHNIQUE_WORDS['ranks']}")
            st.dataframe(ranks, hide_index=True, width="stretch")


__all__ = ["INTRO", "MEMORY_NEXT_STEP", "PLANS", "STOP_KEEPS", "render"]
