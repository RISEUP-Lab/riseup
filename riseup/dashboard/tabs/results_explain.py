"""Results ▸ a kept model's explanations: the ones on the dataset, drawn, and **Explain this model**.

**It renders; it
decides nothing.** The explanation runs (``runs/explain-<h16>/``) are listed and read by
``riseup.experiments.readers`` (``explanations``, ``explanation``); their figures are
listed by ``viz.render.explain.figure_choices`` and drawn by ``draw_figure`` from the run's
own tables, each carrying the run's in-sample mark when the people explained were fitted;
a figure is saved through ``viz.figures`` beside the run's own (``figures/explain/<run id>/``).

For a readout of frozen foundation models, the pane says why nothing is offered, before the
reader tries, and draws no way to try (its numbers mean nothing one by one,
and ``models.explanations`` refuses a model reading embeddings).

**Explain this model** composes ``riseup.run.explain``'s command from the page's choices
(the methods that apply to the model, ``readers.explain_methods``, and on whom), checks it
with the runner's own ``--dry-run`` and shows its plan or its refusal in its own words, then
launches it detached through ``dashboard.jobs``, with its output and **Stop**, as the Models
tab does for an experiment. **On a governed (``gs://``) root the page shows the command only**: an
explanation there is started from a terminal, after a check.
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import pane
from riseup.dashboard import save_form
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.experiments import places
from riseup.experiments import readers
from riseup.run import _entry
from riseup.viz import figures
from riseup.viz.render import explain as render_explain
from riseup.viz.views import experiment_files as files_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import results as results_view
from riseup.viz.words import plural

_KEY = "riseup.results.explain"
RUNNER = model_view.EXPLAIN_RUNNER


def _k(name: str, root: str) -> str:
    return f"{_KEY}.{name}.{root}"


def _reference(analysis_id: str, rung: str) -> str:
    """The kept model as ``riseup.run.explain --kept`` names it."""
    return f"{analysis_id}/{rung}"


def render(root: str, filesystem, analysis_id: str, rung: str, kept: dict, *, not_offered: str | None = None) -> None:
    """Draw the explanations of one rung's kept model, and the way to make one; or, where ``not_offered`` says why
    none can be made (a readout of frozen foundation models: ``viz.views.readouts.explain_words``), that, and no way
    to try (``models.explanations`` would refuse it)."""
    st.markdown("**What this model relies on**")
    pane.term("explanation")
    if not_offered is not None:
        st.info(not_offered, icon=":material/info:")
        return
    runs = cache.explanations(root, kept.get("kept_id"), filesystem)
    complete = [r for r in runs if r.status == "complete"]
    unfinished = [r for r in runs if r.status != "complete"]
    if complete:
        _render_explanation(root, filesystem, analysis_id, rung, kept, complete)
    else:
        st.caption("None yet on this dataset. Explain the model below: it takes seconds to minutes.")
    if unfinished:
        st.caption(f"{plural(len(unfinished), 'more explanation')} of this model did not finish (stopped or failed); "
                   "explaining it again with the same choices starts afresh.")
    _render_launcher(root, filesystem, analysis_id, rung, kept)


# --- one explanation, drawn ---------------------------------------------------------------------------


def _run_label(run: readers.ExplanationRun, protocol: str | None) -> str:
    whom = model_view.explained_whom_words(run.subset, protocol=protocol, in_sample=run.in_sample)
    when = (run.created_utc or "")[:16].replace("T", " ")
    people = f"{run.n_people:,} people" if run.n_people is not None else ""
    return " · ".join(p for p in (", ".join(run.methods), whom, people, f"{when} UTC" if when else "") if p)


def _render_explanation(root: str, filesystem, analysis_id: str, rung: str, kept: dict,
                        complete: list[readers.ExplanationRun]) -> None:
    by_id = {r.run_id: r for r in complete}
    protocol = model_view.kept_protocol(kept)
    run_id = st.selectbox("Explanation", list(by_id), key=_k(f"run.{analysis_id}.{rung}", root),
                          format_func=lambda r: _run_label(by_id[r], protocol))
    run = by_id[run_id]
    st.caption(files_view.explanation_words(root, places.run_folder(root, run.run_id), run.run_id))
    if run.in_sample:
        st.warning(f"**{run.mark}.** {model_view.in_sample_words(run.subset, kept=kept)}", icon=":material/warning:")
    try:
        found = cache.explanation(root, run_id, filesystem)
    except (FileNotFoundError, ValueError) as error:
        st.warning(f"This explanation can't be read: {error}", icon="⚠️")
        return
    if found.metrics:
        m = found.metrics
        interval = "" if m.get("ci_low") is None else f" (interval {m['ci_low']:.3f} to {m['ci_high']:.3f})"
        name = results_view.metric_name(m["metric"], markdown=True)
        st.caption(f"For context: on these {m['n_people']:,} people the model's {name} is {m['value']:.3f}{interval}.")
    choices = render_explain.figure_choices(found.importance, found.attributions)
    if not choices:
        st.info("This explanation has nothing to draw. " + " ".join(found.notes), icon=":material/info:")
        return
    name = st.selectbox("Figure", list(choices), key=_k(f"figure.{run_id}", root),
                        format_func=lambda n: render_explain.figure_words(choices[n]))
    about = choices[name]
    if about["renderer"] == "person_map":
        people = render_explain.map_people(found.attributions, output=about["settings"]["output"])
        person = st.selectbox("Person", people, key=_k(f"person.{run_id}", root))
        about = {**about, "settings": {**about["settings"], "person": person}}
        name = figures.suggest_name(name, person)
    fig = render_explain.draw_figure(found.importance, found.attributions, about, mark=run.mark)
    st.pyplot(fig)
    for note in found.notes:
        st.caption(note)
    save_form.render(
        fig, key=_k(f"save.{run_id}.{name}", root), tab=figures.TAB_EXPLAIN, run_id=run_id,
        suggested_name=figures.suggest_name("page", name),
        provenance=lambda: {"figure": f"riseup.viz.render.explain.{about['renderer']}", "model": run.model,
                            "rung": run.rung, "kept": run.kept, "kept_id": run.kept_id, "subset": run.subset,
                            "in_sample": bool(run.in_sample), "in_sample_mark": run.mark, **about["settings"]})


# --- Explain this model -------------------------------------------------------------------------------


def _render_launcher(root: str, filesystem, analysis_id: str, rung: str, kept: dict) -> None:
    reference = _reference(analysis_id, rung)
    record = jobs.latest_for(root, RUNNER)
    running = record is not None and jobs.state(record) == jobs.RUNNING
    if running:
        _render_live(root, record)
        return
    with st.container(border=True):
        st.markdown("**Explain this model**")
        _render_last(root, record, reference)
        offered = list(readers.explain_methods(kept))
        methods = st.multiselect(
            "Methods", offered, default=offered, key=_k(f"methods.{analysis_id}.{rung}", root),
            format_func=lambda m: model_view.EXPLAIN_METHOD_WORDS.get(m, m),
            help="The methods that apply to this model; each is an established library's.")
        protocol = model_view.kept_protocol(kept)
        subsets = list(readers.explain_subsets())
        subset = st.radio("On whom", subsets, key=_k(f"subset.{analysis_id}.{rung}", root),
                          format_func=lambda s: model_view.explain_subset_words(s, protocol=protocol),
                          captions=model_view.explain_subset_captions(subsets, protocol=protocol))
        term = model_view.in_sample_term(subset, protocol=protocol)
        if term:
            st.caption(term)
        argv = model_view.explain_argv(root, kept=reference, subset=subset,
                                       methods=() if set(methods) == set(offered) else methods)
        if guards.is_governed_root(root):
            st.code(model_view.command_text(RUNNER, argv), language="bash", wrap_lines=True)
            st.info("For a dataset in cloud storage, an explanation is started from a terminal, after a check: "
                    "run the command above there.", icon="ℹ️")
            return
        if not methods:
            st.warning("Pick at least one method.")
            return
        if pane.show_command(RUNNER, argv):
            return
        check_key = _k(f"checked.{analysis_id}.{rung}", root)
        if st.button("Check", key=_k(f"check.{analysis_id}.{rung}", root),
                     help="Finds the model and the people, and counts the work. Explains nothing, writes nothing."):
            pane.check(RUNNER, argv, check_key)
        done = pane.checked(argv, check_key)
        if done is None:
            st.caption("Check first: on whom, how, and how much work it is, are shown before it starts.")
            return
        if done.exit_code != 0:
            pane.refusal(done)
            return
        outcome = done.outcome or {}
        _render_plan(outcome, done.output, kept)
        if outcome.get("state") == "complete":
            st.info("This exact explanation is already on the dataset: pick it above.", icon="ℹ️")
            return
        live, _, _ = tables_pane._is_live(root, filesystem)
        if live:
            st.warning("Another run is writing this dataset; start the explanation once it has finished.")
            return
        if st.button("Explain", type="primary", key=_k(f"launch.{analysis_id}.{rung}", root)):
            if pane.invalid(pane.parser(RUNNER), argv):
                st.error("Not started: RISE UP's check refuses this command.")
                return
            jobs.launch(RUNNER, argv, root=root, command=model_view.command_text(RUNNER, argv))
            st.rerun()


def _render_plan(outcome: dict, printed: str, kept: dict) -> None:
    people, units = outcome.get("n_people"), outcome.get("n_units")
    whom = (f"on {people:,} people ({units:,} windows)" if people is not None and units is not None else "")
    st.markdown(f"**The plan**: {outcome.get('model', 'the model')} explained {whom} with "
                f"{', '.join(outcome.get('methods') or []) or 'no method'}.")
    if outcome.get("in_sample"):
        st.warning(f"**{readers.in_sample_mark()}.** {model_view.in_sample_words(outcome.get('subset'), kept=kept)}",
                   icon=":material/warning:")
    elif outcome.get("n_outer_rounds"):
        st.caption(f"Each of the {outcome['n_outer_rounds']} held-out parts is explained by the model its own "
                   "round kept, which never saw it.")
    scoring = outcome.get("scoring")
    if scoring:
        st.caption(f"Each input is shuffled {scoring['n_repeats']} times and the model scored by "
                   f"{results_view.metric_name(scoring['metric'], markdown=True)} "
                   f"each time; the interval re-draws the people {scoring['n_draws']:,} times.")
    estimate = outcome.get("estimate") or {}
    if estimate.get("n_predictions"):
        st.caption(f"About {estimate['n_predictions']:,} predictions of every window.")
    for warning in outcome.get("warnings") or []:
        st.warning(warning, icon="⚠️")
    with st.expander("What the check printed"):
        st.code(printed.strip() or "(nothing)", language="text")


#: What to do after an explanation that ran out of memory, or most likely did: nothing of an unfinished one is kept,
#: so it is started again.
MEMORY_NEXT_STEP: str = "Close other programs and start it again."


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
        st.success(f"The last explanation ({when} UTC) finished: pick it above.", icon="✅")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        st.info(f"The last explanation ({when} UTC) was already on the dataset.", icon="ℹ️")
    elif code == _entry.EXIT_STOPPED:
        st.info(f"The last explanation ({when} UTC) was stopped; nothing of it is kept.", icon="⏹️")
    else:
        st.error(f"The last explanation ({when} UTC) stopped without finishing, and said why:", icon="❌")
        st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)


def _render_live(root: str, record: jobs.RunRecord) -> None:
    st.markdown("**An explanation is running**")
    st.caption("You can close this page; it carries on. Stop ends it cleanly; nothing of it is kept.")
    pane.follow(root, record, stop_words="Stopping… nothing of this explanation is kept.", key=f"{_KEY}.stop")


__all__ = ["render"]
