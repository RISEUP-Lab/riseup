"""The Models tab: train models for the study designed on Study design.

**It renders; it decides nothing**. The tab needs a complete design from
Study design and says so without one: what Study design still needs, each answer with its pane
(``study_design.render_missing``); Study design's panes where it has not been drawn this session
(``study_design_view.UNSEEN_WORDS``); or, where the library refused the study, that Study design says why
(``study_design_view.REFUSED_ON_MODELS``). Testing a kept model on another dataset is not here
(the dashboard's question is which model works best on the study): ``riseup.run.apply`` does it from the command line.

It writes the **rungs** (one model with its inputs and settings each; *rung* is the spec's word, the page
says *model*), the **selection**, the **threshold policy** and the **controls** of the experiment whose task Study
design composed
(:func:`riseup.dashboard.tabs.study_design.chosen`), with the **protocol** the design chosen in Study design ⑤ names.
Every choice it offers is read from the registries by
``riseup.experiments.compose`` and ``riseup.experiments.design``; what a model *is* in the results is
``experiments.pipeline.rung_role``'s (``design.rung_role``); the words are :mod:`riseup.viz.views.models_view`'s.
It opens on **Your study**, the study a line per pane as Study design drew it above its last line
(:func:`riseup.dashboard.tabs.study_design.render_summary`).

**One step on screen at a time.** Under the summary a step bar (:mod:`riseup.dashboard.steps`) names the five steps
with their states, then the step on screen is drawn alone in a bordered panel under its heading, with *Back* and
*Next* under it. Each step is two functions: ``_answer_<step>`` works out its answer from the session and the
library's cached reads, **draws nothing**, and does the state work the step needs whether or not it is drawn (a
choice's starting value, a choice no longer offered forgotten); ``_draw_<step>`` draws its widgets, with the same
keys, from the answers (:class:`_Answers`). Every answer phase runs on every redraw (:func:`_answers`); the states
are ``models_view.models_steps``'; the step on screen is stored on every run, so a step becoming settled moves no
one. A first visit opens on ①; an opened experiment (:func:`load`) on its first step still to choose. Steps, in
order:

1. **Model selection** -- the protocol is the design chosen in Study design ⑤, which
   **Your study** states, so the step states no fact of it: under Hold-out it says what is chosen and
   asks nothing (``models_view.selection_words``); under nested cross-validation it asks how each round chooses its
   best model (``inner``), nothing preselected, each answer with what it costs and what the experiment loader refuses
   under it (``models_view.inner_captions``), under one fixed line of advice ending with how many people of each
   group one fold holds (``cache.fold_sizes``, worded by ``models_view.inner_advice_words``: the sizes alone for a
   clustering) and how many candidate settings each round compares (``design.candidate_settings``,
   ``models_view.candidates_words``), no answer marked as recommended; under Describe it is not needed, and the bar
   says why. The experiment's
   seed is never asked: it is ``models_view.EXPERIMENT_SEED``, or an opened experiment's own while the study it
   opened is the one designed (:func:`load`), shown read only in ⑤ (``models_view.read_only_settings``);
2. **The models** -- the trivial baseline (the spec's *floor*) added by default (``compose.DEFAULT_FLOORS``), with
   which one it is and where the others are (``models_view.baseline_words``), each model added by its kind (a trivial
   baseline, classical machine learning, deep learning, or a foundation model for time series where a readout reads
   the study's label; that no other kind is built is said, never offered) with
   what it reads and its settings (:mod:`riseup.dashboard.tabs.models_add`), in a card of its own that says what is
   still to choose; each model of the experiment on a card with its state (:func:`_draw_cards`: *ready*, or why it
   cannot run as it stands); under Describe, how each model's number of clusters is
   set and several are compared (``models_view.clusters_number_words``); for a clustering, a model the chosen score
   cannot score (``compose.clustering_scored_by``, the experiment gate's own rule) says on its card that it won't
   compete, the trivial baseline under its tick, unless the loaders refuse it alone (:func:`_answer_cards`);
3. **Criterion for model selection, and the cut-off** (a clustering's heading names no cut-off, having none:
   ``models_view.step_heading``) -- the selection metric (``compose.selection_metrics``, each by its name in full:
   ``models_view.metric_option``), on the model-selection set only, with what it does and what Results reports
   instead (``models_view.reported_words``);
   and, for a classification of two groups, **where the cut-off between them comes from**,
   nothing chosen in advance: the answers the experiment's gate accepts under the design
   (``compose.threshold_refusals``; one it refuses shown unavailable, with why), what a chosen cut-off may make
   largest for this study (``compose.threshold_objectives``: only those the gate allows, with why Youden's J and
   balanced accuracy choose the same cut-off and why the others are missing, those never offered on any design,
   ``compose.extreme_objectives``, among them), and the scores it adds (``compose.reported_metrics``), in
   ``models_view``'s words, which also turn the answers into the experiment's ``threshold_policy``
   (``models_view.cutoff_choice``) and back
   (``models_view.cutoff_of``); with more than two groups, why nothing is asked and which scores are reported at each
   unit's most likely group (``models_view.cutoff_not_asked_words``, ``compose.most_likely_group_metrics``); not
   needed for a clustering under Describe, which chooses nothing;
4. **Controls** -- permutation controls, optional (``compose.control_body``), said for the study's task and level
   (``model.permutation_control_words``), with what the draws are (``models_view.DRAWS_WORDS``); not needed under
   Describe, whose experiment refuses one (``models_view.controls_offered``), nor for a clustering reading no label;
5. **Check and launch** -- drawn by ``models_launch.render_step``, which is told what ①–④ still need
   (:mod:`riseup.dashboard.tabs.models_launch`); on the bar it says *Not yet* while ①–④ still need something, *To
   check* once they do not, and *Ready* (done) once the plan it makes when opened has passed
   (:func:`_answer_ready`);

**The check on every redraw** (:func:`_answer_check`). Once ①–④ give an experiment, the loaders' check
(``cache.check_experiment``; it reads no data) runs on every redraw, and its refusal is put on the step it concerns,
which is then to choose again: found by composing the experiment again (each model alone, then without its cut-off
or with another score, then with the other answer to ①), never by reading a model's name out of the message. One
thing is read of a refusal, through the plain-words catalogue (``viz.views.refusals.plain``): whether it is about a
choice made for the whole experiment, which is then never blamed on a card (a score that scores none of the models
is refused for each model checked alone too). A refusal is drawn in plain words by
:func:`riseup.dashboard.refusal.show`.

And, below the steps, the experiments recorded on the dataset and the runs this app started
(:mod:`riseup.dashboard.tabs.models_runs`). What the reader chooses is kept while another tab is open, and while
another step is on screen (:func:`riseup.dashboard.pane.keep`), and an experiment can be opened into the forms
(:func:`load`). The tab's introduction is ``models_view.INTRO``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.dashboard import refusal
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import state
from riseup.dashboard import steps as steps_ui
from riseup.dashboard.tabs import models_add
from riseup.dashboard.tabs import models_launch
from riseup.dashboard.tabs import models_runs
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.dashboard.tabs import study_design
from riseup.experiments import compose
from riseup.experiments import design as design_reads
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from riseup.viz.views import refusals as refusals_view
from riseup.viz.views import steps as steps_view
from riseup.viz.views import study_design as study_design_view

PREFIX = "riseup.models"


def _k(name: str, root: str) -> str:
    return pane.choice(PREFIX, f"{PREFIX}.{name}.{root}")


def _start(name: str, root: str, value: t.Any) -> str:
    """:func:`_k` for a widget starting at ``value``, set as its state (``pane.start``), never as its default too."""
    return pane.start(PREFIX, f"{PREFIX}.{name}.{root}", value)


def _b(name: str, root: str) -> str:
    return f"{PREFIX}.do.{name}.{root}"


def _rungs_key(root: str, analysis: str) -> str:
    return f"{PREFIX}::rungs.{analysis}.{root}"


def _nights_key(root: str, analysis: str) -> str:
    return f"{PREFIX}::night_sets.{analysis}.{root}"


def _embeddings_key(root: str, analysis: str) -> str:
    """Where the experiment's embedding sets are kept (one per foundation model added), as its night sets are."""
    return f"{PREFIX}::embedding_sets.{analysis}.{root}"


def _opened_step_key(root: str) -> str:
    """Set by :func:`load`: the tab then opens on its first step still to choose, not on ①."""
    return f"{PREFIX}::opened_step.{root}"


@dataclasses.dataclass
class _Answers:
    """Every step's answer, worked out before anything is drawn (:func:`_answers`): what each draw function reads.

    ``rungs`` are the models as the tab keeps them (the dict the add form and *Remove* change); ``listed`` the models
    the experiment holds: a clustering's trivial baseline with them, once its number of clusters is given.
    ``models_missing`` and its kin are what each step still needs, in the page's words; ``problems`` a refusal by the
    step it is shown on (``checked``: those the loaders' check gave); ``waiting`` what ⑤ is told ①–④ still need.
    ``ready`` is whether ⑤ may say *Ready* (:func:`_answer_ready`).
    ``cards`` is each model that cannot run as it stands with why, in the page's words, and ``card_refusals`` each
    one the loaders' check refuses alone, in theirs. For a clustering, ``wont_compete`` are the models the chosen
    score cannot score, which run all the same and are never the model chosen.
    """

    design: study_design.Design
    protocol: str | None
    inner: str | None = None
    tuned_refused: bool = False
    rungs: dict = dataclasses.field(default_factory=dict)
    listed: dict = dataclasses.field(default_factory=dict)
    night_sets: dict = dataclasses.field(default_factory=dict)
    embedding_sets: dict = dataclasses.field(default_factory=dict)
    selection_missing: list[str] = dataclasses.field(default_factory=list)
    models_missing: list[str] = dataclasses.field(default_factory=list)
    score_missing: list[str] = dataclasses.field(default_factory=list)
    score_asked: bool = True
    metric: str | None = None
    refusals: dict = dataclasses.field(default_factory=dict)
    cutoff_asked: bool = False
    cutoff_answer: str | None = None
    cutoff: tuple[dict | None, str | None] = (None, None)
    objectives: dict = dataclasses.field(default_factory=dict)
    controls: list[str] = dataclasses.field(default_factory=list)
    controls_not_offered: str | None = None
    seed: int = 0
    experiment: dict | None = None
    wont_compete: list[str] = dataclasses.field(default_factory=list)
    problems: dict[int, str] = dataclasses.field(default_factory=dict)
    checked: set[int] = dataclasses.field(default_factory=set)
    cards: dict[str, str] = dataclasses.field(default_factory=dict)
    card_refusals: dict[str, str] = dataclasses.field(default_factory=dict)
    ready: bool = False
    steps: list = dataclasses.field(default_factory=list)

    @property
    def waiting(self) -> list[str]:
        """What ①–④ still need, in words, each with its step."""
        return [*models_view.waiting_words(self.selection_missing, 1),
                *models_view.waiting_words(self.models_missing, 2),
                *models_view.waiting_words(self.score_missing, 3)]


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Models", prefixes=(PREFIX,), key="models")
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="no_dataset")
        return
    pane.keep(PREFIX)
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(models_view.INTRO)
    live, status, ours = tables_pane._is_live(root, filesystem)
    if live:
        models_launch.render_live(root, filesystem, status, ours)
        _render_runs(root, filesystem)
        return
    models_launch.render_last(root)
    design = study_design.chosen(root)
    still = study_design.missing(root)  # None where Study design was not drawn this session
    if design is None:
        if still:
            study_design.render_missing(still, on_models=True)
        elif still is None:
            st.info(study_design_view.UNSEEN_WORDS, icon="ℹ️")
        else:  # nothing still to choose, and the library refused the study at the end of Study design
            st.warning(study_design_view.REFUSED_ON_MODELS, icon=":material/warning:")
        navigation.go_to("Study design", where="not_designed")
        _render_runs(root, filesystem)
        return
    study_design.render_summary(design.summary, expanded=False)

    answers = _answers(root, filesystem, design)  # draws nothing
    key = steps_ui.step_key(PREFIX, root)
    asked = st.session_state.get(key)
    if asked is None and not st.session_state.pop(_opened_step_key(root), False):
        asked = 1  # a first visit opens on ①; an opened experiment on its first step still to choose
    current = steps_view.current(answers.steps, asked, has_end=False)
    st.session_state[key] = current  # sticky: only the bar, Back, Next and steps_ui.go move it
    steps_ui.bar(answers.steps, prefix=PREFIX, root=root, current=current)
    with st.container(border=True, key=steps_ui.body_container_key(PREFIX, current)):
        st.subheader(models_view.step_heading(current, clustering=design.clustering))
        _DRAW[current](root, filesystem, answers)
        on_screen = answers.steps[current - 1]
        if on_screen.state == steps_view.TODO and current not in answers.problems and current != len(answers.steps):
            st.caption(on_screen.reason)  # what this step still needs, in the page's words
    steps_ui.footer(answers.steps, prefix=PREFIX, root=root, current=current, has_end=False)
    _render_runs(root, filesystem)


def _render_runs(root: str, filesystem) -> None:
    st.subheader("Experiments on this dataset")
    models_runs.render(root, filesystem)


def _answers(root: str, filesystem, design: study_design.Design) -> _Answers:
    """Every step's answer, from the session and the library's cached reads. **It draws nothing**, and does all the
    state work the steps need whether or not they are drawn (a choice's starting value, a choice no longer offered
    forgotten), so no answer depends on which step is on screen."""
    answers = _Answers(design=design, protocol=design.protocol)
    _answer_protocol(root, answers)
    _answer_models(root, filesystem, answers)
    _answer_selection(root, answers)
    _answer_controls(root, answers)
    _answer_experiment(root, answers)
    _answer_cards(root, filesystem, answers)
    _answer_check(answers)
    _answer_ready(root, answers)
    answers.steps = models_view.models_steps(
        protocol=answers.protocol, inner=answers.inner,
        n_models=sum(1 for body in answers.listed.values() if not body.get("permute_targets")),
        score_asked=answers.score_asked, metric=answers.metric,
        cutoff=answers.cutoff_answer if answers.cutoff_asked else None,
        selection_missing=answers.selection_missing, models_missing=answers.models_missing,
        score_missing=answers.score_missing, controls=answers.controls,
        controls_not_offered=answers.controls_not_offered, problems=answers.problems,
        ready=answers.ready)
    return answers


def _show_refusal(text: str, *, model: str | None = None) -> None:
    """A refusal in plain words: where, what happened and what to try, the library's own words folded under them
    (:func:`riseup.dashboard.refusal.show`)."""
    refusal.show(text, model=model)


def _draw_problem(a: _Answers, number: int) -> None:
    """What is wrong on step ``number``, if anything: the checks' refusal in their words, or the page's own."""
    if not a.problems.get(number):
        return
    if number in a.checked:
        _show_refusal(a.problems[number])
    else:
        st.warning(a.problems[number], icon="⚠️")


# --- ① model selection ----------------------------------------------------------------------------


def _inner_key(root: str, design: study_design.Design) -> str:
    return _k(f"{design.analysis}.inner", root)


def _answer_protocol(root: str, a: _Answers) -> None:
    """①'s answer: under nested cross-validation, how each round chooses its best model; nothing otherwise."""
    design = a.design
    if a.protocol is None:
        a.selection_missing.append(models_view.WAIT_PROTOCOL)
        return
    if a.protocol != "nested_cv":
        return
    # Whether the next fold refuses a cut-off chosen on the model-selection set is the loader's answer, asked of a
    # classification only (a clustering has no cut-off between groups).
    if not design.clustering:
        refusals = _refusals(design, design.protocol, "holdout")
        a.tuned_refused = bool(refusals.get("tuned")) and models_view.cutoff_asked(refusals)
    inner = st.session_state.get(_inner_key(root, design))
    a.inner = inner if inner in models_view.INNER_WORDS else None
    if a.inner is None:
        a.selection_missing.append(models_view.WAIT_INNER)


def _draw_protocol(root: str, filesystem, a: _Answers) -> None:
    """① Model selection: under Hold-out and Describe what is chosen, nothing asked; under nested cross-validation,
    how each round chooses its best model, nothing preselected, under the advice with the study's own sizes and the
    candidate settings each round compares (:func:`_draw_inner_advice`)."""
    design = a.design
    words = models_view.selection_words(design.protocol)
    if words is not None:
        st.markdown(words)
    if design.protocol == "nested_cv":
        _draw_inner_advice(root, filesystem, a)
        st.radio(models_view.INNER_QUESTION, list(models_view.INNER_WORDS), index=None,
                 key=_inner_key(root, design), format_func=models_view.INNER_WORDS.get,
                 captions=models_view.inner_captions(clustering=design.clustering,
                                                     tuned_cutoff_refused=a.tuned_refused))
    _draw_problem(a, 1)


def _draw_inner_advice(root: str, filesystem, a: _Answers) -> None:
    """Above ①'s question under nested cross-validation: the fixed line of advice with how many people of each group
    one fold holds, the study's own units counted (``cache.fold_sizes``; the sizes left out where the task cannot be
    built), worded by ``models_view.inner_advice_words``; then how many candidate settings each round compares, of
    the models the experiment holds that compete (``design.candidate_settings``; a clustering's model the chosen score
    cannot score never does), or that this is known once ② holds them (``models_view.candidates_words``); nothing
    while a search cannot be read, since the experiment's check says why."""
    design = a.design
    sizes = cache.fold_sizes(root, json.dumps(design.task, sort_keys=True), filesystem)
    advice = models_view.inner_advice_words(sizes, clustering=design.clustering)
    if advice is not None:
        st.markdown(advice)
    competing = {name: body for name, body in a.listed.items() if name not in a.wont_compete}
    try:
        n = design_reads.candidate_settings(competing)
    except ValueError:  # a search that cannot be read: the experiment's check says why, so no count is said
        return
    st.caption(models_view.candidates_words(n))


def _opened_seed_key(root: str) -> str:
    """Where an opened experiment's seed is kept (:func:`load`), with the study it opened: a value the tab stores
    itself, never a control's."""
    return f"{PREFIX}::opened_seed.{root}"


def _seed(root: str, design: study_design.Design) -> int:
    """The experiment's seed: an opened experiment's own while the study it opened is the one designed, otherwise
    ``models_view.EXPERIMENT_SEED``.

    The study it opened is the first one Study design composes after it is opened (``study_design.load`` clears the
    design composed before, so Models shows none until Study design has composed the opened task again); a study
    designed afterwards, or changed, takes ``EXPERIMENT_SEED``, so an opened seed never travels unseen into another
    study. Either is shown, read only, in ⑤.
    """
    opened = st.session_state.get(_opened_seed_key(root))
    if not opened:
        return models_view.EXPERIMENT_SEED
    if opened.get("task") is None:
        opened["task"] = copy.deepcopy(design.task)
    return int(opened["seed"]) if design.task == opened["task"] else models_view.EXPERIMENT_SEED


# --- ② the models ---------------------------------------------------------------------------------


#: The name a clustering's trivial baseline takes in the experiment (``models_add._CLUSTERING_RESERVED``).
_BASELINE: str = "dummy"


def _rungs(root: str, design: study_design.Design) -> dict:
    key = _rungs_key(root, design.analysis)
    if key not in st.session_state:
        st.session_state[key] = {} if design.clustering else {
            compose.DEFAULT_FLOORS[design.target_kind]: {"model": compose.DEFAULT_FLOORS[design.target_kind],
                                                         "sources": []}}
    return st.session_state[key]


def _answer_models(root: str, filesystem, a: _Answers) -> None:
    """②'s answer: the models kept, and those the experiment holds (a clustering's trivial baseline with them)."""
    design = a.design
    a.rungs = _rungs(root, design)
    a.night_sets = st.session_state.setdefault(_nights_key(root, design.analysis), {})
    a.embedding_sets = st.session_state.setdefault(_embeddings_key(root, design.analysis), {})
    a.listed = dict(a.rungs)
    if not design.clustering:
        models_add.trim_nights(root, filesystem, design.task)
    if design.clustering:
        floor = compose.clustering_floor()
        k = st.session_state.get(_k("cl.floor_k", root))
        body = compose.clustering_rung_body(floor, values={"n_clusters": [int(k or 2)]})
        keep = bool(st.session_state.get(_start("cl.floor", root, True)))
        if keep and k:
            a.listed = {_BASELINE: body, **a.rungs}
        if keep and not k:
            a.models_missing.append(models_view.WAIT_BASELINE_CLUSTERS)
        if not any(body.get("model") != floor for body in a.rungs.values()):
            a.models_missing.append(models_view.WAIT_MODEL)
    elif not a.rungs:
        a.models_missing.append(models_view.WAIT_MODEL)


def _draw_models(root: str, filesystem, a: _Answers) -> None:
    """② The models: the trivial baseline, the models added, and the form adding one."""
    design, protocol, rungs = a.design, a.protocol, a.rungs
    st.caption(model_view.trivial_baseline_term(clustering=design.clustering))
    _draw_problem(a, 2)
    baseline = None
    if design.clustering:
        f1, f2 = st.columns([3, 1])
        with f1:
            keep = st.checkbox("Compare with a trivial baseline: people put in clusters at random",
                               key=_start("cl.floor", root, True))
        with f2:
            st.number_input("among how many clusters", min_value=2, step=1, value=None,
                            key=_k("cl.floor_k", root), disabled=not keep, placeholder="needs your decision")
        if not keep:
            st.warning(model_view.no_baseline_words(clustering=True), icon="⚠️")
        if _BASELINE in a.card_refusals:  # the baseline has no card: its refusal is said under its tick
            _show_refusal(a.card_refusals[_BASELINE], model=models_view.BASELINE_NAME)
        elif _BASELINE in a.wont_compete:
            st.caption(models_view.card_wont_compete_words(a.metric, baseline=True))
        number_words = models_view.clusters_number_words(protocol)
        if number_words is not None:
            st.caption(number_words)
    else:
        floors = compose.floors_for(design.task_kind)
        listed = [body.get("model") for body in rungs.values() if not body.get("permute_targets")]
        if not set(floors) & set(listed):
            st.warning(model_view.no_baseline_words(clustering=False), icon="⚠️")
            st.button("Add the trivial baseline back", key=_b("add_floor", root), on_click=_add_floor,
                      args=(rungs, design))
        baseline = models_view.baseline_words(floors, listed, level=design.task.get("level"))
    _draw_cards(root, a)
    if baseline:
        st.caption(baseline)
    if any(body.get("permute_targets") for body in rungs.values()):
        st.caption(_control_words(design))
    _draw_add(root, filesystem, a)


def _add_floor(rungs: dict, design: study_design.Design) -> None:
    floor = compose.DEFAULT_FLOORS[design.target_kind]
    rungs[floor] = {"model": floor, "sources": []}


def _remove(rungs: dict, name: str) -> None:
    rungs.pop(name, None)


def _kind_of(a: _Answers, body: t.Mapping[str, t.Any], foundation: bool) -> str | None:
    """The kind a model is offered under in the add form (``models_view.model_kind``), for its card."""
    if foundation:
        return foundation_view.KIND
    design = a.design
    models = compose.clustering_models(a.protocol) if design.clustering else compose.models_for(design.task_kind)
    described = models.get(str(body.get("model")))
    return None if described is None else models_view.model_kind(described)


def _draw_cards(root: str, a: _Answers) -> None:
    """Each model on a card: what it is, what it reads and its settings in a line, its state and its kind under it,
    and a button removing it. Its sources are read by the source grammar's own parser (``design.source_parts``) and
    said in words by the line; a model reading an embedding set is named by its foundation model
    (``viz.views.foundation.readout_line``). A model that cannot run as it stands says why on its card: in the page's
    words (:func:`_answer_cards`), or the loaders' refusal of the model alone in plain words (:func:`_answer_check`,
    ``dashboard.refusal.show``)."""
    rungs = a.rungs
    for name, body in list(rungs.items()):
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                parts = [design_reads.source_parts(text) for text in body.get("sources") or []]
                model = _foundation_of(a, parts)
                role = design_reads.rung_role(body)
                if model is not None:
                    embedded = a.embedding_sets[next(p["name"] for p in parts if p.get("kind") == "embeddings")]
                    st.markdown(foundation_view.readout_line(
                        model, readout=str(body.get("model")), channels=embedded["channels"],
                        role_words=None if role == "learner" else f"a {models_view.ROLE_WORDS.get(role, role)}",
                        key=name))
                else:
                    st.markdown(models_view.rung_line(name, body, role, parts))
                ready = name not in a.cards and name not in a.card_refusals
                st.caption(models_view.card_state_words(_kind_of(a, body, model is not None), ready=ready))
            with right:
                st.button("Remove", key=_b(f"remove.{name}", root), on_click=_remove, args=(rungs, name))
            if name in a.cards:
                st.warning(a.cards[name], icon="⚠️")
            if name in a.card_refusals:
                _show_refusal(a.card_refusals[name], model=name)
            elif name in a.wont_compete:
                st.caption(models_view.card_wont_compete_words(a.metric))


def _draw_add(root: str, filesystem, a: _Answers) -> None:
    """The card adding a model: today's form, and at its top what is still to choose before it can be added."""
    design = a.design
    with st.container(border=True):
        st.markdown(f"**{models_view.ADD_CARD_TITLE}**")
        state_line = st.empty()
        if design.clustering:
            missing = models_add.render_add_clustering(root, filesystem, design.task, a.protocol, a.rungs,
                                                       inner=a.inner, metric=a.metric)
        else:
            missing = models_add.render_add(root, filesystem, design.task, design.target_kind, design.task_kind,
                                            a.rungs, a.night_sets, protocol=a.protocol, inner=a.inner,
                                            metric=a.metric, embedding_sets=a.embedding_sets)
        state_line.caption(models_view.add_card_state_words(missing))


# --- ③ the selection -------------------------------------------------------------------------------


#: No cut-off asked, nothing still to choose: ``(threshold_policy, what is still to choose)``.
_NO_CUTOFF: tuple[None, None] = (None, None)


def _metric_options(a: _Answers) -> list[str]:
    design = a.design
    if design.clustering:
        return compose.clustering_selection_metrics(labelled=design.labelled)
    return compose.selection_metrics(design.task_kind)


def _answer_selection(root: str, a: _Answers) -> None:
    """③'s answer: the selection score and, for a classification of two groups, where the cut-off comes from."""
    design, protocol = a.design, a.protocol
    if design.clustering and protocol == "descriptive":
        a.score_asked = False
        return
    metric = st.session_state.get(_k(f"{design.analysis}.metric", root))
    a.metric = metric if metric in _metric_options(a) else None
    if a.metric is None and not (design.clustering and protocol is None):
        a.score_missing.append(models_view.WAIT_SCORE)
    if design.clustering and a.metric is not None:
        # The models the chosen score cannot score (the gate's rule, through ``compose``). Whether one of them may
        # run all the same is the loaders' to say (:func:`_answer_cards`).
        a.wont_compete = [name for name, body in a.listed.items()
                          if not compose.clustering_scored_by(str(body.get("model")), a.metric)]
    a.refusals = {} if design.clustering or protocol is None else _refusals(design, protocol, a.inner)
    a.cutoff_asked = models_view.cutoff_asked(a.refusals)
    if a.cutoff_asked:
        _answer_cutoff(root, a)


def _answer_cutoff(root: str, a: _Answers) -> None:
    design, refusals = a.design, a.refusals
    answer = st.session_state.get(_k(f"{design.analysis}.cutoff", root))
    a.cutoff_answer = answer if answer in models_view.cutoff_answer_keys(refusals) else None
    value = objective = None
    if a.cutoff_answer == "fixed":
        value = st.session_state.get(_k(f"{design.analysis}.cutoff_value", root))
    elif a.cutoff_answer == "tuned" and not refusals.get("tuned"):
        a.objectives = _objectives(design, a.protocol, a.inner)
        offered = models_view.objectives_offered(a.objectives)
        key = _k(f"{design.analysis}.cutoff_objective", root)
        if st.session_state.get(key) not in (None, *offered):
            # A saved experiment's objective this study no longer allows (its ⑥ answer changed): asked again, and
            # forgotten, so it does not come back if the study changes back.
            pane.forget(PREFIX, key)
        objective = st.session_state.get(key)
    a.cutoff = models_view.cutoff_choice(a.cutoff_answer, value=value, objective=objective, refusals=refusals)
    if a.cutoff[1]:
        a.score_missing.append(a.cutoff[1])


def _draw_selection(root: str, filesystem, a: _Answers) -> None:
    """③: the selection score and, for a classification of two groups, where the cut-off between them comes from."""
    design, protocol = a.design, a.protocol
    if not a.score_asked:
        st.caption(models_view.DESCRIBE_SCORE_WORDS)
        return
    options = _metric_options(a)
    help_ = models_view.clustering_metric_help(options) if design.clustering else models_view.METRIC_HELP
    st.selectbox("Choose the best model by", options, index=None,
                 key=_k(f"{design.analysis}.metric", root), placeholder="needs your decision", help=help_,
                 format_func=models_view.metric_option)
    if a.wont_compete and 3 not in a.problems:
        st.caption(models_view.wont_compete_words(a.metric, a.wont_compete, baseline=_BASELINE))
    asked = a.cutoff_asked
    st.caption(models_view.reported_words(asked=asked))
    if not design.clustering:
        words = models_view.chosen_numbers_words(design_reads.selection_prevalence(design.task_kind),
                                                 representative=design.task.get("representative") is not None,
                                                 positive=design.task.get("positive_class"))
        if words:
            st.caption(words)
    if asked:
        _draw_cutoff(root, a)
    elif not design.clustering:
        words = models_view.cutoff_not_asked_words(
            design.n_classes, scores=compose.most_likely_group_metrics(design.task_kind),
            representative=design.task.get("representative") is not None, level=design.task.get("level"))
        if words:
            st.caption(words)
    _draw_problem(a, 3)


def _refusals(design: study_design.Design, protocol: str, inner: str | None) -> dict[str, str | None]:
    """Each threshold policy with the experiment's gate's refusal of it for this study (``compose.threshold_refusals``);
    none where the task itself cannot be read, which the experiment's own check then says."""
    try:
        return compose.threshold_refusals(design.task, protocol=protocol, inner=inner)
    except ValueError:
        return {}


def _objectives(design: study_design.Design, protocol: str, inner: str | None) -> dict[str, dict]:
    """What a chosen cut-off may make largest for this study, each with the gate's refusal of it
    (``compose.threshold_objectives``); none where the task itself cannot be read, which the experiment's own check then
    says."""
    try:
        return compose.threshold_objectives(design.task, protocol=protocol, inner=inner)
    except ValueError:
        return {}


def _draw_cutoff(root: str, a: _Answers) -> None:
    """Where the cut-off between the two groups comes from: nothing chosen in advance; a number asked for a stated
    cut-off, what to make largest for one chosen on the model-selection set; then the scores it adds."""
    design, protocol, inner, refusals = a.design, a.protocol, a.inner, a.refusals
    positive, level = design.task.get("positive_class"), design.task.get("level")
    negative = models_view.other_group(design.task.get("classes") or {}, positive)
    st.caption(models_view.cutoff_intro(positive, negative=negative, level=level))
    answers = models_view.cutoff_answers(positive, level=level, refusals=refusals)
    answer = st.radio(models_view.CUTOFF_QUESTION, list(models_view.cutoff_answer_keys(refusals)), index=None,
                      key=_k(f"{design.analysis}.cutoff", root), format_func=answers.get,
                      captions=models_view.cutoff_captions(positive, level=level, protocol=protocol, inner=inner,
                                                           refusals=refusals))
    if answer == "fixed":
        st.number_input(models_view.CUTOFF_VALUE_LABEL, value=None, step=0.01, format="%.4f",
                        key=_k(f"{design.analysis}.cutoff_value", root), placeholder="needs your decision",
                        help=models_view.cutoff_value_help(positive, level=level))
    elif answer == "tuned" and not refusals.get("tuned"):
        objectives = a.objectives or _objectives(design, protocol, inner)
        offered = models_view.objectives_offered(objectives)
        st.selectbox(
            models_view.CUTOFF_OBJECTIVE_QUESTION, offered, index=None,
            key=_k(f"{design.analysis}.cutoff_objective", root), placeholder="needs your decision",
            format_func=lambda name: models_view.objective_words(
                name, prevalence_dependent=objectives[name]["prevalence_dependent"]))
        for note in (models_view.objectives_same_cutoff_words(offered),
                     models_view.objectives_missing_words(objectives, extreme=compose.extreme_objectives(),
                                                          positive=positive)):
            if note:
                st.caption(note)
    policy = a.cutoff[0]
    if policy is not None:
        try:
            added = models_view.cutoff_scores_words(
                compose.reported_metrics(design.task, a.listed, threshold_policy=policy),
                compose.reported_metrics(design.task, a.listed))
        except ValueError:
            added = None
        if added:
            st.caption(added)


# --- ④ controls ------------------------------------------------------------------------------------


def _control_words(design: study_design.Design) -> str:
    """What a permutation control is, for this study's task and level (``model.permutation_control_words``)."""
    kind = "clustering" if design.clustering else design.task_kind
    return model_view.permutation_control_words(kind, level=design.task.get("level"))


def _answer_controls(root: str, a: _Answers) -> None:
    """④'s answer: the controls added, or why none is offered; the draws start at their default."""
    design = a.design
    _start("control.draws", root, compose.CONTROL_DRAWS)
    if design.clustering and not design.labelled:
        a.controls_not_offered = models_view.CONTROLS_NEED_LABELS
    elif not models_view.controls_offered(design.protocol):
        a.controls_not_offered = models_view.CONTROLS_NEED_HELD_OUT
    a.controls = [name for name, body in a.rungs.items() if body.get("permute_targets")]


def _draw_controls(root: str, filesystem, a: _Answers) -> None:
    design, rungs = a.design, a.rungs
    if design.clustering and not design.labelled:
        st.caption("A permutation control shuffles each person's label, and this clustering reads none.")
        return
    if not models_view.controls_offered(design.protocol):
        st.caption(models_view.NO_CONTROL_UNDER_DESCRIBE)
        return
    candidates = [n for n, b in rungs.items() if design_reads.rung_role(b) == "learner"]
    if not candidates:
        st.caption("A permutation control copies a model of the experiment: add a model first.")
        return
    st.caption(_control_words(design))
    for name in a.controls:
        st.markdown(models_view.rung_line(name, rungs[name], design_reads.rung_role(rungs[name]),
                                          [design_reads.source_parts(s) for s in rungs[name].get("sources") or []]))
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        picked = st.selectbox("Add a permutation control of", candidates, index=None, key=_k("control.of", root),
                              placeholder="No control")
    with c2:
        draws = st.number_input("Draws", min_value=1, step=1,
                                key=_start("control.draws", root, compose.CONTROL_DRAWS))
    with c3:
        st.write("")
        st.button("Add the control", key=_b("control.add", root), disabled=picked is None,
                  on_click=_add_control, args=(rungs, picked, int(draws)))
    st.caption(models_view.DRAWS_WORDS)


def _add_control(rungs: dict, name: str | None, draws: int) -> None:
    if name is None or name not in rungs:
        return
    rungs[f"{name}_permuted"] = compose.control_body(rungs[name], n_draws=draws)


# --- the experiment, and ⑤ --------------------------------------------------------------------------


def _composed(a: _Answers, rungs: t.Mapping[str, dict], *, inner: str | None = None, metric: str | None = None,
              threshold_policy: t.Any = ..., description: str | None = None) -> dict:
    """The experiment ``compose`` writes from the answers with ``rungs`` as its models (each with the night and
    embedding sets it reads): the whole experiment, or one model alone (:func:`_answer_check`). ``inner``,
    ``metric`` and ``threshold_policy`` replace the answers' where given.

    Raises
    ------
    ValueError
        The task cannot be read (``compose.experiment_dict``).
    """
    design = a.design
    inner = a.inner if inner is None else inner
    metric = a.metric if metric is None else metric
    if design.clustering:
        return compose.clustering_experiment_dict(
            protocol=a.protocol, inner=inner, seed=a.seed, metric=metric, rungs=rungs,
            groupings=list(design.groupings), labelled=design.labelled, n_classes=design.n_classes,
            description=description)
    used = {s.split(":", 1)[1] for body in rungs.values() for s in body.get("sources", []) if s.startswith("nights:")}
    embedded = {s.split(":", 1)[1] for body in rungs.values() for s in body.get("sources", [])
                if s.startswith("embeddings:")}
    return compose.experiment_dict(
        target_kind=design.target_kind, protocol=a.protocol, inner=inner, seed=a.seed, metric=metric,
        rungs=rungs, night_sets={n: b for n, b in a.night_sets.items() if n in used} or None,
        description=description, task=design.task,
        threshold_policy=a.cutoff[0] if threshold_policy is ... else threshold_policy,
        embedding_sets={n: b for n, b in a.embedding_sets.items() if n in embedded} or None)


def _answer_experiment(root: str, a: _Answers) -> None:
    """The experiment composed from ①–④'s answers, once nothing is still to choose."""
    a.seed = _seed(root, a.design)
    description = (st.session_state.get(_k("description", root)) or "").strip() or None
    if a.waiting:
        return
    try:
        a.experiment = _composed(a, a.listed, description=description)
    except ValueError as error:
        a.problems[2] = f"The question cannot be read as it stands: {error}"


def _answer_cards(root: str, filesystem, a: _Answers) -> None:
    """Each model that cannot run as it stands, with why in the page's words: a foundation model the experiment's
    design refuses (①'s answer changed after it was added), and nights of sleep asking what the study's windows or
    the dataset cannot give (the limits the add form holds a new model to: an opened experiment, or windows changed
    after the model was added), or asking a summary of a night measure from another number of nights than another
    model does (``compose.night_conflicts``, which the add form refuses to add: an opened experiment).

    For a clustering, a model the chosen score cannot score (``a.wont_compete``) is asked of the loaders **alone**:
    where they refuse the model itself (its hyperparameters are searched, and the search has nothing to rank them
    by), the refusal goes on its card and it is no longer one that merely won't compete. Alone it is always refused
    for want of a model the score does score, which is no fault of its own: a refusal about a choice made for the
    whole experiment (:func:`_about_the_experiment`) is not a card's.
    """
    design = a.design
    if design.clustering:
        if a.waiting:
            return
        for name in list(a.wont_compete):
            try:
                alone = _check(a, _composed(a, {name: a.listed[name]}))
            except ValueError:
                continue
            if alone is not None and not _about_the_experiment(alone):
                a.card_refusals[name] = alone
                a.wont_compete.remove(name)
        return
    limits = compose.night_set_limits(int(design.task["unit"]["length"]))
    conflicts = compose.night_conflicts(a.rungs, a.night_sets)
    for name, body in a.rungs.items():
        clash = models_view.night_conflict_words(conflicts, model=name, adding=False)
        if clash:
            a.cards[name] = clash
        parts = [design_reads.source_parts(text) for text in body.get("sources") or []]
        model = _foundation_of(a, parts)
        if model is not None:
            refused = cache.foundation_design_refusals(a.protocol, a.inner, design.target_kind).get(model.key)
            if refused is not None:
                a.cards[name] = foundation_view.design_refusal_words(model, refused, in_experiment=True)
        for part in parts:
            night_set = a.night_sets.get(part.get("name")) if part.get("kind") == "nights" else None
            if night_set is None:
                continue
            on_root = cache.night_root(root, filesystem)
            problems = models_view.night_set_problems(
                night_set, refused=limits.refused_statistics, max_min_nights=limits.max_min_nights,
                unusable=on_root.unusable, empty=cache.night_columns_without_values(root, filesystem))
            if problems:  # with the clash above, where the card has both: neither hides the other
                a.cards[name] = "\n\n".join([models_view.card_nights_words(problems), *([clash] if clash else [])])


def _foundation_of(a: _Answers, parts: t.Sequence[t.Mapping[str, t.Any]]):
    """The foundation model a rung reads through its embedding set, or ``None``."""
    read = [part["name"] for part in parts if part.get("kind") == "embeddings"]
    embedded = a.embedding_sets.get(read[0]) if read else None
    return cache.foundation_models().get(embedded.get("embedder")) if embedded else None


def _check(a: _Answers, experiment: dict) -> str | None:
    """The loaders' check of ``experiment`` with the study's task (``cache.check_experiment``): its refusal, or
    ``None``."""
    return cache.check_experiment(json.dumps(a.design.task, sort_keys=True), json.dumps(experiment, sort_keys=True))


def _answer_check(a: _Answers) -> None:
    """The live check: once the experiment composes, the loaders' check on every redraw (it reads no data), and
    its refusal put on the step it concerns, which is then to choose again.

    Which step is found by composing again, never by reading a name out of the message: each model **alone** (its
    night and embedding sets with it, through ``compose``, since what is reported depends on the models), and a model
    whose own experiment is refused is blamed on its card, unless the refusal is about a choice made for the whole
    experiment (:func:`_about_the_experiment`); otherwise the experiment without its cut-off or with another score
    (③), then, under nested cross-validation, with the other answer to ① (①); a refusal none of these explains is
    between the models, and stays on ②.
    """
    if a.cards or a.card_refusals:
        a.problems.setdefault(2, models_view.cards_problem_words([*a.cards, *a.card_refusals]))
    if a.experiment is None or a.problems:
        return
    refused = _check(a, a.experiment)
    if refused is None:
        return
    for name, body in a.listed.items():
        if body.get("permute_targets"):
            continue  # a control copies a model: its own refusal is its model's
        try:
            alone = _check(a, _composed(a, {name: body}))
        except ValueError:
            continue
        if alone is not None and not _about_the_experiment(alone):
            a.card_refusals[name] = alone
    if a.card_refusals:
        a.problems[2] = models_view.cards_problem_words(list(a.card_refusals))
        return
    step = _refused_step(a)
    a.checked.add(step)
    a.problems[step] = refused


def _about_the_experiment(refused: str) -> bool:
    """Whether a refusal is about a choice made for the whole experiment (``viz.views.refusals``' part
    ``"settings"``: the score, the cut-off, how each round chooses), so never one model's own, even where the
    loaders give it for that model checked alone."""
    return refusals_view.plain(refused).part == "settings"


def _refused_step(a: _Answers) -> int:
    """The step a refusal of the whole experiment concerns, where no model alone is refused (:func:`_answer_check`):
    ③ where the experiment passes without its cut-off, or with another of the scores ③ offers; ① where it passes
    with the other answer to ①; else ②."""
    try:
        if a.cutoff[0] is not None and _check(a, _composed(a, a.listed, threshold_policy=None)) is None:
            return 3
        if any(_check(a, _composed(a, a.listed, metric=score)) is None
               for score in _metric_options(a) if score != a.metric):
            return 3
        if a.protocol == "nested_cv":
            other = next(answer for answer in models_view.INNER_WORDS if answer != a.inner)
            if _check(a, _composed(a, a.listed, inner=other)) is None:
                return 1
    except ValueError:
        pass
    return 2


def _answer_ready(root: str, a: _Answers) -> None:
    """Whether ⑤ may say *Ready* on the bar: the experiment composes, the loaders' check passes (no step shows a
    problem), and the plan of exactly this experiment was made, passed and still stands
    (``models_launch.plan_passed``, which reads the session and runs nothing). The plan is made on ⑤ only, so until
    ⑤ has been opened with these choices, and wherever its plan refused, ⑤ says *To check*."""
    a.ready = (a.experiment is not None and not a.problems
               and models_launch.plan_passed(root, a.design.task, a.experiment))


def _draw_launch(root: str, filesystem, a: _Answers) -> None:
    """⑤ Check and launch (:func:`riseup.dashboard.tabs.models_launch.render_step`). The bar above was drawn before
    the step made its plan, so where the plan's verdict has changed since (made for the first time, made again), the
    page is drawn once more and the bar says what the checklist says."""
    design = a.design
    fixed = compose.CLUSTERING_FIXED if design.clustering else compose.FIXED_FIELDS[design.target_kind]
    shown = models_view.read_only_settings(fixed, protocol=a.protocol, level=design.task.get("level"), seed=a.seed)
    models_launch.render_step(root, filesystem, design, a.experiment,
                              default_name=design.task.get("labelling") or "", fixed=shown, waiting=a.waiting)
    if a.experiment is not None and not a.problems:
        if models_launch.plan_passed(root, design.task, a.experiment) != a.ready:
            st.rerun()


_DRAW: dict[int, t.Callable[[str, t.Any, _Answers], None]] = {
    1: _draw_protocol, 2: _draw_models, 3: _draw_selection, 4: _draw_controls, 5: _draw_launch}


def load(root: str, name: str, experiment: dict, *, clustering: bool) -> None:
    """Put an experiment into this tab's form before it is drawn (``study_design.load``, which opens its task)."""
    ss = st.session_state
    put = lambda key, value: pane.put(PREFIX, f"{PREFIX}.{key}.{root}", value)  # noqa: E731
    task_analysis = ss.get(f"{study_design.PREFIX}.analysis.{root}")
    analysis = "clustering" if clustering else task_analysis
    # The protocol is Study design ⑤'s (``study_design.load`` puts it there as its design); the round's choice is here.
    put(f"{analysis}.inner", experiment.get("inner"))
    put(f"{analysis}.metric", (experiment.get("selection") or {}).get("metric"))
    if not clustering:
        # Where the cut-off comes from: no policy is the answer "None", as a study saved before the question reads.
        answer, value, objective = models_view.cutoff_of((experiment.get("metrics") or {}).get("threshold_policy"))
        put(f"{analysis}.cutoff", answer)
        put(f"{analysis}.cutoff_value", value)
        put(f"{analysis}.cutoff_objective", objective)
    # The seed is never a control: kept for the study Study design composes from this
    # experiment, and for no other (``_seed``).
    st.session_state[_opened_seed_key(root)] = {"seed": int(experiment.get("seed", models_view.EXPERIMENT_SEED)),
                                               "task": None}
    put("name", name)
    put("description", experiment.get("description") or "")
    # Replacing a saved file is ticked afresh after an experiment is opened (``models_launch.render_step``).
    models_launch.forget_replace_ticks(root)
    rungs = dict(experiment.get("rungs") or {})
    if clustering:
        floor = compose.clustering_floor()
        floors = [n for n, body in rungs.items() if body.get("model") == floor and not body.get("permute_targets")]
        put("cl.floor", bool(floors))
        put("cl.floor_k", (rungs[floors[0]].get("params") or {}).get("n_clusters") if floors else None)
        for floor_name in floors[:1]:
            rungs.pop(floor_name)
    ss[_rungs_key(root, analysis)] = rungs
    ss[_nights_key(root, analysis)] = dict(experiment.get("night_sets") or {})
    ss[_embeddings_key(root, analysis)] = dict(experiment.get("embedding_sets") or {})
    # The stored step is forgotten, so the tab opens on its first step still to choose (⑤, where nothing is).
    ss.pop(steps_ui.step_key(PREFIX, root), None)
    ss[_opened_step_key(root)] = True


__all__ = ["load", "render"]
