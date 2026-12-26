"""The Study design tab: what to find out from this cohort, asked in the order a study is designed.

**It renders; it decides nothing.**
It writes the **task** part of one experiment spec -- the analysis, the labels it uses, the windows a
model reads, the level of the results, how the dataset is used -- and the protocol the design names; the Models tab
writes the rest. What an analysis needs and what the dataset holds is read by the library and put into words by
:mod:`riseup.viz.views.study_design`, :mod:`riseup.viz.views.split_use` and :mod:`riseup.viz.views.model`; the task
is composed by ``riseup.experiments.compose`` and checked by the loaders on the Models tab, before anything is
written.

**One step on screen at a time.** Under the introduction and the saved experiments to open, a step bar
(:mod:`riseup.dashboard.steps`) names the six steps and the end view, *Your study*, with their states; then the step
on screen is drawn alone in a bordered panel under its pane's heading, with *Back* and *Next* under it. Each step is
two functions: ``_answer_<step>`` works out its answer from the session and the library's cached reads, **draws
nothing**, and does the state work the step needs whether or not it is drawn (a choice no longer offered dropped,
the only split that suits chosen for the reader, a choice's starting value); ``_draw_<step>`` draws its widgets,
with the same keys, from the answers (:class:`_Answers`). Every answer phase runs on every redraw (:func:`_answers`),
and with it the study is composed, checked and stored for the Models tab, so Models reads a designed study
whichever step this tab was left on. The states are ``view.design_steps``', read from ``view.missing_answers`` and
never decided anew; the step on screen is stored on every run, so a step becoming settled moves no one. The tab
opens on its first step still to choose; an opened experiment (:func:`load`) on *Your study*, where it answers every
step. The panel of a step still to choose ends on what it still needs. Steps, in order:

1. **Which analysis do you want to run?** -- each analysis (``compose.analyses_for``): its name, what it does and why it
   matters (``models.tasks.analyses``), and its state on this dataset, in two groups, those whose models learn from
   labels and those that learn without them (:func:`riseup.viz.views.study_design.analysis_groups`),
   each a radio of its own; the ones not in the dashboard listed beneath their group, saying so;
2. **Which labels do you want to use?** -- what a label is and how the analysis uses labels (its ``label_use``); a
   label file the analysis can read, made here from a participants column or brought by the user
   (:mod:`riseup.dashboard.tabs.study_design_labels`); and, for a classification, the groups it tells apart
   (:func:`riseup.viz.views.study_design.groups_from`: the categories picked, some put together; a clustering takes
   the same step in its own words, its results being clusters, once it is answered whose recordings are put into
   clusters, a question asked with nothing chosen);
3. **Segmentation and windowing** -- the windows every model of the study reads: a
   feature set's windows, or four settings set by hand (their words are ``viz.views.features.CONFIG_WORDS``, the one
   map), the feature sets that have them (``compose.feature_sets``; one a model refuses, from an earlier build of
   the tables or over a signal the dataset declares unusable, listed marked with why and giving no answer once
   chosen: ``compose.refused_feature_sets``), what they give on this dataset
   (``viz.views.preprocess.window_fit``, Preprocess ▸ Features' count), and a sketch of them on an example recording
   (:mod:`riseup.viz.views.windowing_example`, cut by the library's own placement);
4. **The level of the results** -- per person, or per recording session, offered from
   what the label file allows (asked where both are, stated where one is); what a result is made of and what the
   label file holds per person, said before the choice; at the per-person level, the refusal at once where ②'s
   groups put someone in two, with its ways out; and the lines on how results are made;
5. **How this dataset is used** -- one question answered by a named design
   (Hold-out, Nested cross-validation or Describe), sketched above it on a made-up dataset
   (:mod:`riseup.viz.views.split_example`, dealt by the library's own draw), each naming a protocol
   (:func:`riseup.viz.views.split_use.protocol_of`), which the Models tab then states; the **split** among those
   that suit the design (or, under Describe, one taken without asking where it includes everyone:
   :func:`riseup.viz.views.split_use.split_for_describe`), with its people in a sentence and how ②'s groups, or a
   participants column, spread over it (the only one that suits, chosen for the reader): over every person dealt
   into the split until ① to ④ are answered, then over the people with windows in the study, its units built as the
   plan builds them (``cache.people_with_windows``), said under each table; a new one drawn here or saved from the
   user's own file (:mod:`riseup.dashboard.tabs.study_design_split`);
6. **How the people were recruited** -- with a label file only: the task's ``representative``, after the split,
   since a part of the split may be marked as drawn from the population; not needed, and said so on the bar, where
   no label file is read.

What the study still needs, each answer with its pane (:func:`riseup.viz.views.study_design.missing_answers`), is
kept for the Models tab (:func:`missing`), which says the list in place of its steps (:func:`render_missing`); here
the bar says it step by step. Once every step is answered the study is composed and, where it reads a label file,
checked (:func:`_answer_check`): the exact count of the people holding more than one label among the windows the
study scores, by the library's one definition (``compose.several_labels``), or the library's refusal. The page never
sets ``mixed_participants``: that opt-in is the command line's, kept only in a saved experiment opened here that
holds it, and said so.

**The end view, Your study** (:func:`_draw_end`), opens once every step is settled: how many results the study
gives at its level, counted on its units (:func:`riseup.viz.views.study_design.results_count`); the check's count;
then the study a line per pane, each labelled by name (:func:`riseup.viz.views.study_design.design_summary`), in a
section that opens and closes, drawn by :func:`render_summary` open just above the last line, *The study is
designed*, and closed at the top of the Models tab, so the two say it the same. Where the library refuses the study,
the end view shows the refusal, an error, with a button back to ④, whose ways out answer it, and is itself still to
choose on the bar.

It designs a study to be trained. Testing a kept model on another dataset is not in the dashboard:
``riseup.run.apply`` does it from the command line.

What the reader chooses is kept while another tab is open (:func:`riseup.dashboard.pane.keep`), and the composed
design is handed to the Models tab by :func:`chosen`. A saved experiment, or one recorded on the dataset, opens into
both tabs at once (:func:`open_saved`, :func:`open_recorded`).
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import state
from riseup.dashboard import steps as steps_ui
from riseup.dashboard.tabs import study_design_labels as labels_pane
from riseup.dashboard.tabs import study_design_split as split_pane
from riseup.experiments import compose
from riseup.experiments import design as design_reader
from riseup.experiments import specs
from riseup.viz import docs
from riseup.viz.views import features as features_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import preprocess as pp
from riseup.viz.views import reset as reset_words
from riseup.viz.views import split_example
from riseup.viz.views import split_use
from riseup.viz.views import steps as steps_view
from riseup.viz.views import study_design as view
from riseup.viz.views import windowing_example

PREFIX = "riseup.design"

_INTRO = ("Design a study of this cohort: which analysis you want to run, which labels you want to use (if any), the "
          "windows the models read, whether results are given per person or per recording session, and how this "
          "dataset is used. Then choose the models on the **Models** tab, and read what they found on **Results**.")

#: ①'s two radios, by whether their analyses learn from labels (``view.analysis_groups``): choosing in one clears the
#: other. The first keeps the key the page has always used.
_ANALYSIS_KEYS = {True: "analysis", False: "analysis.unlabelled"}

_EVERYONE, _STATES = view.CLUSTER_EVERYONE, view.CLUSTER_STATES
_WHO = view.CLUSTER_WHO_WORDS


def _k(name: str, root: str) -> str:
    """A widget's key that holds one of the reader's choices (kept across tabs)."""
    return pane.choice(PREFIX, f"{PREFIX}.{name}.{root}")


def _b(name: str, root: str) -> str:
    """A button's key."""
    return f"{PREFIX}.do.{name}.{root}"


def _design_key(root: str) -> str:
    return f"{PREFIX}::design.{root}"


def _missing_key(root: str) -> str:
    """Where what the study still needs is kept, beside the design (:func:`missing`): a value the tab stores itself,
    never a control's."""
    return f"{PREFIX}::missing.{root}"


@dataclasses.dataclass(frozen=True)
class Design:
    """A study designed on this tab, as the Models tab reads it.

    Attributes
    ----------
    analysis : str
        The analysis's key (``models.tasks.analyses.ANALYSES``: ``"classification"``, ``"regression"``,
        ``"clustering"``).
    question : str
        Its task spec's question (``spec.QUESTIONS``): ``"prediction"`` or ``"clustering"``.
    task : dict
        The task spec, as ``compose.task_dict`` or ``compose.clustering_task_dict`` composed it; checked by the loader
        when the experiment is checked.
    target_kind : str
        ``"classes"`` or ``"value"``.
    task_kind : str
        ``models.schema.TASK_KINDS``' word for it.
    labelled : bool
        Whether a label file is read (a clustering of everyone reads none).
    n_classes : int
    groupings : tuple of str
        A clustering's groupings (the experiment spec's word): the label files its clusters are compared with.
    protocol : str or None
        The experiment's protocol, named by the design chosen in ⑤ (``split_use.protocol_of``); the Models tab states
        it and writes it into the experiment.
    how_used : str or None
        The design chosen in ⑤ (``split_use.DESIGNS``), by whose name the Models tab states the protocol
        (``split_use.design_words``).
    summary : view.DesignSummary or None
        The study, a line per pane (``view.design_summary``), drawn above the page's last line and at the top of the
        Models tab (:func:`render_summary`), so both say it the same; ``None`` until the study stands.
    """

    analysis: str
    question: str
    task: dict
    target_kind: str
    task_kind: str
    labelled: bool
    n_classes: int
    groupings: tuple[str, ...] = ()
    protocol: str | None = None
    how_used: str | None = None
    summary: view.DesignSummary | None = None

    @property
    def clustering(self) -> bool:
        return self.question == "clustering"


def chosen(root: str) -> Design | None:
    """The study last designed on ``root`` this session, complete; ``None`` while anything is still to choose."""
    return st.session_state.get(_design_key(root))


def missing(root: str) -> tuple[view.Missing, ...] | None:
    """What the study last drawn on ``root`` this session still needs, each answer with its pane
    (``view.missing_answers``), in the panes' order.

    ``()`` where nothing is: the study is designed, or the library refused it at the end of the page, which the page
    says as an error, not as an answer to give. ``None`` where the tab has not been drawn on ``root`` this session
    (tabs are drawn only while open), an experiment was opened into the forms since (:func:`load`), or the tab
    could not work the study out for want of the ``models`` extra (:func:`render`).
    """
    return st.session_state.get(_missing_key(root))


def render() -> None:
    """Draw the tab: its introduction, the saved experiments to open, the step bar, the step on screen in a bordered
    panel under its pane's heading, and *Back* and *Next*. Where the modelling library cannot be imported for want of
    the ``models`` extra (an analysis chosen on ``riseup[dashboard]`` alone), what to install in their place."""
    reset_ui.header("Study design", prefixes=(PREFIX, "riseup.models"), key="design",
                    also=reset_words.MODELS_TOO)
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="no_dataset")
        return
    pane.keep(PREFIX)
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(_INTRO)
    _render_open(root)

    try:
        answers = _answers(root, filesystem)  # draws nothing; stores the design and what is missing for the Models tab
    except ModuleNotFoundError as error:
        st.warning(_models_extra_words(error), icon=":material/warning:")
        st.session_state[_missing_key(root)] = None  # not worked out: Models sends the reader back here
        return
    n_steps = len(answers.steps)
    key = steps_ui.step_key(PREFIX, root)
    current = steps_view.current(answers.steps, st.session_state.get(key), has_end=True)
    st.session_state[key] = current  # sticky: only the bar, Back, Next and steps_ui.go move it
    steps_ui.bar(answers.steps, prefix=PREFIX, root=root, current=current, end=answers.end)
    with st.container(border=True, key=steps_ui.body_container_key(PREFIX, current)):
        if current > n_steps:
            _draw_end(root, filesystem, answers)
        else:
            st.subheader(view.pane_heading(current, levels=answers.levels))
            _DRAW[current](root, filesystem, answers)
            on_screen = answers.steps[current - 1]
            if on_screen.state == steps_view.TODO:
                st.caption(on_screen.reason)  # what this step still needs, in the page's words
    steps_ui.footer(answers.steps, prefix=PREFIX, root=root, current=current, has_end=True,
                    end_title=view.SUMMARY_HEADING)


def _models_extra_words(error: ModuleNotFoundError) -> str:
    """What to install where ``error`` is a package of the ``models`` extra missing
    (``machine_view.models_extra_words``); any other missing module is raised again as it is."""
    words = machine_view.models_extra_words(error)
    if words is None:
        raise error
    return words


def render_missing(still: t.Sequence[view.Missing] | None, *, on_models: bool) -> None:
    """What the study still needs, each answer with its pane, in a yellow box (``view.missing_words``): on the Models
    tab in place of its steps, the panes there named as Study design's (``on_models``). Study design itself says it
    on its step bar and at the foot of the step on screen. Nothing where nothing is still to choose."""
    if still:
        st.warning(view.missing_words(still, on_models=on_models), icon=":material/warning:")


# --- the answers, worked out before anything is drawn -------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Outcome:
    labelling: str | None
    mode: str | None
    target_kind: str
    classes: dict[str, list[str]]
    positive: str | None
    groupings: tuple[str, ...]
    missing: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _GroupsAnswer:
    """②'s groups (``view.groups_from``) with what their widgets are drawn from: the label file's categories and
    their words, each row of categories put together (the keys of its name and its categories, and the categories it
    may still take), whether that section opens, and whether the group a high score points to is asked."""

    groups: view.Groups
    categories: list[str]
    described: dict[str, str]
    rows: tuple[tuple[str, str, list[str]], ...]
    expanded: bool
    ask_positive: bool


@dataclasses.dataclass(frozen=True)
class _Used:
    """⑤'s choices, the design, the protocol it names and the split, and ⑥'s, the recruitment.

    ``split`` is ``None`` both while no split is chosen and where none is needed (``needs_split`` false: a dataset
    described with no frozen split at all, everyone with recordings put in clusters). ``representative`` is the
    task's value, complete only where ``recruited``.
    """

    design: str | None
    protocol: str | None
    split: str | None
    needs_split: bool
    representative: t.Any
    recruited: bool


@dataclasses.dataclass
class _Answers:
    """Every step's answer, worked out before anything is drawn (:func:`_answers`): what each draw function reads.

    By step: ① the analyses offered and the one chosen (``choice``; ``None`` leaves every later field at its
    start); ② the label files, whose recordings a clustering takes, the file chosen, its groups and ``outcome``;
    ③ the feature sets whose windows can be used (and those of them a model refuses, each with why), where the
    settings come from and the ``unit``; ④ the ``levels``
    offered, the label file's facts, the ``level`` and whether its refusal blocks it; ⑤ the designs and splits
    offered and ``used``; ⑥ the answer and the split it reads its columns from. Then ``still``, what the study still
    needs; ``composed``, the study once nothing is; ``several`` and ``refusal``, the check of the people holding more
    than one label; ``design``, the study as the Models tab reads it, once it stands; and ``steps`` and ``end``, the
    bar's.
    """

    choices: tuple = ()
    offered: dict = dataclasses.field(default_factory=dict)
    ready: dict = dataclasses.field(default_factory=dict)
    choice: view.AnalysisChoice | None = None
    every: tuple = ()
    readable: dict = dataclasses.field(default_factory=dict)
    who: str | None = None
    written: str | None = None
    file: t.Any = None
    grouped: _GroupsAnswer | None = None
    with_categories: list = dataclasses.field(default_factory=list)
    outcome: _Outcome | None = None
    store: t.Any = None
    feature_sets: dict = dataclasses.field(default_factory=dict)
    refused_sets: dict = dataclasses.field(default_factory=dict)
    source: str | None = None
    slug: str | None = None
    lengths: list = dataclasses.field(default_factory=list)
    unit: dict | None = None
    levels: list = dataclasses.field(default_factory=list)
    facts: view.LabelFacts | None = None
    level: str | None = None
    blocked: bool = False
    designs: list = dataclasses.field(default_factory=list)
    summaries: t.Any = ()
    splits: list = dataclasses.field(default_factory=list)
    taken: str | None = None
    used: _Used | None = None
    recruitment: str | None = None
    recruitment_options: list = dataclasses.field(default_factory=list)
    split_summary: t.Any = None
    still: tuple = ()
    composed: Design | None = None
    several: t.Any = None
    refusal: str | None = None
    design: Design | None = None
    steps: list = dataclasses.field(default_factory=list)
    end: steps_view.Step | None = None


def _answers(root: str, filesystem) -> _Answers:
    """Every step's answer, from the session and the library's cached reads. **It draws nothing**, and does all the
    state work the steps need whether or not they are drawn (a choice no longer offered dropped, the only split that
    suits chosen for the reader, a choice's starting value), so no answer depends on which step is on screen.

    It stores, on every run, what the Models tab reads: what the study still needs (:func:`missing`) and, once
    nothing is and the check of the people holding more than one label lets the study stand, the design
    (:func:`chosen`). So Models sees a designed study whichever step this tab was left on.
    """
    a = _Answers()
    st.session_state[_design_key(root)] = None
    _answer_analysis(root, filesystem, a)
    if a.choice is None:
        a.still = view.missing_answers(analysis=False)
    else:
        _answer_outcome(root, filesystem, a)
        _answer_windows(root, filesystem, a)
        _answer_level(root, filesystem, a)
        _answer_use(root, filesystem, a)
        _answer_recruitment(root, a)
        outcome, used = a.outcome, a.used
        a.still = view.missing_answers(
            analysis=True, labels=outcome.missing, windows=bool(a.unit), level=bool(a.level),
            ways_out=not a.blocked, design=used.design is not None,
            split=not (used.needs_split and used.split is None),
            recruitment=outcome.labelling is None or used.recruited, levels=a.levels)
        if not a.still:
            _answer_check(root, filesystem, a)
    st.session_state[_missing_key(root)] = a.still
    outcome, used = a.outcome, a.used
    a.steps = view.design_steps(
        missing=a.still, analysis=a.choice.name if a.choice else None,
        labelling=outcome.labelling if outcome else None, classes=outcome.classes if outcome else None,
        numbers=bool(outcome and outcome.target_kind == "value"), unit=a.unit, level=a.level,
        design=used.design if used else None, split=used.split if used else None, recruitment=a.recruitment)
    a.end = view.end_step(missing=a.still, refusal=a.refusal)
    return a


def _answer_check(root: str, filesystem, a: _Answers) -> None:
    """The study composed, and the check at the end: the people holding more than one label among the windows the
    study scores, counted as the run will count them (``cache.several_labels``), or the library's refusal. Where the
    study stands, its summary is made and the design stored for the Models tab; where the library refuses it, nothing
    is stored, so no tab calls it designed."""
    a.composed = _compose(root, a.choice, a.outcome, a.level, a.unit, a.used)
    if a.composed.labelled:
        a.several, a.refusal = cache.several_labels(root, json.dumps(a.composed.task, sort_keys=True), filesystem)
    if a.refusal is None:
        a.design = dataclasses.replace(a.composed, summary=_summary(root, filesystem, a.choice, a.composed))
        st.session_state[_design_key(root)] = a.design


# --- ① the analysis -------------------------------------------------------------------------------


def _answer_analysis(root: str, filesystem, a: _Answers) -> None:
    """①'s answer: the analysis chosen in either of its two radios, of those the dashboard runs."""
    a.choices = view.analysis_choices(cache.analyses_for(root, filesystem))
    a.offered = {c.key: c for c in a.choices if c.selectable}
    summaries = cache.split_summaries(root, filesystem)
    a.ready = {k: view.ready_to_describe(c, design_reader.protocols(k), summaries) for k, c in a.offered.items()}
    picked = None
    for group in view.analysis_groups(a.choices):
        selectable = [c.key for c in group.choices if c.selectable]
        if selectable:
            key = _k(_ANALYSIS_KEYS[group.learns_from_labels], root)
            _keep_only(key, selectable, single=True)
            picked = picked or st.session_state.get(key)
    a.choice = a.offered[picked] if picked is not None else None


def _draw_analysis(root: str, filesystem, a: _Answers) -> None:
    """Every analysis the dashboard runs, to pick, each with why it matters and its state on this dataset; the others
    listed beneath, not to pick."""
    st.caption(view.ANALYSIS_ONE_CHOICE_WORDS)
    offered, ready = a.offered, a.ready
    for group in view.analysis_groups(a.choices):
        st.markdown(f"**{group.heading}**")
        if group.caption:
            st.caption(group.caption)
        selectable = [c.key for c in group.choices if c.selectable]
        if selectable:
            st.radio(group.heading, selectable, index=None, key=_k(_ANALYSIS_KEYS[group.learns_from_labels], root),
                     format_func=lambda key: view.analysis_label(offered[key]),
                     captions=[view.analysis_caption(offered[k], describe_ready=ready[k]) for k in selectable],
                     label_visibility="collapsed", on_change=_clear,
                     args=(_k(_ANALYSIS_KEYS[not group.learns_from_labels], root),))
        for c in (c for c in group.choices if not c.selectable):
            st.markdown(f"{view.PLANNED_ICON} {view.analysis_label(c)}")
            st.caption(view.analysis_caption(c))
    if a.choice is None:
        return
    notice = view.not_ready_notice(a.choice, describe_ready=ready[a.choice.key])
    if notice:
        st.info(notice, icon="ℹ️")


# --- ② the labels, if any --------------------------------------------------------------------------


def _answer_outcome(root: str, filesystem, a: _Answers) -> None:
    """②'s answer: whose recordings a clustering takes, the label file, its groups, and the label files a
    clustering's clusters are compared with."""
    choice = a.choice
    a.every = tuple(cache.label_files(root, filesystem))
    files = [f for f in a.every if f.problem is None]
    target_kind = compose.target_kind_of(choice.task_kinds[0])
    a.readable = {f.name: f for f in files if f.name in choice.labellings}
    clustering = choice.question == "clustering"
    labelling = None
    labelling_key = _k("labelling", root)
    # A label file written on the last run is chosen here, where this analysis can use it and asks for one (a
    # clustering of everyone asks for none).
    written = labels_pane.take_written(root)
    if clustering:
        who_key = _k("cl.who", root)
        _keep_only(who_key, [_EVERYONE, _STATES] if a.readable else [_EVERYONE], single=True)
        a.who = st.session_state.get(who_key)
        asked = a.who == _STATES
    else:
        asked = bool(a.readable)
    if asked:
        if written in a.readable:
            st.session_state[labelling_key] = a.written = written
        _keep_only(labelling_key, list(a.readable), single=True)
        labelling = st.session_state.get(labelling_key)
    a.file = a.readable.get(labelling) if labelling else None
    if a.file is not None and target_kind == "classes":
        a.grouped = _answer_groups(root, a.file, clustering=clustering)
    groupings: tuple[str, ...] = ()
    if clustering:
        a.with_categories = [x.name for x in files if x.kind == "state"]
        groupings_key = _k("cl.groupings", root)
        _keep_only(groupings_key, a.with_categories)
        groupings = tuple(st.session_state.get(groupings_key) or ())
    groups = a.grouped.groups if a.grouped is not None else None
    missing = view.labels_missing(clustering=clustering, who=a.who, labelling=labelling,
                                  groups_missing=groups.missing if groups is not None else ())
    a.outcome = _Outcome(labelling=labelling, mode=a.file.mode if a.file else None, target_kind=target_kind,
                         classes={k: list(v) for k, v in groups.classes.items()} if groups else {},
                         positive=groups.positive if groups else None, groupings=groupings, missing=missing)


def _draw_outcome(root: str, filesystem, a: _Answers) -> None:
    """What a label is and how the analysis uses labels, the label file, its groups, and the dataset's label files."""
    choice, outcome = a.choice, a.outcome
    clustering = choice.question == "clustering"
    pane.term("label")
    if choice.label_use:
        st.caption(choice.label_use)
    pane.term("label file")
    if clustering:
        pane.term("cluster")
        st.radio(view.CLUSTER_WHO_QUESTION, [_EVERYONE, _STATES] if a.readable else [_EVERYONE], index=None,
                 key=_k("cl.who", root), format_func=_WHO.get, horizontal=True, help=view.CLUSTER_WHO_HELP)
        if a.who == _STATES:
            st.selectbox("Label file", list(a.readable), index=None, key=_k("labelling", root),
                         placeholder=view.LABEL_FILE_PLACEHOLDER, help=view.LABEL_FILE_HELP)
        elif a.who == _EVERYONE:
            st.caption(view.EVERYONE_CLUSTERS_WORDS)
    elif a.readable:
        st.selectbox("Label file", list(a.readable), index=None, key=_k("labelling", root),
                     placeholder=view.LABEL_FILE_PLACEHOLDER, help=view.LABEL_FILE_HELP)
    else:
        what = "numbers, one per recording session" if outcome.target_kind == "value" else "categories"
        st.info(f"This analysis needs a label file of {what}, and the dataset has none it can use yet: make one "
                "below, or use your own file.", icon="ℹ️")
    f = a.file
    if a.written is not None and f is not None and f.name == a.written:
        st.success(f"The label file `{a.written}` is written, and chosen here.", icon="✅")
    if outcome.labelling in choice.waiting:
        st.info(view.waiting_words(choice, outcome.labelling), icon="ℹ️")
    if f is not None:
        mode = model_view.MODE_WORDS.get(f.mode or "", f.mode or "")
        st.caption(f"{mode[:1].upper()}{mode[1:]}; made {f.made}.")
        if a.grouped is not None:
            _draw_groups(root, f, a.grouped, clustering=clustering)
        else:
            st.caption(view.number_label_words(f.values))
    if clustering:
        st.multiselect("Compare the clusters with these labels (optional)", a.with_categories,
                       key=_k("cl.groupings", root), placeholder="Choose label files",
                       help="Any label file of categories: sex, an age band, a symptom state. "
                            "Comparing chooses nothing; more can be compared on the Results tab "
                            "afterwards.")
    _render_label_files(root, filesystem, a.every, open_maker=view.label_maker_open(choice, a.every), choice=choice)


def _render_label_files(root: str, filesystem, every, *, open_maker: bool, choice: view.AnalysisChoice) -> None:
    """The label files on the dataset and a new one, in an expander; the maker in the open where ``open_maker``
    (``view.label_maker_open``: the dataset holds no label file the question can use), the files then in an
    expander of their own above it."""
    if not open_maker:
        with st.expander("See this dataset's label files, or make a new one"):
            labels_pane.render_files(every)
            labels_pane.render_new(root, filesystem, every, analysis=choice.key)
        return
    if every:
        with st.expander("See this dataset's label files"):
            labels_pane.render_files(every)
    labels_pane.render_new(root, filesystem, every, analysis=choice.key)


def _groups_rows_key(root: str, labelling: str) -> str:
    """Where the number of rows of categories put together is kept, for the label file ``labelling``."""
    return _k(f"groups.rows.{labelling}", root)


def _answer_groups(root: str, f, *, clustering: bool) -> _GroupsAnswer:
    """The groups a classification tells apart (a clustering: the categories its clusters are compared with): the
    categories picked, each its own group, and any put together under a name; then, for two, which one a high score
    points to. Built and checked by ``view.groups_from``; a category not picked is left out of the question. A
    category no longer picked is dropped from the rows that held it, and a group no longer built from the one a high
    score points to."""
    words = view.GROUPS_WORDS["clustering" if clustering else "classification"]
    labelling = f.name
    categories = [s.state for s in f.states]
    described = {s.state: view.category_words(s) for s in f.states}
    picked_key = _k(f"groups.picked.{labelling}", root)
    _keep_only(picked_key, categories)
    chosen = set(st.session_state.get(picked_key) or ())
    picked = [c for c in categories if c in chosen]
    n_rows = int(st.session_state.setdefault(_groups_rows_key(root, labelling), 1))
    merge_keys = [(_k(f"groups.merge_name.{labelling}.{i}", root),
                   _k(f"groups.merge_categories.{labelling}.{i}", root)) for i in range(n_rows)]
    merges = [((st.session_state.get(name_key) or "").strip(), list(st.session_state.get(cats_key) or []))
              for name_key, cats_key in merge_keys]
    expanded = any(name or cats for name, cats in merges)
    rows = []
    for i, (name_key, cats_key) in enumerate(merge_keys):
        options = view.merge_options(picked, merges, i)
        _keep_only(cats_key, options)
        merges[i] = (merges[i][0], list(st.session_state.get(cats_key) or []))
        rows.append((name_key, cats_key, options))
    positive_key = _k("positive", root)
    groups = view.groups_from(categories, picked, merges, positive=st.session_state.get(positive_key),
                              clustering=clustering)
    ask_positive = len(groups.classes) == 2 and set(groups.missing) <= {words["missing_positive"]}
    if ask_positive:
        _keep_only(positive_key, list(groups.classes), single=True)
        groups = view.groups_from(categories, picked, merges, positive=st.session_state.get(positive_key),
                                  clustering=clustering)
    return _GroupsAnswer(groups=groups, categories=categories, described=described, rows=tuple(rows),
                         expanded=expanded, ask_positive=ask_positive)


def _draw_groups(root: str, f, g: _GroupsAnswer, *, clustering: bool) -> None:
    """②'s groups, drawn from :func:`_answer_groups`' answer: the categories to pick, those put together, what is
    wrong with them, the groups built, and, for two, which one a high score points to."""
    words = view.GROUPS_WORDS["clustering" if clustering else "classification"]
    labelling, described, groups = f.name, g.described, g.groups
    pane.term("category")
    st.multiselect(words["pick"], g.categories, key=_k(f"groups.picked.{labelling}", root),
                   format_func=lambda c: described.get(c, c), placeholder="Choose categories", wrap=True)
    st.caption(words["pick_note"])
    if not clustering:
        pane.term("group")
    with st.expander(words["merge"], expanded=g.expanded):
        st.caption(words["merge_note"])
        for name_key, cats_key, options in g.rows:
            c1, c2 = st.columns([1, 3])
            with c1:
                st.text_input(words["merge_name"], key=name_key, placeholder="e.g. patients")
            with c2:
                st.multiselect(words["merge_categories"], options, key=cats_key,
                               format_func=lambda c: described.get(c, c), placeholder="Choose categories", wrap=True)
        st.button(words["add"], key=_b(f"groups.add.{labelling}", root), on_click=_add_slot,
                  args=(_groups_rows_key(root, labelling), len(g.rows)))
    for problem in groups.problems:
        st.error(problem, icon="❌")
    if groups.classes and not groups.problems:
        st.markdown(words["summary"].format(built=view.groups_sentence(groups.classes)))
    if g.ask_positive:
        names = list(groups.classes)
        st.selectbox(words["positive"], names, index=None, key=_k("positive", root),
                     format_func=lambda n: view.group_label(n, groups.classes[n]),
                     placeholder="needs your decision", help=words["positive_help"])


def _clear(key: str) -> None:
    """A callback: empty the widget of ``key`` (①'s other radio, once one is chosen)."""
    st.session_state[key] = None


def _keep_only(key: str, options, *, single: bool = False) -> None:
    """Drop from a widget's kept value what its options no longer offer, before it is drawn (Streamlit refuses a
    value outside the options): a category unpicked above, or a group renamed. Called in the answer phase, so the
    answer read after it is the one the widget will show."""
    if key not in st.session_state:
        return
    value = st.session_state[key]
    if single:
        if value is not None and value not in options:
            st.session_state[key] = None
    elif value and any(v not in options for v in value):
        st.session_state[key] = [v for v in value if v in options]


def _add_slot(key: str, n_slots: int) -> None:
    st.session_state[key] = n_slots + 1


# --- ③ segmentation and windowing ---------------------------------------------------------------


def _answer_windows(root: str, filesystem, a: _Answers) -> None:
    """③'s answer, the task's ``unit`` once every setting is chosen: a feature set's windows, or four settings set by
    hand (the only way where the dataset has no feature set to offer). A set a model refuses is offered marked and
    gives no answer once chosen, so a choice made before it was refused stays on screen, saying why."""
    a.store = pp.store_summary(root, filesystem=filesystem)
    a.feature_sets, a.refused_sets = _offered_feature_sets(root, filesystem, a.store)
    if a.feature_sets:
        source_key = _k("unit_source", root)
        _keep_only(source_key, list(view.WINDOWS_SOURCE_WORDS), single=True)
        a.source = st.session_state.get(source_key)
    else:
        a.source = view.WINDOWS_BY_HAND
    if a.source == view.WINDOWS_FROM_SET:
        set_key = _k("unit_set", root)
        _keep_only(set_key, list(a.feature_sets), single=True)
        a.slug = st.session_state.get(set_key)
        if a.slug is not None and a.slug not in a.refused_sets:
            a.unit = view.unit_of(a.feature_sets[a.slug])
    elif a.source == view.WINDOWS_BY_HAND:
        a.unit = _answer_windows_by_hand(root, a)


def _draw_windows(root: str, filesystem, a: _Answers) -> None:
    """The windows every model of the study reads: a feature set's, or set by hand; what they give on this dataset;
    and a sketch of them on an example recording."""
    st.caption(view.SEGMENTATION_INTRO)
    more = docs.markdown_link(view.SEGMENTATION_PAGE, view.SEGMENTATION_LINK)
    if more:
        st.caption("More: " + more + ".")
    offered, unit = a.feature_sets, a.unit
    if offered:
        st.radio(view.WINDOWS_SOURCE_LABEL, list(view.WINDOWS_SOURCE_WORDS), index=None,
                 key=_k("unit_source", root), format_func=view.WINDOWS_SOURCE_WORDS.get,
                 captions=[view.WINDOWS_SOURCE_CAPTIONS[s] for s in view.WINDOWS_SOURCE_WORDS])
    else:
        st.info(view.NO_FEATURE_SET_WORDS, icon="ℹ️")
    if a.source == view.WINDOWS_FROM_SET:
        st.selectbox(view.FEATURE_SET_LABEL, list(offered), index=None, key=_k("unit_set", root),
                     placeholder=view.FEATURE_SET_PLACEHOLDER,
                     format_func=lambda s: view.feature_set_option(s, features_view.set_label(offered[s], s),
                                                                   refused=a.refused_sets.get(s)))
        if a.slug in a.refused_sets:
            st.warning(view.refused_set_words(a.refused_sets[a.slug]), icon="⚠️")
        elif a.slug is not None:
            st.caption(view.FEATURE_SET_READ_WORDS if unit is not None else view.FEATURE_SET_INCOMPLETE_WORDS)
    elif a.source == view.WINDOWS_BY_HAND:
        _draw_windows_by_hand(root, a)
        if unit is not None:
            windows = (root, *(unit[k] for k in view.UNIT_KEYS), filesystem)
            st.caption(view.feature_set_match_words(cache.unit_feature_sets(*windows),
                                                    cache.refused_unit_feature_sets(*windows)))
    if unit is not None:
        _render_windows_facts(root, filesystem, unit)
    _render_sketch(unit)


def _offered_feature_sets(root: str, filesystem, summary: pp.StoreSummary) -> tuple[dict[str, dict], dict[str, str]]:
    """The complete feature sets ③ offers, each with its ``config.json``, and those of them a model refuses, each with
    why. Offered: those ``compose.feature_sets`` lists for their own window settings, those recording too few settings
    to tell (the pane then says so once one is chosen), and those whose windows suit but which a model refuses
    (``compose.refused_feature_sets``), marked."""
    offered, refused = {}, {}
    for s in summary.feature_sets:
        if not s.complete:
            continue
        unit = view.unit_of(s.config)
        windows = None if unit is None else (root, *(unit[k] for k in view.UNIT_KEYS), filesystem)
        why = None if windows is None else cache.refused_unit_feature_sets(*windows).get(s.slug)
        if windows is None or why is not None or s.slug in cache.unit_feature_sets(*windows):
            offered[s.slug] = dict(s.config)
        if why is not None:
            refused[s.slug] = why
    return offered, refused


def _unit_keys(root: str) -> dict[str, str]:
    """The keys of the four window settings set by hand, by setting (``view.UNIT_KEYS``)."""
    return {name: _k(f"unit.{name}", root) for name in view.UNIT_KEYS}


def _answer_windows_by_hand(root: str, a: _Answers) -> dict | None:
    """The four window settings set by hand, once all are given. A resolution the store no longer holds is dropped,
    and a step longer than the window is emptied, to be given again (Preprocess ▸ Features' bounds)."""
    a.lengths = sorted({t.epoch_length_s for t in a.store.tables if t.table == "epochs"})
    keys = _unit_keys(root)
    _keep_only(keys["epoch_length_s"], a.lengths, single=True)
    length_now = st.session_state.get(keys["length"])
    step_now = st.session_state.get(keys["step_size"])
    if length_now is not None and step_now is not None and step_now > length_now:
        st.session_state[keys["step_size"]] = None
    unit = {name: st.session_state.get(key) for name, key in keys.items()}
    if any(v is None for v in unit.values()):
        return None
    return {k: int(v) for k, v in unit.items()}


def _draw_windows_by_hand(root: str, a: _Answers) -> None:
    """The four window settings, each starting empty, in the one map's words (``features_view.CONFIG_WORDS``), with
    Preprocess ▸ Features' bounds: the resolutions this dataset's store holds, a step no longer than the window."""
    words = features_view.CONFIG_WORDS
    keys = _unit_keys(root)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        label, help_text = words["epoch_length_s"]
        st.selectbox(label, a.lengths, index=None, key=keys["epoch_length_s"], format_func=pp.duration_words,
                     placeholder=view.NEEDS_DECISION, help=help_text)
    with c2:
        label, help_text = words["length"]
        length = st.number_input(label, min_value=1, step=1, value=None, key=keys["length"],
                                 placeholder=view.NEEDS_DECISION, help=help_text)
    with c3:
        label, help_text = words["step_size"]
        st.number_input(label, min_value=1, max_value=length, step=1, value=None, key=keys["step_size"],
                        placeholder=view.NEEDS_DECISION, help=help_text)
    with c4:
        label, help_text = words["max_gap_days"]
        st.number_input(label, min_value=0, step=1, value=None, key=keys["max_gap_days"],
                        placeholder=view.NEEDS_DECISION, help=help_text)


def _render_windows_facts(root: str, filesystem, unit: dict) -> None:
    """The windows in a sentence, then what they give on this dataset: Preprocess ▸ Features' count, with the task's
    own placement (``design.respects_sessions``); a warning where no window fits."""
    fit = cache.window_fit(root, unit["epoch_length_s"], unit["length"], unit["step_size"], unit["max_gap_days"],
                           design_reader.respects_sessions(), filesystem)
    n_without = fit.n_participants - fit.n_people if fit.measured and fit.n_windows else 0
    words = view.windows_facts(unit, pp.window_fit_words(fit, length=unit["length"], gap_chosen=True),
                               n_without=n_without)
    if fit.measured and fit.n_windows == 0:
        st.warning(words, icon="⚠️")
    else:
        st.caption(words)


def _render_sketch(unit: dict | None) -> None:
    """The example recording cut by the reader's settings once all are chosen, by the worked example's until then.
    The resolution moves no window, so it is not drawn. Its image is kept for each choice of the settings
    (``cache.windowing_sketch_png``)."""
    settings = (dict(windowing_example.EXAMPLE_SETTINGS) if unit is None
                else {k: unit[k] for k in ("length", "step_size", "max_gap_days")})
    cache.show_png(cache.windowing_sketch_png(**{k: int(v) for k, v in settings.items()}))
    st.caption(view.sketch_caption(**settings, yours=unit is not None))


# --- ④ the level ---------------------------------------------------------------------------------


def _levels(root: str, filesystem, choice: view.AnalysisChoice, outcome: _Outcome) -> list[str]:
    levels = compose.CLUSTERING_LEVELS if choice.question == "clustering" else compose.LEVELS[outcome.target_kind]
    has_sessions = cache.label_columns(root, filesystem).modes.get("session") is None
    return view.levels_offered(levels, label_mode=outcome.mode, has_sessions=has_sessions)


def _answer_level(root: str, filesystem, a: _Answers) -> None:
    """④'s answer: the levels offered, the level (chosen where two are offered, the one offered where one is), the
    label file's facts, and whether the per-person refusal blocks the level: a refused level composes no study."""
    a.levels = _levels(root, filesystem, a.choice, a.outcome)
    a.facts = _label_facts(root, filesystem, a.outcome)
    if len(a.levels) > 1:
        key = _k("level", root)
        _keep_only(key, a.levels, single=True)
        a.level = st.session_state.get(key)
    elif a.levels:
        a.level = a.levels[0]
    a.blocked = bool(a.level == "participant" and a.facts is not None and a.facts.n_groups_differ)


def _draw_level(root: str, filesystem, a: _Answers) -> None:
    """④: what a result is made of, what the label file holds per person, the level (asked where two are offered,
    stated where one is), the per-person refusal at once with its ways out, and how results are made."""
    outcome, offered, facts = a.outcome, a.levels, a.facts
    clustering = a.choice.question == "clustering"
    labelled = outcome.labelling is not None
    st.caption(view.level_intro(clustering=clustering, labelled=labelled, label_mode=outcome.mode, levels=offered))
    if facts is not None:
        st.markdown(facts.words)
    if len(offered) > 1:
        st.radio(view.LEVEL_QUESTION, offered, index=None, key=_k("level", root), format_func=view.LEVEL_WORDS.get,
                 captions=[view.level_caption(lv, clustering=clustering, labelled=labelled) for lv in offered])
    elif offered:
        st.markdown(view.single_level_words(a.level, label_mode=outcome.mode))
    else:
        st.info(view.single_level_words(None, label_mode=outcome.mode), icon="ℹ️")
    if a.blocked:
        _render_refusal(root, facts, outcome, clustering=clustering, session_offered="session" in offered)
    fixed = compose.CLUSTERING_FIXED if clustering else compose.FIXED_FIELDS[outcome.target_kind]
    st.markdown(f"**{view.HOW_RESULTS_LABEL}**")
    st.markdown("\n".join(f"- {line}" for line in view.how_results_made(fixed, levels=offered)))


def _label_facts(root: str, filesystem, outcome: _Outcome) -> view.LabelFacts | None:
    """The label file's facts, from its rows read through the outcome gate; ``None`` with no label file, or where
    its rows cannot be read here (the label pane says why)."""
    if outcome.labelling is None or outcome.mode is None:
        return None
    try:
        rows = cache.label_rows(root, outcome.labelling, filesystem)
    except (FileNotFoundError, ValueError, OSError):
        return None
    return view.label_facts(rows, name=outcome.labelling, mode=outcome.mode, numbers=outcome.target_kind == "value",
                            classes=outcome.classes)


def _per_session(key: str) -> None:
    """The way out's button: results per recording session, set before the next page."""
    st.session_state[key] = "session"


def _render_refusal(root: str, facts: view.LabelFacts, outcome: _Outcome, *, clustering: bool,
                    session_offered: bool) -> None:
    """④'s refusal at the per-person level, at once, where ②'s groups put someone in two: the reason, then the ways
    out (results per recording session where they are offered, a click away and never applied for the reader)."""
    mode = outcome.mode or "session"
    st.error(view.person_level_refusal(facts.n_groups_differ, facts.example, mode=mode, clustering=clustering),
             icon="❌")
    ways = view.ways_out(mode=mode, clustering=clustering)
    if session_offered:
        st.button(ways["per_session"], key=_b("per_session", root), on_click=_per_session, args=(_k("level", root),))
    more = docs.markdown_link(view.CURATED_LABELS_PAGE, view.CURATED_LABELS_LINK)
    st.markdown(f"- {ways['merge']}\n- {ways['curated']}" + (f" {more}." if more else ""))


# --- ⑤ how this dataset is used ----------------------------------------------------------------------


def _answer_use(root: str, filesystem, a: _Answers) -> None:
    """⑤'s answer: the design, the protocol it names, and the split among those that suit it: the one chosen; under
    Describe, one taken without asking where it includes everyone (``split_use.split_for_describe``); the only one
    that suits, chosen for the reader; or none, describing a dataset that holds none (everyone). The recruitment is
    ⑥'s."""
    a.designs = split_use.designs_offered(design_reader.protocols(a.choice.key))
    key = _k("used", root)
    _keep_only(key, a.designs, single=True)
    design = st.session_state.get(key)
    protocol = split_use.protocol_of(design)
    a.summaries = cache.split_summaries(root, filesystem)
    split, needs_split = None, True
    if protocol is not None:
        needs_split = split_use.needs_split(a.summaries, protocol)
    if protocol is not None and needs_split:
        a.splits = split_use.splits_for(a.summaries, protocol)
        split_key = _k("split", root)
        _keep_only(split_key, a.splits, single=True)
        if protocol == split_use.DESCRIPTIVE:
            a.taken = split_use.split_for_describe(a.summaries, st.session_state.get(split_key))
        if a.taken is not None:
            split = a.taken
        elif a.splits:
            if len(a.splits) == 1 and st.session_state.get(split_key) is None:
                st.session_state[split_key] = a.splits[0]
            split = st.session_state.get(split_key)
    a.used = _Used(design=design, protocol=protocol, split=split, needs_split=needs_split, representative=None,
                   recruited=True)


def _draw_use(root: str, filesystem, a: _Answers) -> None:
    """⑤: how the dataset is used, by a named design; the split among those that suit it, how ②'s groups spread
    over it, and a new split. Folds and the three sets are said before the sketch uses them. Once ① to ④ are
    answered and the split is known, the spread counts the people with windows in the study
    (:func:`_people_with_windows`)."""
    choice, used = a.choice, a.used
    st.caption(split_use.INTRO)
    st.caption(split_use.FOLDS_AND_SETS_WORDS)
    designs = a.designs
    _render_split_sketch(designs)
    st.radio(split_use.DESIGN_QUESTION, designs, index=None, key=_k("used", root),
             format_func=split_use.DESIGN_WORDS.get,
             captions=[split_use.design_caption(d, choice.question) for d in designs])
    st.caption(split_use.PLAIN_CV_WORDS)
    st.caption(split_use.uncertainty_words(choice.question))
    if choice.question == "clustering" and {split_use.HOLD_OUT, split_use.NESTED} & set(designs):
        st.caption(split_use.CLUSTERS_HELD_OUT_WORDS)
    if used.protocol is not None:
        _draw_split(root, filesystem, a)
    with st.expander(split_use.NEW_LABEL, expanded=used.protocol is not None and used.needs_split and not a.splits):
        split_pane.render_splits(a.summaries)
        split_pane.render_new(root, filesystem, a.summaries, protocol=used.protocol)


def _render_split_sketch(designs: list[str]) -> None:
    """The designs offered, side by side on a made-up dataset dealt by the library's own draw, above the question so
    the reader compares them before choosing (``split_example.split_example``); its image is kept for each list of
    designs (``cache.split_sketch_png``)."""
    if not designs:
        return
    cache.show_png(cache.split_sketch_png(tuple(designs)))
    st.caption(split_use.sketch_caption(n_people=split_example.EXAMPLE_PEOPLE, n_folds=split_example.EXAMPLE_FOLDS,
                                        nested=split_use.NESTED in designs))


def _draw_split(root: str, filesystem, a: _Answers) -> None:
    """The split for the design, as :func:`_answer_use` settled it: picked among those that suit it, or, under
    Describe, taken without asking; with its people in a sentence and the spread of ②'s groups over it, counted
    over the people with windows in the study where they are known. Describing a dataset that holds none: everyone."""
    used, summaries, protocol = a.used, a.summaries, a.used.protocol
    if not used.needs_split:
        st.info(split_use.EVERYONE_WORDS, icon="ℹ️")
        return
    if a.taken is not None:
        st.markdown(split_use.chosen_for_you_words(next(s for s in summaries if s.name == a.taken)))
        _render_spread(root, filesystem, a.taken, protocol, a.outcome, _people_with_windows(root, filesystem, a))
        return
    if not a.splits:
        st.info(split_use.NO_SPLIT_WORDS, icon="ℹ️")
        return
    st.selectbox(split_use.SPLIT_LABEL, a.splits, index=None, key=_k("split", root),
                 placeholder=split_use.SPLIT_PLACEHOLDER)
    if len(a.splits) == 1:
        st.caption(split_use.ONLY_SPLIT_WORDS)
    if used.split is not None:
        summary = next(s for s in summaries if s.name == used.split)
        st.markdown(split_use.split_facts(summary, protocol, record=cache.split_record(root, used.split, filesystem)))
        _render_spread(root, filesystem, used.split, protocol, a.outcome, _people_with_windows(root, filesystem, a))


def _render_spread(root: str, filesystem, split: str, protocol: str, outcome: _Outcome, windows) -> None:
    """How ②'s groups spread over the split, with a warning where one misses a set or a fold; then, on request, how
    participants columns spread over it, and where age, sex and the like are handled. Read through the outcome gates;
    every count exact. Each table counts the people with windows in the study where ``windows`` holds them
    (``split_use.people_with_windows``), else every person dealt into the split, and says which under it
    (``split_use.spread_caption``)."""
    try:
        frame = cache.split_rows(root, split, filesystem)
    except (FileNotFoundError, ValueError, OSError):
        return
    counted = split_use.spread_caption(frame, windows)
    if outcome.labelling is not None and outcome.target_kind == "classes" and outcome.classes:
        try:
            rows = cache.label_rows(root, outcome.labelling, filesystem)
        except (FileNotFoundError, ValueError, OSError):
            rows = None
        if rows is not None:
            table = split_use.spread_table(frame, split_use.group_values(rows, outcome.classes, windows=windows),
                                           protocol=protocol, rows=list(outcome.classes), name="group")
            if table is not None:
                st.markdown(split_use.SPREAD_HEADING)
                st.dataframe(table, width="stretch")
                st.caption(counted)
                for warning in split_use.spread_warnings(table, protocol):
                    st.warning(warning, icon="⚠️")
    columns = list(cache.stratify_columns(root, filesystem))
    if not columns:
        return
    picked = st.multiselect(split_use.SPREAD_COLUMNS_LABEL, columns, key=_k("spread_columns", root),
                            placeholder="No column")
    st.caption(split_use.SPREAD_COLUMNS_CAPTION)
    if not picked:
        return
    people = cache.read_participants(root, filesystem)
    for column in picked:
        table = split_use.spread_table(frame, split_use.column_values(people, column, windows=windows),
                                       protocol=protocol, name=column)
        if table is not None:
            st.dataframe(table, width="stretch")
            st.caption(counted)


def _people_with_windows(root: str, filesystem, a: _Answers):
    """The people with windows in this study on ⑤'s split, once ① to ④ are answered (②'s answers complete, the
    windows and the level chosen, ④ refusing nothing): the task's units as the plan builds them
    (``cache.people_with_windows``), with no recruitment yet, which moves no window. ``None`` until then, and where
    the units cannot be built: the spread then counts the people dealt into the split, and the end view shows the
    library's refusal once the study is composed."""
    outcome, split = a.outcome, a.used.split
    if outcome.missing or a.unit is None or a.level is None or a.blocked or split is None:
        return None
    task = _task(a.choice, outcome, a.level, a.unit, split, representative=None,
                 mixed=st.session_state.get(_opened_mixed_key(root)))
    people, _ = cache.people_with_windows(root, json.dumps(task, sort_keys=True), filesystem)
    return people


# --- ⑥ how the people were recruited ------------------------------------------------------------------


def _answer_recruitment(root: str, a: _Answers) -> None:
    """⑥'s answer, with a label file only: the task's ``representative``, and whether the answer is complete. A
    marked part starts at the split's first column, set as the choice's own start so the answer never lags a run
    behind the widget."""
    if a.outcome.labelling is None:
        return
    split = a.split_summary = next((s for s in a.summaries if s.name == a.used.split), None)
    a.recruitment_options = split_use.recruitment_options(columns=bool(split is not None and split.columns))
    key = _k("representative", root)
    _keep_only(key, a.recruitment_options, single=True)
    a.recruitment = st.session_state.get(key)
    column, values = None, []
    if a.recruitment == "column" and split is not None and split.columns:
        columns = list(split.columns)
        column_key = pane.start(PREFIX, f"{PREFIX}.representative_column.{root}", columns[0])
        if st.session_state.get(column_key) not in columns:
            st.session_state[column_key] = columns[0]
        column = st.session_state[column_key]
        values_key = _k("representative_values", root)
        _keep_only(values_key, list(split.columns.get(column, ())))
        values = list(st.session_state.get(values_key) or [])
    recruited, representative = split_use.representative_of(a.recruitment, column, values)
    a.used = dataclasses.replace(a.used, recruited=recruited, representative=representative)


def _draw_recruitment(root: str, filesystem, a: _Answers) -> None:
    """How the people were recruited, with a label file: the question, what it changes for the analysis, and, for a
    marked part, the split's column and its values."""
    choice, split = a.choice, a.split_summary
    st.radio(split_use.RECRUITMENT_QUESTION, a.recruitment_options, index=None, key=_k("representative", root),
             format_func=split_use.recruitment_answers(choice.key).get)
    explained = split_use.recruitment_words(choice.key)
    if explained:
        st.caption(explained)
    if a.recruitment == "column" and split is not None and split.columns:
        c1, c2 = st.columns(2)
        with c1:
            column = st.selectbox(split_use.RECRUITMENT_COLUMN_LABEL, list(split.columns),
                                  key=_k("representative_column", root))
        with c2:
            st.multiselect(split_use.RECRUITMENT_VALUES_LABEL, list(split.columns.get(column, ())),
                           key=_k("representative_values", root))


# --- the end view, Your study: the check of the people with more than one label, and the summary -----------


def _draw_end(root: str, filesystem, a: _Answers) -> None:
    """The end view, shown once every step is settled: how many results the study gives at its level, counted on its
    units (``cache.results_count``); for a study reading a label file, the exact count of the people holding more
    than one label among the windows it scores, with the warning and the names (:func:`_answer_check`); then
    **Your study**, open, and the way on to the Models tab.

    Where the library refuses the study, its refusal instead, an error, with a button to ④, whose ways out answer
    it: the page never calls such a study designed.
    """
    design = a.composed
    task_json = json.dumps(design.task, sort_keys=True)
    if design.labelled and design.task.get("mixed_participants") == view.OPENED_REFUSE:
        st.info(view.OPENED_REFUSE_WORDS, icon="ℹ️")
    if a.refusal is not None:
        st.error(view.library_refusal_words(a.refusal), icon="❌")
        st.button(view.GO_TO_LEVEL, key=_b("to_level", root), icon=":material/arrow_back:", on_click=steps_ui.go,
                  args=(PREFIX, root, 4))
        return
    _render_results_count(root, filesystem, design, task_json)
    if design.labelled:
        st.markdown(view.several_labels_words(a.several))
        if a.several:
            st.warning(a.several["warning"], icon=":material/group:")
            st.dataframe(model_view.several_states_table(a.several), hide_index=True, width="stretch")
    render_summary(a.design.summary, expanded=True)
    st.success("The study is designed. Choose the models that can answer it on the **Models** tab.",
               icon=":material/arrow_forward:")
    navigation.go_to("Models", where="designed")


def _render_results_count(root: str, filesystem, design: Design, task_json: str) -> None:
    """How many results the study gives at its level, where its units can be built here; nothing otherwise (a
    labelled study's refusal is said by the check, an unlabelled one's when it is launched)."""
    n = cache.results_count(root, task_json, filesystem)
    if n is not None:
        st.markdown(view.results_count_words(n, level=design.task["level"]))


#: Each step's draw function, by its number: the step on screen is the only one called.
_DRAW: dict[int, t.Callable[[str, t.Any, _Answers], None]] = {
    1: _draw_analysis, 2: _draw_outcome, 3: _draw_windows, 4: _draw_level, 5: _draw_use, 6: _draw_recruitment,
}


# --- the design ---------------------------------------------------------------------------------------


def _opened_mixed_key(root: str) -> str:
    """Where a saved experiment's ``mixed_participants`` opt-in is kept once opened (:func:`load`): a value the tab
    stores itself, never a control's."""
    return f"{PREFIX}::opened_mixed.{root}"


def _compose(root: str, choice: view.AnalysisChoice, outcome: _Outcome, level: str, unit: dict,
             used: _Used) -> Design:
    """The task, once everything is chosen and ④ refuses nothing (``view.missing_answers`` empty), with the protocol
    ⑤'s design names.

    ``mixed_participants`` is set only where a saved experiment opened here holds it (:func:`load`), and said so at
    the end of the page; a study designed from scratch never sets it: the page checks the people holding more than
    one label itself (:func:`_answer_check`), and the opt-in stays the command line's.
    """
    task = _task(choice, outcome, level, unit, used.split, representative=used.representative,
                 mixed=st.session_state.get(_opened_mixed_key(root)))
    kind = ("clustering" if choice.question == "clustering"
            else compose.task_kind(len(outcome.classes), outcome.target_kind))
    return Design(analysis=choice.key, question=str(choice.question), task=task, target_kind=outcome.target_kind,
                  task_kind=kind,
                  labelled=outcome.labelling is not None, n_classes=len(outcome.classes),
                  groupings=outcome.groupings, protocol=used.protocol, how_used=used.design)


def _task(choice: view.AnalysisChoice, outcome: _Outcome, level: str, unit: dict, split: str | None, *,
          representative: t.Any, mixed: t.Any) -> dict:
    """The task spec the page's answers compose (``compose.clustering_task_dict`` or ``compose.task_dict``): the one
    :func:`_compose` hands to the Models tab, and, with no recruitment yet, the one ⑤ builds its units from."""
    if choice.question == "clustering":
        return compose.clustering_task_dict(
            labelling=outcome.labelling, labelling_mode=outcome.mode, level=level, unit=unit, split=split,
            classes=outcome.classes or None, positive_class=outcome.positive, representative=representative,
            mixed_participants=mixed)
    return compose.task_dict(labelling=outcome.labelling, labelling_mode=outcome.mode, level=level, unit=unit,
                             split=split, target_kind=outcome.target_kind, classes=outcome.classes or None,
                             positive_class=outcome.positive, representative=representative,
                             mixed_participants=mixed)


# --- the study, a line per pane -----------------------------------------------------------------------------


def _summary(root: str, filesystem, choice: view.AnalysisChoice, design: Design) -> view.DesignSummary:
    """The designed study, a line per pane, in ``view.design_summary``'s words: with the split the task names, the
    feature set ③'s windows come from, and, describing a dataset with no split, the people ③ counts with a window."""
    task = design.task
    unit = [task["unit"][k] for k in view.UNIT_KEYS]
    split = next((s for s in cache.split_summaries(root, filesystem) if s.name == task.get("split")), None)
    n_people = None
    if task.get("split") is None:
        fit = cache.window_fit(root, *unit, design_reader.respects_sessions(), filesystem)
        n_people = fit.n_people if fit.measured else None
    return view.design_summary(analysis=choice.name, task=task, design=str(design.how_used),
                               clustering=design.clustering, split=split,
                               feature_set=_feature_set(root, unit, filesystem), groupings=design.groupings,
                               n_people=n_people)


def _feature_set(root: str, unit: list[int], filesystem) -> str | None:
    """The feature set whose windows ③ uses, read from its choices; ``None`` where the windows were set by hand. A
    set kept from an earlier choice is named only where it still has these windows and a model reads it
    (``compose.feature_sets``); one refused since gives ③ no answer, saying why, so no study is summarised."""
    if st.session_state.get(_k("unit_source", root)) != view.WINDOWS_FROM_SET:
        return None
    slug = st.session_state.get(_k("unit_set", root))
    return slug if slug in cache.unit_feature_sets(root, *unit, filesystem) else None


def render_summary(summary: view.DesignSummary | None, *, expanded: bool) -> None:
    """The study, a line per pane, each labelled by name (``view.DesignSummary.markdown``), in a section headed
    *Your study* that opens and closes: open above Study design's last line, closed at the top of the Models tab
    (``expanded``)."""
    if summary is not None:
        with st.expander(summary.heading, expanded=expanded):
            st.markdown(summary.markdown)


# --- opening a saved or recorded experiment into both tabs ------------------------------------------


def _render_open(root: str) -> None:
    names = specs.list_specs(root, specs.EXPERIMENTS)
    outcome = st.session_state.pop(f"{PREFIX}::opened.{root}", None)
    if outcome is not None:
        opened, words = outcome
        (st.success if opened else st.error)(words, icon="✅" if opened else "❌")
    if not names:
        return
    with st.expander(f"Open a saved experiment ({len(names)} on this dataset)"):
        left, right = st.columns([3, 1])
        with left:
            name = st.selectbox("Saved experiment", names, key=_k("open_name", root))
        with right:
            st.write("")
            st.button("Open", key=_b("open", root), on_click=open_saved, args=(root, name))
        st.caption("It opens here and on the **Models** tab; save it under a new name to keep the original as it is.")


def open_saved(root: str, name: str | None) -> None:
    """Open a saved experiment (``specs/``) into this tab and the Models tab (a button's callback)."""
    if name is None:
        return
    try:
        experiment, task = specs.read_experiment(root, name)
        load(root, name, experiment, task, filesystem=state.filesystem())
    except (FileNotFoundError, specs.SpecsRefused, KeyError, ValueError, TypeError) as error:
        st.session_state[f"{PREFIX}::opened.{root}"] = (False, f"`{name}` can't be opened as it stands: {error}")
        return
    except ModuleNotFoundError as error:  # reading a spec needs the models extra: what to install, not a traceback
        st.session_state[f"{PREFIX}::opened.{root}"] = (False, _models_extra_words(error))
        return
    st.session_state[f"{PREFIX}::opened.{root}"] = (True, f"`{name}` is open here and on the **Models** tab.")


def open_recorded(root: str, analysis_id: str, filesystem) -> tuple[bool, str]:
    """Open a recorded experiment's spec, as it ran, into this tab and the Models tab (a button's callback).

    The spec is ``riseup.experiments.readers.spec_of_record``'s (the task inline, its groupings put back), so
    saving it writes the task beside it under the dataset's ``specs/``. Returns whether it opened, and what to say.
    """
    from riseup.experiments import readers

    try:
        raw = readers.spec_of_record(cache.experiment_record(root, analysis_id, filesystem))
        task = raw.pop("task")
        load(root, f"from_{analysis_id}", raw, task, filesystem=filesystem)
    except (KeyError, ValueError, TypeError) as error:
        return False, f"`{analysis_id}` can't be opened in the forms: {error}"
    return True, (f"`{analysis_id}` is open, as it ran, on the **Study design** and **Models** tabs: change it there "
                  "(its labels, groups or models), save it under a new name and launch it.")


def _opened_feature_set(root: str, unit: dict, experiment: dict, filesystem) -> str | None:
    """The feature set ③ comes back as for an opened experiment (``view.opened_feature_set``): one whose windows are
    the task's ``unit``, preferring one its models read; ``None`` where none has them, or the unit is not whole."""
    if any(unit.get(k) is None for k in view.UNIT_KEYS):
        return None
    matching = cache.unit_feature_sets(root, *(int(unit[k]) for k in view.UNIT_KEYS), filesystem)
    read = [parts["name"] for body in (experiment.get("rungs") or {}).values()
            for parts in map(design_reader.source_parts, body.get("sources") or [])
            if parts["kind"] == "features"]
    return view.opened_feature_set(matching, read)


def load(root: str, name: str, experiment: dict, task: dict, *, filesystem) -> None:
    """Put a task and its experiment into the forms of this tab and the Models tab, before either is drawn.

    ③ comes back as a feature set's windows where a complete feature set has the task's windows
    (:func:`_opened_feature_set`), else as windows set by hand; the four settings are put in either way, so that
    switching to *Set the windows yourself* shows them.

    Raises
    ------
    ValueError
        A task the loader refuses (``compose.asks_clustering``).
    """
    from riseup.dashboard.tabs import models as models_tab

    put = lambda key, value: pane.put(PREFIX, f"{PREFIX}.{key}.{root}", value)  # noqa: E731
    clustering = compose.asks_clustering(task)
    labelling = task.get("labelling")
    if clustering:
        put(_ANALYSIS_KEYS[True], None)
        put(_ANALYSIS_KEYS[False], "clustering")
        put("cl.who", _STATES if labelling else _EVERYONE)
        put("cl.groupings", list(experiment.get("groupings") or []))
    else:
        put(_ANALYSIS_KEYS[False], None)
        put(_ANALYSIS_KEYS[True], "regression" if task.get("target_kind") == "value" else "classification")
    put("labelling", labelling)
    if labelling:
        picked, merges = view.groups_form(task.get("classes") or {})
        before = int(st.session_state.get(f"{PREFIX}.groups.rows.{labelling}.{root}") or 0)
        pane.forget(PREFIX, *(f"{PREFIX}.groups.merge_{part}.{labelling}.{i}.{root}"
                              for i in range(len(merges), before) for part in ("name", "categories")))
        put(f"groups.picked.{labelling}", picked)
        put(f"groups.rows.{labelling}", max(1, len(merges)))
        # Not `name`: the experiment's own name, which the Models tab is given below.
        for i, (group, categories) in enumerate(merges):
            put(f"groups.merge_name.{labelling}.{i}", group)
            put(f"groups.merge_categories.{labelling}.{i}", categories)
        put("positive", task.get("positive_class"))
    put("level", task.get("level"))
    put("used", split_use.design_of(experiment.get("protocol")))
    put("split", task.get("split"))
    unit = task.get("unit") or {}
    slug = _opened_feature_set(root, unit, experiment, filesystem)
    put("unit_source", view.WINDOWS_FROM_SET if slug else view.WINDOWS_BY_HAND)
    put("unit_set", slug)
    for key in view.UNIT_KEYS:
        put(f"unit.{key}", unit.get(key))
    recruitment, column, values = split_use.recruitment_of(task.get("representative"))
    put("representative", recruitment)
    if column is not None:
        put("representative_column", column)
        put("representative_values", values)
    # The opt-in to stop where anyone holds two labels is the command line's: kept from the experiment opened, and said.
    st.session_state[_opened_mixed_key(root)] = task.get("mixed_participants")
    # The design this tab composed last is not the one opened: Models waits until this tab has composed it again,
    # and says nothing of what it still needs until then.
    st.session_state[_design_key(root)] = None
    st.session_state[_missing_key(root)] = None
    # The stored step is forgotten, so the tab opens on its first step still to choose: on **Your study**, the end
    # view, where the experiment opened answers every step (``models_tab.load`` forgets the Models tab's own).
    st.session_state.pop(steps_ui.step_key(PREFIX, root), None)
    models_tab.load(root, name, experiment, clustering=clustering)


__all__ = ["Design", "chosen", "load", "missing", "open_recorded", "open_saved", "render", "render_missing",
           "render_summary"]
