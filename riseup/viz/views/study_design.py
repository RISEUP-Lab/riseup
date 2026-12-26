"""What the Study design tab says about a dataset's questions, and the words it says them in.

**It decides about the dataset; it never fits.** Study design asks, in the
order a study is designed: which analysis, then which labels, the windows a model reads (segmentation and
windowing), the level of the results, and how the dataset is used (its words are
:mod:`riseup.viz.views.split_use`'s); at its end, how many people hold more than one label among the
windows the study scores. The facts come from the library, through ``riseup.experiments`` (which
analyses this root supports, ``compose.analyses_for``; the people in several states, counted on the task's units by
``tasks.units.people_in_several_states``), and reach this module as plain data, since ``viz`` imports neither
``models``, ``analysis`` nor ``experiments`` (``tests/dashboard/test_import_purity.py``,
``tests/experiments/test_layering.py``). This module turns them into what the page lists and says:

- :func:`analysis_choices` -- one row per analysis the page lists (never one the library keeps to itself, status
  ``library``: self-supervised pre-training), in one of four states (:data:`AVAILABLE`, :data:`UNVALIDATED`,
  :data:`UNAVAILABLE`, :data:`PLANNED`), and the label files each may read; :func:`analysis_groups`, ①'s two
  groups, the analyses whose models learn from labels (:data:`LEARN_FROM_LABELS`) and those that learn without
  them; :func:`analysis_label`,
  :func:`analysis_caption` and :func:`state_words` -- each analysis's name, what it does, why it matters and its
  state on this dataset (for the ones the page does not run, :data:`COMMAND_LINE_WORDS` or :data:`PLANNED_WORDS`
  and nothing more), and :data:`NEEDS_WORDS`, what a waiting analysis needs, made in a pane
  below; :func:`not_ready_notice`, the box under an analysis picked that cannot run yet, only for a reason no pane
  below can fix; :func:`waiting_words`, why a label file of the right kind cannot be used yet, in the same words where a
  pane makes what it waits for; :func:`label_maker_open`, whether the labels pane opens its label maker (the
  dataset holds no label file the question can use); each choice's ``label_use``, how the analysis uses labels, said
  beneath what a label is;
- :func:`groups_from`, :func:`merge_options`, :func:`groups_form` and :data:`GROUPS_WORDS` -- the groups a
  classification tells apart (the task spec's ``classes``): the categories picked,
  each its own group named by its code, or several put together under a name; what is still missing, and why a
  group cannot be built. A clustering takes the same step in its own words, its results being clusters, never
  groups; :func:`category_words`, :func:`group_label` and :func:`groups_sentence` say them;
  :data:`CLUSTER_WHO_QUESTION` and :data:`CLUSTER_WHO_WORDS`, whose recordings a clustering puts in clusters, asked
  with nothing chosen; :func:`labels_missing`, what ② still needs; and :func:`number_label_words`, a regression's
  label file once chosen;
- :data:`SEGMENTATION_INTRO`, :data:`WINDOWS_SOURCE_WORDS` (with :data:`WINDOWS_SOURCE_CAPTIONS` and
  :data:`FEATURE_SET_EXPLAINED`) and the words beside them -- ③ segmentation and windowing:
  what windows are, where their settings come from (a feature set's, or set by
  hand), :func:`unit_of` (a feature set's four settings), :func:`feature_set_option` and
  :func:`feature_set_match_words` (which feature sets have the windows set by hand); :func:`windows_words` -- the
  windows in a sentence, and :func:`windows_facts`, that sentence followed by what the settings give on this
  dataset; :func:`sketch_caption` -- what the example sketch beside them shows
  (:mod:`riseup.viz.views.windowing_example`);
- ④ the level of the results: :func:`levels_offered`, per person, or per recording
  session where the label file is in session mode (no control that only makes sense with sessions on a root
  without them); :func:`level_heading`, :func:`level_intro`, :data:`LEVEL_QUESTION`, :data:`LEVEL_WORDS` and
  :func:`level_caption` say it, and :func:`single_level_words` states a level offered alone; :func:`label_facts`,
  what the label file holds per person and whose labels or groups differ, said before the choice; at the per-person
  level, :func:`person_level_refusal` and :func:`ways_out`, the refusal shown at once where ②'s groups put someone
  in two; and :func:`how_results_made`: how a result is made from its windows and how each person
  counts in fitting, stated, editable only in the saved spec (by field, :func:`fixed_field_words`, which the Models
  tab's table of the settings it does not ask reads);
- :func:`several_labels_words` and :func:`library_refusal_words` -- the check at the end of the page:
  the library's exact count before the run, or its refusal; :func:`results_count` and :func:`results_count_words`,
  how many results the study gives at its level, counted on its units; :data:`OPENED_REFUSE_WORDS`, what it says of
  a saved experiment opened here that asks to stop where anyone holds more than one label;
- :func:`missing_answers` and :func:`missing_words` -- what the study still needs, each answer with the pane it is
  given in (:class:`Missing`), said where the page's last line would be and, worded for
  it, on the Models tab; there too, :data:`UNSEEN_WORDS`, Study design's panes where the tab has not been drawn this
  session, and :data:`REFUSED_ON_MODELS`, where the library refused the study; :func:`pane_heading`, each
  pane's heading as the page draws it (:data:`PANE_NUMBERS`, :data:`PANE_TITLES`), the one definition both read;
- :func:`design_steps` and :func:`end_step` -- the six steps and the end view as the tab's step bar shows them
  (``viz.views.steps``): each step's short word (:data:`STEP_TITLES`), its state, read from :func:`missing_answers`
  and never decided anew, and its answer in a few words; ⑥ not needed where no label file is read
  (:data:`NO_LABELS_READ`);
- :func:`design_summary` -- the designed study, a line per pane, each labelled by name (:class:`DesignSummary`,
  :data:`SUMMARY_NAMES`, under :data:`SUMMARY_HEADING`), put together from the words each pane already says: drawn
  just above the page's last line, *The study is designed*, and at the top of the Models tab
  (a section that opens and closes, its lines named, never numbered).

Every count is exact: the app shows its user what it holds.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.viz.views import model as model_view
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import results as results_view
from riseup.viz.views import split_use
from riseup.viz.views import steps as steps_view

__all__ = [
    "END_DESIGNED",
    "END_WAITS",
    "GO_TO_LEVEL",
    "NO_LABELS_READ",
    "NO_LABELS_READ_REASON",
    "RECRUITMENT_TITLE",
    "STEP_TITLES",
    "STEP_WAITS_FOR_ANALYSIS",
    "STEP_WAITS_FOR_LABELS",
    "design_steps",
    "end_step",
    "AVAILABLE",
    "FEATURE_SET_EXPLAINED",
    "FEATURE_SET_INCOMPLETE_WORDS",
    "FEATURE_SET_LABEL",
    "FEATURE_SET_PLACEHOLDER",
    "FEATURE_SET_READ_WORDS",
    "NEEDS_DECISION",
    "NO_FEATURE_SET_WORDS",
    "NO_SET_MATCHES_WORDS",
    "REFUSED_SET_STEPS",
    "REFUSED_SET_WORDS",
    "SIGNALS_READ_WORDS",
    "SEGMENTATION_INTRO",
    "SEGMENTATION_LINK",
    "SEGMENTATION_PAGE",
    "SKETCH_CAPTION",
    "WINDOWS_BY_HAND",
    "WINDOWS_FROM_SET",
    "WINDOWS_SOURCE_LABEL",
    "WINDOWS_SOURCE_CAPTIONS",
    "WINDOWS_SOURCE_WORDS",
    "ANALYSIS_GROUP_HEADINGS",
    "ANALYSIS_ONE_CHOICE_WORDS",
    "AnalysisChoice",
    "AnalysisGroup",
    "BLOCKS_AFTER",
    "BLOCKS_WORDS",
    "CLUSTER_WORDS",
    "CLUSTER_EVERYONE",
    "CLUSTER_STATES",
    "CLUSTER_WHO_HELP",
    "CLUSTER_WHO_MISSING",
    "CLUSTER_WHO_QUESTION",
    "CLUSTER_WHO_WORDS",
    "CURATED_LABELS_LINK",
    "DesignSummary",
    "MISSING_LEAD",
    "MISSING_LEAD_ON_MODELS",
    "MISSING_WORDS",
    "Missing",
    "HIGH_SCORE_WORDS",
    "NUMBER_LABEL_WORDS",
    "PANE_NUMBERS",
    "PANE_TITLES",
    "REFUSED_ON_MODELS",
    "UNSEEN_WORDS",
    "SUMMARY_HEADING",
    "SUMMARY_NAMES",
    "design_summary",
    "CURATED_LABELS_PAGE",
    "GROUPS_WORDS",
    "Groups",
    "HOW_RESULTS_LABEL",
    "LABEL_FILE_HELP",
    "LABEL_FILE_PLACEHOLDER",
    "LEVEL_QUESTION",
    "LEVEL_WORDS",
    "LABEL_FILE_MISSING",
    "LabelFacts",
    "NEEDS_WORDS",
    "NOBODY_SEVERAL_WORDS",
    "EVERYONE_CLUSTERS_WORDS",
    "DESCRIBE_READY_WORDS",
    "NO_LEVEL_WORDS",
    "OPENED_REFUSE",
    "OPENED_REFUSE_WORDS",
    "PLANNED",
    "COMMAND_LINE_WORDS",
    "PLANNED_ICON",
    "PLANNED_WORDS",
    "READY_WORDS",
    "TOGETHER_WORDS",
    "SESSIONS_COUNT_WORDS",
    "UNAVAILABLE",
    "UNITS_WORDS",
    "UNVALIDATED",
    "WEIGHTING_WORDS",
    "analysis_caption",
    "LEARN_FROM_LABELS",
    "WITHOUT_LABELS_CAPTION",
    "analysis_choices",
    "analysis_groups",
    "analysis_label",
    "category_words",
    "group_label",
    "groups_form",
    "groups_from",
    "groups_sentence",
    "how_results_made",
    "label_facts",
    "label_maker_open",
    "level_caption",
    "level_heading",
    "level_intro",
    "levels_offered",
    "library_refusal_words",
    "merge_options",
    "not_ready_notice",
    "not_ready_words",
    "number_label_words",
    "person_level_refusal",
    "labels_missing",
    "missing_answers",
    "missing_words",
    "pane_heading",
    "pane_title",
    "results_count",
    "results_count_words",
    "several_labels_words",
    "single_level_words",
    "state_words",
    "waiting_words",
    "ways_out",
    "feature_set_match_words",
    "feature_set_option",
    "refused_mark",
    "refused_set_words",
    "opened_feature_set",
    "fixed_field_words",
    "sketch_caption",
    "unit_of",
    "window_settings_words",
    "windows_facts",
    "windows_words",
]

#: The label file selector's words (Study design ②, a classification's, a regression's and a clustering's alike):
#: its placeholder, and its tooltip saying what a label file holds and the two ways to get one.
LABEL_FILE_PLACEHOLDER: str = "Choose the label file your analysis uses"
LABEL_FILE_HELP: str = ("A label file holds one label (e.g. diagnosis) for every person or recording session in the "
                        "dataset: a row per recording session, or per period of dates. Get one by making it from a "
                        "column of the participants file, or by using your own file (below).")

#: An analysis this root can run, with a label file that validates it.
AVAILABLE: str = "available"
#: An analysis this root can run, but no label file on it can validate the result (a clustering of everyone).
UNVALIDATED: str = "unvalidated"
#: An analysis the dashboard runs, which this root cannot yet: its reason names the one thing that would let it.
UNAVAILABLE: str = "unavailable"
#: An analysis the dashboard does not run.
PLANNED: str = "planned"

#: The label for an analysis the dashboard does not run, by whether the library runs it: one built and run from a
#: terminal (status ``command_line``), and one not built (status ``planned``). Not clickable, no date, no command.
COMMAND_LINE_WORDS: str = "Runs from a terminal, under development."
PLANNED_WORDS: str = "Not built."

#: The icon an analysis the dashboard does not run is listed with (a Material Symbol, in Streamlit's Markdown).
PLANNED_ICON: str = ":material/construction:"

#: What the page says of an analysis this dataset can run.
READY_WORDS: str = "Ready on this dataset."

#: What a waiting analysis needs, in the page's words, by ``tasks.support.ANALYSIS_NEEDS`` (``check_analyses``'
#: ``needs``; ``tests/viz/test_study_design_view.py`` holds the keys equal): the pane that makes it is named by its
#: number on the Study design tab.
NEEDS_WORDS: dict[str, str] = {
    "state_labels": "Needs a label file of categories: make one in ②.",
    "value_labels": "Needs a label file of numbers: make one in ②.",
    "split": "Needs a split: make one in ⑤.",
}

#: What ① says of an analysis waiting only for a split that Describe does not need (:func:`ready_to_describe`).
DESCRIBE_READY_WORDS: str = "Ready on this dataset to describe everyone. To hold people out, make a split in ⑤."

#: The statuses of ``models.tasks.analyses.STATUSES``, as the page reads them: run here; run from a terminal, under
#: development; and kept in the library, never listed (``tests/viz/test_study_design_view.py`` builds its
#: frame from the library's own statuses).
_DASHBOARD, _COMMAND_LINE, _LIBRARY = "dashboard", "command_line", "library"


@dataclasses.dataclass(frozen=True)
class AnalysisChoice:
    """One analysis as the page lists it.

    Attributes
    ----------
    key, name, asks : str
        The analysis's key, its name and what it does (``models.tasks.analyses.ANALYSES``; ``asks`` is that
        entry's field of the same name).
    why : str or None
        Why it matters (the entry's ``why``, a column of the frame), where the frame gives it.
    state : str
        :data:`AVAILABLE`, :data:`UNVALIDATED`, :data:`UNAVAILABLE` or :data:`PLANNED`.
    reason : str or None
        Why it is not available: the one thing that would make it so, in the library's words.
    needs : str or None
        What it waits for where a pane below can make it (``tasks.support.ANALYSIS_NEEDS``, a key of
        :data:`NEEDS_WORDS`), else ``None``.
    labellings : tuple of str
        The label files of the kind it reads as its target (so each would validate it), in the root's order,
        whether or not the root can run it on them yet.
    waiting : dict
        The reason each of those label files cannot be used yet (``{labelling: reason}``; a split to draw, say), in
        the library's words; :func:`waiting_words` says it on the page.
    waiting_needs : dict
        What each of them waits for where a pane below can make it (``{labelling: needs}``, a key of
        :data:`NEEDS_WORDS`, or ``None``).
    unlabelled : bool
        Whether it runs here with no label file (a clustering of everyone), unvalidated.
    docs : str or None
        The docs page introducing it; ``None`` where the documentation has none.
    command_line : bool
        Whether it runs from a terminal today (a :data:`PLANNED` analysis; the page says
        :data:`COMMAND_LINE_WORDS` of it).
    label_use : str or None
        How it uses labels, in a sentence (the entry's ``label_use``, a column of the frame): the labels pane says it
        beneath what a label is.
    question : str or None
        Its task spec's question (``spec.QUESTIONS``); ``None`` where no task spec runs it.
    task_kinds : tuple of str
        The task kinds its specs make (``models.schema.TASK_KINDS``' words).
    """

    key: str
    name: str
    asks: str
    state: str
    reason: str | None
    labellings: tuple[str, ...]
    docs: str | None
    command_line: bool
    waiting: dict = dataclasses.field(default_factory=dict)
    unlabelled: bool = False
    question: str | None = None
    task_kinds: tuple[str, ...] = ()
    why: str | None = None
    needs: str | None = None
    waiting_needs: dict = dataclasses.field(default_factory=dict)
    label_use: str | None = None

    @property
    def selectable(self) -> bool:
        """Whether the reader can pick it: the dashboard runs it, here or once what it needs is made below."""
        return self.state != PLANNED


def _text(value: t.Any) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return str(value)


def analysis_choices(frame: pd.DataFrame) -> tuple[AnalysisChoice, ...]:
    """Each analysis of ``compose.analyses_for``'s frame as the page lists it, in the frame's order. **Pure.**

    An analysis whose status is ``library`` (self-supervised pre-training: in the library and its documentation, never
    on the page) is left out; the library's report keeps its row.

    ``frame`` holds one row per (analysis, label file) with ``analysis``, ``labelling``, ``supported``,
    ``validated``, ``reason``, ``needs`` (``tasks.support.check_analyses``) and the analysis's ``name``, ``asks``,
    ``why``, ``status``, ``docs`` and ``label_use`` (``compose.ANALYSIS_WORD_COLUMNS``). A row is ``validated`` when
    its label file is of the kind the analysis reads as its target. An analysis is :data:`AVAILABLE` where such a row is
    supported, :data:`UNVALIDATED` where only its unlabelled row is (a clustering of everyone), :data:`UNAVAILABLE`
    otherwise, and :data:`PLANNED` when the dashboard does not run it. An unavailable one takes the reason and
    ``needs`` of its first row waiting for something a pane below can make (``needs`` set), else of its first row
    with a reason.
    """
    out = []
    for key in dict.fromkeys(frame["analysis"].astype(str)):
        rows = frame.loc[frame["analysis"].astype(str) == key]
        first = rows.iloc[0]
        status = str(first["status"])
        if status == _LIBRARY:
            continue
        supported = rows["supported"].fillna(False).astype(bool).to_numpy()
        validated = rows["validated"].fillna(False).astype(bool).to_numpy()
        named = rows["labelling"].notna().to_numpy()
        labellings = tuple(str(x) for x in rows.loc[validated & named, "labelling"])
        held = list(rows.loc[validated & named & ~supported].itertuples(index=False))
        waiting = {str(r.labelling): _text(r.reason) or "" for r in held}
        waiting_needs = {str(r.labelling): _text(getattr(r, "needs", None)) for r in held}
        unlabelled = bool((supported & ~named).any())
        needs: str | None = None
        if status != _DASHBOARD:
            state, reason = PLANNED, None
        elif (supported & validated & named).any():
            state, reason = AVAILABLE, None
        elif unlabelled:
            state, reason = UNVALIDATED, None
        else:
            waits = [(_text(r.reason), _text(getattr(r, "needs", None))) for r in rows.itertuples(index=False)]
            waits = [w for w in waits if w[1]] + [w for w in waits if w[0] and not w[1]]
            state = UNAVAILABLE
            reason, needs = waits[0] if waits else (None, None)
        out.append(AnalysisChoice(key=key, name=str(first["name"]), asks=str(first["asks"]), state=state,
                                  reason=reason, labellings=labellings, docs=_text(first.get("docs")),
                                  command_line=status == _COMMAND_LINE, waiting=waiting, unlabelled=unlabelled,
                                  question=_text(first.get("question")),
                                  task_kinds=tuple(first.get("task_kinds") or ()),
                                  why=_text(first.get("why")), needs=needs, waiting_needs=waiting_needs,
                                  label_use=_text(first.get("label_use"))))
    return tuple(out)


def waiting_words(choice: AnalysisChoice, labelling: str) -> str:
    """Why the label file ``labelling`` cannot be used yet for ``choice``, as ② says it. **Pure.**

    The page's words (:data:`NEEDS_WORDS`) where what it waits for is one thing a pane below makes (its row's
    ``needs``: a split); the library's reason otherwise, as the last resort. No other reason a label file of the
    right kind waits for is a named constant the page could key on (``tasks.support``'s reasons for a coverage table,
    an events labelling or too few states are composed where they are raised).
    """
    needs = choice.waiting_needs.get(labelling)
    if needs in NEEDS_WORDS:
        return f"`{labelling}` cannot be used yet. {NEEDS_WORDS[needs]}"
    reason = (choice.waiting.get(labelling) or "").rstrip(".")
    return f"`{labelling}` cannot be used yet" + (f": {reason}." if reason else ".")


def label_maker_open(choice: AnalysisChoice, files: t.Sequence[model_view.LabelFile]) -> bool:
    """Whether ② shows the label maker in the open, rather than in its expander. **Pure.**

    In the open where the dataset holds no label file the question can use: none readable of the kind it reads as
    its target (categories for a classification, numbers for a regression: the choice's ``labellings``, from
    ``check_analyses``' ``validated``), since then the next step is to make one. A clustering needs no label file,
    so it opens the maker only where the dataset holds none at all. ``files`` are ``model_view.label_files``',
    a file that cannot be read included.
    """
    if choice.question == "clustering":
        return not files
    return not any(f.problem is None and f.name in choice.labellings for f in files)


def ready_to_describe(choice: AnalysisChoice, protocols: t.Iterable[str], summaries: t.Iterable[t.Any]) -> bool:
    """Whether an analysis waiting for a split runs here anyway, under Describe. **Pure.**

    ``tasks.support.check_analyses`` reads no design, so it reports a clustering on a dataset with no usable split as
    waiting for one (its ``needs``, ``"split"``). Yet Describe needs none on a dataset holding no frozen split: the
    task's ``split`` is null and everyone with recordings is put in clusters (``split_use.needs_split``). So an
    unavailable analysis whose one need is a split is ready to describe where its preset offers Describe
    (``protocols``, ``Preset.protocols``) and the dataset's splits (``summaries``, ``model.SplitSummary``) need none.
    """
    return (choice.state == UNAVAILABLE and choice.needs == "split"
            and split_use.DESCRIBE in split_use.designs_offered(protocols)
            and not split_use.needs_split(list(summaries), split_use.DESCRIPTIVE))


def state_words(choice: AnalysisChoice, *, describe_ready: bool = False) -> str:
    """An analysis's state on this dataset, in words: what the page says beneath it. **Pure.**

    Ready (a clustering of everyone too: the outcome pane says nothing validates it); ready to describe everyone
    where only the held-out designs wait for a split (``describe_ready``, :func:`ready_to_describe`:
    :data:`DESCRIBE_READY_WORDS`); what it needs, where a pane below makes it (:data:`NEEDS_WORDS`); the library's
    reason otherwise; or, for one the dashboard does not run, :data:`COMMAND_LINE_WORDS` (run from a terminal) or
    :data:`PLANNED_WORDS`, in bold.
    """
    if choice.state in (AVAILABLE, UNVALIDATED):
        return READY_WORDS
    if describe_ready:
        return DESCRIBE_READY_WORDS
    if choice.state == UNAVAILABLE:
        if choice.needs in NEEDS_WORDS:
            return NEEDS_WORDS[choice.needs]
        return "Not ready on this dataset" + (f": {choice.reason.rstrip('.')}." if choice.reason else ".")
    return f"**{COMMAND_LINE_WORDS if choice.command_line else PLANNED_WORDS}**"


def analysis_label(choice: AnalysisChoice) -> str:
    """An analysis's name and what it does, as one Markdown line: ``**Classification.** Map wearable ...``. **Pure.**"""
    return f"**{choice.name}.** {choice.asks}"


def analysis_caption(choice: AnalysisChoice, *, describe_ready: bool = False) -> str:
    """What the page says beneath an analysis: why it matters, then its state on this dataset (:func:`state_words`).
    **Pure.**"""
    words = state_words(choice, describe_ready=describe_ready)
    return f"Why it matters: {choice.why}  \n{words}" if choice.why else words


#: The analyses whose models learn from labels; every other one learns without them. ①
#: lists them in two groups, so a reader sees first whether an analysis needs labels to learn. A test holds every
#: analysis that predicts a label (``models.tasks.analyses``, question ``prediction``) to this list.
LEARN_FROM_LABELS: tuple[str, ...] = ("classification", "regression", "ranking")

#: Said under ①'s heading: the two lists are one choice, and choosing in one clears the other (the page's radios).
ANALYSIS_ONE_CHOICE_WORDS: str = "Choose one analysis: choosing in either list clears the other."

#: ①'s two headings, by whether the group's models learn from labels.
ANALYSIS_GROUP_HEADINGS: dict[bool, str] = {True: "Models that learn from labels",
                                            False: "Models that learn without labels"}

#: Said under the heading of the analyses that learn without labels: labels may still choose or judge.
WITHOUT_LABELS_CAPTION: str = ("Labels never guide these models, but they may choose whom a model sees (normative "
                               "modelling's reference group, such as healthy controls) or judge what it finds (the "
                               "episodes a novelty detector should flag, the categories clusters are compared with).")


@dataclasses.dataclass(frozen=True)
class AnalysisGroup:
    """One of ①'s two groups: its heading, what is said under it, and its analyses, those the dashboard runs first."""

    learns_from_labels: bool
    heading: str
    caption: str | None
    choices: tuple[AnalysisChoice, ...]


def analysis_groups(choices: t.Sequence[AnalysisChoice]) -> tuple[AnalysisGroup, ...]:
    """①'s analyses in two groups, those that learn from labels (:data:`LEARN_FROM_LABELS`) and those that learn
    without them; within each, the ones the dashboard runs before the planned ones, each in ``choices``' order. A
    group with no analysis is left out. **Pure.**"""
    groups = []
    for learns in (True, False):
        members = sorted((c for c in choices if (c.key in LEARN_FROM_LABELS) is learns),
                         key=lambda c: not c.selectable)
        if members:
            groups.append(AnalysisGroup(learns_from_labels=learns, heading=ANALYSIS_GROUP_HEADINGS[learns],
                                        caption=None if learns else WITHOUT_LABELS_CAPTION, choices=tuple(members)))
    return tuple(groups)


def not_ready_words(choice: AnalysisChoice) -> str:
    """What the page says when an analysis that cannot run yet is picked: its state line, after its name. **Pure.**"""
    return f"{choice.name} cannot run here yet. {state_words(choice)}"


def not_ready_notice(choice: AnalysisChoice, *, describe_ready: bool = False) -> str | None:
    """The box ① shows under an analysis picked that cannot run yet (:func:`not_ready_words`), or ``None``. **Pure.**

    ``None`` where it runs here (ready, or ready to describe everyone: ``describe_ready``), and where what it waits
    for is made in a pane below (its ``needs``, a key of :data:`NEEDS_WORDS`): its caption in the list already says
    so, and the pane says it again where the thing is made. The box stays for a reason no pane
    can fix, said in RISE UP's own words.
    """
    if choice.state != UNAVAILABLE or describe_ready or choice.needs in NEEDS_WORDS:
        return None
    return not_ready_words(choice)


# --- the groups a classification tells apart ------------------------------------------------------

#: The groups step's words, by analysis: a classification's groups (what the model tells apart), and a clustering's
#: categories put together (what its clusters are compared with, never "groups": the clusters are its results).
#: The task spec is the same either way: ``classes`` (a group's name to its categories) and ``positive_class``.
GROUPS_WORDS: dict[str, dict[str, str]] = {
    "classification": {
        "pick": "Which categories should the model tell apart?",
        "pick_note": ("Each category picked is its own group. A category not picked is left out of the question, "
                      "never counted as another group."),
        "merge": "Put categories together (optional)",
        "merge_note": ("Name a group and pick the categories it gathers, e.g. *patients* = bipolar disorder and "
                       "depression. A category belongs to one group at most; each category picked and put together "
                       "nowhere stays a group of its own."),
        "merge_name": "Name of the group",
        "merge_categories": "The categories it gathers",
        "add": "Put more categories together",
        "positive": "Which group should a high score point to?",
        "positive_help": ("The model scores each person, or recording session: a high score says they are likely "
                          "in this group, and the scores are read that way."),
        "summary": "The groups the model tells apart: {built}.",
        "missing_pick": "the categories to tell apart",
        "missing_two": "two groups or more",
        "missing_positive": "which group a high score points to",
        "missing_fix": "a fix to the groups above",
        "missing_name": "a name for {categories} put together",
        "missing_categories": "the categories {name} gathers",
        "bad_name": "{name} cannot name a group: a name holds only letters, digits, '.', '_' or '-'.",
        "twice": "{category} is put together twice ({first} and {second}): a category belongs to one group at most.",
        "clash": "The name {name} is used twice: each group needs a name of its own.",
        "no_name": "{category} holds no character a name may take: put it together under a name.",
    },
    "clustering": {
        "pick": "Which categories should the clusters be compared with?",
        "pick_note": ("Only the people holding a category picked are put into clusters, and the clusters are "
                      "compared with each category picked. A category not picked is left out."),
        "merge": "Put categories together (optional)",
        "merge_note": ("Name them and pick the categories, e.g. *patients* = bipolar disorder and depression: the "
                       "clusters are then compared with them as one. A category can be put together once only."),
        "merge_name": "Name",
        "merge_categories": "The categories put together",
        "add": "Put more categories together",
        "positive": "Which one should a high score point to?",
        "positive_help": ("The cluster holding the largest share of it is found on the model-selection set, and "
                          "that cluster's score is read as a score for it."),
        "summary": "The clusters are compared with: {built}.",
        "missing_pick": "the categories to compare the clusters with",
        "missing_two": "two categories or more, once put together",
        "missing_positive": "which one a high score points to",
        "missing_fix": "a fix to the categories put together above",
        "missing_name": "a name for {categories} put together",
        "missing_categories": "the categories {name} gathers",
        "bad_name": "{name} cannot be a name: a name holds only letters, digits, '.', '_' or '-'.",
        "twice": ("{category} is put together twice ({first} and {second}): a category can be put together once "
                  "only."),
        "clash": "The name {name} is used twice: each needs a name of its own.",
        "no_name": "{category} holds no character a name may take: put it together under a name.",
    },
}


@dataclasses.dataclass(frozen=True)
class Groups:
    """The groups built from the step's choices.

    Attributes
    ----------
    classes : dict
        Each group's name and its categories, in the label file's order (the task spec's ``classes``).
    positive : str or None
        The group a high score points to, kept only where there are exactly two groups and it is one of them.
    missing : tuple of str
        What is still to choose, in the page's words, in the order it is chosen.
    problems : tuple of str
        Why a group cannot be built as chosen, in the page's words; any one adds a fix to ``missing``.
    """

    classes: dict[str, tuple[str, ...]]
    positive: str | None
    missing: tuple[str, ...]
    problems: tuple[str, ...]


def _and(items: t.Sequence[str]) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def groups_from(categories: t.Sequence[str], picked: t.Iterable[str],
                merges: t.Sequence[tuple[str, t.Sequence[str]]], *, positive: str | None = None,
                clustering: bool = False) -> Groups:
    """The groups a question tells apart, from the categories picked and those put together. **Pure.**

    ``categories`` are the label file's, in its order; ``picked`` those picked (any other is left out of the
    question, never counted as another group); ``merges`` each ``(name, categories)`` put together, a row with
    neither being no row. The groups are those put together, each under its name, and every other category picked on
    its own, named by its code (:func:`model_view.name_from`, so a code with a space still names one), in the order of
    their first category in the file. A name outside ``schema.ID_PATTERN``, a category put together twice and a name
    used twice are problems; a row with categories and no name, or a name and no categories, is still to choose. With
    neither, two groups or more are needed, and with exactly two, which one a high score points to (``positive``,
    kept only when it names one of them). ``clustering`` says it in a clustering's words (:data:`GROUPS_WORDS`).
    """
    words = GROUPS_WORDS["clustering" if clustering else "classification"]
    order = {c: i for i, c in enumerate(categories)}
    wanted = set(picked)
    chosen = [c for c in categories if c in wanted]
    if not chosen:
        return Groups(classes={}, positive=None, missing=(words["missing_pick"],), problems=())
    missing: list[str] = []
    problems: list[str] = []
    groups: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    held: set[str] = set()
    pending = 0
    for name, gathered in merges:
        name = (name or "").strip()
        within = set(gathered or ())
        cats = [c for c in chosen if c in within]
        if not name and not cats:
            continue
        held.update(cats)
        if not cats:
            missing.append(words["missing_categories"].format(name=name))
            continue
        if not name:
            missing.append(words["missing_name"].format(categories=_and(cats)))
            pending += 1
            continue
        if not schema.ID_PATTERN.fullmatch(name):
            problems.append(words["bad_name"].format(name=repr(name)))
            continue
        for c in cats:
            if c in owner:
                problems.append(words["twice"].format(category=repr(c), first=repr(owner[c]), second=repr(name)))
        if name in groups:
            problems.append(words["clash"].format(name=repr(name)))
            continue
        groups[name] = [c for c in cats if c not in owner]
        owner.update({c: name for c in cats if c not in owner})
    for c in chosen:
        if c in held:
            continue
        name = model_view.name_from(c)
        if not name:
            problems.append(words["no_name"].format(category=repr(c)))
        elif name in groups:
            problems.append(words["clash"].format(name=repr(name)))
        else:
            groups[name] = [c]
    classes = {name: tuple(cats) for name, cats in
               sorted(((n, cs) for n, cs in groups.items() if cs), key=lambda item: min(order[c] for c in item[1]))}
    if problems:
        missing.append(words["missing_fix"])
    kept = None
    if not missing:
        if len(classes) + pending < 2:
            missing.append(words["missing_two"])
        elif len(classes) == 2:
            if positive in classes:
                kept = positive
            else:
                missing.append(words["missing_positive"])
    return Groups(classes=classes, positive=kept, missing=tuple(missing), problems=tuple(problems))


def merge_options(picked: t.Sequence[str], merges: t.Sequence[tuple[str, t.Sequence[str]]], row: int) -> list[str]:
    """The categories row ``row`` may put together: those picked that no other row holds, in ``picked``'s order.
    **Pure.** So a category belongs to one group at most by construction."""
    others = {c for i, (_, cats) in enumerate(merges) if i != row for c in (cats or ())}
    return [c for c in picked if c not in others]


def groups_form(classes: t.Mapping[str, t.Sequence[str]]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """A task spec's ``classes`` as the step's choices: the categories picked and those put together. **Pure.**

    A class of one category named by its code (:func:`model_view.name_from`) needs no row; any other is a row put
    together under its name. :func:`groups_from` builds the same classes back.
    """
    picked = [c for states in classes.values() for c in states]
    merges = [(str(name), list(states)) for name, states in classes.items()
              if not (len(states) == 1 and model_view.name_from(states[0]) == name)]
    return picked, merges


def category_words(state: model_view.LabelState) -> str:
    """A category as the step offers it: ``bd: bipolar disorder, 23 people``, or ``hc (1 person)``. **Pure.**"""
    people = f"{state.n_participants:,} {'person' if state.n_participants == 1 else 'people'}"
    return f"{state.state}: {state.description}, {people}" if state.description else f"{state.state} ({people})"


def group_label(name: str, categories: t.Sequence[str]) -> str:
    """A group as a picker lists it: its name, and its categories where they are not just its name. **Pure.**"""
    return name if tuple(categories) == (name,) else f"{name} ({', '.join(categories)})"


def groups_sentence(classes: t.Mapping[str, t.Sequence[str]]) -> str:
    """The groups built, in Markdown: ``**patients** (bd, mdd) and **hc**``. **Pure.**"""
    return _and([f"**{name}**" + ("" if tuple(cats) == (name,) else f" ({', '.join(cats)})")
                 for name, cats in classes.items()])


# --- ④ the level of the results --------------------------------------------------------------------------

#: The two levels a result may describe, in the radio's words: Results' nouns (``viz.views.results.LEVEL_WORDS``, the
#: one map), so a level is called the same on both tabs. A session is a *recording session*, never a *visit*: the
#: occasion level is the visit, and a cohort's sessions need not be visits (an EmbracePlus deployment).
LEVEL_WORDS: dict[str, str] = {level: f"Per {results_view.LEVEL_WORDS[level]}" for level in ("participant", "session")}

#: The question ④ asks when both levels are offered.
LEVEL_QUESTION: str = "Should results be per person or per recording session?"

#: Said, as an information box, when no level can be offered (a number on a label file of periods of dates).
NO_LEVEL_WORDS: str = ("No result can be placed here yet: a number describes a recording session, and this label "
                       "file's labels cover periods of dates.")


def levels_offered(levels: t.Iterable[str], *, label_mode: str | None, has_sessions: bool) -> list[str]:
    """The levels the page offers, of those the task allows (``compose.LEVELS``), in their order. **Pure.**

    Per recording session only where a result can be placed on one: the label file is in session mode, or, with
    no label file (a clustering of everyone), the dataset knows its sessions. A root without sessions (All of Us) is
    never asked about them.
    """
    out = []
    for level in levels:
        if level == "session" and not (label_mode == "session" if label_mode is not None else has_sessions):
            continue
        out.append(level)
    return out


def level_heading(levels: t.Sequence[str]) -> str:
    """④'s heading, from the levels offered (:func:`levels_offered`); the page puts its number before it. **Pure.**"""
    offered = set(levels)
    if offered >= {"participant", "session"}:
        return "Person-level or session-level results"
    if offered == {"participant"}:
        return "Person-level results"
    if offered == {"session"}:
        return "Session-level results"
    return "Level of the results"


def _judged(clustering: bool) -> str:
    """How a result meets its label: a clustering's is compared with it, the others' judged against it."""
    return "compared with" if clustering else "judged against"


def level_intro(*, clustering: bool, labelled: bool, label_mode: str | None, levels: t.Sequence[str]) -> str:
    """④'s introduction, always shown: what a result is made of and what it is held against. **Pure.**

    ``labelled`` says whether a label file is read (a clustering of everyone reads none), ``label_mode`` is its mode
    (``"session"`` or ``"span"``, periods of dates) and ``levels`` the levels offered. A classification or regression
    whose label file is still to choose is introduced by the levels the dataset allows: by recording session where
    it offers both, by periods of dates where it offers a person only (as a dataset without sessions, All of Us,
    holds its labels); the introduction follows the label file once one is chosen.
    """
    if clustering and not labelled:
        if "session" in levels:
            return ("Models read windows. A person's windows, or a recording session's, are combined into one "
                    "result: the cluster they are put in.")
        return "Models read windows. A person's windows are combined into one result: the cluster they are put in."
    mode = label_mode or ("session" if "session" in levels else "span")
    judged = _judged(clustering)
    if mode == "span":
        return ("Labels cover periods of dates, but models score windows. Each window takes the label of the days it "
                "covers (a window across a change of label takes none), and a model's window scores are combined "
                f"into one result per person. These results are {judged} the labels, never single windows.")
    if set(levels) >= {"participant", "session"}:
        per = "per person or per recording session"
    elif "session" in levels:
        per = "per recording session"
    else:
        per = "per person"
    return ("Labels describe recording sessions, but models score windows. Each window takes the label of its "
            f"session, and a model's window scores are combined into one result {per}. These results are {judged} "
            "the labels, never single windows.")


#: Said beneath the per-session level: a person's recordings stay together in the split (it is drawn per person,
#: ``splits.draw_split``), so the people a model is evaluated on are never people it learnt from.
TOGETHER_WORDS: str = ("A person's recordings always stay together in the split, so no model is evaluated on someone "
                       "it learnt from.")

#: Said of results per session that are scored against labels: a person's sessions are several cases in a score's
#: point estimate, and the interval resamples people (``analysis.bootstrap``: the cluster is the participant at every
#: level), so it allows for that.
SESSIONS_COUNT_WORDS: str = ("A person with several sessions counts once per session in the results. Each score's "
                             "interval resamples people, not sessions, so it allows for this.")


def level_caption(level: str, *, clustering: bool, labelled: bool) -> str:
    """What the radio says beneath a level, when both are offered. **Pure.**"""
    split = TOGETHER_WORDS
    if clustering and not labelled:
        if level == "participant":
            return "All of a person's windows give one result: the cluster they are put in."
        return f"Each recording session gives its own result: the cluster it is put in. {split}"
    judged = _judged(clustering)
    if level == "participant":
        return (f"All of a person's windows give one result, {judged} their label. Each person must hold one label "
                "throughout.")
    return f"Each recording session gives its own result, {judged} its own label. {split} {SESSIONS_COUNT_WORDS}"


def single_level_words(level: str | None, *, label_mode: str | None) -> str:
    """What ④ states when one level, or none, is offered, so nothing is asked. **Pure.**

    ``level`` is the one offered (``None``: none, said as :data:`NO_LEVEL_WORDS`); ``label_mode`` the label file's
    mode, ``None`` where none is read.
    """
    if level is None:
        return NO_LEVEL_WORDS
    if level == "session":
        if label_mode is None:
            return ("Each result describes one recording session: a regression's label is a number per recording "
                    f"session, so its results are per session too. {SESSIONS_COUNT_WORDS}")
        return ("Each result describes one recording session: a number in this label file describes one session. "
                f"{SESSIONS_COUNT_WORDS}")
    if label_mode == "span":
        return ("Each result describes one person: this label file's labels cover periods of dates, not recording "
                "sessions.")
    return "Each result describes one person: this dataset's recordings are not divided into sessions."


def _n(n: int, one: str, many: str) -> str:
    return f"1 {one}" if int(n) == 1 else f"{int(n):,} {many}"


def _have(n: int) -> str:
    return "has" if int(n) == 1 else "have"


def _whose(n: int, noun: str, verb: str) -> str:
    """``Nobody's categories differ``, ``1 person's categories differ``, ``3 people's categories differ``."""
    who = "Nobody's" if n == 0 else "1 person's" if n == 1 else f"{n:,} people's"
    return f"{who} {noun} {verb}"


@dataclasses.dataclass(frozen=True)
class LabelFacts:
    """What ④ says of a label file before the level is chosen, and what its refusal box needs.

    Attributes
    ----------
    words : str
        The facts line, in Markdown.
    n_differ : int
        The people whose categories (or numbers) differ between their rows.
    n_groups_differ : int
        The people whose groups from ② differ between their rows; 0 while ② has no groups.
    example : tuple or None
        The first of them by id, with their groups sorted: ``(participant_id, (group, ...))``; ``None`` when nobody.
    """

    words: str
    n_differ: int
    n_groups_differ: int
    example: tuple[str, tuple[str, ...]] | None


def label_facts(rows: pd.DataFrame, *, name: str, mode: str, numbers: bool,
                classes: t.Mapping[str, t.Sequence[str]] | None = None) -> LabelFacts:
    """The facts line of ④: what the label file holds per person, and whose labels differ, at once. **Pure.**

    ``rows`` are the label file's rows as the outcome gate reads them (``cohort_labels.read_rows``); ``mode`` is
    ``"session"`` (a row per recording session, counted once per ``(participant_id, session_id)``) or ``"span"`` (a
    row per period of dates); ``numbers`` says the file holds ``label_value``, else ``label_state``. ``classes`` are
    ②'s groups (a group's name to its categories): each category maps to its group, a category in no group is left
    out (it is not in the analysis), and a person's groups differ when their rows left hold more than one.

    This describes the file as written. Who holds more than one label among the windows a study scores is counted
    by the library on the study's own units once it is composed (``tasks.units.people_in_several_states``, the
    check at the end of the page): a session with no window is in the file and not in the study.
    """
    pid = rows[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy()
    if mode == "session":
        keys = pd.DataFrame({"p": pid, "s": rows[schema.SESSION_COLUMN].astype(str).to_numpy()}).drop_duplicates()
        per_person = keys.groupby("p").size()
        n_rows = len(keys)
    else:
        per_person = pd.Series(pid).value_counts()
        n_rows = len(rows)
    n_people = int(len(per_person))
    one, more = int((per_person == 1).sum()), int((per_person > 1).sum())
    column = schema.LABEL_VALUE_COLUMN if numbers else schema.LABEL_STATE_COLUMN
    values = rows[column] if numbers else rows[column].astype(str)
    held = pd.Series(values.to_numpy()).groupby(pid).nunique(dropna=True)
    n_differ = int((held > 1).sum())
    what = "numbers" if numbers else "categories"
    if mode == "session":
        words = (f"`{name}` labels {_n(n_rows, 'recording session', 'recording sessions')} of "
                 f"{_n(n_people, 'person', 'people')}: {one:,} {_have(one)} one session, {more:,} {_have(more)} more. "
                 f"{_whose(n_differ, what, 'differ')} between their sessions.")
    else:
        words = (f"`{name}` labels {_n(n_rows, 'period of dates', 'periods of dates')} of "
                 f"{_n(n_people, 'person', 'people')}: {one:,} {_have(one)} one period, {more:,} {_have(more)} more. "
                 f"{_whose(n_differ, what, 'change')} over their recording.")
    n_groups, example = 0, None
    if classes and not numbers:
        group_of = {str(c): str(g) for g, cats in classes.items() for c in cats}
        mapped = pd.Series(values.map(group_of).to_numpy(), index=pid).dropna()
        groups = mapped.groupby(level=0).agg(lambda v: tuple(sorted(set(v))))
        varying = groups[groups.map(len) > 1].sort_index()
        n_groups = int(len(varying))
        if n_groups:
            example = (str(varying.index[0]), tuple(varying.iloc[0]))
        verb = "differ" if mode == "session" else "change"
        noun, verb = ("groups", verb) if n_groups > 1 else ("group", f"{verb}s")
        said = _whose(n_groups, noun, verb)
        words += f" With your groups from ②, {said[:1].lower()}{said[1:]}"
        # The people whose categories differ inside the groups are pooled into one group: say so.
        cats = pd.Series(values.to_numpy(), index=pid)
        in_group = cats.map(group_of).notna().to_numpy()
        pooled = int((cats[in_group].groupby(level=0).nunique() > 1).sum())
        if pooled and not n_groups:
            who = "person" if pooled == 1 else "people"
            within = "" if pooled == n_differ else " within your groups"
            unit = "sessions" if mode == "session" else "periods"
            change = "differ" if mode == "session" else "change"
            words += (f": the {unit} of the {pooled:,} {who} whose categories {change}{within} all fall in one "
                      "group, so per person they are scored together")
        words += "."
    return LabelFacts(words=words, n_differ=n_differ, n_groups_differ=n_groups, example=example)


def person_level_refusal(n: int, example: tuple[str, t.Sequence[str]], *, mode: str, clustering: bool) -> str:
    """The error ④ shows at once when results are per person and ②'s groups put someone in two. **Pure.**

    ``n`` people's groups differ (:attr:`LabelFacts.n_groups_differ`), ``example`` the first of them with their
    groups (joined with "and", as ``tasks.units.held_words`` joins a person's groups in the library's warning);
    ``mode`` the label file's. The ways out follow (:func:`ways_out`).
    """
    person, groups = example
    held = " and ".join(str(g) for g in groups)
    if mode == "span":
        who = "1 person's labels change" if n == 1 else f"{n:,} people's labels change"
        what = f"{who} over their recording into more than one group"
    else:
        what = ("1 person has sessions in more than one group" if n == 1
                else f"{n:,} people have sessions in more than one group")
    return (f"Person-level results are not possible with these groups: {what} (for example {person}: {held}), and "
            f"one result cannot be {_judged(clustering)} two labels. Ways out:")


def ways_out(*, mode: str, clustering: bool) -> dict[str, str]:
    """The ways out of ④'s refusal, in the order the page offers them. **Pure.**

    ``per_session`` is a button, offered only where results per recording session are; ``merge`` and ``curated``
    are said, the latter followed by the docs link :data:`CURATED_LABELS_LINK`.
    """
    curated = ("Supply a label file of your own with one category per person, for example labelling only the "
               "stretch you study, chosen by a rule you can state in your methods." if mode == "span" else
               "Supply a label file of your own with one category per person, chosen by a rule you can state in "
               "your methods.")
    return {
        "per_session": (f"Use session-level results instead: each session is {_judged(clustering)} its own label, "
                        "and the person is kept."),
        "merge": ("Put their categories together in one group, in ②: a person whose categories all fall in one "
                  "group holds one label."),
        "curated": curated,
    }


#: The bold label above the lines saying how results are made.
HOW_RESULTS_LABEL: str = "How results are made"

#: How a result is made from its windows, by the aggregator a spec names (``analysis.aggregate.AGGREGATORS``).
#: A clustering's (``key_value``) depends on the levels offered, so it is :data:`CLUSTER_WORDS`'.
UNITS_WORDS: dict[str, str] = {
    "mean_probability": ("A model gives each window a probability for each group, and a result is the mean of its "
                         "windows' probabilities."),
    "majority_vote": ("A model gives each window a probability, and each window at or above a cut-off the experiment "
                      "states votes for the group a high score points to; a result is that group when at least half "
                      "its windows vote for it."),
    "mean_value": "A model gives each window a number, and a result is the mean of its windows' numbers.",
}

#: A clustering's result, by the levels offered: both, a person only, a session only.
CLUSTER_WORDS: dict[str, str] = {
    "both": ("The features of a person's windows, or a session's, are averaged, and a model puts that average in one "
             "cluster: each result is one cluster."),
    "participant": ("The features of a person's windows are averaged, and a model puts that average in one cluster: "
                    "each result is one cluster."),
    "session": ("The features of a session's windows are averaged, and a model puts that average in one cluster: "
                "each result is one cluster."),
}

#: How a sequence model's stretches make a result, by ``level_aggregation.blocks``: said for categories only (there
#: is no sequence model of numbers, and a clustering reads features), after a mean of probabilities or a vote
#: (:data:`BLOCKS_AFTER`). The term is introduced where it is used, since the reader meets sequence models only on
#: the Models tab.
BLOCKS_WORDS: dict[str, str] = {
    "length_weighted": ("A model that reads windows in order (a sequence model, one of the choices on the Models "
                        "tab) scores each unbroken stretch of recording; a result combines its stretches, a longer "
                        "stretch counting for more."),
    "mean": ("A model that reads windows in order (a sequence model, one of the choices on the Models tab) scores "
             "each unbroken stretch of recording; a result combines its stretches, each stretch counting once."),
}

#: The aggregators of categories :data:`BLOCKS_WORDS` follows. Under each, a stretch's score reaches the result
#: through its windows (``models.experiment.scored_rows_for_round``): ``length_weighted`` gives every window its
#: stretch's score, so a longer stretch counts for more in the mean and casts more votes; ``mean`` keeps one row per
#: stretch, so each stretch counts once.
BLOCKS_AFTER: tuple[str, ...] = ("mean_probability", "majority_vote")

#: How each person counts in fitting, by the experiment's ``weighting`` (``models.fit.WEIGHTINGS``); ``none`` (a
#: clustering) is not said.
WEIGHTING_WORDS: dict[str, str] = {
    "per_person": "In fitting, each person counts the same, however many windows they have.",
}


def _results_lines(fixed: t.Mapping[str, t.Any], *, levels: t.Sequence[str]) -> list[tuple[str, str]]:
    """:func:`how_results_made`'s lines, each with the fixed field it says: ``level_aggregation`` or ``weighting``."""
    aggregation = fixed.get("level_aggregation") or {}
    units = aggregation.get("units")
    out = []
    if units == "key_value":
        offered = set(levels)
        out.append(("level_aggregation", CLUSTER_WORDS["both" if offered >= {"participant", "session"} else
                                                       "session" if offered == {"session"} else "participant"]))
    elif units in UNITS_WORDS:
        out.append(("level_aggregation", UNITS_WORDS[units]))
    if units in BLOCKS_AFTER and aggregation.get("blocks") in BLOCKS_WORDS:
        out.append(("level_aggregation", BLOCKS_WORDS[aggregation["blocks"]]))
    if fixed.get("weighting") in WEIGHTING_WORDS:
        out.append(("weighting", WEIGHTING_WORDS[fixed["weighting"]]))
    return out


def how_results_made(fixed: t.Mapping[str, t.Any], *, levels: t.Sequence[str]) -> list[str]:
    """The lines under :data:`HOW_RESULTS_LABEL`, for a composed experiment's fixed fields. **Pure.**

    ``fixed`` holds ``weighting`` and ``level_aggregation`` (``units``, ``blocks``), as
    ``compose.FIXED_FIELDS[target_kind]`` or ``compose.CLUSTERING_FIXED`` write them, so only the analysis's own
    lines are said; ``levels`` are the levels offered (:func:`levels_offered`), which a clustering's line names.
    """
    return [line for _, line in _results_lines(fixed, levels=levels)]


def fixed_field_words(fixed: t.Mapping[str, t.Any], *, levels: t.Sequence[str]) -> dict[str, str]:
    """:func:`how_results_made`'s lines by the fixed field each says (``level_aggregation``, ``weighting``), the lines
    of one field joined: what the Models tab's table of the settings it does not ask says of them, in these words
    (one definition). A field the lines do not say is not a key. **Pure.**"""
    out: dict[str, str] = {}
    for field, line in _results_lines(fixed, levels=levels):
        out[field] = f"{out[field]} {line}" if field in out else line
    return out


def _days(n: int) -> str:
    return "1 day" if n == 1 else f"{n} days"


def _windows_phrase(length: int, step_size: int) -> str:
    if length == 1 and step_size == 1:
        return "A window per day"
    if step_size == length:
        return f"{length}-day windows, one after another with no overlap"
    return f"{length}-day windows, a new one every " + ("day" if step_size == 1 else _days(step_size))


def _gaps_phrase(max_gap_days: int) -> str:
    return "gaps are not bridged" if max_gap_days == 0 else f"gaps of up to {_days(max_gap_days)} are bridged"


def windows_words(*, epoch_length_s: int, length: int, step_size: int, max_gap_days: int) -> str:
    """The windows a model reads, in a sentence: a task's ``unit`` (``compose.task_dict``'s), in words. **Pure.**

    ``A window per day, at 1-minute resolution; gaps are not bridged.`` or ``7-day windows, a new one every day,
    at 1-minute resolution; gaps of up to 1 day are bridged.`` The resolution is the epoch's length
    (``viz.views.preprocess.duration_adjective``, the one wording of a duration as an adjective); ``step_size``
    days separate the starts of two windows, and ``max_gap_days`` is the widest run of empty days a window may
    span.
    """
    resolution = preprocess_view.duration_adjective(int(epoch_length_s))
    return f"{_windows_phrase(length, step_size)}, at {resolution} resolution; {_gaps_phrase(max_gap_days)}."


def window_settings_words(*, length: int, step_size: int, max_gap_days: int) -> str:
    """:func:`windows_words` without the resolution, which does not move a window: the example sketch's settings.
    **Pure.** ``7-day windows, a new one every day; gaps of up to 2 days are bridged.``"""
    return f"{_windows_phrase(length, step_size)}; {_gaps_phrase(max_gap_days)}."


# --- ③ segmentation and windowing ------------------------------------------------------------------

#: ③'s introduction, always shown: what windows are and the two steps that make them.
SEGMENTATION_INTRO: str = (
    "Models read a recording in equal-sized pieces called windows. Two steps make them. **Segmentation** finds the "
    "stretches of each recording session that are continuous enough to use: a gap of missing days longer than you "
    "allow ends a stretch. **Windowing** cuts windows of whole days from each stretch. A window never crosses a gap "
    "it may not bridge, nor the end of a recording session. Every model in this study reads the same windows, so "
    "differences in their results come from the models, not from how the recordings were cut.")

#: What a model reads inside a window, and what a feature set is: said under the answer it serves, *Use a feature
#: set's windows*.
FEATURE_SET_EXPLAINED: str = (
    "Inside each window, a model reads either the minute-by-minute signals (such as movement or heart rate) or "
    "features describing the window; which one is chosen for each model on the Models tab. Some features take long "
    "to compute, circadian ones above all, so Preprocess ▸ Features computes them once for a given set of windows "
    "and stores them as a feature set. A model can read a feature set only if the study uses that set's windows.")

#: The docs section ③ links to, how windows are cut and where they may not lie, and the link's words.
SEGMENTATION_PAGE: str = "user-guide/features.md#windows"
SEGMENTATION_LINK: str = "Segmentation and windowing"

#: Where the window settings come from: a feature set's, or set by hand. Neither is chosen for the reader.
WINDOWS_SOURCE_LABEL: str = "Where do the window settings come from?"
WINDOWS_FROM_SET, WINDOWS_BY_HAND = "feature_set", "by_hand"
WINDOWS_SOURCE_WORDS: dict[str, str] = {WINDOWS_FROM_SET: "Use a feature set's windows",
                                        WINDOWS_BY_HAND: "Set the windows yourself"}
#: Each answer's caption: what a feature set is, under the answer it serves; nothing under the other.
WINDOWS_SOURCE_CAPTIONS: dict[str, str] = {WINDOWS_FROM_SET: FEATURE_SET_EXPLAINED, WINDOWS_BY_HAND: ""}

#: Said, with no choice offered, on a dataset with no complete feature set whose windows a study can use.
NO_FEATURE_SET_WORDS: str = ("This dataset has no feature set yet: make one in Preprocess ▸ Features, or set the "
                             "windows yourself.")

#: The feature-set picker: its label, its placeholder, what is said once a set is chosen, and what is said of a set
#: whose ``config.json`` lacks one of the four settings.
FEATURE_SET_LABEL: str = "Feature set"
FEATURE_SET_PLACEHOLDER: str = "Choose a feature set"
FEATURE_SET_READ_WORDS: str = "Models can read this feature set, or the signals over the same windows."
FEATURE_SET_INCOMPLETE_WORDS: str = ("This feature set does not record all of its window settings: set the windows "
                                     "yourself.")

#: The placeholder of a setting still to choose.
NEEDS_DECISION: str = "needs your decision"

#: What models can read over windows no feature set they can read has.
SIGNALS_READ_WORDS: str = ("Models can read the signals and a few inputs computed on the fly (sleep summaries, "
                           "demographics)")

#: Said of windows set by hand that no complete feature set has.
NO_SET_MATCHES_WORDS: str = (f"No feature set has these windows. {SIGNALS_READ_WORDS}, unless you make a feature set "
                             "with these windows in Preprocess ▸ Features.")

#: Why models can't read a complete feature set whose windows suit the study, by the library's reason
#: (``compose.REFUSED_EARLIER_BUILD`` and ``compose.REFUSED_UNUSABLE_SIGNAL``, said again because ``viz`` may not
#: import ``riseup.experiments``; a test holds the keys to them). Such a set is still listed, marked with these
#: words, and refused once chosen, so a choice already made never vanishes without a word.
REFUSED_SET_WORDS: dict[str, str] = {
    "earlier_build": "it was computed from an earlier build of the tables",
    "unusable_signal": "its signal is marked as unusable in this dataset's description file",
}
#: What to do about a feature set models can't read, by the same reasons.
REFUSED_SET_STEPS: dict[str, str] = {
    "earlier_build": "Compute it again from the current tables in Preprocess ▸ Features, or choose another.",
    "unusable_signal": "Choose a feature set of another signal.",
}

#: The window settings of a task's ``unit``, in its order (``compose.task_dict``).
UNIT_KEYS: tuple[str, ...] = ("epoch_length_s", "length", "step_size", "max_gap_days")


def unit_of(config: t.Mapping[str, t.Any]) -> dict[str, int] | None:
    """A feature set's windows as a task's ``unit``, from its ``config.json``; ``None`` when one setting is not
    recorded (an older set). **Pure.**"""
    unit = {k: config.get(k) for k in UNIT_KEYS}
    if any(v is None for v in unit.values()):
        return None
    return {k: int(v) for k, v in unit.items()}


def opened_feature_set(matching: t.Sequence[str], read: t.Sequence[str]) -> str | None:
    """The feature set ③ comes back as when a saved or recorded experiment is opened; ``None`` to come back set by
    hand. **Pure.**

    A task keeps its windows (``unit``), never the feature set ③ named, so the set is found again from the windows:
    of the complete feature sets that have them (``matching``, ``compose.feature_sets``, sorted by name), the first one
    the experiment's models read (``read``, its feature sets in the order of its models and their sources), else the
    first of them. Whichever is named, the windows are the same; with none, the windows come back set by hand, as
    they were then.
    """
    found = list(matching)
    return next((slug for slug in read if slug in found), found[0] if found else None)


def feature_set_option(slug: str, label: str, *, refused: str | None = None) -> str:
    """A feature set as the picker lists it: its name, then its settings in words
    (``viz.views.features.set_label``), and, for a set models can't read (``refused``, the library's reason,
    :data:`REFUSED_SET_WORDS`), why. **Pure.**"""
    option = f"{slug}: {label}"
    return option if refused is None else f"{option} {refused_mark(refused)}"


def refused_mark(refused: str) -> str:
    """What follows a feature set in a picker when models can't read it (``refused``, the library's reason,
    :data:`REFUSED_SET_WORDS`). **Pure.**"""
    return f"(can't be used: {REFUSED_SET_WORDS[refused]})"


def refused_set_words(refused: str) -> str:
    """Said once a feature set models can't read is chosen: why (``refused``, the library's reason,
    :data:`REFUSED_SET_WORDS`), and what to do instead (:data:`REFUSED_SET_STEPS`). **Pure.**"""
    return f"Models can't read this feature set: {REFUSED_SET_WORDS[refused]}. {REFUSED_SET_STEPS[refused]}"


def feature_set_match_words(matching: t.Sequence[str], refused: t.Mapping[str, str] | None = None) -> str:
    """What windows set by hand mean for the feature sets, given those that have them and models can read
    (``compose.feature_sets``: every window setting matched), and those that have them but models can't read
    (``refused``, each with the library's reason: ``compose.refused_feature_sets``). **Pure.**"""
    names = [f"`{name}`" for name in matching]
    marked = [f"The feature set `{slug}` has these windows{' too' if names else ''}, but models can't read it: "
              f"{REFUSED_SET_WORDS[why]}." for slug, why in (refused or {}).items()]
    if not names:
        return " ".join([*marked, f"{SIGNALS_READ_WORDS}."]) if marked else NO_SET_MATCHES_WORDS
    if len(names) == 1:
        said = f"The feature set {names[0]} has these windows: models can read it."
    else:
        said = f"The feature sets {_and(names)} have these windows: models can read them."
    return " ".join([said, *marked])


def windows_facts(unit: t.Mapping[str, int], fit_words: str | None, *, n_without: int = 0) -> str:
    """The windows in a sentence (:func:`windows_words`), then what they give on this dataset: the count
    Preprocess ▸ Features shows (``viz.views.preprocess.window_fit_words``), where it was measured, and the
    ``n_without`` people it gives no window, who stay in the split but get no result. **Pure.**"""
    words = windows_words(**{k: int(unit[k]) for k in UNIT_KEYS})
    if not fit_words:
        return words
    out = f"{words} {fit_words}"
    if n_without == 1:
        out += " The 1 person with no window stays in the split but gets no result."
    elif n_without > 1:
        out += f" The {n_without:,} people with no window stay in the split but get no result."
    return out


#: The sketch's caption, always said.
SKETCH_CAPTION: str = "An example recording, not your data."


def sketch_caption(*, length: int, step_size: int, max_gap_days: int, yours: bool) -> str:
    """What the sketch beside ③ shows: the reader's settings on the example recording once all are chosen
    (``yours``), the worked example's settings, said in words, until then. **Pure.**"""
    if yours:
        return "Your settings, on an example recording."
    settings = window_settings_words(length=length, step_size=step_size, max_gap_days=max_gap_days)
    return f"{SKETCH_CAPTION} Example settings: {settings[:1].lower()}{settings[1:]}"


# --- people with more than one label: the check at the end of the page ----------------------------------

#: The docs section saying how a label file is made and supplied: the way out of a curated label file.
CURATED_LABELS_PAGE: str = "user-guide/tables/outcome-tables.md#making-a-label-file"

#: The words of the link to :data:`CURATED_LABELS_PAGE`, after the way out of a curated label file.
CURATED_LABELS_LINK: str = "How a label file is made and supplied"

#: A task's opt-in to stop where anyone holds more than one label (``mixed_participants``, ``tasks.spec``): never set
#: on the page, kept from a saved experiment opened here that holds it, and said at the end of the page.
OPENED_REFUSE: str = "refuse"
OPENED_REFUSE_WORDS: str = ("The experiment you opened asks to stop if anyone holds more than one label, a setting "
                            "made outside this page. It is kept.")


#: Whose recordings a clustering puts in clusters, ②'s answers by key: everyone's, with no label file, or those of the
#: people holding categories picked from a label file.
CLUSTER_EVERYONE, CLUSTER_STATES = "everyone", "states"
CLUSTER_WHO_WORDS: dict[str, str] = {CLUSTER_EVERYONE: "Everyone with recordings",
                                     CLUSTER_STATES: "The people holding chosen categories of a label file"}

#: ②'s question for a clustering, asked with nothing chosen, as every question of the page is,
#: and its tooltip.
CLUSTER_WHO_QUESTION: str = "Whose recordings are put into clusters?"
CLUSTER_WHO_HELP: str = ("With a label file, the clusters are also compared with the categories you pick; either way "
                         "they can be compared with any label below.")

#: What ② still needs, in the words of the list of what is still to choose (:func:`labels_missing`,
#: :func:`missing_answers`).
CLUSTER_WHO_MISSING: str = "whose recordings are put into clusters"
LABEL_FILE_MISSING: str = "the label file"


def labels_missing(*, clustering: bool, who: str | None, labelling: str | None,
                   groups_missing: t.Sequence[str] = ()) -> tuple[str, ...]:
    """What ② still needs before the study can be composed, in the study's "Still to choose" words. **Pure.**

    A clustering first needs whose recordings are put into clusters (``who``, a key of :data:`CLUSTER_WHO_WORDS`,
    ``None`` until answered): the study waits for it, and nothing below assumes an answer. A label file is needed
    by every other analysis, and by a clustering of the people holding chosen categories; then ``groups_missing``,
    what the groups step still needs (:attr:`Groups.missing`).
    """
    if clustering and who is None:
        return (CLUSTER_WHO_MISSING,)
    needs_file = not clustering or who == CLUSTER_STATES
    return ((LABEL_FILE_MISSING,) if needs_file and labelling is None else ()) + tuple(groups_missing)

#: Said in ② when a clustering puts everyone with recordings into clusters, with no label file: no label guides or
#: chooses, but label files may still be compared with the clusters (the experiment's ``groupings``: who is in which
#: cluster), and AMI and ARI against one are read on Results, which asks how its people were chosen
#: (``split_use.COMPARISON_RECRUITMENT_QUESTION``).
EVERYONE_CLUSTERS_WORDS: str = ("No label guides these clusters or chooses between models, so every result is marked "
                                "unvalidated. You can still compare the clusters with label files below, to see who "
                                "falls in which cluster. AMI and ARI, which say how far the clusters agree with a "
                                "file, are read on **Results** once the study has run, where you say how that file's "
                                "people were chosen. Comparing chooses nothing.")

#: Said at the end of the page when nobody the study scores holds more than one label.
NOBODY_SEVERAL_WORDS: str = "Everyone this study scores holds one label across all the windows it scores."


def several_labels_words(record: t.Mapping[str, t.Any] | None) -> str:
    """What the end of the page says of the people holding more than one label, given the library's count. **Pure.**

    ``record`` is ``models.experiment.several_states_record``'s (``None`` when nobody is), counted on the study's
    units as the run will count them, so the number shown before the run is the one the run records.
    """
    if not record:
        return NOBODY_SEVERAL_WORDS
    n, total = int(record["n_in_several_states"]), int(record["n_people"])
    return (f"{n:,} of the {total:,} people this study scores hold more than one label; the run records the same "
            "count beside its results.")


def results_count(units: pd.DataFrame, *, level: str) -> int:
    """How many results a study gives at ``level``: its units' distinct people, or distinct recording sessions of a
    person (``participant_id`` with ``session_id``). **Pure.**

    ``units`` are the study's units as an experiment's plan builds them (``tasks.support.build_task``'s ``units``,
    one row per window): every window kept is scored, so every person (or session) holding one gets a result.
    """
    key = [schema.PARTICIPANT_ID_COLUMN] + ([schema.SESSION_COLUMN] if level == "session" else [])
    return int(len(units[key].drop_duplicates()))


def results_count_words(n: int, *, level: str) -> str:
    """The end of the page's count of results at the chosen level: ``This study gives 100 results, one per
    person.``, in Results' nouns (``viz.views.results.LEVEL_WORDS``). **Pure.**"""
    return f"This study gives {_n(n, 'result', 'results')}, one per {results_view.LEVEL_WORDS[level]}."


def library_refusal_words(refusal: str) -> str:
    """The end of the page's error when the library refuses the study as composed, in its own words. **Pure.**

    No way out is offered here: ④'s refusal box holds them.
    """
    return f"This study cannot be built as it stands, and RISE UP says why:\n\n{refusal}"


# --- what the study still needs, each with its pane --------------------------------------------------------------

#: Study design's pane numbers, as the page numbers its panes.
PANE_NUMBERS: tuple[str, ...] = ("①", "②", "③", "④", "⑤", "⑥")

#: Each pane's title, as the page draws it after the pane's number, by the pane's number; ④'s is made from the levels
#: offered (:func:`level_heading`), so it is :func:`pane_title`'s.
PANE_TITLES: dict[int, str] = {1: "Which analysis do you want to run?", 2: "Which labels do you want to use?",
                               3: "Segmentation and windowing", 5: "How this dataset is used",
                               6: "How the people were recruited"}


def pane_title(pane: int, *, levels: t.Sequence[str] = ()) -> str:
    """A pane's title as the page draws it after the pane's number (:data:`PANE_TITLES`); ④'s from the levels
    offered (:func:`level_heading`). **Pure.**"""
    return level_heading(levels) if pane == 4 else PANE_TITLES[pane]


def pane_heading(pane: int, *, levels: t.Sequence[str] = ()) -> str:
    """A pane's heading as the page draws it: its number, then its title (``② Which labels do you want to use?``).
    **Pure.**"""
    return _heading(pane, pane_title(pane, levels=levels))


def _heading(pane: int, title: str) -> str:
    return f"{PANE_NUMBERS[pane - 1]} {title}"


#: What the study may still need besides ②'s answers (:func:`labels_missing`), by what is missing: the pane it is
#: chosen in, and the words said of it in the list of what is still to choose (:func:`missing_answers`). ``ways_out``
#: is still to choose while ④'s per-person refusal stands: the study is not composed until a way out is taken.
MISSING_WORDS: dict[str, tuple[int, str]] = {
    "analysis": (1, "the analysis"),
    "windows": (3, "the windows"),
    "level": (4, "the level of the results"),
    "ways_out": (4, "one of the ways out"),
    "design": (5, "how this dataset is used"),
    "split": (5, "a split"),
    "recruitment": (6, "how the people were recruited"),
}

#: The first words of the list of what is still to choose: on Study design, where the green box saying the study is
#: designed would be; on the Models tab, in place of its first pane, naming the tab the answers are given on.
MISSING_LEAD: str = "The study is not designed yet. Still to choose:"
MISSING_LEAD_ON_MODELS: str = "**Study design** is not finished. Still to choose:"


@dataclasses.dataclass(frozen=True)
class Missing:
    """One answer the study still needs, with the Study design pane it is given in (:func:`missing_answers`).

    Attributes
    ----------
    pane : int
        The pane's number, 1 to 6.
    title : str
        The pane's title as the page draws it (:func:`pane_title`).
    words : str
        What is still to choose there, such as ``the label file``.
    """

    pane: int
    title: str
    words: str

    @property
    def heading(self) -> str:
        """The pane's heading as the page draws it: its number, then its title (:func:`pane_heading`)."""
        return _heading(self.pane, self.title)


def missing_answers(*, analysis: bool, labels: t.Sequence[str] = (), windows: bool = True, level: bool = True,
                    ways_out: bool = True, design: bool = True, split: bool = True, recruitment: bool = True,
                    levels: t.Sequence[str] = ()) -> tuple[Missing, ...]:
    """What the study still needs before it can be composed, each with the pane it is chosen in, in the panes'
    order. **Pure.**

    Each flag says whether that answer is given: ``analysis`` (①; without it the panes below are not drawn, so it
    is the one answer missing); ``labels``, what ② still needs, in :func:`labels_missing`'s words; ``windows`` (③);
    ``level`` (④), and ``ways_out``, ``False`` while ④ refuses the level chosen; ``design`` (⑤), then ``split``,
    ``False`` where the design needs a split and none is chosen; ``recruitment`` (⑥, asked only where a label file is
    read). ``levels`` are the levels offered, from which ④'s title is made (:func:`level_heading`).
    """
    def item(key: str) -> Missing:
        pane, words = MISSING_WORDS[key]
        return Missing(pane=pane, title=pane_title(pane, levels=levels), words=words)

    if not analysis:
        return (item("analysis"),)
    out = [Missing(pane=2, title=pane_title(2), words=words) for words in labels]
    out += [item(key) for key, given in (("windows", windows), ("level", level), ("ways_out", ways_out))
            if not given]
    if not design:
        out.append(item("design"))
    elif not split:
        out.append(item("split"))
    if not recruitment:
        out.append(item("recruitment"))
    return tuple(out)


def missing_words(missing: t.Sequence[Missing], *, on_models: bool = False) -> str:
    """The list of what the study still needs, each answer followed by its pane. **Pure.**

    On Study design: ``The study is not designed yet. Still to choose: the label file (② Which labels do you want to
    use?); the windows (③ Segmentation and windowing).`` On the Models tab (``on_models``) each pane is named as a
    step of the Study design tab (``step ③ of the Study design tab, Segmentation and windowing``),
    since a number alone there would mean one of Models' own panes. An answer whose words are its pane's
    title is said by its pane alone (``⑤ How this dataset is used``). Answers are parted by semicolons, since
    some of ②'s hold a comma.
    """
    def pane(m: Missing) -> str:
        return f"step {PANE_NUMBERS[m.pane - 1]} of the Study design tab, {m.title}" if on_models else m.heading

    items = "; ".join(pane(m) if m.words.lower() == m.title.lower() else f"{m.words} ({pane(m)})" for m in missing)
    return f"{MISSING_LEAD_ON_MODELS if on_models else MISSING_LEAD} {items}."


# --- the steps, for the tab's step bar -----------------------------------------------------------------------------

#: ⑥'s short word on the step bar, named once: renaming the step on the bar (and on *Back* and *Next*, which name a
#: step by the same word) is this one edit. A seventh of a laptop's page holds about ten letters after the numeral.
#: The summary's line for ⑥ has its own name (:data:`SUMMARY_NAMES`).
RECRUITMENT_TITLE: str = "Sampling"

#: Each step's short word on the step bar (``viz.views.steps``), by the pane's number: one word, so a button a seventh
#: of the page wide never cuts it. The panel under the bar keeps the pane's full heading (:func:`pane_heading`).
STEP_TITLES: tuple[str, ...] = ("Analysis", "Labels", "Windows", "Level", "Split", RECRUITMENT_TITLE)

#: Why a step after ① waits while no analysis is chosen: what it asks depends on the analysis.
STEP_WAITS_FOR_ANALYSIS: str = "Choose the analysis first (①)."

#: Why ⑥ waits while ② is still to choose: it is asked only of a study that reads a label file.
STEP_WAITS_FOR_LABELS: str = "Asked once the labels are chosen (②)."

#: ⑥ where the study reads no label file (a clustering of everyone with recordings): under its button, and why: it is
#: asked on Results instead, of each label file its clusters are compared with.
NO_LABELS_READ: str = "no labels read"
NO_LABELS_READ_REASON: str = ("Not asked here: this study reads no label file. Once it has run, compare its clusters "
                              "with any label file on Results, which asks this then.")

#: ②'s answer on the bar where no label file is read, and a regression's label after its file's name.
_NO_LABEL_FILE: str = "no label file"
_A_NUMBER: str = "a number"

#: The longest list of groups ②'s answer spells out; a longer one is counted (``mood: 5 groups``).
_GROUPS_SPELT: int = 28

#: ⑤'s designs on the bar, by key (``split_use.DESIGNS``): short enough to stand beside the split's name.
_DESIGN_SHORT: dict[str, str] = {split_use.HOLD_OUT: "Hold-out", split_use.NESTED: "nested CV",
                                 split_use.DESCRIBE: "Describe"}

#: ⑤'s answer after the design where no split is used: everyone with recordings is described.
_EVERYONE_SHORT: str = "everyone"

#: ⑥'s answers on the bar, by key (``split_use.recruitment_options``); a regression's first answer has its own
#: words, since it chooses a range of the number, not a number of people per group.
_RECRUITMENT_SHORT: dict[str, str] = {"none": "case-control", "all": "from the population",
                                      "column": "a marked part"}
_RECRUITMENT_SHORT_NUMBER: str = "a chosen range"

#: The end view on the bar: what it says once the study stands, and why it waits until then.
END_DESIGNED: str = "designed"
END_WAITS: str = "Steps ① to ⑥ come first."

#: The end view's button back to ④, where the library refuses the study: ④'s ways out answer the refusal.
GO_TO_LEVEL: str = "Go to ④, the level of the results"


def _labels_answer(labelling: str | None, classes: t.Mapping[str, t.Sequence[str]], *, numbers: bool) -> str:
    """②'s answer on the bar: the label file, then its groups by name (counted where they would not fit), or *a
    number* for a regression; *no label file* where none is read."""
    if labelling is None:
        return _NO_LABEL_FILE
    if numbers:
        return f"{labelling}: {_A_NUMBER}"
    names = ", ".join(classes)
    if not names:
        return labelling
    return f"{labelling}: {names}" if len(names) <= _GROUPS_SPELT else f"{labelling}: {len(classes)} groups"


def design_steps(*, missing: t.Sequence[Missing], analysis: str | None = None, labelling: str | None = None,
                 classes: t.Mapping[str, t.Sequence[str]] | None = None, numbers: bool = False,
                 unit: t.Mapping[str, t.Any] | None = None, level: str | None = None, design: str | None = None,
                 split: str | None = None, recruitment: str | None = None) -> list[steps_view.Step]:
    """Study design's six steps with their states, for its step bar (``viz.views.steps``). **Pure.**

    No new rule decides a state: a step is to choose where :func:`missing_answers` lists an answer of its pane, its
    reason those answers in words; otherwise it is done, with its answer in two to four words that stand alone
    beside the step's short title (:data:`STEP_TITLES`), with no full stop.

    Parameters
    ----------
    missing : sequence of Missing
        What the study still needs (:func:`missing_answers`).
    analysis : str or None
        ①'s analysis by name (``AnalysisChoice.name``); ``None`` while none is chosen: every later step then waits
        for it (:data:`STEP_WAITS_FOR_ANALYSIS`), since what each asks depends on the analysis.
    labelling : str or None
        The label file the study reads; ``None`` where it reads none.
    classes : mapping, optional
        ②'s groups, by name.
    numbers : bool
        Whether the label is a number (a regression).
    unit : mapping or None
        ③'s windows (the task's ``unit``).
    level : str or None
        ④'s level, chosen or, where one is offered, stated.
    design, split : str or None
        ⑤'s design (``split_use.DESIGNS``) and the split used; no split where everyone is described.
    recruitment : str or None
        ⑥'s answer (``split_use.recruitment_options``).

    Returns
    -------
    list of viz.views.steps.Step
        ① to ⑥. ④ is done where one level is offered and stated. ⑥ is **not needed** where ② is answered and no
        label file is read (:data:`NO_LABELS_READ`, with :data:`NO_LABELS_READ_REASON`); while ② is still to choose
        and no label file is, it waits (:data:`STEP_WAITS_FOR_LABELS`).
    """
    step, todo, done = steps_view.Step, steps_view.TODO, steps_view.DONE
    by_pane: dict[int, list[str]] = {}
    for m in missing:
        by_pane.setdefault(m.pane, []).append(m.words)
    if analysis is None:
        first = step(1, STEP_TITLES[0], todo, reason=steps_view.still_to_choose_words(
            by_pane.get(1) or [MISSING_WORDS["analysis"][1]]))
        return [first] + [step(n, STEP_TITLES[n - 1], todo, reason=STEP_WAITS_FOR_ANALYSIS) for n in range(2, 7)]
    answers = {
        1: analysis,
        2: _labels_answer(labelling, classes or {}, numbers=numbers),
        3: f"{int(unit['length'])}-day windows" if unit else None,
        4: _lower_first(LEVEL_WORDS[level]) if level in LEVEL_WORDS else None,
        5: (f"{_DESIGN_SHORT[design]} · {split if split is not None else _EVERYONE_SHORT}"
            if design in _DESIGN_SHORT else None),
        6: (_RECRUITMENT_SHORT_NUMBER if numbers and recruitment == "none"
            else _RECRUITMENT_SHORT.get(str(recruitment))),
    }
    out = []
    for n in range(1, 7):
        if by_pane.get(n):
            out.append(step(n, STEP_TITLES[n - 1], todo, reason=steps_view.still_to_choose_words(by_pane[n])))
        elif n == 6 and labelling is None:
            if by_pane.get(2):
                out.append(step(6, STEP_TITLES[5], todo, reason=STEP_WAITS_FOR_LABELS))
            else:
                out.append(step(6, STEP_TITLES[5], steps_view.NOT_NEEDED, answer=NO_LABELS_READ,
                                reason=NO_LABELS_READ_REASON))
        else:
            out.append(step(n, STEP_TITLES[n - 1], done, answer=answers[n]))
    return out


def end_step(*, missing: t.Sequence[Missing], refusal: str | None = None) -> steps_view.Step:
    """Study design's end view, *Your study* (:data:`SUMMARY_HEADING`), as the bar shows it after the six steps.
    **Pure.**

    Done once the study stands (:data:`END_DESIGNED`). To choose while any step still is (:data:`END_WAITS`), and
    where every step is answered and the library refuses the study at the check of the people holding more than one
    label: ``refusal`` is then its reason, in :func:`library_refusal_words`.
    """
    number = len(STEP_TITLES) + 1
    if missing:
        return steps_view.Step(number, SUMMARY_HEADING, steps_view.TODO, reason=END_WAITS)
    if refusal is not None:
        return steps_view.Step(number, SUMMARY_HEADING, steps_view.TODO, reason=library_refusal_words(refusal))
    return steps_view.Step(number, SUMMARY_HEADING, steps_view.DONE, answer=END_DESIGNED)


#: Said on the Models tab, in place of its panes, where Study design has not been drawn on the dataset this session
#: (tabs are drawn only while open), or an experiment was opened into the forms since, so what it still needs is not
#: known: its panes, by their headings (:func:`pane_heading`, ④'s before any level is offered), ⑥ said as asked only of
#: a study with labels.
UNSEEN_WORDS: str = (f"Design the study first, on the **Study design** tab: "
                     f"{'; '.join(pane_heading(n) for n in range(1, 6))}; and, for a study with labels, "
                     f"{pane_heading(6)}. The models that can answer it are chosen here.")


#: Said on the Models tab where Study design has nothing still to choose but the library refused the study as composed,
#: at the end of that tab (:func:`library_refusal_words`).
REFUSED_ON_MODELS: str = ("**Study design** cannot build this study as it stands: the end of that tab says why. The "
                          "models that can answer it are chosen here once it can.")


# --- the study, a line per pane -------------------------------------------------------------------------------

#: The summary's heading: the label of the section that opens and closes, at the end of Study design (open) and at
#: the top of the Models tab (closed).
SUMMARY_HEADING: str = "Your study"

#: What each line of the summary is labelled by, in the panes' order: a name, never a
#: pane's number, which on the Models tab would mean one of its own panes.
SUMMARY_NAMES: tuple[str, ...] = ("Analysis", "Labels", "Windows", "Results", "Split", "Recruitment")

#: The group a high score points to, said after the groups (a clustering's: after the categories compared).
HIGH_SCORE_WORDS: str = "a high score points to **{name}**"

#: A regression's label, said after its label file: a number kept as it is describes a recording session only
#: (``model.label_modes``), so a regression's label file is in session mode.
NUMBER_LABEL_WORDS: str = "a number per recording session"


def number_label_words(values: str | None) -> str:
    """What ② says of a regression's label file once chosen: its numbers' range (``model.LabelFile.values``), and
    what the models do with them. **Pure.**"""
    held = f" ({values})" if values else ""
    return (f"{NUMBER_LABEL_WORDS[:1].upper()}{NUMBER_LABEL_WORDS[1:]}{held}: the models learn to give it from the "
            "wearable data.")


@dataclasses.dataclass(frozen=True)
class DesignSummary:
    """A designed study, a line per pane, each line labelled in bold by its name in :data:`SUMMARY_NAMES`
    (:func:`design_summary`).

    Attributes
    ----------
    heading : str
        :data:`SUMMARY_HEADING`, the label of the section the lines are drawn in.
    lines : tuple of str
        One line per pane asked for the analysis, in Markdown, in the panes' order, such as
        ``**Results**: one result per person``; a pane not asked has no line.
    """

    heading: str
    lines: tuple[str, ...]

    @property
    def markdown(self) -> str:
        """The lines, each a paragraph of its own: what the page draws inside the section."""
        return "\n\n".join(self.lines)


def _sentence_end(words: str) -> str:
    """A sentence as a line of the summary: its full stop dropped."""
    return words[:-1] if words.endswith(".") else words


def _lower_first(words: str) -> str:
    return words[:1].lower() + words[1:]


def _labels_line(task: t.Mapping[str, t.Any], *, clustering: bool, groupings: t.Sequence[str]) -> str:
    """②: the label file and the groups it tells apart (two, one against the other; a clustering's: the categories
    its clusters are compared with), the group a high score points to, a regression's number, or no label file; then
    the label files a clustering's clusters are compared with besides. No colon follows the line's name."""
    labelling = task.get("labelling")
    parts = []
    if labelling is None:
        parts.append(f"No label file ({_lower_first(CLUSTER_WHO_WORDS[CLUSTER_EVERYONE])})")
    elif task.get("target_kind") == "value":
        parts.append(f"`{labelling}`, {NUMBER_LABEL_WORDS}")
    else:
        classes = task.get("classes") or {}
        groups = groups_sentence(classes)
        if clustering:
            parts.append(f"`{labelling}`, the clusters compared with {groups}")
        elif len(classes) == 2:
            parts.append(f"`{labelling}`, {_against(classes)}")
        else:
            parts.append(f"`{labelling}`, groups {groups}")
        if task.get("positive_class"):
            parts.append(HIGH_SCORE_WORDS.format(name=task["positive_class"]))
    if groupings:
        files = "label file" + ("s" if len(groupings) > 1 else "")
        also = "also " if labelling is not None else ""
        parts.append(f"the clusters are {also}compared with the {files} {_and([f'`{g}`' for g in groupings])}")
    return "; ".join(parts)


def _against(classes: t.Mapping[str, t.Sequence[str]]) -> str:
    """Two groups, one against the other, each as :func:`groups_sentence` writes it: ``**patients** (bd, mdd) against
    **hc**``."""
    first, second = (groups_sentence({name: cats}) for name, cats in classes.items())
    return f"{first} against {second}"


def _windows_line(unit: t.Mapping[str, t.Any], feature_set: str | None) -> str:
    """③: the windows in a sentence (:func:`windows_words`), and the feature set they are taken from, if any."""
    words = _sentence_end(windows_words(**{k: int(unit[k]) for k in UNIT_KEYS}))
    return f"{words} (feature set `{feature_set}`)" if feature_set else words


def _use_line(design: str, split: t.Any, task: t.Mapping[str, t.Any], *, n_people: int | None) -> str:
    """⑤: the design by its name (``split_use.design_words``) on its split, then what the split holds for it
    (``split_use.split_holds``, ⑤'s words); describing a dataset with no split, that everyone with recordings is put
    in clusters (``split_use.EVERYONE_WORDS``), with the people holding a window where they were counted."""
    name = split_use.design_words(design)
    if split is not None:
        return f"{name} on `{split.name}`, which {split_use.split_holds(split, split_use.protocol_of(design))}"
    if task.get("split") is not None:
        return f"{name} on `{task['split']}`"
    words = _lower_first(_sentence_end(split_use.EVERYONE_WORDS))
    if n_people is not None:
        words += f" ({_n(n_people, 'person', 'people')} with at least one window)"
    return f"{name}, and {words}"


def _recruitment_line(representative: t.Any, *, analysis: str) -> str:
    """⑥: the answer, in ⑥'s words for ``analysis`` (``split_use.recruitment_answers``) without their example, such
    as *a number chosen for each group, as in a case-control study*; for a marked part, the
    people it marks, as drawn from the population."""
    choice, column, values = split_use.recruitment_of(representative)
    short = {k: v.split(" (for example", 1)[0] for k, v in split_use.recruitment_answers(analysis).items()}
    if choice == "none":
        return short["none"]
    if choice == "all":
        return short["all"]
    marked = [str(v) for v in values]
    listed = marked[0] if len(marked) == 1 else ", ".join(marked[:-1]) + " or " + marked[-1]
    return f"{short['all']} (only the people whose `{column}` is {listed})"


def design_summary(*, analysis: str, task: t.Mapping[str, t.Any], design: str, clustering: bool,
                   split: t.Any = None, feature_set: str | None = None, groupings: t.Sequence[str] = (),
                   n_people: int | None = None) -> DesignSummary:
    """The designed study, a line per pane, for checking each against its pane and for a methods section. **Pure.**

    Each line is labelled by its name in :data:`SUMMARY_NAMES` (``**Labels**: …``), never by its pane's number, and
    put together from the words its pane already says (one definition per phrase), its first letter in lower case
    unless it is a name (the analysis's, the design's), with no second colon after its name: Analysis, ①'s
    analysis by name; Labels, ②'s label file and :func:`groups_sentence` (two groups one against the other), with the
    group a high score points to (a clustering's clusters compared with the categories, or with nobody's label:
    :data:`CLUSTER_WHO_WORDS`), and the label files a clustering's clusters are compared with besides; Windows, ③'s
    :func:`windows_words`, with the feature set the windows are taken from; Results, ④'s level, in
    :data:`LEVEL_WORDS`' words; Split, ⑤'s design (``split_use.design_words``) on its split and what the split holds
    for it (``split_use.split_holds``); Recruitment, ⑥'s answer (``split_use.RECRUITMENT_WORDS``), only where it is
    asked: where a label file is read.

    Parameters
    ----------
    analysis : str
        The analysis's name (``AnalysisChoice.name``: ``Classification``).
    task : mapping
        The task spec as composed (``compose.task_dict`` or ``compose.clustering_task_dict``).
    design : str
        ⑤'s design (a key of ``split_use.DESIGN_WORDS``).
    clustering : bool
        Whether the analysis is a clustering: its results are clusters, compared with the categories picked.
    split : model.SplitSummary or None
        The split the task names; ``None`` where it names none (describing a dataset with no split).
    feature_set : str or None
        The feature set ③'s windows are taken from; ``None`` where they were set by hand.
    groupings : sequence of str
        The label files a clustering's clusters are compared with besides (the experiment's ``groupings``).
    n_people : int or None
        Describing a dataset with no split: the people with at least one window, as ③ counts them; ``None`` where
        not counted.
    """
    lines = [analysis, _lower_first(_labels_line(task, clustering=clustering, groupings=groupings)),
             _lower_first(_windows_line(task["unit"], feature_set)),
             f"one result {_lower_first(LEVEL_WORDS[task['level']])}",
             _use_line(design, split, task, n_people=n_people)]
    if task.get("labelling") is not None:
        key = "clustering" if clustering else "regression" if task.get("target_kind") == "value" else "classification"
        lines.append(_lower_first(_recruitment_line(task.get("representative"), analysis=key)))
    return DesignSummary(heading=SUMMARY_HEADING,
                         lines=tuple(f"**{name}**: {line}" for name, line in zip(SUMMARY_NAMES, lines)))
