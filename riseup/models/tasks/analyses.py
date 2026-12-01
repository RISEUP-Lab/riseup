"""The analyses: the kinds of question a researcher can ask of a cohort, as data.

An **analysis** is what the dashboard's Study design tab offers first --
classification, regression, clustering, and the analyses it lists but does not run
(online novelty detection, ranking, normative modelling); self-supervised
pre-training is declared too, run from the library alone and never listed by
the page. It is not a new kind of task: each analysis the page runs is a
task spec of one preset and one or more target kinds, so it is declared here
by those axes (its ``question``, ``spec.QUESTIONS``; its ``target_kinds``,
``spec.TARGET_KINDS``), and its preset is found from its question
(:func:`preset_for`, through ``presets.for_question``), never named. A new
analysis is a new entry of :data:`ANALYSES`, never a new page.

Each entry says, in the page's words, what it does (:attr:`Analysis.asks`),
why it matters (:attr:`Analysis.why`) and how it uses labels (:attr:`Analysis.label_use`, said where the
labels are chosen), whether the page can run it (:attr:`Analysis.status`, one of
:data:`STATUSES`), whether it needs a label file (:attr:`Analysis.labels`, one
of :data:`LABEL_NEEDS`), what happens to a person holding several labels
(:attr:`Analysis.several_labels`, one of :data:`SEVERAL_LABELS`), and how a
scoring key's units become its one answer (:attr:`Analysis.unit_aggregation`,
an ``analysis.aggregate.AGGREGATORS`` key). ``support.check_analyses`` answers,
for a root, which of them it can run and on which label file.

Pure data: nothing here reads a root, and nothing imports torch (a test holds
it). The words with a constant elsewhere are imported (the questions, the task
kinds); two are written out, each held by ``tests/models/tasks/test_analyses.py``:
the aggregators' names, because ``riseup.models`` may not import
``riseup.analysis``, and the target kinds ``classes`` and ``value``, which no
constant names (``spec.TARGET_KINDS`` lists them).
"""

from __future__ import annotations

import dataclasses

from riseup.models import schema as models_schema
from riseup.models.tasks import presets
from riseup.models.tasks import spec as task_spec

__all__ = [
    "ANALYSES",
    "Analysis",
    "LABEL_NEEDS",
    "SEVERAL_LABELS",
    "STATUSES",
    "STATUS_REASONS",
    "preset_for",
]

#: Where an analysis runs: ``dashboard`` (the page builds and runs its spec), ``command_line`` (built in the
#: library and run from a terminal, under development), ``planned`` (not built) or ``library`` (in the
#: library and its documentation only, run from a terminal and never on the page: self-supervised pre-training, which
#: clinicians will not run from a dashboard). The page lists ``command_line`` as "Runs from a terminal, under
#: development." and ``planned`` as "Not built.", neither clickable, and says nothing more of them; it never lists
#: ``library``.
STATUSES: tuple[str, ...] = ("dashboard", "command_line", "planned", "library")

#: Whether an analysis reads a label file: ``required`` (its target comes from one, and it does not run without
#: it), ``optional`` (it runs with none, its result then unvalidated, or reads one against its result: clustering)
#: or ``none`` (it reads no label: pre-training learns from the recordings alone).
LABEL_NEEDS: tuple[str, ...] = ("required", "optional", "none")

#: What happens to a person holding several labels. ``kept_per_visit``: kept where each visit is
#: scored (a ``session`` or ``occasion`` level), with a warning, the person still one cross-validation group so
#: their visits stay on one side of every fit (``models.schema.CV_GROUP_KEY``); refused where each person is
#: scored once (``units.build_units``), the ways out being to score per visit, merge the states into one class, or
#: curate the label file. ``within_person``: a person's labels change over the record by design -- the state task's
#: hot and cold days, each day scored on the person's own past -- so several labels are the data, not a conflict.
SEVERAL_LABELS: tuple[str, ...] = ("kept_per_visit", "within_person")

#: Why an analysis has no answer on any root, by status: the reason ``support.check_analyses`` gives it, in plain
#: words. ``None`` for ``dashboard``, whose answer is the root's. A
#: ``library`` analysis keeps its row in the library's report, saying it is never on the page; the page leaves it out.
STATUS_REASONS: dict[str, str | None] = {
    "dashboard": None,
    "command_line": "not in the dashboard; it runs from a terminal, under development",
    "planned": "not built",
    "library": "in the library only, never in the dashboard; it runs from the command line",
}


@dataclasses.dataclass(frozen=True)
class Analysis:
    """One analysis: what it does and why it matters, where it runs, and the task axes it is made of.

    Attributes
    ----------
    key : str
        Its name in code: ``classification``, ``regression``, ``clustering``,
        ``novelty``, ``ranking``, ``normative``, ``pretraining``.
    name : str
        Its name in the page's words ("Classification").
    asks : str
        What it does, in a sentence or two, for a reader who does not code
        (the page shows it beside the name). The field keeps the name the
        support frame's word columns read (``experiments.compose``).
    why : str
        Why it matters, in a sentence, for the same reader (the page shows it
        beneath, after "Why it matters:").
    status : str
        One of :data:`STATUSES`.
    docs : str
        The docs page that introduces it, as its path under ``docs/``
        (``"models/developer-guide/novelty.md"``, with an optional
        ``#anchor``): the form ``viz.docs.docs_link`` takes.
    label_use : str or None
        How it uses labels, in a sentence for the same reader: the page
        shows it beneath the definition of a label, in the pane choosing
        the labels (Study design's ②). Required of a ``dashboard``
        analysis; ``None`` for the others, a ``command_line`` or
        ``planned`` one bringing its own when it joins the dashboard.
    question : str or None
        The task spec's ``question`` (``spec.QUESTIONS``), which finds its
        preset (:func:`preset_for`); ``None`` where no task spec runs it.
    target_kinds : tuple of str
        The target kinds it accepts (``spec.TARGET_KINDS``): ``classes`` reads
        a state label file, ``value`` a value label file, ``none`` no label
        file (``models.schema.LABEL_KIND_OF_TARGET``).
    task_kinds : tuple of str
        The task kinds its specs make (``models.schema.TASK_KINDS``), so the
        models it may name are those whose ``ModelSpec.task_kinds`` declare
        one of them.
    labels : str or None
        One of :data:`LABEL_NEEDS`.
    several_labels : str or None
        One of :data:`SEVERAL_LABELS`.
    unit_aggregation : str or None
        How a scoring key's units become its one answer: an
        ``analysis.aggregate.AGGREGATORS`` key, applying to every one of
        :attr:`task_kinds` (``Aggregator.kinds``). ``None`` where no unit is
        aggregated.

    Raises
    ------
    ValueError
        A field outside its vocabulary, or a ``dashboard`` analysis with no
        ``question`` (the page runs it through a task spec) or no
        ``label_use`` (the page says it where the labels are chosen).
    """

    key: str
    name: str
    asks: str
    why: str
    status: str
    docs: str
    label_use: str | None = None
    question: str | None = None
    target_kinds: tuple[str, ...] = ()
    task_kinds: tuple[str, ...] = ()
    labels: str | None = None
    several_labels: str | None = None
    unit_aggregation: str | None = None

    def __post_init__(self) -> None:
        checks = (
            ("status", (self.status,), STATUSES),
            ("question", () if self.question is None else (self.question,), task_spec.QUESTIONS),
            ("target_kinds", self.target_kinds, task_spec.TARGET_KINDS),
            ("task_kinds", self.task_kinds, models_schema.TASK_KINDS),
            ("labels", () if self.labels is None else (self.labels,), LABEL_NEEDS),
            ("several_labels", () if self.several_labels is None else (self.several_labels,), SEVERAL_LABELS),
        )
        for field, values, known in checks:
            unknown = [v for v in values if v not in known]
            if unknown:
                raise ValueError(f"analysis {self.key!r}: {field} {unknown} not among {list(known)}")
        if self.status == "dashboard" and self.question is None:
            raise ValueError(f"analysis {self.key!r} runs in the dashboard, which runs it through a task spec: "
                             "it needs a question")
        if self.status == "dashboard" and not self.label_use:
            raise ValueError(f"analysis {self.key!r} runs in the dashboard, whose labels pane says how it uses "
                             "labels: it needs a label_use")


#: Every analysis, by key, in the order the page lists them.
ANALYSES: dict[str, Analysis] = {a.key: a for a in (
    Analysis(
        key="classification", name="Classification",
        asks=("Map wearable data to distinct categories for a person or a recording session (e.g. clinical case vs "
              "healthy control). The model learns from people whose category is known and is judged on people it "
              "has never seen."),
        why="It tests whether rest-activity patterns carry a signature of a diagnosis or a clinical state.",
        status="dashboard", docs="models/developer-guide/tasks.md",
        label_use="Classification learns from labels that are categories (e.g. bipolar disorder).",
        question=task_spec.PREDICTION, target_kinds=("classes",),
        task_kinds=(models_schema.BINARY, models_schema.MULTICLASS),
        labels="required", several_labels="kept_per_visit", unit_aggregation="mean_probability",
    ),
    Analysis(
        key="regression", name="Regression",
        asks="Map wearable data to a number for each recording session (e.g. a depression rating-scale total).",
        why=("It estimates symptom severity on a continuous scale rather than in categories, so a model can tell mild "
             "from severe."),
        status="dashboard", docs="models/developer-guide/target-kinds.md",
        label_use="Regression learns from labels that are numbers (e.g. 17 on a depression rating scale).",
        question=task_spec.PREDICTION, target_kinds=("value",),
        task_kinds=(models_schema.REGRESSION,),
        labels="required", several_labels="kept_per_visit", unit_aggregation="mean_value",
    ),
    Analysis(
        key="clustering", name="Clustering",
        asks=("Find clusters of people, or recording sessions, whose wearable data are alike, with no label guiding "
              "them (e.g. distinct rest-activity profiles). The clusters can then be compared with clinical labels."),
        why="It can suggest subgroups that diagnoses do not capture.",
        status="dashboard", docs="models/developer-guide/clustering.md",
        label_use=("Clustering finds its clusters in the wearable data alone, never in labels. You may compare the "
                   "clusters with the categories of clinical or demographic labels (e.g. diagnosis, sex)."),
        question=task_spec.CLUSTERING_QUESTION, target_kinds=("classes", task_spec.NO_TARGET),
        task_kinds=(models_schema.CLUSTERING,),
        labels="optional", several_labels="kept_per_visit", unit_aggregation="key_value",
    ),
    Analysis(
        key="novelty", name="Online novelty detection",
        asks="Flag the days when a person's wearable data depart from their own usual pattern.",
        why="It asks whether a change from the person's own baseline precedes a new episode.",
        status="command_line", docs="models/developer-guide/novelty.md",
        question=task_spec.NOVELTY_QUESTION, target_kinds=("classes",),
        task_kinds=(models_schema.NOVELTY,),
        labels="required", several_labels="within_person",
    ),
    Analysis(
        key="ranking", name="Ranking",
        asks="Order people, or recording sessions, by a label (e.g. from least to most severe).",
        why="It is useful when the order is more trustworthy than the exact score.",
        status="planned", docs="models/developer-guide/target-kinds.md#words-used-here",
    ),
    Analysis(
        key="normative", name="Normative modelling",
        asks=("Measure how far each person's wearable data sit from what is typical for people like them (e.g. the "
              "same age and sex)."),
        why="Each person gets their own deviation score, instead of a comparison of averages.",
        status="planned", docs="models/developer-guide/clustering.md#not-built-yet",
    ),
    Analysis(
        key="pretraining", name="Self-supervised pre-training",
        asks=("Learn a general summary of wearable data from the recordings alone, with no clinical labels, to reuse "
              "in the analyses above."),
        why="It makes use of large unlabelled datasets when labelled ones are small.",
        status="library", docs="models/training.md",
        labels="none",
    ),
)}


def preset_for(analysis: Analysis) -> presets.Preset | None:
    """The task preset an analysis's specs name: the built one pinning its question (``presets.for_question``).

    ``None`` for an analysis no task spec runs (``question`` ``None``:
    pre-training, and the planned ones).
    """
    return None if analysis.question is None else presets.for_question(analysis.question)
