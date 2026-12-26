"""The task spec: which question a task asks, as a JSON file the user writes.

A task spec says **what question**: which label file, which of its states make
which class, how a unit gets its target, what a unit is, whose score is one row
(the level), which frozen split scores it, and whether the matched sets are
read. It does not say how a model is fitted or scored -- the signals, rungs,
protocol, aggregation, metrics and threshold policy belong to the experiment
spec, which holds a task spec.

An example of a file, its names and values invented::

    {
      "task": "trait_supervised",
      "labelling": "dx",
      "classes": {"case": ["case"], "control": ["control_a", "control_b"]},
      "positive_class": "case",
      "target_rule": "whole_unit_in_one_state",
      "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 1},
      "split": "my_split",
      "matched": true,
      "representative": {"column": "subsample", "values": ["random"]},
      "report_groups": {"control_a": ["control_a"]}
    }

``task`` names a **preset** (``tasks.presets``): it fills in every **axis** the
file leaves out -- ``level`` (``participant``), ``labelling_mode`` (``span``),
``target_rule`` (``whole_unit_in_one_state``) and ``unit.anchor``
(``calendar``) for ``trait_supervised`` -- so the file above is the same question
as one stating all four. A field the file sets wins over the preset.

The axes, as read:

- ``level``: whose score is one row, ``models.schema.LEVELS`` --
  ``participant``, ``session`` or ``occasion`` (a study's grouping of sessions
  into one assessment, a visit; it needs ``labelling_mode`` ``session``, and
  ``tasks.support`` refuses a label file without ``occasion_id``).
  ``episode`` is the state task's level, refused on any other task; ``unit``
  stays reserved. ``matched`` is allowed only at ``participant``.
- ``labelling_mode``: what a label row attaches to, :data:`LABELLING_MODES` --
  ``span`` (dated days) or ``session`` (a recording session).
- ``unit.anchor``: what the unit grid is anchored on, :data:`UNIT_ANCHORS` --
  ``calendar``; ``recording`` is designed later.

**The target kind** (``target_kind``, :data:`TARGET_KINDS`) says what a unit is
compared with: ``classes`` (absent means it) or ``value``, a number, which makes a
**regression** task. A value spec names
no ``classes``, ``positive_class``, ``report_groups``, ``matched``,
``mixed_participants`` or ``defined_by`` (each is about classes; refused); it
reads a session-mode value label file (span mode is refused), scores at
``session`` or ``occasion`` (``participant`` is refused: a person holds one value
per visit), and its rule is ``value_of_unit`` (the preset's axis resolves per
kind). ``representative`` keeps its meaning: the spread-dependent metrics (R²,
skill) are read on it. An example::

    {"task": "trait_supervised", "target_kind": "value", "labelling": "severity",
     "labelling_mode": "session", "level": "session", "split": "my_split",
     "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}}

**The question** (``question``, :data:`QUESTIONS`)
says what kind of answer the task asks for: ``prediction`` (a target per
scoring key, the default, never written by :meth:`TaskSpec.to_dict`) or
``clustering`` (groups among the scoring keys, ``trait_unsupervised``). Each
built preset pins its value, so a file seldom writes it and the preset's name
stays shorthand. A clustering task's task kind is ``clustering`` whatever its
classes (``targets.task_kind``). It reads a state labelling, whose classes say
what the clusters are read against and, where the experiment chooses by a
label-based metric, chosen by, or **no labelling** (``labelling: null``):
its units come from the coverage table alone, it names no ``classes``,
``positive_class``, ``representative`` or ``labelling_mode`` (refused beside a
null labelling, as are ``report_groups``, ``matched``,
``mixed_participants``, ``defined_by`` and ``target_rule``), and its target
kind is ``none`` (``models.schema.TARGET_COLUMNS``: no target column). A
clustering task scores at ``participant`` or ``session``; ``occasion`` needs a
label file's occasions. ``matched`` and ``report_groups`` are refused for
clustering: a clustering experiment reads its assignments against groupings
of its own (the experiment's ``groupings``).
**``split: null``** is allowed for a clustering task alone, for the
descriptive mode: ``models.experiment`` refuses it under any other
protocol, and on a root holding any frozen split. An example::

    {"task": "trait_unsupervised", "labelling": null, "level": "participant", "split": null,
     "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}}

**The state task** (``"task": "state"``, online novelty detection)
asks the question ``novelty`` and reads a
span-mode state labelling at level ``episode`` (one score per scored start),
its classes a hot class and a cold class, beside fields of its own
(:data:`STATE_FIELDS`, :data:`STATE_UNIT_FIELDS`), every one required and
refused on any other task: ``anchors`` and ``resumes`` (the events labellings
the detector stops and resumes learning at, read in those roles), ``cold_in``
(the labellings a day must be cold in to be cold for the participant, the
task's own among them), ``min_history_days`` (the burn-in, in valid days), and
in ``unit`` ``day_start_hour``, ``min_worn_hours`` and ``reset_after_days``
(the streamed day's start hour, the scored-window rule, the reset after a gap).
Its unit is one day at 3600 s with no gap budget (``unit.max_gap_days`` 0, read
by nothing: its days are the label timeline's). One optional field of its own
(:data:`STATE_OPTIONAL_FIELDS`), refused on any other task: ``hot_runs``
(``true`` or ``false``, absent meaning ``false``) says how a hot span is read.
Without it a hot span is one scored start's whole window, ``hot_pre + 1 +
hot_post`` days, its anchor ``label_start + hot_pre``. With it a hot span is a
**run** of hot days (a window's ready days, so a window may hold two runs with
a silence between), its start's anchor the first event of the ``anchors`` file
after the run's last day, and the labelling's hot window ``[H, 0]``
(``units.state_runs``). An example, its values illustrative::

    {"task": "state", "labelling": "my_state",
     "classes": {"hot": ["hot"], "cold": ["cold"]}, "positive_class": "hot",
     "cold_in": ["my_state", "other_state"],
     "anchors": "my_state__anchors", "resumes": "my_state__resumes", "min_history_days": 30,
     "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0, "anchor": "calendar",
              "day_start_hour": 6, "min_worn_hours": 10, "reset_after_days": 14},
     "split": "my_split", "representative": {"column": "subsample", "values": ["random"]}}

**Reserved fields** (:data:`RESERVED_FIELDS`) have a fixed name and meaning and
are refused while unbuilt: ``outputs`` (several conditions at once) and
``unit.context_days``. Each enters :meth:`TaskSpec.to_dict` only when set, once
built, so no existing hash moves when one arrives; the state task's fields
entered it so (none is written for another task).

Two levels of checking
----------------------
:func:`load` checks the spec **on its own**: every field known, every required
one present, the types, a state in at most one class, ``positive_class`` exactly
when there are two classes, a known target rule, a unit with no default for any
value that changes which units exist. Whether the spec fits a dataset root -- the
label file holds those states, the split has frozen folds, a coverage table
exists at that resolution -- is ``tasks.support``'s question, answered against
the data.

**The representative sample** (``representative``) says which scored people a
prevalence-dependent metric (AUPRC, the Brier score, ...) may be computed on:
absent means **none** (those metrics are refused); the column
form names the split column and values of a representative subsample (above,
``subsample == "random"``); the
string ``"all"`` (:data:`REPRESENTATIVE_ALL`) says everyone scored is one, as
on a cohort recruited for the question and scored whole.

**A state in no class is excluded, never a negative.** Were the label file
above to hold one more state, say ``unsure``, in no class, its units would not be
in the analysis at all.

**A person holding two classes** (``mixed_participants``). A *mixed participant*
holds units of two classes or more after the class mapping (states in no class
do not count). **Absent, they are kept, with a warning**, at level ``session``
or ``occasion`` (``units.people_in_several_states``,
``units.several_states_warning``): the split is by person, so nobody is fitted
and scored in one round, and RISE UP never chooses who goes in. One result per
person (level ``participant``) cannot be compared with two classes, so it is
refused for them, naming them and the ways out; a task reading matched sets
refuses them too (a matched set compares one person with their controls).
``"refuse"`` is an opt-in that refuses them at any level, with a count: a
curated root (one state per person, chosen outside ``riseup/``) asks RISE UP to
check the curation held. ``"exclude"`` was removed and is refused
with the reason. The constraint belongs to the task, never to the label file:
nothing is written to ``labels/``.

Identity
--------
:meth:`TaskSpec.to_dict` is the spec with every optional field and every axis
resolved, and :meth:`TaskSpec.spec_hash` a content hash of it. Two specs that
resolve to the same dict ask the same question. **The preset's name is not in
it**: it is shorthand for axes the dict already states, and
an experiment records it beside its spec (``spec_source``), outside the
identity.

Declarations: what the labels are made of
-----------------------------------------
``defined_by`` lists the families whose records decide who is in each class. A
report group may declare its own, written ``{"states": [...], "defined_by":
[...]}``: what its subset adds to the task's. The package never
interprets a name; it only intersects it with a covariate's ``derived_from``
(``preprocessing.tables.covariates.check_set``). Both are optional: an
experiment reading a ``covariates`` source refuses a task without them
(``models.experiment``), and every other rung runs as before.

**They are kept out of** :meth:`TaskSpec.to_dict` **and** :meth:`TaskSpec.spec_hash`.
A declaration changes no unit, and ``analysis.compare.COMPARABLE_FIELDS``
compares ``units.task_spec_hash``, so in the hash it would make two experiments
over identical units incomparable and move every existing ``task_spec_hash``.
They are recorded instead where they act: in each covariates source's run
inputs, which moves the run ids of exactly the rungs they affect, and in the
experiment spec as it runs (:meth:`TaskSpec.declarations`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import typing as t

from riseup.models import schema as models_schema
from riseup.models.tasks import presets, targets
from riseup.preprocessing import labeling, schema
from riseup.preprocessing.windowing import stream

__all__ = [
    "BUILT_TASKS",
    "DECLARED_TASKS",
    "LABELLING_MODES",
    "EXCLUDE_REMOVED",
    "MIXED_PARTICIPANTS",
    "NO_TARGET",
    "PREDICTION",
    "CLUSTERING_QUESTION",
    "NOVELTY_QUESTION",
    "QUESTIONS",
    "REPRESENTATIVE_ALL",
    "RESERVED_FIELDS",
    "STATE_FIELDS",
    "STATE_OPTIONAL_FIELDS",
    "STATE_UNIT_FIELDS",
    "TARGET_KINDS",
    "UNIT_ANCHORS",
    "Representative",
    "TaskSpec",
    "TaskSpecError",
    "UnitSpec",
    "load",
]

#: Presets that run today (``presets.PRESETS`` with ``built``).
BUILT_TASKS: tuple[str, ...] = tuple(name for name, p in presets.PRESETS.items() if p.built)

#: Presets declared and refused until built.
DECLARED_TASKS: tuple[str, ...] = tuple(name for name, p in presets.PRESETS.items() if not p.built)

#: What a label row attaches to: dated ``span`` days, or a recording ``session``.
#: Read from ``labeling.LABEL_FILE_MODES``, the one definition.
LABELLING_MODES: tuple[str, ...] = labeling.LABEL_FILE_MODES

#: What the unit grid is anchored on. ``recording`` (each recording's first day)
#: is designed later.
UNIT_ANCHORS: tuple[str, ...] = ("calendar",)

#: The target kinds built (``models.schema.TARGET_COLUMNS``, the one definition):
#: ``classes`` (a state names a class), ``value`` (a number, a regression task)
#: and ``none`` (:data:`NO_TARGET`: a task with no labelling, a clustering task
#: only, whose units carry no target). ``order`` is reserved
#: (``models.schema.RESERVED_TARGET_COLUMNS``).
TARGET_KINDS: tuple[str, ...] = tuple(models_schema.TARGET_COLUMNS)

#: The kinds of question a task asks (module docstring): ``prediction``, the
#: default (never written by :meth:`TaskSpec.to_dict`), ``clustering`` and ``novelty`` (the state task's).
#: Each built preset pins one (``presets.Preset.pinned``). Normative modelling will add its own.
PREDICTION: str = "prediction"
CLUSTERING_QUESTION: str = "clustering"
#: The state task's question:
#: does a person's day depart from their own normal before an episode is documented?
NOVELTY_QUESTION: str = "novelty"
QUESTIONS: tuple[str, ...] = (PREDICTION, CLUSTERING_QUESTION, NOVELTY_QUESTION)

#: The target kind of a task with no labelling (``labelling: null``, a clustering task only): its units
#: carry no target column (``models.schema.TARGET_COLUMNS["none"]`` is empty).
NO_TARGET: str = "none"

#: Reserved task-spec fields, refused while unbuilt (module docstring). Dotted
#: names live inside an object (``unit.context_days``).
RESERVED_FIELDS: tuple[str, ...] = ("outputs", "unit.context_days")

#: The state task's own fields (module docstring), each required there and refused on any other task: the events
#: labellings read in the roles ``anchors`` and ``resumes``, the cold-for-participant labellings, the burn-in.
STATE_FIELDS: tuple[str, ...] = ("anchors", "resumes", "cold_in", "min_history_days")
#: The state task's own optional fields (module docstring), refused on any other task: ``hot_runs``, whether a hot
#: span is a run of hot days anchored on the ``anchors`` file (``units.state_runs``) rather than a whole window.
STATE_OPTIONAL_FIELDS: tuple[str, ...] = ("hot_runs",)
#: The state task's own ``unit`` fields: the streamed day's start hour, the scored-window rule, the reset after a gap.
STATE_UNIT_FIELDS: tuple[str, ...] = ("day_start_hour", "min_worn_hours", "reset_after_days")

#: The state task's level (a scored start: ``models.schema.EPISODE``), refused on any other; ``unit`` stays reserved.
_STATE_LEVELS = ("unit", models_schema.EPISODE)
_EPISODE = models_schema.EPISODE
#: The resolution the state task's streamed day is built from (``preprocessing.windowing.stream``).
_STATE_EPOCH_LENGTH_S = stream.STREAM_EPOCH_LENGTH_S

_REQUIRED_FIELDS = ("task", "labelling", "classes", "target_rule", "unit", "split", "level", "labelling_mode")
#: ``representative: "all"``: everyone scored is a representative sample.
REPRESENTATIVE_ALL: str = "all"

_OPTIONAL_FIELDS = ("positive_class", "matched", "representative", "report_groups", "defined_by",
                    "mixed_participants", "target_kind", "question")

#: The fields a task with no labelling may not set: each reads a label file. Absent or in its resolved,
#: empty form (``TaskSpec.to_dict``) they are accepted, so a kept unlabelled task loads again.
_LABELLED_ONLY_FIELDS = ("classes", "positive_class", "representative", "labelling_mode", "report_groups", "matched",
                         "mixed_participants", "defined_by", "target_rule")

#: The fields a ``value`` spec may not set: each is about classes.
_CLASS_ONLY_FIELDS = ("classes", "positive_class", "report_groups", "matched", "mixed_participants", "defined_by")

#: What a task may ask of a person holding units of two classes (module docstring): ``refuse`` them
#: at any level. Absent keeps them, with a warning, where the level allows.
MIXED_PARTICIPANTS: tuple[str, ...] = ("refuse",)

#: Why ``mixed_participants: "exclude"`` is refused (removed).
EXCLUDE_REMOVED: str = (
    "mixed_participants 'exclude' was removed: RISE UP does not choose who goes in. A person in two "
    "classes is kept with a warning when the task scores each recording or visit (remove the field), or leave "
    "them out of the label file by a rule of your own; 'refuse' stops the task if anyone is in two classes")
_GROUP_FIELDS = ("states", "defined_by")
_UNIT_REQUIRED = ("epoch_length_s", "length", "step_size", "max_gap_days", "anchor")
_UNIT_OPTIONAL = STATE_UNIT_FIELDS
_RESERVED_TOP = tuple(f for f in RESERVED_FIELDS if "." not in f)
_RESERVED_UNIT = tuple(f.split(".", 1)[1] for f in RESERVED_FIELDS if f.startswith("unit."))


class TaskSpecError(ValueError):
    """A task spec that cannot be read as written."""


@dataclasses.dataclass(frozen=True)
class UnitSpec:
    """What a unit is: a span of whole days on the grid of one resolution.

    Attributes
    ----------
    epoch_length_s : int
        The resolution whose coverage table places the grid.
    length : int
        *L*, in whole days.
    step_size : int
        Days between unit starts, from 1 to *L*.
    max_gap_days : int
        The gap budget: a hole no wider than this is bridged inside a coverage
        block, a wider one ends it.
    anchor : str
        What the grid is anchored on (:data:`UNIT_ANCHORS`): ``calendar``, each
        coverage block's first day.

    A unit never spans two sessions: that is a rule of the task layer, not a
    setting (``units.unit_grid``). ``day_start_hour``, ``min_worn_hours`` and
    ``reset_after_days`` are the state task's (module docstring), ``None`` on
    every other.
    """

    epoch_length_s: int
    length: int
    step_size: int
    max_gap_days: int
    anchor: str
    day_start_hour: int | None = None
    min_worn_hours: int | None = None
    reset_after_days: int | None = None

    def to_dict(self) -> dict[str, t.Any]:
        """The unit as a task records it: the state task's fields only when set, so no other task's dict moves."""
        out = dataclasses.asdict(self)
        return {k: v for k, v in out.items() if k in _UNIT_REQUIRED or v is not None}


@dataclasses.dataclass(frozen=True)
class Representative:
    """The split column and values naming the representative subsample (say ``subsample == "random"``)."""

    column: str
    values: tuple[t.Any, ...]


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """One task spec, as read and checked by :func:`load`.

    Attributes mirror the file's fields, with its preset's axes filled in.
    ``task`` is the preset's name, kept for the record (never hashed).
    ``classes`` keeps the file's class order, each class's states sorted.
    ``matched`` is ``False`` when absent: matched sets are one study's design,
    never a default. ``hot_runs`` is the state task's (module docstring),
    ``False`` when absent and on every other task.

    ``defined_by`` is ``None`` when the file declares nothing (an empty tuple is
    a declaration: the labels are made of no record), and
    ``report_groups_defined_by`` holds the groups that declare their own, each
    sorted. Neither is in :meth:`to_dict` (module docstring).
    """

    task: str
    labelling: str | None
    classes: tuple[tuple[str, tuple[str, ...]], ...]
    target_rule: str | None
    unit: UnitSpec
    split: str | None
    level: str
    labelling_mode: str | None
    positive_class: str | None = None
    matched: bool = False
    representative: Representative | str | None = None
    report_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    defined_by: tuple[str, ...] | None = None
    report_groups_defined_by: tuple[tuple[str, tuple[str, ...]], ...] = ()
    mixed_participants: str | None = None
    target_kind: str = "classes"
    question: str = PREDICTION
    anchors: str | None = None
    resumes: str | None = None
    cold_in: tuple[str, ...] | None = None
    min_history_days: int | None = None
    hot_runs: bool = False

    @property
    def novelty(self) -> bool:
        """Whether the task asks the novelty question (:data:`NOVELTY_QUESTION`): the state task."""
        return self.question == NOVELTY_QUESTION

    @property
    def cold_class(self) -> str | None:
        """The state task's cold class: the class that is not ``positive_class``; ``None`` on another task."""
        if not self.novelty:
            return None
        return next(name for name, _ in self.classes if name != self.positive_class)

    @property
    def clustering(self) -> bool:
        """Whether the task asks the clustering question (:data:`CLUSTERING_QUESTION`)."""
        return self.question == CLUSTERING_QUESTION

    @property
    def labelled(self) -> bool:
        """Whether the task reads a label file (``False`` only for a clustering task's ``labelling: null``)."""
        return self.labelling is not None

    @property
    def class_names(self) -> tuple[str, ...]:
        """The class names, in the file's order."""
        return tuple(name for name, _ in self.classes)

    @property
    def class_of_state(self) -> dict[str, str]:
        """State name -> class name, for every state in some class."""
        return {state: name for name, states in self.classes for state in states}

    @property
    def states(self) -> tuple[str, ...]:
        """Every state in some class, sorted."""
        return tuple(sorted(self.class_of_state))

    @property
    def kind(self) -> str:
        """``"binary"``, ``"multiclass"``, ``"regression"`` or ``"clustering"`` (``targets.task_kind``): read from
        the question, then the target kind, then the class count."""
        return targets.task_kind(len(self.classes), target_kind=self.target_kind, question=self.question)

    @property
    def positive_states(self) -> tuple[str, ...]:
        """The states of ``positive_class``; empty for a multiclass spec."""
        return dict(self.classes).get(self.positive_class, ()) if self.positive_class else ()

    def group_defined_by(self, group: str) -> tuple[str, ...] | None:
        """The report group's own declaration, ``None`` when it declares none."""
        return dict(self.report_groups_defined_by).get(group)

    def declarations(self) -> dict[str, t.Any]:
        """What the labels are made of: ``{"defined_by": [...] or None, "report_groups": {group: [...] or None}}``.

        The form recorded beside a covariates source (``models.experiment``);
        never part of :meth:`to_dict` or :meth:`spec_hash` (module docstring).
        """
        return {
            "defined_by": None if self.defined_by is None else list(self.defined_by),
            "report_groups": {name: (None if self.group_defined_by(name) is None
                                     else list(self.group_defined_by(name)))
                              for name, _ in self.report_groups},
        }

    def to_dict(self) -> dict[str, t.Any]:
        """The spec with every optional field and axis resolved: the form recorded with a result.

        Exactly ``labelling``, ``level``, ``labelling_mode``, ``classes``,
        ``positive_class``, ``target_rule``, ``unit`` (with its ``anchor``),
        ``split``, ``matched``, ``representative`` and ``report_groups``, and
        ``mixed_participants`` only when set, so a spec without it keeps its
        hash; ``target_kind`` only when it is not ``"classes"``
        (a value spec writes ``classes`` ``{}``); ``question`` only when it is
        not ``"prediction"``, so no existing hash moves. A task with no
        labelling writes ``labelling``, ``labelling_mode`` and ``target_rule``
        null, ``classes`` ``{}``, and ``split`` null without one. The preset's name is left out (module docstring,
        Identity), and so are ``defined_by`` and the report groups'
        declarations, so a declaration never moves :meth:`spec_hash`; report
        groups are written as their states only.
        """
        out: dict[str, t.Any] = {
            "labelling": self.labelling,
            "level": self.level,
            "labelling_mode": self.labelling_mode,
            "classes": {name: list(states) for name, states in self.classes},
            "positive_class": self.positive_class,
            "target_rule": self.target_rule,
            "unit": self.unit.to_dict(),
            "split": self.split,
            "matched": self.matched,
            "representative": (self.representative if self.representative is None
                               or self.representative == REPRESENTATIVE_ALL else {
                "column": self.representative.column, "values": list(self.representative.values)}),
            "report_groups": {name: list(states) for name, states in self.report_groups},
        }
        if self.mixed_participants is not None:
            out["mixed_participants"] = self.mixed_participants
        if self.target_kind != "classes":
            # Only when not the classes default, so no existing task_spec_hash moves.
            out["target_kind"] = self.target_kind
        if self.question != PREDICTION:
            # Only when not the prediction default, so no existing task_spec_hash moves.
            out["question"] = self.question
        for name in STATE_FIELDS:
            # The state task's own fields, only when set: no other task's hash moves.
            value = getattr(self, name)
            if value is not None:
                out[name] = list(value) if isinstance(value, tuple) else value
        if self.hot_runs:
            # Only when set, so no state task reading whole windows moves its hash.
            out["hot_runs"] = True
        return out

    def spec_hash(self) -> str:
        """A content hash of :meth:`to_dict`, 16 hex characters."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def _fail(message: str) -> t.NoReturn:
    raise TaskSpecError(message)


def _whole_number(value: t.Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{where} must be a whole number, got {value!r}")
    if value < minimum:
        _fail(f"{where} must be at least {minimum}, got {value}")
    return int(value)


def _name(value: t.Any, where: str) -> str:
    # Class, group, split and label-file names reach file names, output names and
    # result tables, so they keep to the identifier alphabet.
    if not isinstance(value, str) or not schema.ID_PATTERN.fullmatch(value):
        _fail(f"{where} must be a non-empty name of letters, digits, '.', '_' or '-', got {value!r}")
    return value


def _states(value: t.Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        _fail(f"{where} must be a non-empty list of state names, got {value!r}")
    for state in value:
        if not isinstance(state, str) or not state:
            _fail(f"{where} holds {state!r}, which is not a state name")
    if len(set(value)) != len(value):
        _fail(f"{where} names a state twice")
    return tuple(sorted(value))


def _named_lists(value: t.Any, where: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if not isinstance(value, dict):
        _fail(f"{where} must map names to lists of states, got {type(value).__name__}")
    return tuple((_name(name, f"a name in {where}"), _states(states, f"{where}[{name!r}]"))
                 for name, states in value.items())


def _declared(value: t.Any, where: str) -> tuple[str, ...]:
    # Family names and "psychiatric": the identifier alphabet, each once, sorted
    # so the order a file lists them in means nothing.
    if not isinstance(value, list):
        _fail(f"{where} must be a list of the families (and \"psychiatric\") whose records decide membership, "
              f"got {value!r}")
    names = [_name(v, f"a name in {where}") for v in value]
    if len(set(names)) != len(names):
        _fail(f"{where} names a family twice")
    return tuple(sorted(names))


def _report_groups(value: t.Any) -> tuple[tuple, tuple]:
    """``report_groups``: each entry a list of states, or ``{"states": [...], "defined_by": [...]}``."""
    if not isinstance(value, dict):
        _fail(f"report_groups must map names to lists of states, got {type(value).__name__}")
    groups, declared = [], []
    for name, body in value.items():
        name = _name(name, "a name in report_groups")
        where = f"report_groups[{name!r}]"
        if isinstance(body, dict):
            unknown = sorted(set(body) - set(_GROUP_FIELDS))
            if unknown or "states" not in body:
                _fail(f"{where} must be a list of states or {{\"states\": [...], \"defined_by\": [...]}}, "
                      f"got fields {sorted(body)}")
            groups.append((name, _states(body["states"], f"{where}.states")))
            if "defined_by" in body:
                declared.append((name, _declared(body["defined_by"], f"{where}.defined_by")))
        else:
            groups.append((name, _states(body, where)))
    return tuple(groups), tuple(declared)


def _unit(value: t.Any, *, state: bool = False) -> UnitSpec:
    if not isinstance(value, dict):
        _fail(f"unit must be an object, got {type(value).__name__}")
    reserved = [k for k in _RESERVED_UNIT if k in value]
    if reserved:
        _fail(f"unit field(s) {reserved} are reserved; not built")
    own = [k for k in STATE_UNIT_FIELDS if k in value]
    if own and not state:
        _fail(f"unit field(s) {own} belong to the state task (online novelty detection), not to this task")
    unknown = sorted(set(value) - set(_UNIT_REQUIRED) - (set(_UNIT_OPTIONAL) if state else set()))
    if unknown:
        _fail(f"unit has unknown field(s) {unknown}; known: {sorted(_UNIT_REQUIRED)}"
              + (". A unit never spans two sessions, so there is nothing to set" if "respect_sessions" in unknown
                 else ""))
    missing = [k for k in _UNIT_REQUIRED if k not in value]
    if missing:
        _fail(f"unit lacks {missing}: each changes which units exist, so none has a default")
    epoch = _whole_number(value["epoch_length_s"], "unit.epoch_length_s", minimum=1)
    length = _whole_number(value["length"], "unit.length", minimum=1)
    step = _whole_number(value["step_size"], "unit.step_size", minimum=1)
    if step > length:
        _fail(f"unit.step_size ({step}) may not exceed unit.length ({length}): days would fall between units")
    gap = _whole_number(value["max_gap_days"], "unit.max_gap_days", minimum=0)
    anchor = value["anchor"]
    if anchor == "recording":
        _fail("unit.anchor 'recording' (each recording's first day) is designed later; use 'calendar'")
    if anchor not in UNIT_ANCHORS:
        _fail(f"unknown unit.anchor {anchor!r}; known: {list(UNIT_ANCHORS)}")
    if not state:
        return UnitSpec(epoch_length_s=epoch, length=length, step_size=step, max_gap_days=gap, anchor=anchor)
    lacking = [k for k in STATE_UNIT_FIELDS if k not in value]
    if lacking:
        _fail(f"unit lacks {lacking}: the state task's streamed day needs each (its start hour, the scored-window "
              "rule, the reset after a gap), and each decides which days are scored, so none has a default")
    if epoch != _STATE_EPOCH_LENGTH_S:
        _fail(f"unit.epoch_length_s is {epoch}, and the state task's streamed day is built from the hourly profile "
              f"({_STATE_EPOCH_LENGTH_S} s epochs)")
    if step != 1:
        _fail(f"unit.step_size is {step}, and the state task scores every day: 1")
    hour = _whole_number(value["day_start_hour"], "unit.day_start_hour", minimum=0)
    if hour > 23:
        _fail(f"unit.day_start_hour is a whole hour, 0 to 23, got {hour}")
    worn = _whole_number(value["min_worn_hours"], "unit.min_worn_hours", minimum=1)
    if worn > 24:
        _fail(f"unit.min_worn_hours is a whole number of hours, 1 to 24, got {worn}")
    reset = _whole_number(value["reset_after_days"], "unit.reset_after_days", minimum=1)
    return UnitSpec(epoch_length_s=epoch, length=length, step_size=step, max_gap_days=gap, anchor=anchor,
                    day_start_hour=hour, min_worn_hours=worn, reset_after_days=reset)


def _representative(value: t.Any) -> Representative | str | None:
    if value is None:
        return None
    if value == REPRESENTATIVE_ALL:
        return REPRESENTATIVE_ALL
    if not isinstance(value, dict) or set(value) != {"column", "values"}:
        _fail(f"representative must be {{\"column\": ..., \"values\": [...]}} or {REPRESENTATIVE_ALL!r}, "
              f"got {value!r}")
    column = value["column"]
    if not isinstance(column, str) or not column:
        _fail(f"representative.column must name a column of the split file, got {column!r}")
    values = value["values"]
    if not isinstance(values, list) or not values:
        _fail(f"representative.values must be a non-empty list, got {values!r}")
    for item in values:
        if isinstance(item, (dict, list)):
            _fail(f"representative.values holds {item!r}; values are strings, numbers or booleans")
    # Sorted, so the order a file lists them in does not move the spec's hash.
    return Representative(column=column, values=tuple(sorted(set(values), key=lambda v: (type(v).__name__, str(v)))))


def _target_rule(rule: t.Any, target_kind: str) -> str:
    """``target_rule`` checked: a known rule, of the spec's target kind (``targets.TargetRule.target_kind``)."""
    if not isinstance(rule, str) or rule not in targets.TARGET_RULES:
        _fail(f"unknown target_rule {rule!r}; known: {sorted(targets.TARGET_RULES)}")
    made = targets.TARGET_RULES[rule].target_kind
    if made != target_kind:
        _fail(f"target_rule {rule!r} makes {made} targets, and this spec's target_kind is {target_kind!r}; its "
              f"rules are {targets.rules_for(target_kind)}")
    return rule


def _load_value(raw: t.Mapping[str, t.Any], *, task: str, level: str, mode: str, labelling: str) -> TaskSpec:
    """A ``value`` spec (a regression task), after the axes and the class-only fields are checked.

    Session mode only (span-mode value files are built with the
    first cohort that needs one), scored per session or occasion (a person
    holds one value per visit, so a participant-level score would compare
    one number with several), its rule a value rule (``value_of_unit``).
    """
    if mode != "session":
        _fail(f"a value target reads a session-mode label file (span-mode values are not built yet); this spec "
              f"reads labelling_mode {mode!r}: set \"labelling_mode\": \"session\"")
    if level == "participant":
        _fail("a value target is refused at level 'participant': a person has one value per visit, so score at "
              "'session' or 'occasion' (each scored once, against its one value)")
    rule = _target_rule(raw["target_rule"], "value")
    return TaskSpec(
        task=task,
        labelling=labelling,
        classes=(),
        target_rule=rule,
        unit=_unit(raw["unit"]),
        split=_name(raw["split"], "split"),
        level=level,
        labelling_mode=mode,
        representative=_representative(raw.get("representative")),
        target_kind="value",
    )


def load(source: str | pathlib.Path | t.Mapping[str, t.Any]) -> TaskSpec:
    """Read a task spec from a JSON file, or from a dict already parsed, and check it on its own.

    Parameters
    ----------
    source : str, Path or mapping
        A path to the JSON file, or its parsed content.

    Returns
    -------
    TaskSpec

    Raises
    ------
    TaskSpecError
        Anything the spec gets wrong on its own (module docstring); the message
        names the field and what it accepts.
    FileNotFoundError
        No such file.
    """
    if isinstance(source, (str, pathlib.Path)):
        try:
            raw = json.loads(pathlib.Path(source).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            _fail(f"{source} is not valid JSON: {error}")
    else:
        raw = dict(source)
    if not isinstance(raw, dict):
        _fail(f"a task spec is a JSON object, got {type(raw).__name__}")

    reserved = [k for k in _RESERVED_TOP if k in raw]
    if reserved:
        _fail(f"field(s) {reserved} are reserved (outputs: several conditions at once); not built")
    unknown = sorted(set(raw) - set(_REQUIRED_FIELDS) - set(_OPTIONAL_FIELDS) - set(STATE_FIELDS)
                     - set(STATE_OPTIONAL_FIELDS))
    if unknown:
        _fail(f"unknown field(s) {unknown}; a task spec holds {sorted(_REQUIRED_FIELDS + _OPTIONAL_FIELDS)}, and "
              f"the state task's also {sorted(STATE_FIELDS + STATE_OPTIONAL_FIELDS)} (its own, refused on any "
              "other task). Signals, rungs, protocol and metrics belong to the experiment spec")
    if "task" not in raw:
        _fail("missing required field(s) ['task']: it names the preset the spec's axes are read through")

    task = raw["task"]
    if not isinstance(task, str) or task not in presets.PRESETS:
        _fail(f"unknown task {task!r}; built: {list(BUILT_TASKS)}, declared: {list(DECLARED_TASKS)}")
    if not presets.get(task).built:
        _fail(f"task {task!r} is declared but not built yet; built: {list(BUILT_TASKS)}")
    if presets.get(task).pinned.get("question") != NOVELTY_QUESTION:
        own = [k for k in (*STATE_FIELDS, *STATE_OPTIONAL_FIELDS) if k in raw]
        if own:
            _fail(f"field(s) {own} belong to the state task (online novelty detection), not to the {task!r} task")
    if "labelling" in raw and raw["labelling"] is None:
        # No labelling: a clustering task's units from the coverage table alone, no target.
        return _load_unlabelled(raw, task=task)
    target_kind = raw.get("target_kind", "classes")
    if target_kind == NO_TARGET:
        _fail(f"target_kind {NO_TARGET!r} is a task with no labelling (\"labelling\": null, a clustering task "
              "only), and this spec names a labelling: remove target_kind, or set \"labelling\": null")
    if target_kind not in TARGET_KINDS:
        reserved = " (reserved, not built)" if target_kind in models_schema.RESERVED_TARGET_COLUMNS else ""
        _fail(f"unknown target_kind {target_kind!r}{reserved}; built: {list(TARGET_KINDS)}")
    if target_kind != "classes":
        # The resolved form (TaskSpec.to_dict: classes {}, positive_class null, matched false, report_groups {})
        # names nothing, so a kept value task loads again; any other value is refused.
        stray = [k for k in _CLASS_ONLY_FIELDS if k in raw and raw[k] not in (None, False, {}, [])]
        if stray:
            _fail(f"field(s) {stray} are about classes, and this spec's target_kind is {target_kind!r}: a value "
                  "target names no class, no positive class, no report group and no matched set; remove them")
    raw = presets.expand(raw)
    question = _question(raw)
    if question == NOVELTY_QUESTION:
        return _load_state(raw, task=task, target_kind=target_kind)
    if question == CLUSTERING_QUESTION and target_kind != "classes":
        _fail(f"a clustering task reads its classes from a state labelling, or no labelling (\"labelling\": null); "
              f"this spec's target_kind is {target_kind!r}: a value target is a prediction task's")
    required = [k for k in _REQUIRED_FIELDS if not (k == "classes" and target_kind != "classes")]
    missing = [k for k in required if k not in raw]
    if missing:
        _fail(f"missing required field(s) {missing}")
    if raw.get("split", "") is None and question != CLUSTERING_QUESTION:
        _fail("split is null, which is allowed for a clustering task's descriptive mode only: a prediction task "
              "fits, chooses and scores on the people a frozen split holds out from pre-training; name the split")
    given = raw.get("representative")
    if raw.get("split", "") is None and isinstance(given, dict):
        _fail("representative names a column of the split, and split is null: with no split, everyone clustered is "
              "the sample (\"representative\": \"all\") or none is named")

    level = raw["level"]
    if level == _EPISODE:
        _fail(f"level {level!r} is the state task's (one score per scored start), not this task's; built here: "
              f"{[lv for lv in models_schema.LEVELS if lv != _EPISODE]}")
    if level in _STATE_LEVELS:
        _fail(f"level {level!r} is reserved for the state task, not built; built: {list(models_schema.LEVELS)}")
    if level not in models_schema.LEVELS:
        _fail(f"unknown level {level!r}; built: {list(models_schema.LEVELS)}")
    mode = raw["labelling_mode"]
    if mode not in LABELLING_MODES:
        _fail(f"unknown labelling_mode {mode!r}; known: {list(LABELLING_MODES)}")
    if level == "occasion" and mode != "session":
        # An occasion groups recording sessions: only a session-mode file names them.
        _fail(f"level 'occasion' scores each occasion (a study's grouping of sessions, a visit) once, and only a "
              f"session-mode label file names occasions (its occasion_id column); this spec reads labelling_mode "
              f"{mode!r}: set \"labelling_mode\": \"session\" and name a file carrying occasion_id")

    labelling = _name(raw["labelling"], "labelling (a label file's stem)")

    if target_kind == "value":
        return _load_value(raw, task=task, level=level, mode=mode, labelling=labelling)

    classes = _named_lists(raw["classes"], "classes")
    if len(classes) < 2:
        _fail(f"classes must name at least two classes, got {len(classes)}")
    owner: dict[str, str] = {}
    for name, states in classes:
        for state in states:
            if state in owner:
                _fail(f"state {state!r} is in two classes, {owner[state]!r} and {name!r}")
            owner[state] = name

    kind = targets.task_kind(len(classes))
    positive = raw.get("positive_class")
    if positive is not None and not isinstance(positive, str):
        _fail(f"positive_class must be a class name, got {positive!r}")
    if kind == targets.BINARY:
        if positive is None:
            _fail("positive_class is required for two classes: it says which class is 1, so AUROC has a direction")
        if positive not in dict(classes):
            _fail(f"positive_class {positive!r} is not one of the classes {[n for n, _ in classes]}")
    elif positive is not None:
        _fail(f"positive_class is for a binary task; this spec has {len(classes)} classes")

    rule = _target_rule(raw["target_rule"], "classes")

    split = None if raw["split"] is None else _name(raw["split"], "split")

    matched = raw.get("matched", False)
    if not isinstance(matched, bool):
        _fail(f"matched must be true or false, got {matched!r}")
    if question == CLUSTERING_QUESTION and (matched or raw.get("report_groups")):
        # Clustering reads its assignments against groupings the experiment names;
        # matched readings for clustering are a later delivery.
        _fail("matched and report_groups are refused for a clustering task: its assignments are read against the "
              "experiment's groupings (label files on the root, \"groupings\": [...]); matched readings for "
              "clustering are not built")
    if matched and kind != targets.BINARY:
        _fail("matched is for a binary task: a matched set is one case and its controls")
    if matched and mode != "span":
        _fail(f"matched is for labelling_mode 'span': a matched set compares dated periods, and this spec reads "
              f"labelling_mode {mode!r}")
    if matched and level != "participant":
        _fail(f"matched is for level 'participant': a matched set compares people, and this spec scores at "
              f"level {level!r}")

    mixed = raw.get("mixed_participants")
    if mixed == "exclude":
        _fail(EXCLUDE_REMOVED)
    if mixed is not None and mixed not in MIXED_PARTICIPANTS:
        _fail(f"mixed_participants must be one of {list(MIXED_PARTICIPANTS)} or absent, got {mixed!r}")

    groups, groups_declared = _report_groups(raw.get("report_groups") or {})
    for name, states in groups:
        stray = sorted(set(states) - set(owner))
        if stray:
            _fail(f"report_groups[{name!r}] names state(s) {stray} that are in no class")

    return TaskSpec(
        task=task,
        labelling=labelling,
        classes=classes,
        target_rule=rule,
        unit=_unit(raw["unit"]),
        split=split,
        level=level,
        labelling_mode=mode,
        positive_class=positive,
        matched=matched,
        representative=_representative(raw.get("representative")),
        report_groups=groups,
        defined_by=None if raw.get("defined_by") is None else _declared(raw["defined_by"], "defined_by"),
        report_groups_defined_by=groups_declared,
        mixed_participants=mixed,
        target_kind="classes",
        question=question,
    )


def _question(raw: t.Mapping[str, t.Any]) -> str:
    """The resolved ``question`` (filled by the preset, ``presets.expand``), checked against :data:`QUESTIONS`."""
    question = raw.get("question", PREDICTION)
    if question not in QUESTIONS:
        _fail(f"unknown question {question!r}; known: {list(QUESTIONS)}")
    return question


def _load_unlabelled(written: t.Mapping[str, t.Any], *, task: str) -> TaskSpec:
    """A task with no labelling (``"labelling": null``), as the file wrote it.

    Only a clustering task reads none: its units are the coverage table's
    alone, with no target (:data:`NO_TARGET`), at ``participant`` or
    ``session`` (an occasion is named by a label file). The labelled-only
    fields (:data:`_LABELLED_ONLY_FIELDS`) are refused unless absent or in the
    resolved, empty form :meth:`TaskSpec.to_dict` writes, which is why this
    reads the file before the preset fills its axes. ``split`` may be null (the
    descriptive mode).
    """
    raw = presets.expand(written)
    question = _question(raw)
    if question != CLUSTERING_QUESTION:
        _fail(f"labelling is null, and only a clustering task reads no labelling: its "
              f"units come from the coverage table alone. A {question} task is compared with labels: name a label "
              "file")
    stray = [k for k in _LABELLED_ONLY_FIELDS if k in written and written[k] not in (None, False, {}, [])]
    if stray:
        _fail(f"field(s) {stray} read a label file, and labelling is null: a task with no labelling names "
              "no classes, positive class, representative sample, labelling mode, target rule, report group, "
              "matched set or mixed-participants rule; remove them")
    kind = written.get("target_kind", NO_TARGET)
    if kind != NO_TARGET:
        _fail(f"target_kind {kind!r} reads a label file, and labelling is null: a task with no labelling has no "
              f"target (target_kind {NO_TARGET!r}); remove target_kind")
    missing = [k for k in ("unit", "split", "level") if k not in raw]
    if missing:
        _fail(f"missing required field(s) {missing} (\"split\": null for the descriptive mode with no split)")
    level = raw["level"]
    if level == "occasion":
        _fail("level 'occasion' groups sessions by a label file's occasion_id, and labelling is null: score at "
              "'participant' or 'session'")
    if level in _STATE_LEVELS or level not in models_schema.LEVELS:
        _fail(f"unknown level {level!r}; a task with no labelling scores at 'participant' or 'session'")
    return TaskSpec(
        task=task,
        labelling=None,
        classes=(),
        target_rule=None,
        unit=_unit(raw["unit"]),
        split=None if raw["split"] is None else _name(raw["split"], "split"),
        level=level,
        labelling_mode=None,
        target_kind=NO_TARGET,
        question=question,
    )


#: The fields the state task refuses: each is about a population task's units or classes.
_STATE_REFUSED_FIELDS = ("matched", "report_groups", "mixed_participants", "defined_by")


def _load_state(raw: t.Mapping[str, t.Any], *, task: str, target_kind: str) -> TaskSpec:
    """The state task's spec (module docstring), after the preset filled its axes.

    Two classes, the hot one named by ``positive_class``; the state task's own fields, every one required, and
    ``hot_runs`` (true or false, absent false); a span-mode state labelling at level ``episode``; the unit of one day
    at 3600 s.
    """
    if target_kind != "classes":
        _fail(f"the state task reads a state labelling's hot and cold days; target_kind {target_kind!r} is refused")
    stray = [k for k in _STATE_REFUSED_FIELDS if k in raw and raw[k] not in (None, False, {}, [])]
    if stray:
        _fail(f"field(s) {stray} are refused for the state task: it scores each start of an episode on a person's "
              "own past, with no matched set, report group or class mixing")
    missing = [k for k in (*_REQUIRED_FIELDS, "positive_class", *STATE_FIELDS) if k not in raw or raw[k] is None]
    if missing:
        _fail(f"missing required field(s) {missing}: the state task needs each, and none has a default")
    if raw["level"] != _EPISODE or raw["labelling_mode"] != "span":
        _fail(f"the state task scores at level {_EPISODE!r} on a span-mode labelling; got level {raw['level']!r}, "
              f"labelling_mode {raw['labelling_mode']!r}")
    labelling = _name(raw["labelling"], "labelling (a label file's stem)")
    classes = _named_lists(raw["classes"], "classes")
    if len(classes) != 2:
        _fail(f"the state task's classes are two, a hot class and a cold class; got {len(classes)}")
    owner: dict[str, str] = {}
    for name, states in classes:
        for state in states:
            if state in owner:
                _fail(f"state {state!r} is in two classes, {owner[state]!r} and {name!r}")
            owner[state] = name
    positive = raw["positive_class"]
    if positive not in dict(classes):
        _fail(f"positive_class {positive!r} is not one of the classes {[n for n, _ in classes]}: it names the hot "
              "class, whose spans are the scored starts")
    rule = _target_rule(raw["target_rule"], "classes")
    cold_in = raw["cold_in"]
    if not isinstance(cold_in, list) or not cold_in:
        _fail(f"cold_in is a non-empty list of label file stems, got {cold_in!r}")
    cold_in = tuple(_name(v, "a name in cold_in") for v in cold_in)
    if len(set(cold_in)) != len(cold_in):
        _fail("cold_in names a labelling twice")
    if labelling not in cold_in:
        _fail(f"cold_in names {list(cold_in)}, and not the task's own labelling {labelling!r}: a day cold for the "
              "participant is cold in it too")
    cold_in = tuple(sorted(cold_in))  # a set of labellings: the order a file lists them in is no part of the question
    anchors = _name(raw["anchors"], "anchors (an events labelling's stem)")
    resumes = _name(raw["resumes"], "resumes (an events labelling's stem)")
    if anchors == resumes:
        _fail("anchors and resumes name one file: they are two events labellings")
    history = _whole_number(raw["min_history_days"], "min_history_days", minimum=2)
    if history % 2:
        _fail(f"min_history_days is an even number (its first half fits, its second seeds), got {history}")
    split = _name(raw["split"], "split")
    hot_runs = raw.get("hot_runs", False)
    if not isinstance(hot_runs, bool):
        _fail(f"hot_runs must be true or false, got {hot_runs!r}")
    return TaskSpec(
        task=task,
        labelling=labelling,
        classes=classes,
        target_rule=rule,
        unit=_unit(raw["unit"], state=True),
        split=split,
        level=_EPISODE,
        labelling_mode="span",
        positive_class=positive,
        representative=_representative(raw.get("representative")),
        target_kind="classes",
        question=NOVELTY_QUESTION,
        anchors=anchors,
        resumes=resumes,
        cold_in=cold_in,
        min_history_days=history,
        hot_runs=hot_runs,
    )

