"""Presets: named settings of a task spec's axes.

A task spec answers one question along a few **axes** -- the task fields whose
values decide what kind of question it is: ``level`` (whose score is one row:
a participant, a session), ``labelling_mode`` (what a label row attaches to:
dated ``span`` days or a recording ``session``), ``target_rule`` (how a unit's
days make its target) and ``unit.anchor`` (what the unit grid is anchored on).
A fifth axis, ``question`` (``spec.QUESTIONS``),
says what kind of answer is asked: each built preset **pins** it --
``prediction`` for ``trait_supervised``, ``clustering`` for
``trait_unsupervised``, ``novelty`` for ``state`` -- so a file need not write it, and a supervised file
saying ``"question": "clustering"`` is refused (:func:`expand`).
A **preset** fills in the axes a file leaves out, so the familiar question needs
only its name::

    {"task": "trait_supervised", "labelling": "depressive_trait", ...}

reads as if the file had also said ``"level": "participant"``,
``"labelling_mode": "span"``, ``"target_rule": "whole_unit_in_one_state"`` and
``"unit": {..., "anchor": "calendar"}``. A field the file sets wins over the
preset's axis; a field the preset **pins** may not be contradicted.

The preset's name is shorthand: it is recorded with an experiment
(``spec_source``) and never hashed. Two specs that resolve to
the same axes ask the same question, whichever preset they named.

**This module is the only place a preset's name is written** (a test sweeps
``riseup/`` for any other): a module that needs to know something about a task
asks its preset (:func:`get`) for the property, never compares the name. That
is what lets a cohort's label catalogue say ``"task": "state"`` without the
package reading it: the protection a name check gave now comes from the
data, a participant-level task refusing a person who holds two classes
(``units.build_units``).
"""

from __future__ import annotations

import copy
import dataclasses
import typing as t

__all__ = ["PRESETS", "Preset", "expand", "for_question", "get"]


@dataclasses.dataclass(frozen=True)
class Preset:
    """One preset: what it fills in, what it forbids, and what it needs.

    Attributes
    ----------
    name : str
        The value of a task spec's ``task`` field.
    built : bool
        Whether a spec naming it runs today; an unbuilt preset is refused by
        ``spec.load`` as "declared but not built".
    axes : mapping
        Dotted field -> value filled in when the file leaves the field out:
        ``level``, ``labelling_mode``, ``target_rule``, ``unit.anchor`` and
        ``question``.
    pinned : mapping
        Dotted field -> the only value a file may set it to.
    protocols : tuple of str
        The experiment protocols the preset allows (``models.experiment.PROTOCOLS``'
        words): ``experiment.load_experiment`` refuses any other.
    fit_reads_labels : bool
        Whether a fit is handed targets at all (a supervised fit is; an
        unsupervised one or a detector is not).
    matched_sets_task : str or None
        The ``task`` value its sets carry in a matched-sets file
        (``splits.MATCHED_SET_COLUMNS``); ``None`` when it reads no sets.
    requirements : tuple of str
        What it needs of a root, in words, for ``support.check_root``.
    keep_untargeted : bool
        Whether a window the target rule gives no target is still a unit:
        a supervised task drops it (its fit and its score need a
        target); novelty detection keeps every day. When kept, its target
        columns are null (``units.build_units``).
    target_rules : mapping
        Target kind -> the ``target_rule`` axis filled in for a spec of that
        kind (``models.schema.TARGET_COLUMNS``); the ``classes`` one is
        ``axes["target_rule"]``. A kind absent here takes no default rule.
    """

    name: str
    built: bool
    axes: t.Mapping[str, t.Any]
    pinned: t.Mapping[str, t.Any]
    protocols: tuple[str, ...]
    fit_reads_labels: bool
    matched_sets_task: str | None
    requirements: tuple[str, ...]
    keep_untargeted: bool = False
    target_rules: t.Mapping[str, str] = dataclasses.field(default_factory=dict)


_TRAIT_AXES = {
    "level": "participant",
    "labelling_mode": "span",
    "target_rule": "whole_unit_in_one_state",
    "unit.anchor": "calendar",
}

#: Every preset, by name, in the order ``support.check_root`` reports them.
PRESETS: dict[str, Preset] = {
    "trait_supervised": Preset(
        name="trait_supervised",
        built=True,
        axes={**_TRAIT_AXES, "question": "prediction"},
        # The question is the preset's: a supervised file may not ask another.
        pinned={"question": "prediction"},
        protocols=("single_split", "nested_cv", "apply"),
        fit_reads_labels=True,
        matched_sets_task="trait",
        requirements=(
            "a complete coverage table at the unit's resolution",
            "a label file in the spec's labelling_mode holding every state the spec names, giving at least "
            "two classes (session mode: a store that records sessions; level occasion: a session-mode file "
            "whose occasion_id groups its sessions)",
            "a frozen split (with frozen parts under nested_cv, task sets under single_split)",
            "only the people held out from pre-training (pretrain_held_out) are scored",
            "under nested_cv, every class present in every part",
            "with matched, frozen matched sets for the labelling and its case states",
            "a value target (target_kind \"value\"): a session-mode value label file, scored per session or "
            "occasion, every role holding units",
        ),
        keep_untargeted=False,
        target_rules={"classes": "whole_unit_in_one_state", "value": "value_of_unit"},
    ),
    "trait_unsupervised": Preset(
        name="trait_unsupervised",
        built=True,
        axes={**_TRAIT_AXES, "question": "clustering"},
        pinned={"question": "clustering"},
        # No task but pre-training reads pretrain_fit; clustering works inside pretrain_held_out's roles, its
        # labels choosing on task_select where they exist; the descriptive mode fits and assigns the same people,
        # nothing held out.
        protocols=("single_split", "nested_cv", "descriptive", "apply"),
        fit_reads_labels=False,
        matched_sets_task=None,
        requirements=(
            "a complete coverage table at the unit's resolution",
            "a state label file in the spec's labelling_mode holding every state the spec names, or no labelling "
            "(labelling null: the units from the coverage table alone, every result unvalidated)",
            "a frozen split whose pretrain_held_out set holds the people, with task sets under single_split and parts "
            "under nested_cv; split null only under the descriptive protocol and only on a root holding no frozen "
            "split (everyone with coverage)",
            "a clustering rung (kmeans, gaussian_mixture, ward, dummy_cluster) reading a table source, pooled to "
            "one vector per scoring key",
        ),
        # With a labelling, a unit the rule gives no class is no unit (as the supervised task); with none, every
        # unit is kept, since no unit has a target (units.build_units).
        keep_untargeted=False,
    ),
    "state": Preset(
        name="state",
        built=True,
        axes={
            "level": "episode",
            "labelling_mode": "span",
            "target_rule": "state_of_day",
            "unit.anchor": "calendar",
            "question": "novelty",
        },
        # Online novelty detection: a day at a time, one score per scored start,
        # its days the label timeline's (no gap budget).
        pinned={"question": "novelty", "level": "episode", "labelling_mode": "span", "target_rule": "state_of_day",
                "unit.length": 1, "unit.step_size": 1, "unit.max_gap_days": 0},
        # single_split for every approach, never nested_cv. apply is declared and refused until a second cohort is
        # integrated.
        protocols=("single_split", "apply"),
        fit_reads_labels=False,
        matched_sets_task=None,
        requirements=(
            "a span-mode state labelling whose hot class's spans are the scored starts, its catalogue entry giving "
            "parameters.hot.default [hot_pre, hot_post], and a cold class",
            "the cold_in labellings, the task's own among them, each holding the task's cold states",
            "two events labellings, read in the roles anchors and resumes (one-day spans)",
            "every label file it reads dating days that start at the spec's unit.day_start_hour, as its catalogue "
            "entry's parameters.day_start_hour says",
            "a complete coverage table at 3600 s, and the epochs (at 3600 s) and intervals tables the streamed day "
            "reads",
            "a frozen split with task sets, a scored start in the selection data and in task_evaluate",
        ),
        # Novelty detection scores every day, a day with no clinical knowledge as unscorable.
        keep_untargeted=True,
    ),
}


def get(name: str) -> Preset:
    """The preset named ``name``.

    Raises
    ------
    KeyError
        An unknown name; the message lists the known presets.
    """
    try:
        return PRESETS[name]
    except (KeyError, TypeError):
        raise KeyError(f"unknown task preset {name!r}; known: {list(PRESETS)}") from None


def for_question(question: str) -> Preset:
    """The built preset that pins ``question`` (``spec.QUESTIONS``' words).

    How a module finds a task's preset from what it asks -- ``prediction``,
    ``clustering``, ``novelty`` -- rather than by writing the preset's name, so
    that this module stays the only one that writes a name (module docstring).
    ``analyses.preset_for`` reads an analysis's preset through it. Each built
    preset pins one question, and no two the same one
    (``tests/models/tasks/test_analyses.py``), so the answer is unique.

    Raises
    ------
    KeyError
        No built preset pins ``question``, or more than one does; the message
        lists the questions the built presets pin.
    """
    found = [p for p in PRESETS.values() if p.built and p.pinned.get("question") == question]
    if len(found) != 1:
        pinned = sorted({str(p.pinned.get("question")) for p in PRESETS.values() if p.built})
        raise KeyError(f"{len(found)} built task presets pin the question {question!r}, and exactly one must; "
                       f"the built presets pin {pinned}")
    return found[0]


def _lookup(raw: t.Mapping[str, t.Any], dotted: str) -> tuple[bool, t.Any]:
    node: t.Any = raw
    for part in dotted.split("."):
        if not isinstance(node, t.Mapping) or part not in node:
            return False, None
        node = node[part]
    return True, node


def expand(raw: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A copy of a task spec's raw fields with every axis it leaves out filled from its preset.

    The preset is ``raw["task"]``. A dotted axis (``unit.anchor``) is filled
    into its object (``raw["unit"]``) when that object is there; a missing or
    malformed object is left for ``spec.load`` to refuse with its own message.

    Raises
    ------
    KeyError
        ``raw["task"]`` names no preset.
    spec.TaskSpecError
        The file sets a field the preset pins to another value.
    """
    from riseup.models.tasks import spec as task_spec

    preset = get(raw.get("task"))
    for dotted, value in preset.pinned.items():
        present, given = _lookup(raw, dotted)
        if present and given != value:
            raise task_spec.TaskSpecError(
                f"{dotted} is {given!r}, and the {preset.name!r} preset pins it to {value!r}")
    out = copy.deepcopy(dict(raw))
    kind = out.get("target_kind", "classes")
    if kind != "classes" and "target_rule" not in out and kind in preset.target_rules:
        # The target_rule axis resolves per target kind: a value spec takes its kind's rule.
        out["target_rule"] = preset.target_rules[kind]
    for dotted, value in preset.axes.items():
        if dotted == "target_rule" and kind != "classes":
            continue  # never a class rule on another kind's spec: spec.load refuses a rule of the wrong kind
        *parents, leaf = dotted.split(".")
        node = out
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and leaf not in node:
            node[leaf] = value
    return out
