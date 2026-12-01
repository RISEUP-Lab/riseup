"""Target rules: from what a unit's label facts say to the class it is scored as.

``labeling.label_facts`` returns **facts, never a class** -- the dominant state
of a unit, its share of the unit, how many states it overlaps. Turning those
facts into a target is a scientific choice, so it lives here as a small set of
**named** rules rather than free code: two results either share a rule or are
refused as incomparable. A task
spec names its rule (``spec.TaskSpec.target_rule``).

A rule maps a unit to a class name or to ``<NA>``. ``<NA>`` means **excluded**,
never a negative: a unit whose state belongs to no class of the spec -- an
unselected case kind, a kind of control the question does not count -- is not in
the analysis at all.

The task kind follows from the number of classes: two make a
**binary** task, more a **multiclass** one. It is decided by the spec, never by
the label file, whose states are not the classes (a label file holding two kinds
of case and two kinds of control can still ask a binary question).

**A value target** (the spec's ``target_kind`` ``"value"``)
makes a **regression** task. Its rule
maps a unit to a number or to ``NaN`` (excluded), from value facts: a
session-mode value file gives every unit of a labelled session the session's
value (``value_of_unit``). Each rule declares the target kind
it serves (:attr:`TargetRule.target_kind`), so a class rule never reads a value
file and a value rule never makes a class.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema as models_schema

__all__ = [
    "BINARY",
    "CLUSTERING",
    "MULTICLASS",
    "NOVELTY",
    "REGRESSION",
    "TARGET_RULES",
    "VALUE_FACTS",
    "TargetRule",
    "apply_rule",
    "rules_for",
    "state_of_day",
    "task_kind",
    "value_of_unit",
    "whole_unit_in_one_state",
]

#: The task kinds a spec resolves to (:func:`task_kind`). Defined once, in ``models.schema.TASK_KINDS``, because
#: ``analysis`` reads them too (its metrics declare the kinds they apply to).
BINARY: str = models_schema.BINARY
MULTICLASS: str = models_schema.MULTICLASS
REGRESSION: str = models_schema.REGRESSION
CLUSTERING: str = models_schema.CLUSTERING
NOVELTY: str = models_schema.NOVELTY


def task_kind(n_classes: int, *, target_kind: str = "classes", question: str = "prediction") -> str:
    """``"binary"`` for two classes, ``"multiclass"`` for more; ``"regression"`` for a value target;
    ``"clustering"`` for a clustering task, whatever its classes; ``"novelty"`` for
    the state task.

    The question decides first (``tasks.spec.QUESTIONS``): a clustering task's
    classes say what its clusters are read against, never what a model
    predicts, and a clustering task with no labelling (target kind ``none``)
    has none.

    Raises
    ------
    ValueError
        Fewer than two classes: there is nothing to tell apart; a target kind
        not built; or a task with no target that is no clustering task.
    """
    if question == "novelty":
        # The state task: a hot and a cold class, scored per start of an episode.
        if target_kind != "classes" or n_classes != 2:
            raise ValueError(f"a novelty task's classes are two, a hot and a cold one, got {n_classes} of kind "
                             f"{target_kind!r}")
        return NOVELTY
    if question == "clustering":
        if target_kind == "classes" and n_classes and n_classes < 2:
            raise ValueError(f"a clustering task's classes are at least two, got {n_classes}")
        return CLUSTERING
    if target_kind == "none":
        raise ValueError("a task with no target (target kind 'none') is a clustering task's only")
    if target_kind == "value":
        return REGRESSION
    if target_kind != "classes":
        raise ValueError(f"target kind {target_kind!r} is not built; built: {list(models_schema.TARGET_COLUMNS)}")
    if n_classes < 2:
        raise ValueError(f"a supervised task needs at least two classes, got {n_classes}")
    return BINARY if n_classes == 2 else MULTICLASS


def whole_unit_in_one_state(facts: pd.DataFrame, class_of_state: t.Mapping[str, str]) -> pd.Series:
    """The class of every unit lying wholly in labelled days of one state; ``<NA>`` for the rest.

    Kept when the unit overlaps exactly one state (``n_states_in_window == 1``)
    and that state covers every one of its days (``dominant_state_fraction ==
    1.0``: the fraction counts unlabelled days in its denominator, so this also
    means no unlabelled day), and the state belongs to a class.

    The rule asks about **days, not rows of the label file**: two rows of the
    same state that abut (one questionnaire period after another, both
    ``depressed``) read as one run of that state, and a unit across their
    boundary is kept, since every one of its days carries the state.

    Parameters
    ----------
    facts : pandas.DataFrame
        ``labeling.label_facts`` output: ``n_states_in_window``,
        ``dominant_state`` and ``dominant_state_fraction`` are read.
    class_of_state : mapping
        State name -> class name. A state absent from it is excluded.

    Returns
    -------
    pandas.Series
        ``string`` dtype, aligned to ``facts.index``: the class, or ``<NA>``.
    """
    one_state = facts["n_states_in_window"].astype("Int64").eq(1).fillna(False)
    whole = facts["dominant_state_fraction"].astype("Float64").eq(1.0).fillna(False)
    state = facts["dominant_state"].astype("string")
    target = state.map(dict(class_of_state)).astype("string")
    keep = (one_state & whole).to_numpy(dtype=bool)
    return target.where(keep, pd.NA).astype("string")


#: The value facts a session-mode value file implies for every unit of its session
#: (``units.session_value_facts``): how many values the unit lies in (1 for a unit of a
#: labelled session, 0 otherwise) and that value.
VALUE_FACTS: tuple[str, ...] = ("n_values_in_window", "value")


def value_of_unit(facts: pd.DataFrame, class_of_state: t.Mapping[str, str] | None = None) -> pd.Series:
    """The value of every unit lying in exactly one labelled value; ``NaN`` for the rest.

    Under a session-mode value file every unit of a labelled session lies in
    that session's one value (every unit of a visit's session
    takes the visit's value). A span-mode value file is not built, so a unit
    straddling two values (which would be dropped) cannot arise yet; the rule
    already reads ``n_values_in_window == 1`` so it keeps that meaning when it
    does.

    Parameters
    ----------
    facts : pandas.DataFrame
        :data:`VALUE_FACTS`.
    class_of_state : mapping, optional
        Ignored: a value rule reads no class (the signature is the rules' one).

    Returns
    -------
    pandas.Series
        ``float64``, aligned to ``facts.index``: the value, or ``NaN``.
    """
    one = facts["n_values_in_window"].astype("Int64").eq(1).fillna(False).to_numpy(dtype=bool)
    values = facts["value"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    return pd.Series(np.where(one, values, np.nan), index=facts.index, dtype="float64")


@dataclasses.dataclass(frozen=True)
class TargetRule:
    """One named rule.

    Attributes
    ----------
    name : str
        What a task spec writes in ``target_rule``.
    facts : tuple of str
        The ``label_facts`` columns the rule reads (a value rule, :data:`VALUE_FACTS`).
    function : callable
        ``(facts, class_of_state) -> pandas.Series`` of class names or ``<NA>``
        (``classes``), or of numbers or ``NaN`` (``value``).
    summary : str
        One line, for a support report or an error.
    target_kind : str
        The target kind the rule makes (``models.schema.TARGET_COLUMNS``):
        ``"classes"`` or ``"value"``. A spec naming a rule of another kind is
        refused (``spec.load``).
    """

    name: str
    facts: tuple[str, ...]
    function: t.Callable[[pd.DataFrame, t.Mapping[str, str]], pd.Series]
    summary: str
    target_kind: str = "classes"


def state_of_day(facts: pd.DataFrame, class_of_state: t.Mapping[str, str]) -> pd.Series:
    """The class of every day's state; ``<NA>`` for a day in no class's state (the state task).

    The state task's unit is one day, and a span file holds at most one state a
    day, so the day's class is its state's: :func:`whole_unit_in_one_state` on
    a one-day unit, named for the task it serves. A hot state the task does not
    list is unscorable, never cold.
    """
    return whole_unit_in_one_state(facts, class_of_state)


#: Every rule a task spec may name. Adding one is a scientific decision, recorded
#: before the code.
TARGET_RULES: dict[str, TargetRule] = {
    "whole_unit_in_one_state": TargetRule(
        name="whole_unit_in_one_state",
        facts=("n_states_in_window", "dominant_state", "dominant_state_fraction"),
        function=whole_unit_in_one_state,
        summary="every day of the unit carries one state, and that state belongs to a class",
    ),
    "state_of_day": TargetRule(
        name="state_of_day",
        facts=("n_states_in_window", "dominant_state", "dominant_state_fraction"),
        function=state_of_day,
        summary="the day's state belongs to a class (the state task's one-day unit)",
    ),
    "value_of_unit": TargetRule(
        name="value_of_unit",
        facts=VALUE_FACTS,
        function=value_of_unit,
        summary="every unit of a labelled session takes the session's value",
        target_kind="value",
    ),
}


def rules_for(target_kind: str) -> list[str]:
    """The names of the rules that make ``target_kind``'s targets, sorted."""
    return sorted(name for name, rule in TARGET_RULES.items() if rule.target_kind == target_kind)


def apply_rule(name: str, facts: pd.DataFrame, class_of_state: t.Mapping[str, str]) -> pd.Series:
    """Apply the rule called ``name``.

    Raises
    ------
    KeyError
        An unknown rule, naming the known ones.
    """
    if name not in TARGET_RULES:
        raise KeyError(f"unknown target rule {name!r}; known: {sorted(TARGET_RULES)}")
    return TARGET_RULES[name].function(facts, class_of_state)
