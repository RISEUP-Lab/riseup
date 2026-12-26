"""Hyperparameter search: the search file, the domain gate, and which settings are tried.

A **search** is a set of **trials** -- each one candidate **setting** of a
model's hyperparameters, fitted and scored on data it was not fitted on -- and
a rule for choosing among them. It lives inside one round of an experiment and
never sees that round's scored people: ``models/fit.py`` hands :func:`run_search`
an *objective* that fits a candidate and scores it on the round's selection
data, and this module only decides which candidates are tried, in which order,
and which one is best.

The search file
---------------
A rung's ``search`` is written in a subset of W&B's sweep ``parameters`` syntax,
inline in the experiment spec or as the path of a ``.yaml``, ``.yml`` or
``.json`` file, and read into a :class:`SearchFile`, a Pydantic model whose
JSON Schema is ``SearchFile.model_json_schema()``::

    method: random                 # grid | random | bayes            (required)
    seed: 0                        # which candidates are tried         (required)
    n_trials: 40                   # random and bayes: required; grid: refused
    stop:                          # optional; the first met ends the search
      target: 0.80                 #   the target reaches this value
      patience: 10                 #   trials without improvement ...
      min_delta: 0.001             #   ... by more than this
    parameters:                    # dotted names, shared by every alternative
      estimator_params.C: {distribution: log_uniform_values, min: 0.001, max: 100}
    one_of:                        # optional alternatives
      - estimator_params.kernel: {value: linear}
      - estimator_params.kernel: {value: rbf}
        estimator_params.gamma: {distribution: log_uniform_values, min: 0.0001, max: 1}

A parameter is ``{values: [...]}`` (a choice, tried in the order written),
``{value: x}`` (fixed within that alternative), or ``{distribution, min, max}``
with ``distribution`` one of :data:`DISTRIBUTIONS`: ``uniform`` and
``log_uniform_values`` draw numbers, ``int_uniform`` and
``q_log_uniform_values`` (with ``q: 1``) whole numbers, both ends included.
Refused, each with its reason (:func:`load_search`): W&B's ``log_uniform``
(whose ends are logarithms; say ``log_uniform_values``), the normal family,
any other distribution, ``early_terminate``, ``metric`` (the target is the
experiment's ``selection.metric``), ``run_cap`` (say ``n_trials``), the older
format (``space``); ``n_trials`` missing under random and bayes or given
under grid; a missing ``seed``; ``stop.target`` without ``n_trials``;
``stop.patience`` without ``stop.min_delta``, or the reverse; a range under
grid; ``min`` not below ``max``; a log range not above 0; a fractional end of a
whole-number range; an empty or repeated choice; a name written both in
``parameters`` and in an alternative.

**The normalised form** (:func:`normalise`) is what ids hash and what a run
records -- never Pydantic's own dump -- the same for the same search written as
YAML, as JSON or inline, with its keys in any order::

    {"method", "seed", "n_trials"?, "stop"?,
     "space": [{name: {"kind": "choice", "values"} | {"kind": "constant", "value"}
                    | {"kind": "float" | "int", "low", "high", "log"}}, ...]}

one ``space`` entry per alternative (one without ``one_of``), each holding the
shared ``parameters`` and its own; ``n_trials`` and ``stop`` only when set.

The gate's domain part
----------------------
:func:`check_domains` reads each model's parameter domains from its
``ModelSpec.params_model`` (``models/domains.py``) and refuses, with the
reason: a name the model does not take (dotted names included); a value, or
either end of a range, outside its domain; a draw of the wrong kind (a
whole-number range on a float, a number range on a whole number); a log scale
not above 0; a fixed ``params`` value outside its domain; an early-stopping
switch (:data:`SWITCHES`) in the space; a setting fixed or searched that its
choice does not read (``domains.unread``: a network's ``momentum`` beside
``optimiser: adamw``, or beside an ``optimiser`` drawn from ``[adamw, sgd]`` --
each choice with its own settings goes in its own ``one_of`` alternative); a
setting its count never lets be read (``domains.unread_by_count``: an LSTM's
``dropout`` above 0 with ``n_layers`` held at 1, where a search drawing the two
together passes). A
dotted name reaching into the generic rung's ``estimator_params`` is checked as
a name only: its values' domains are scikit-learn's own validation.
:func:`check_search` is what an experiment calls: the file, the domains, and the
rules that came before.

**Dotted names** name a nested argument: ``estimator_params.C`` is
``params["estimator_params"]["C"]``. A setting keeps the dotted names (as its
record does), and :func:`merge_setting` is the one place they become the
nested arguments a model is built with.

The three methods
-----------------
Each wraps a library's candidate generator; nothing else
in the package knows which ran:

========  ==========================================================================
grid      scikit-learn ``ParameterGrid`` over the alternatives: each alternative's
          grid in turn, every combination once, in its fixed order
random    scikit-learn ``ParameterSampler`` over the alternatives, ``random_state=seed``,
          by its own rule: each trial draws an alternative uniformly, then a value
          per parameter (a range becomes ``scipy.stats`` ``uniform`` /
          ``loguniform`` / ``randint``, or :class:`_LogInt`); when every parameter of
          every alternative is a list of values, it draws combinations without
          replacement over all alternatives instead, so no setting is tried twice
bayes     Optuna's ``TPESampler(seed=seed)``, run sequentially, so a seed reproduces
          the trials; the alternative is drawn as one more categorical parameter
          (:data:`ALTERNATIVE`); Optuna is the optional extra ``riseup[search]``,
          imported here only, and only when ``bayes`` runs
========  ==========================================================================

A search written without ``one_of`` draws exactly the candidates the older
format drew for the same space (a list as ``values``, ``{"float": ...}`` as
``uniform`` or ``log_uniform_values``, ``{"int": ...}`` as ``int_uniform``, and
``{"int": ..., "log": true}`` as ``q_log_uniform_values``), so a seed tries the
same settings it did. ``q_log_uniform_values`` is drawn as before, the floor of
a log-uniform draw on ``[min, max + 1)``, not W&B's rounding: only the syntax is
W&B's, never its controller.

Scikit-learn's ``GridSearchCV`` / ``RandomizedSearchCV`` are deliberately not
used. By default they split rows and score rows, where every split here is a
split of people and a score may be read per person; given ``cv=GroupKFold(...)``
and the groups they split people, and ``cv=PredefinedSplit(...)`` could hold out
a round's select part, so the split alone is no reason. The reasons are the
rest: one service serves table and array rungs alike (a network is no
scikit-learn estimator), records each trial before the next begins so that a
stopped search resumes (below), and draws by the ``bayes`` method as well as
``grid`` and ``random``.

The search service
------------------
:func:`run_search` is the one service every consumer calls: a
table rung's job and an array rung's job (``models/fit.py``), and pre-training
at toy scale. In: a checked search, an *objective* -- ``objective(setting,
context) -> {name: value}``, which fits a candidate and returns **every scalar
it measured**, the :class:`Target` among them -- and the target, whose
direction comes from the metric registry (through the lent scorer) or from the
loss registry (:data:`LOSSES`, :func:`loss_target`), never from the user.
Out: a :class:`SearchResult` -- the chosen setting, its trial and score,
the tied trials, every trial's scalars, how the search ended, how many trials
failed. The service knows nothing of tasks, sets or models.

- **The record** (:class:`SearchRecord`, ``searches/search-<h16>.json``)
  is written after every trial, before the next begins, through
  ``runs.write_search``: the normalised search, the target, the outer round,
  one visit per finished trial (``setting`` as a 16-hex hash, ``status``,
  ``reason``, ``score``, ``inner_scores``, ``scalars``, ``seconds``),
  ``stopped_by``, ``chosen`` and ``n_failed``. A rerun on the same path
  **resumes**: the finished trials are skipped -- ``bayes`` replays them,
  asking Optuna and telling it the recorded value, so it suggests what an
  uninterrupted search would have -- and a finished search is returned without
  a call. A record of another search or target at the path is refused.
- **Failures**: an objective raising :class:`TrialFailed` or a
  non-finite target is a *failed* trial, recorded with its reason, and the
  search goes on (Optuna is told it failed); any other exception is a bug and
  stops the search, the trial it hit unrecorded. A search whose every trial
  failed raises :class:`SearchFailed`.
- **Out of memory pauses**: a ``MemoryError`` in a trial
  is the machine's, not the setting's -- a smaller computer would fail a
  trial a larger one fits, and choose another setting -- so it is never a
  failed trial. The search stops as a pause, the trial it hit unrecorded
  (``stopped_by: "paused"``), and raises :class:`SearchOutOfMemory`; the same
  command, after memory is freed or on a larger machine, continues it at that
  trial to the result an uninterrupted search gives.
- **Stopping**: the first rule met ends the search -- ``stop.target``
  once a trial's target reaches the value (at or above for a target that
  rises, at or below for one that falls), ``stop.patience`` after that many
  trials in a row without an improvement of the best by more than
  ``stop.min_delta`` (``_StopRule``); else ``grid`` runs whole and ``random``
  and ``bayes`` run ``n_trials``. ``stopped_by`` says which.
- **Pausing**: past a ``deadline`` (``--search-hours``) no trial is
  started; the record says ``stopped_by: "paused"`` and the next run
  continues it to the result an uninterrupted search gives. A trial out of
  memory pauses the search the same way (above).
- **Trials run one at a time**. A visit's ``scalars`` are keyed by the
  names the objective measured them under -- the experiment's
  ``selection.metric`` and ``metrics.report`` for a supervised rung, a loss's
  registered name (``val/loss``) in pre-training -- so the target's name is
  always one of them; the service renames nothing.

**A tie is flagged and drawn at random**:
when several successful trials share the best score, equal up to rounding
(``models.schema.scores_tie``), one of them is drawn with the rung's seed, so a
rerun draws the same, and the tied trials are recorded (``chosen.tied``,
:attr:`SearchResult.tied`). A finished record keeps its choice on a replay while
it is still one of the best; only a fresh record draws anew. :func:`choose` is that
rule's one definition; :func:`better` (strictly better) is how a running best is
tracked.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import pathlib
import re
import time
import typing as t

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, ValidationError, model_validator

from riseup.models import domains, schema

__all__ = [
    "ALTERNATIVE",
    "DISTRIBUTIONS",
    "KINDS",
    "METHODS",
    "LOSSES",
    "NO_SUCCESSFUL_TRIAL",
    "SUFFIXES",
    "SWITCHES",
    "TARGET_NOT_FINITE",
    "TARGET_SOURCES",
    "Distribution",
    "SearchFailed",
    "SearchFile",
    "SearchOutOfMemory",
    "SearchPaused",
    "SearchRecord",
    "SearchResult",
    "Stop",
    "Target",
    "TrialFailed",
    "Value",
    "Values",
    "as_written",
    "better",
    "check_domains",
    "check_search",
    "choose",
    "load_search",
    "loss_target",
    "merge_setting",
    "n_candidates",
    "normalise",
    "run_search",
]

#: The search methods built.
METHODS: tuple[str, ...] = ("grid", "random", "bayes")

#: A trial's reason when its objective returned a target that is not a finite number: its
#: ``target`` and ``value`` filled in. The search's own words; the visit's ``reason`` holds them.
TARGET_NOT_FINITE: str = "the target {target!r} is not finite ({value!r}): the setting diverged"

#: :class:`SearchFailed`'s message, a search whose every trial failed: its ``path``, ``n`` trials, and their
#: distinct ``reasons`` joined by ``"; "``.
NO_SUCCESSFUL_TRIAL: str = "the search at {path} has no successful trial among {n}: {reasons}"

#: W&B's distributions this subset takes: two of numbers, two of whole numbers.
DISTRIBUTIONS: tuple[str, ...] = ("uniform", "log_uniform_values", "int_uniform", "q_log_uniform_values")

#: Each distribution's kind and scale in the normalised form.
_KIND_OF: dict[str, tuple[str, bool]] = {
    "uniform": ("float", False),
    "log_uniform_values": ("float", True),
    "int_uniform": ("int", False),
    "q_log_uniform_values": ("int", True),
}

#: The kinds of a normalised parameter.
KINDS: tuple[str, ...] = ("choice", "constant", "float", "int")

#: Parameters that switch a model's use of the selection data on or off. They are
#: set in the rung's ``params``, never searched: whether a round chooses an
#: iteration count must not vary from trial to trial.
SWITCHES: tuple[str, ...] = ("early_stopping", "early_stopping_rounds")

#: The suffixes a search file may have.
SUFFIXES: tuple[str, ...] = (".yaml", ".yml", ".json")

#: The name of the categorical parameter ``bayes`` draws an alternative by; ``@``
#: is in no parameter name (:data:`_NAME`), so it cannot collide with one.
ALTERNATIVE: str = "@one_of"

#: A parameter name: identifiers joined by dots.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")

#: The fields of a search file, in the order the docs give them.
_FIELDS: tuple[str, ...] = ("method", "seed", "n_trials", "stop", "parameters", "one_of")

#: W&B sweep keys this subset leaves out, each with what to write instead.
_REFUSED_KEYS: dict[str, str] = {
    "metric": "the target is the experiment's selection.metric, never the search file's",
    "early_terminate": "W&B's early termination is not offered; stop: {target, patience, min_delta} ends a search",
    "run_cap": "write n_trials: a run here is a run directory, and n_trials counts the trials",
    "space": "that is an older search format; write parameters, in W&B's syntax "
             "({values: [...]}, {value: x} or {distribution, min, max})",
}

_NORMAL_FAMILY = ("normal", "q_normal", "log_normal", "q_log_normal")
_REFUSED_DISTRIBUTIONS: dict[str, str] = {
    "log_uniform": "W&B's log_uniform takes the natural logarithms of its ends; write log_uniform_values, "
                   "whose min and max are the values themselves",
    **{name: "an unbounded distribution is not offered: a range here has a min and a max "
             "(uniform or log_uniform_values)" for name in _NORMAL_FAMILY},
    "categorical": "write {values: [...]}",
    "constant": "write {value: x}",
}

_SEED_MAX = 2**32  # numpy's RandomState and Optuna take seeds below this

_Finite = t.Annotated[float, Field(strict=True, allow_inf_nan=False)]
#: A value a choice or a constant may hold: a finite number, a string, true/false or null (strict: no coercion).
Scalar = t.Annotated[bool, Field(strict=True)] | t.Annotated[int, Field(strict=True)] | _Finite | \
    t.Annotated[str, Field(strict=True)] | None
#: A range's end: a finite number.
Number = t.Annotated[int, Field(strict=True)] | _Finite


def _fail(message: str) -> t.NoReturn:
    raise ValueError(message)


# --- the search file ---------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Values(_Strict):
    """A choice among listed values, tried in the order written: ``{values: [...]}``, none twice."""

    values: list[Scalar] = Field(min_length=1, description="The values tried: numbers, strings, true/false or null, "
                                                           "none listed twice.")

    @model_validator(mode="after")
    def _rules(self) -> Values:
        if len({json.dumps(v) for v in self.values}) != len(self.values):
            raise ValueError("a value is listed twice")
        return self


class Value(_Strict):
    """One fixed value (within its alternative): ``{value: x}``."""

    value: Scalar = Field(description="A number, a string, true/false or null.")


class Distribution(_Strict):
    """A range drawn from, both ends included: ``{distribution, min, max}`` (``q: 1`` with ``q_log_uniform_values``).

    Its rules are this model's (:meth:`_rules`), so a ``Distribution`` cannot hold
    a range that would not run: whole-number ends for a whole-number draw, ``q: 1``
    with ``q_log_uniform_values`` and with it only, ``min`` below ``max``, and a log
    scale above 0.
    """

    distribution: t.Literal["uniform", "log_uniform_values", "int_uniform", "q_log_uniform_values"] = Field(
        description="uniform and log_uniform_values draw numbers; int_uniform and q_log_uniform_values "
                    "(with q: 1) whole numbers; the log_ ones on a log scale, min above 0.")
    min: Number = Field(description="The lower end, included; below max; above 0 on a log scale.")
    max: Number = Field(description="The upper end, included.")
    q: t.Literal[1] | None = Field(None, description="1, with q_log_uniform_values only.")

    @model_validator(mode="after")
    def _rules(self) -> Distribution:
        name, low, high = self.distribution, self.min, self.max
        kind, log = _KIND_OF[name]
        if kind == "int" and not all(isinstance(v, int) or float(v).is_integer() for v in (low, high)):
            raise ValueError(f"{name} draws whole numbers, so its ends are whole numbers, got {low!r} and {high!r}")
        if name == "q_log_uniform_values":
            if self.q is None:
                raise ValueError(f"q_log_uniform_values is taken with q: 1 only (whole numbers on a log scale), "
                                 f"got q {self.q!r}")
        elif self.q is not None:
            raise ValueError(f"{name} takes ['distribution', 'max', 'min'], not ['q'] "
                             "(q goes with q_log_uniform_values only)")
        if not low < high:
            raise ValueError(f"min must be below max, got {low!r} and {high!r} (a single value is {{value: x}})")
        if log and low <= 0:
            raise ValueError(f"{name} is a log scale, so min is above 0, got {low!r}")
        return self


#: The tag of each parameter form, which picks the one model a parameter is validated by.
_FORMS: dict[type, str] = {Values: "values", Value: "value", Distribution: "distribution"}


def _form(value: t.Any) -> str | None:
    if isinstance(value, dict):
        keys = set(value)
        return "distribution" if "distribution" in keys else {frozenset({"values"}): "values",
                                                            frozenset({"value"}): "value"}.get(frozenset(keys))
    return _FORMS.get(type(value))


#: One parameter: exactly one of the three forms, told apart by its keys.
Parameter = t.Annotated[
    t.Annotated[Values, Tag("values")] | t.Annotated[Value, Tag("value")]
    | t.Annotated[Distribution, Tag("distribution")],
    Discriminator(_form, custom_error_type="parameter_form",
                  custom_error_message="a parameter is {values: [...]}, {value: x} or {distribution, min, max}"),
]


class Stop(_Strict):
    """When a search ends before its last trial: the first rule met."""

    target: Number | None = Field(None, description="The target reaches this value. Needs n_trials.")
    patience: t.Annotated[int, Field(strict=True, ge=1)] | None = Field(
        None, description="Trials without an improvement by more than min_delta (trials, never epochs).")
    min_delta: t.Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] | None = Field(
        None, description="What counts as an improvement; required with patience.")

    @model_validator(mode="after")
    def _rules(self) -> Stop:
        if self.target is None and self.patience is None:
            raise ValueError("search.stop names target, patience or both")
        if (self.patience is None) != (self.min_delta is None):
            raise ValueError("search.stop.patience and search.stop.min_delta go together: an improvement is "
                             "by more than min_delta, which decides when the search ends, so it has no default")
        return self


class SearchFile(_Strict):
    """A rung's search, as written: read it with :func:`load_search`.

    Hash and record :func:`normalise`'s form, never this model's dump.
    """

    method: t.Literal["grid", "random", "bayes"] = Field(
        description="grid: every combination; random: drawn with the seed; bayes: Optuna's TPE sampler.")
    seed: t.Annotated[int, Field(strict=True, ge=0, lt=_SEED_MAX)] = Field(
        description="Which candidates are tried; required, it decides the result.")
    n_trials: t.Annotated[int, Field(strict=True, ge=1)] | None = Field(
        None, description="How many trials: required by random and bayes, refused by grid.")
    stop: Stop | None = None
    parameters: dict[str, Parameter] = Field(
        default_factory=dict, description="Dotted parameter names, shared by every alternative.")
    one_of: list[dict[str, Parameter]] | None = Field(
        None, min_length=1, description="Alternatives, each adding its own parameters to the shared ones.")

    @model_validator(mode="before")
    @classmethod
    def _written(cls, data: t.Any) -> t.Any:
        """Refusals that need the file as written: W&B's keys, the seed, each parameter's form."""
        if not isinstance(data, dict):
            raise ValueError(f"search is a mapping of {list(_FIELDS)}, got {type(data).__name__}")
        for key in data:
            if key in _REFUSED_KEYS:
                raise ValueError(f"search.{key} is refused: {_REFUSED_KEYS[key]}")
        unknown = [str(key) for key in data if key not in _FIELDS]
        if unknown:
            raise ValueError(f"search has unknown key(s) {unknown}; a search file holds {list(_FIELDS)}")
        if data.get("seed") is None:
            raise ValueError("search.seed is required, a whole number: it decides which candidates are tried, "
                             "so it has no default")
        out = dict(data)
        if isinstance(data.get("parameters"), dict):
            out["parameters"] = _parameters(data["parameters"], "search.parameters")
        elif data.get("parameters") is not None:
            raise ValueError("search.parameters maps parameter names to {values}, {value} or "
                             "{distribution, min, max}")
        if data.get("one_of") is not None:
            alternatives = data["one_of"]
            if not isinstance(alternatives, list) or not alternatives:
                raise ValueError("search.one_of is a list of at least one alternative, each a mapping of "
                                 "parameter names")
            checked = []
            for i, alternative in enumerate(alternatives):
                if not isinstance(alternative, dict):
                    raise ValueError(f"search.one_of[{i}] is a mapping of parameter names, "
                                     f"got {type(alternative).__name__}")
                checked.append(_parameters(alternative, f"search.one_of[{i}]"))
            out["one_of"] = checked
        return out

    @model_validator(mode="after")
    def _rules(self) -> SearchFile:
        """Rules across fields: the trial rule, the target's bound, grid's values, the names."""
        if self.method == "grid":
            if self.n_trials is not None:
                raise ValueError("search.n_trials is refused for grid: a grid's size is its own")
        elif self.n_trials is None:
            raise ValueError(f"search.n_trials is required for {self.method}, a whole number >= 1")
        if self.stop is not None and self.stop.target is not None and self.n_trials is None:
            raise ValueError("search.stop.target needs n_trials: an unbounded search cannot be "
                             "priced, and grid has no n_trials")
        alternatives = self.one_of or [{}]
        if not self.parameters and not any(alternatives):
            raise ValueError("search names at least one parameter, in parameters or one_of")
        for i, alternative in enumerate(alternatives):
            where = f"search.one_of[{i}]" if self.one_of else "search.parameters"
            shared = sorted(set(self.parameters) & set(alternative))
            if shared:
                raise ValueError(f"{where} names {shared}, which parameters also names: a shared "
                                 "parameter is written once, in parameters")
            merged = {**self.parameters, **alternative}
            for name in sorted(merged):
                inside = [other for other in merged if other.startswith(name + ".")]
                if inside:
                    raise ValueError(f"{where}: {name} is searched whole and {inside[0]} inside it; search one")
            if self.method == "grid":
                ranges = [name for name, p in merged.items() if isinstance(p, Distribution)]
                if ranges:
                    raise ValueError(f"search: grid takes values and value only; {ranges[0]} is a range "
                                     "(use random or bayes, or list its values)")
        return self


def _parameters(mapping: t.Mapping[t.Any, t.Any], where: str) -> dict[str, dict]:
    """A mapping of parameter specs, each checked for its form (:func:`_parameter`)."""
    out = {}
    for name, spec in mapping.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"{where}: {name!r} is not a parameter name (identifiers joined by dots, "
                             "e.g. estimator_params.C)")
        out[name] = _parameter(spec, f"{where}.{name}")
    return out


def _is_number(value: t.Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_scalar(value: t.Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (bool, int, str))


def _parameter(spec: t.Any, where: str) -> dict:
    """One parameter as written, checked for its shape: exactly one of the three forms, keys and types.

    Only what needs the mapping as written is checked here (W&B's refused
    distributions with their reasons, which keys are present); the rules a
    form's values obey are its model's (:class:`Values`, :class:`Distribution`).
    """
    forms = "a parameter is {values: [...]}, {value: x} or {distribution, min, max}"
    if not isinstance(spec, dict):
        raise ValueError(f"{where}: {forms}; got {spec!r}")
    keys = set(spec)
    if "distribution" in keys:
        name = spec["distribution"]
        if name in _REFUSED_DISTRIBUTIONS:
            raise ValueError(f"{where}: distribution {name} is refused: {_REFUSED_DISTRIBUTIONS[name]}")
        if name not in DISTRIBUTIONS:
            raise ValueError(f"{where}: distribution {name!r} is outside the subset offered: {list(DISTRIBUTIONS)}")
        allowed = {"distribution", "min", "max", "q"}  # whether q may be there is Distribution's rule
        extra = sorted(map(str, keys - allowed))
        if extra:
            taken = sorted(allowed - ({"q"} if name != "q_log_uniform_values" else set()))
            raise ValueError(f"{where}: {name} takes {taken}, not {extra}")
        missing = sorted({"min", "max"} - keys)
        if missing:
            raise ValueError(f"{where}: {name} needs {missing}: a range here is bounded at both ends")
        low, high = spec["min"], spec["max"]
        if not _is_number(low) or not _is_number(high):
            raise ValueError(f"{where}: min and max are finite numbers, got {low!r} and {high!r}")
        q = spec.get("q", None)
        if "q" in keys and (q is None or isinstance(q, bool) or q != 1):
            raise ValueError(f"{where}: q_log_uniform_values is taken with q: 1 only (whole numbers on a log "
                             f"scale), got q {q!r}")
        return {**spec, **({"q": 1} if "q" in keys else {})}
    if keys == {"values"}:
        values = spec["values"]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{where}: values lists at least one value")
        bad = [v for v in values if not _is_scalar(v)]
        if bad:
            raise ValueError(f"{where}: a value is a finite number, a string, true/false or null, got {bad[0]!r}")
        return {"values": list(values)}
    if keys == {"value"}:
        if not _is_scalar(spec["value"]):
            raise ValueError(f"{where}: value is a finite number, a string, true/false or null, "
                             f"got {spec['value']!r}")
        return {"value": spec["value"]}
    raise ValueError(f"{where}: {forms}; got the key(s) {sorted(map(str, keys))}")


def _read_file(path: pathlib.Path) -> t.Any:
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        _fail(f"a search file is YAML or JSON, named {', '.join(SUFFIXES)}; got {path.name!r}")
    if not path.is_file():
        _fail(f"no search file at {path}")
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            _fail(f"{path} is not valid JSON: {error}")
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    try:
        return YAML(typ="safe", pure=True).load(text)  # YAML 1.2: 1e-3 is a number, yes a string
    except YAMLError as error:
        _fail(f"{path} is not valid YAML: {str(error).splitlines()[0]}")


def _location(loc: tuple) -> str:
    """Where an error is, as the file names it: a form's tag (``"distribution"``) after a parameter's name dropped."""
    loc = list(loc)
    at = 2 if loc[:1] == ["parameters"] else 3 if loc[:1] == ["one_of"] else None
    if at is not None and len(loc) > at and loc[at] in _FORMS.values():
        del loc[at]
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def _message(error: ValidationError) -> str:
    """A Pydantic error as one line per problem, each naming where it is."""
    lines = []
    for item in error.errors():
        message = str(item["msg"]).removeprefix("Value error, ")
        where = _location(tuple(item.get("loc", ())))
        lines.append(message if message.startswith("search") or not where else f"search.{where}: {message}")
    return "; ".join(dict.fromkeys(lines))


def load_search(value: t.Any) -> SearchFile:
    """A rung's search, read and checked: an inline mapping, or the path of a ``.yaml``/``.yml``/``.json`` file.

    A :class:`SearchFile` is returned as it is; a mapping is never changed.

    Raises
    ------
    ValueError
        Anything the file gets wrong (module docstring), with the reason: a
        path of another suffix or no file, a file that is not one mapping, a
        value that is neither a mapping nor a path.
    """
    if isinstance(value, SearchFile):
        return value
    if isinstance(value, (str, os.PathLike)):
        data = _read_file(pathlib.Path(value))
        where = f"{value}: "
    elif isinstance(value, t.Mapping):
        data = copy.deepcopy(dict(value))
        where = ""
    else:
        _fail(f"a search is a mapping, or the path of a {'/'.join(SUFFIXES)} file; got {type(value).__name__}")
    if not isinstance(data, dict):
        _fail(f"{where}a search file holds one mapping of {list(_FIELDS)}, got {type(data).__name__}")
    try:
        return SearchFile.model_validate(data)
    except ValidationError as error:
        raise ValueError(where + _message(error)) from None


# --- the normalised form -----------------------------------------------------------------


def _entry(parameter: Parameter) -> dict[str, t.Any]:
    if isinstance(parameter, Values):
        return {"kind": "choice", "values": list(parameter.values)}
    if isinstance(parameter, Value):
        return {"kind": "constant", "value": parameter.value}
    kind, log = _KIND_OF[parameter.distribution]
    cast = int if kind == "int" else float
    return {"kind": kind, "low": cast(parameter.min), "high": cast(parameter.max), "log": log}


def normalise(search: t.Any) -> dict[str, t.Any]:
    """The search's normalised form: what ids hash and a run records (module docstring).

    Parameters
    ----------
    search : SearchFile, mapping or path
        Read with :func:`load_search` unless already a :class:`SearchFile`.

    Returns
    -------
    dict
        ``{"method", "seed", "n_trials"?, "stop"?, "space"}``, plain JSON: ``space``
        one mapping per alternative, its names sorted; a float range's ends floats
        and a whole-number range's ints, so ``min: 0`` and ``min: 0.0`` are one search.
        A choice's or a constant's values are kept as written here, since what
        type a value is depends on the model; :func:`check_search`, which knows
        the model, casts each through its parameter's type, so ``{values: [1, 2]}``
        and ``{values: [1.0, 2.0]}`` on a float parameter (``logreg``'s ``C``) are
        one search with one id.
    """
    loaded = load_search(search)
    out: dict[str, t.Any] = {"method": loaded.method, "seed": int(loaded.seed)}
    if loaded.n_trials is not None:
        out["n_trials"] = int(loaded.n_trials)
    if loaded.stop is not None:
        stop = {"target": loaded.stop.target, "patience": loaded.stop.patience, "min_delta": loaded.stop.min_delta}
        out["stop"] = {name: (int(value) if name == "patience" else float(value))
                       for name, value in stop.items() if value is not None}
    shared = {name: _entry(p) for name, p in loaded.parameters.items()}
    out["space"] = [
        dict(sorted({**copy.deepcopy(shared), **{name: _entry(p) for name, p in alternative.items()}}.items()))
        for alternative in (loaded.one_of or [{}])
    ]
    return out


def as_written(normalised: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A normalised search (:func:`normalise`) written back as a search file: ``normalise(as_written(n)) == n``.

    A record holds the normalised form, which a search file may not (``space`` is
    refused, :data:`_REFUSED_KEYS`), so a reader that loads a recorded spec again
    (``riseup.experiments.readers.spec_of_record``) writes each search back with
    this. An entry every alternative holds alike goes to ``parameters``; the rest,
    one mapping per alternative, to ``one_of``.
    """
    space = [dict(alternative) for alternative in normalised["space"]]
    shared = {name: entry for name, entry in space[0].items() if all(alt.get(name) == entry for alt in space[1:])}
    out: dict[str, t.Any] = {"method": normalised["method"], "seed": normalised["seed"]}
    for field in ("n_trials", "stop"):
        if field in normalised:
            out[field] = copy.deepcopy(normalised[field])
    out["parameters"] = {name: _written_entry(entry) for name, entry in shared.items()}
    if len(space) > 1:
        out["one_of"] = [{name: _written_entry(entry) for name, entry in alt.items() if name not in shared}
                         for alt in space]
    return out


def _written_entry(entry: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """One normalised parameter as a search file writes it (the inverse of :func:`_entry`)."""
    if entry["kind"] == "choice":
        return {"values": list(entry["values"])}
    if entry["kind"] == "constant":
        return {"value": entry["value"]}
    distribution = _DRAWS[(entry["kind"], bool(entry["log"]))]
    written = {"distribution": distribution, "min": entry["low"], "max": entry["high"]}
    if distribution.startswith("q_"):
        written["q"] = 1  # the one step this subset takes (whole numbers on a log scale)
    return written


def _normalised(search: t.Any) -> dict[str, t.Any]:
    """``search`` in the normalised form: as it is when it already is one (a ``space`` list), else normalised."""
    if isinstance(search, t.Mapping) and isinstance(search.get("space"), list):
        return dict(search)
    return normalise(search)


def merge_setting(params: t.Mapping[str, t.Any], setting: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The arguments a model is built with: the rung's fixed ``params`` with a trial's ``setting`` laid over them.

    The one place a dotted name becomes a nested argument:
    ``{"estimator_params.C": 1.0}`` over ``{"estimator_params": {"probability": True}}``
    gives ``{"estimator_params": {"probability": True, "C": 1.0}}``. Neither
    argument is changed.

    Raises
    ------
    ValueError
        A dotted name reaching into a fixed value that is not a mapping.
    """
    out = copy.deepcopy(dict(params))
    for name, value in setting.items():
        *path, leaf = name.split(".")
        node = out
        for part in path:
            child = node.get(part)
            if child is None:
                child = node[part] = {}
            elif not isinstance(child, dict):
                _fail(f"{name}: params.{part} is {child!r}, not a mapping, so {name} cannot be set inside it")
            node = child
        node[leaf] = value
    return out


# --- the gate's domain part -----------------------------------------------------------------


_DRAWS = {("float", False): "uniform", ("float", True): "log_uniform_values",
          ("int", False): "int_uniform", ("int", True): "q_log_uniform_values"}


def _check_value(params_model: type[BaseModel], field: str, value: t.Any, where: str) -> None:
    try:
        domains.adapter(params_model, field).validate_python(value)
    except ValidationError:
        _fail(f"{where}: {value!r} is outside the domain of {field}, which takes "
              f"{domains.describe_domain(params_model, field)}")


def _check_entry(params_model: type[BaseModel], field: str, entry: t.Mapping[str, t.Any], where: str) -> None:
    kind = entry["kind"]
    if kind == "choice":
        for value in entry["values"]:
            _check_value(params_model, field, value, where)
        return
    if kind == "constant":
        _check_value(params_model, field, entry["value"], where)
        return
    draw = _DRAWS[(kind, bool(entry["log"]))]
    adapter = domains.kind_adapter(params_model, field, kind)
    if adapter is None:
        drawn = "whole numbers" if kind == "int" else "numbers with fractions"
        _fail(f"{where}: {draw} draws {drawn}, and {field} takes {domains.describe_domain(params_model, field)}")
    if entry["log"] and entry["low"] <= 0:
        _fail(f"{where}: {draw} is a log scale, so min is above 0, got {entry['low']!r}")
    for end, value in (("min", entry["low"]), ("max", entry["high"])):
        try:
            adapter.validate_python(value)
        except ValidationError:
            _fail(f"{where}: the range's {end}, {value!r}, is outside the domain of {field}, which takes "
                  f"{domains.describe_domain(params_model, field)}")


def check_domains(search: t.Any, *, model: str, params: t.Mapping[str, t.Any] | None = None) -> None:
    """The domain part of the gate: every searched and fixed value inside the model's declared domains.

    Parameters
    ----------
    search : SearchFile, mapping, path or None
        The rung's search (:func:`load_search`); ``None`` for a rung that
        searches nothing, whose fixed ``params`` alone are checked (every rung
        is, when an experiment is loaded).
    model : str
        A key of ``registry.MODELS``; its ``spec.params_model`` declares the domains.
    params : mapping, optional
        The rung's fixed parameters, as the spec writes them.

    Raises
    ------
    ValueError
        With the reason (module docstring): a name the model does not take, a
        value or range end outside its domain, a draw of the wrong kind, a log
        scale not above 0, a fixed value outside its domain, a switch searched,
        a setting fixed or searched that its choice does not read
        (``domains.unread``) or that its count never lets be read
        (``domains.unread_by_count``). The task-kind and metric checks, and
        scikit-learn's own validation of the generic rung's
        ``estimator_params``, are the gate's other parts.
    """
    from riseup.models import registry

    spec = registry.MODELS.get(model).spec
    params_model = None if spec is None else spec.params_model
    if params_model is None:
        _fail(f"model {model!r} declares no parameter domains, so nothing can be checked or searched")
    taken = sorted(params_model.model_fields) or "none"
    for name, value in (params or {}).items():
        if name not in params_model.model_fields:
            _fail(f"params.{name}: model {model!r} takes no parameter {name!r}; it takes {taken}")
        _check_value(params_model, name, value, f"params.{name}")
    if search is None:
        _refuse_unread(params_model, params or {}, {}, "params")
        return
    space = normalise(load_search(search))["space"]
    for i, alternative in enumerate(space):
        for name, entry in alternative.items():
            where = f"search: {name}" + (f" (one_of[{i}])" if len(space) > 1 else "")
            try:
                owner = domains.resolve(params_model, name)
            except KeyError:
                _fail(f"{where}: model {model!r} takes no parameter {name!r}; it takes {taken}")
            except ValueError as error:
                _fail(f"search: {error}")
            if name.split(".")[0] in SWITCHES:
                _fail(f"{where}: {name} switches early stopping on or off, which every trial must share; "
                      "set it in params")
            if owner is not None:  # None: inside estimator_params, the estimator's own validation
                _check_entry(*owner, entry, where)
        _refuse_unread(params_model, params or {}, alternative,
                       "search" + (f" (one_of[{i}])" if len(space) > 1 else ""))


def _possible(entry: t.Mapping[str, t.Any]) -> list[t.Any]:
    """The values a normalised search entry may take: a list's values, a constant's value, a range's two ends."""
    if entry["kind"] == "choice":
        return list(entry["values"])
    if entry["kind"] == "constant":
        return [entry.get("value")]
    return [entry["low"], entry["high"]]


def _refuse_unread(params_model: type[BaseModel], params: t.Mapping[str, t.Any],
                   alternative: t.Mapping[str, t.Mapping[str, t.Any]], where: str) -> None:
    """Refuse a setting fixed in ``params`` or searched in ``alternative`` that its choice does not read
    (``domains.unread``), each choosing parameter taking its fixed value, its searched values, or its default; or
    whose count never lets it be read (``domains.unread_by_count``), on the same values."""
    values: dict[str, list[t.Any]] = {name: [value] for name, value in params.items()}
    values.update({name: _possible(entry) for name, entry in alternative.items()})
    choosing = {name: values[name] for name in domains.NETWORK_CHOICES if name in values}
    refusals = domains.unread(params_model, [*params, *(n.split(".")[0] for n in alternative)], choosing)
    refusals += domains.unread_by_count(params_model, values)
    if refusals:
        _fail(f"{where}: " + "; ".join(refusals))


# --- the check an experiment calls ------------------------------------------------------------


_ABSENT = object()


def _canonical(normalised: dict[str, t.Any], params_model: type[BaseModel]) -> dict[str, t.Any]:
    """``normalised`` with each choice's and constant's values cast through its parameter's type.

    So equivalent spellings share an id: ``1`` on a float parameter is ``1.0``.
    A union keeps a value's own member (``max_features``' ``1`` is a count and
    ``1.0`` a share: two settings). A name inside a mapping
    (``estimator_params.C``) has no declared type here and is kept as written.

    Raises
    ------
    ValueError
        Two values of one choice that are one value once cast.
    """
    out = copy.deepcopy(normalised)
    for alternative in out["space"]:
        for name, entry in alternative.items():
            owner = domains.resolve(params_model, name)
            if owner is None or entry["kind"] not in ("choice", "constant"):
                continue
            cast = domains.adapter(*owner).validate_python
            if entry["kind"] == "constant":
                entry["value"] = cast(entry["value"])
                continue
            entry["values"] = [cast(value) for value in entry["values"]]
            if len({json.dumps(v) for v in entry["values"]}) != len(entry["values"]):
                _fail(f"search: {name}: a value is listed twice once read as {owner[1]}'s type "
                      f"({domains.describe_domain(*owner)})")
    return out


def _grid_size(space: t.Sequence[t.Mapping[str, t.Any]]) -> int | None:
    """How many combinations the alternatives hold when every parameter is a list of values, else ``None``."""
    total = 0
    for alternative in space:
        if any(entry["kind"] in ("float", "int") for entry in alternative.values()):
            return None
        total += int(np.prod([len(e["values"]) if e["kind"] == "choice" else 1 for e in alternative.values()]))
    return total


def check_search(search: t.Any, *, model: str, params: t.Mapping[str, t.Any]) -> dict:
    """A rung's search, read, checked and normalised: what a run records and hashes.

    Parameters
    ----------
    search : mapping, path or SearchFile
        The rung's ``search`` as the experiment spec writes it, or a file's path.
    model : str
        The rung's model, a key of ``registry.MODELS``.
    params : dict
        The rung's fixed parameters; a searched name may not be one of them.

    Returns
    -------
    dict
        :func:`normalise`'s form.

    Raises
    ------
    ValueError
        A model that cannot be searched (``registry.search_refusal``: a model
        with nothing to search), anything :func:`load_search` or
        :func:`check_domains` refuses, a name both fixed in ``params`` and
        searched, ``random`` asking for more trials than a space of listed
        values holds, or ``bayes`` without Optuna.
    """
    from riseup.models import registry

    refusal = registry.search_refusal(model)
    if refusal is not None:
        _fail(refusal)
    loaded = load_search(search)
    check_domains(loaded, model=model, params=params)
    out = _canonical(normalise(loaded), registry.MODELS.get(model).spec.params_model)
    for name in sorted({n for alternative in out["space"] for n in alternative}):
        node: t.Any = params
        for part in name.split("."):
            node = node.get(part, _ABSENT) if isinstance(node, t.Mapping) else _ABSENT
        if node is not _ABSENT:
            _fail(f"search names {name}, which the rung's params also fix; a parameter is fixed or searched")
    if out["method"] == "random":
        size = _grid_size(out["space"])
        if size is not None and out["n_trials"] > size:
            _fail(f"search.n_trials is {out['n_trials']}, more than the {size} combinations the space holds; "
                  "use grid to try them all")
    if out["method"] == "bayes":
        _optuna()
    return out


def n_candidates(search: t.Any) -> int:
    """How many trials a search runs: the grid's size (every alternative's), or ``n_trials``."""
    normalised = _normalised(search)
    if normalised["method"] == "grid":
        return int(_grid_size(normalised["space"]))
    return int(normalised["n_trials"])


def better(score: float, best: float | None, *, greater_is_better: bool) -> bool:
    """Whether ``score`` beats ``best`` -- strictly: a tie (:func:`riseup.models.schema.scores_tie`, the rule
    :func:`choose` applies) is not better, and :func:`choose` settles it."""
    if best is None:
        return True
    if schema.scores_tie(score, best):
        return False
    return score > best if greater_is_better else score < best


def choose(scores: t.Sequence[float], *, greater_is_better: bool, seed: int) -> tuple[int, tuple[int, ...]]:
    """The chosen trial among ``scores``, and every trial tied at the best score (the chosen one included).

    A tie is two scores within ``schema.SCORE_TIE_TOLERANCE`` of each other
    (:func:`riseup.models.schema.scores_tie`): the same exact score can be
    stored as two floats a unit in the last place apart, by the order its sums
    were taken in, and exact equality would miss it. Several tied trials are
    drawn among with ``numpy.random.default_rng(seed)``, the rung's seed, so a
    rerun draws the same one.

    Raises
    ------
    ValueError
        No score, or a NaN among them (a search cannot rank what it could not score).
    """
    values = [float(s) for s in scores]
    if not values or any(math.isnan(v) for v in values):
        raise ValueError("choosing a trial needs every trial's score, and none may be NaN")
    best = max(values) if greater_is_better else min(values)
    tied = tuple(i for i, v in enumerate(values) if schema.scores_tie(v, best))
    if len(tied) == 1:
        return tied[0], tied
    return int(tied[int(np.random.default_rng(int(seed)).integers(len(tied)))]), tied


# --- the candidate generators -----------------------------------------------------


def _native(value: t.Any) -> t.Any:
    """A NumPy scalar as the Python value it stands for, so a setting is JSON and hashes alike."""
    if isinstance(value, np.generic):
        return value.item()
    return value


class _LogInt:
    """A log-uniform draw rounded down to a whole number in ``[low, high]``: what scipy lacks for whole numbers
    on a log scale (``q_log_uniform_values``)."""

    def __init__(self, low: int, high: int) -> None:
        from scipy import stats

        self.low, self.high = low, high
        self._dist = stats.loguniform(low, high + 1)

    def rvs(self, random_state=None):
        value = int(math.floor(float(self._dist.rvs(random_state=random_state))))
        return min(max(value, self.low), self.high)


def _values(entry: t.Mapping[str, t.Any]) -> list:
    """A listed parameter's values (a constant is a list of one)."""
    return list(entry["values"]) if entry["kind"] == "choice" else [entry["value"]]


def _distribution(entry: t.Mapping[str, t.Any]) -> t.Any:
    """A normalised parameter as a ``ParameterSampler`` distribution (a list stays a list)."""
    from scipy import stats

    if entry["kind"] in ("choice", "constant"):
        return _values(entry)
    low, high = entry["low"], entry["high"]
    if entry["kind"] == "float":
        return stats.loguniform(low, high) if entry["log"] else stats.uniform(low, high - low)
    return _LogInt(low, high) if entry["log"] else stats.randint(low, high + 1)


def _grid(space: t.Sequence[t.Mapping[str, t.Any]]) -> t.Iterator[dict]:
    from sklearn.model_selection import ParameterGrid

    for candidate in ParameterGrid([{name: _values(e) for name, e in alt.items()} for alt in space]):
        yield {k: _native(v) for k, v in candidate.items()}


def _random(space: t.Sequence[t.Mapping[str, t.Any]], n_trials: int, seed: int) -> t.Iterator[dict]:
    from sklearn.model_selection import ParameterSampler

    sampler = ParameterSampler([{name: _distribution(e) for name, e in alt.items()} for alt in space],
                               n_iter=n_trials, random_state=seed)
    for candidate in sampler:
        yield {k: _native(candidate[k]) for k in sorted(candidate)}


def _optuna():
    try:
        import optuna
    except ImportError as error:
        raise ValueError("the bayes search needs Optuna: install the optional extra riseup[search]") from error
    return optuna


def _optuna_names(space: t.Sequence[t.Mapping[str, t.Any]]) -> list[dict[str, str]]:
    """Each alternative's parameter names as Optuna knows them.

    A name every alternative holding it declares alike keeps its name, so Optuna
    learns it across alternatives (a shared parameter); a name declared
    differently by two alternatives is told apart as ``<name>@<alternative>``,
    since Optuna refuses one name with two kinds of distribution.
    """
    entries: dict[str, list[tuple[int, t.Mapping]]] = {}
    for i, alternative in enumerate(space):
        for name, entry in alternative.items():
            entries.setdefault(name, []).append((i, entry))
    names: list[dict[str, str]] = [{} for _ in space]
    for name, found in entries.items():
        alike = all(entry == found[0][1] for _, entry in found)
        for i, _ in found:
            names[i][name] = name if alike else f"{name}@{i}"
    return names


def _suggest(trial, space: t.Sequence[t.Mapping[str, t.Any]], names: list[dict[str, str]]) -> dict:
    """One candidate from Optuna's trial: the alternative as a categorical (when there are several), then its values."""
    i = 0 if len(space) == 1 else int(trial.suggest_categorical(ALTERNATIVE, list(range(len(space)))))
    out = {}
    for name in sorted(space[i]):
        entry, key = space[i][name], names[i][name]
        if entry["kind"] in ("choice", "constant"):  # a constant is one choice: Optuna draws nothing for it
            out[name] = trial.suggest_categorical(key, _values(entry))
        elif entry["kind"] == "float":
            out[name] = trial.suggest_float(key, entry["low"], entry["high"], log=entry["log"])
        else:
            out[name] = trial.suggest_int(key, entry["low"], entry["high"], log=entry["log"])
    return {k: _native(v) for k, v in out.items()}


# --- the search service ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Target:
    """The one scalar a search optimises.

    Attributes
    ----------
    name : str
        The scalar's name as the objective returns it: the experiment's
        ``selection.metric`` (``auroc``), or a loss of :data:`LOSSES`
        (``val/loss``).
    greater_is_better : bool
        Its direction, from the metric registry (through the lent scorer) or
        the loss registry -- never from the user.
    source : str
        ``"metric"`` or ``"loss"``.
    """

    name: str
    greater_is_better: bool
    source: str

    def __post_init__(self) -> None:
        if self.source not in TARGET_SOURCES:
            raise ValueError(f"a target's source is one of {list(TARGET_SOURCES)}, got {self.source!r}")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a target has a name")


#: Where a target's direction comes from.
TARGET_SOURCES: tuple[str, ...] = ("metric", "loss")

#: The losses a training loop reports that a search may optimise, each with its
#: direction: a loss falls. ``val/loss`` is the participant-mean validation loss the pre-training
#: engine records (``models/pretrain.py``, ``best_val_loss``).
LOSSES: dict[str, Target] = {
    "val/loss": Target(name="val/loss", greater_is_better=False, source="loss"),
}


def loss_target(name: str) -> Target:
    """The :class:`Target` of a registered loss (:data:`LOSSES`), refusing a name it does not hold.

    Raises
    ------
    ValueError
        Naming the unknown loss and the losses registered.
    """
    try:
        return LOSSES[name]
    except KeyError:
        raise ValueError(f"{name!r} is not a registered loss; the losses a search may optimise are "
                         f"{sorted(LOSSES)}") from None


class TrialFailed(Exception):
    """Raised by an objective: this trial failed for a reason that is information, not a bug.

    A setting that diverged (a non-finite score, predictions that are not
    finite), or that a model declares failed. The search records the trial as
    failed with ``reason`` and goes on; a ``MemoryError`` pauses it
    (:class:`SearchOutOfMemory`), and any other exception stops it.
    """

    def __init__(self, reason: str) -> None:
        self.reason = str(reason)
        super().__init__(self.reason)


class SearchFailed(ValueError):
    """A search that ended with no successful trial: nothing can be chosen, and the reasons say why.

    ``result`` is the search as it ended (:class:`SearchResult`, ``chosen`` ``None``): every trial's visit and
    candidate, so a caller records the failed trials without reading the record back. ``None`` from a caller
    that raises it without a search behind it.
    """

    def __init__(self, message: str, *, result: "SearchResult | None" = None) -> None:
        self.result = result
        super().__init__(message)


class SearchPaused(Exception):
    """A search paused by its deadline (``--search-hours``): its record says ``stopped_by:
    "paused"``, and running the same command again continues it. Not an error.

    Public as ``riseup.experiments.SearchPaused``, which ``riseup.experiments.run`` raises with
    ``ExperimentOptions(search_hours=...)``."""

    def __init__(self, path: t.Any, n_visits: int) -> None:
        self.path, self.n_visits = path, int(n_visits)
        super().__init__(f"the search at {path} paused after {n_visits} trial(s) (--search-hours): run the same "
                         "command again to continue it, without the flag or with a longer one")


class SearchOutOfMemory(MemoryError):
    """A trial ran out of memory, so the search paused there (module docstring): its record says ``stopped_by:
    "paused"`` and holds the trials before it, nothing of this one; the same command continues it at that trial.

    A ``MemoryError`` (the computer's, never the setting's), so a caller that does not know searches reports it as
    any other run out of memory.
    """

    def __init__(self, path: t.Any, trial: int) -> None:
        self.path, self.trial = path, int(trial)
        super().__init__(f"the computer ran out of memory during trial {trial} of the search at {path}. Nothing was "
                         f"recorded for that trial, and the {trial} trial(s) before it are kept. Run the same command "
                         "again after freeing memory (close other programs), or on a computer with more memory: the "
                         "search continues at that trial, and chooses as a search that never ran out would")

    @property
    def n_visits(self) -> int:
        """The trials recorded before the one that ran out of memory (as :class:`SearchPaused` counts them)."""
        return self.trial


class SearchRecord:
    """Where one search is recorded: ``searches/search-<h16>.json``, read and written whole.

    Written by :func:`run_search` after every trial, before the next begins,
    through ``runs.write_search`` and read through ``runs.read_search``,
    so a rerun on the same path skips the trials already finished. One record
    is one search in one outer round.

    Parameters
    ----------
    path : Path or str
        ``runs.search_path`` of the search's id, or any path ending
        ``searches/search-<h16>.json``.
    outer_round : int or str
        The outer round the search belongs to (a number, or ``"final"``),
        written into the record; ``0`` under ``single_split``.
    filesystem : pyarrow.fs.FileSystem, optional
    fresh : bool
        Discard a record already at ``path`` when the search starts (an
        experiment run with ``--overwrite`` refits every trial).
    """

    def __init__(self, path: t.Any, *, outer_round: int | str = 0, filesystem=None, fresh: bool = False) -> None:
        self.path = path
        self.outer_round = outer_round
        self.filesystem = filesystem
        self.fresh = bool(fresh)

    def read(self) -> dict | None:
        """The record at the path, gated (``runs.read_search``), or ``None`` when there is none."""
        from riseup.models.io import runs
        from riseup.preprocessing.io import paths

        if not paths.exists(self.path, self.filesystem):
            return None
        return runs.read_search(self.path, filesystem=self.filesystem)

    def write(self, record: t.Mapping[str, t.Any]) -> None:
        """Write the record whole, gated (``runs.write_search``)."""
        from riseup.models.io import runs

        runs.write_search(self.path, record, filesystem=self.filesystem)

    def discard(self) -> None:
        """Remove the record at the path, if any."""
        from riseup.preprocessing.io import paths

        paths.remove_file(self.path, self.filesystem)


@dataclasses.dataclass(frozen=True)
class SearchResult:
    """What :func:`run_search` found.

    Attributes
    ----------
    chosen : dict or None
        The chosen setting, its names dotted as the search writes them
        (:func:`merge_setting` nests them); ``None`` when the search paused.
    chosen_trial : int or None
        Its trial number, from 0, in the order the trials ran.
    score : float or None
        Its target value.
    tied : tuple of int
        The trials tied at the best score, ``chosen_trial`` among them: one
        when there is no tie (:func:`choose`).
    trials : tuple of dict
        Every finished trial's visit, as the record holds it (``trial``,
        ``setting``, ``status``, ``reason``, ``score``, ``inner_scores``,
        ``scalars`` -- every scalar the objective returned --, ``seconds``, and
        what ``visit_extra`` added).
    candidates : tuple of dict
        Each trial's setting, by trial number: what the objective was handed.
    stopped_by : str or None
        One of ``runs.STOPPED_BY`` (``grid``, ``n_trials``, ``target``,
        ``patience``, ``paused``).
    n_failed : int
    """

    chosen: dict | None
    chosen_trial: int | None
    score: float | None
    tied: tuple[int, ...]
    trials: tuple[dict, ...]
    candidates: tuple[dict, ...]
    stopped_by: str | None
    n_failed: int


class _Stream:
    """The candidates of one search, in order, told each trial's outcome (``bayes`` learns from it).

    ``grid`` and ``random`` are fixed sequences (seeded by the search's own
    ``seed``, so every outer round and every rerun tries the same
    settings); ``bayes`` asks Optuna for each candidate and tells it the value, or
    that the trial failed -- a resumed search replays its finished trials
    this way, so Optuna suggests what an uninterrupted search would have.
    A search of ``None`` (a learner with nothing to choose) is one
    trial of the empty setting.
    """

    def __init__(self, normalised: dict | None, *, greater_is_better: bool) -> None:
        self.method = "grid" if normalised is None else normalised["method"]
        self.exhausted_by = "grid" if self.method == "grid" else "n_trials"
        self._study = None
        self._trial = None
        if normalised is None:
            self._iterator: t.Iterator[dict] = iter([{}])
        elif self.method == "grid":
            self._iterator = _grid(normalised["space"])
        elif self.method == "random":
            self._iterator = _random(normalised["space"], int(normalised["n_trials"]), int(normalised["seed"]))
        else:
            optuna = _optuna()
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            self._optuna = optuna
            self._space = normalised["space"]
            self._names = _optuna_names(self._space)
            self._left = int(normalised["n_trials"])
            self._study = optuna.create_study(direction="maximize" if greater_is_better else "minimize",
                                              sampler=optuna.samplers.TPESampler(seed=int(normalised["seed"])))

    def next(self) -> dict | None:
        """The next candidate, or ``None`` when the search has tried them all."""
        if self._study is None:
            return next(self._iterator, None)
        if self._left <= 0:
            return None
        self._left -= 1
        self._trial = self._study.ask()
        return _suggest(self._trial, self._space, self._names)

    def tell(self, score: float | None) -> None:
        """Tell the stream how the last candidate did: its target, or ``None`` for a failed trial."""
        if self._study is None or self._trial is None:
            return
        if score is None:
            self._study.tell(self._trial, state=self._optuna.trial.TrialState.FAIL)
        else:
            self._study.tell(self._trial, float(score))
        self._trial = None


class _StopRule:
    """The ``stop`` rules, applied to every visit in order (replayed ones included): the first met ends the
    search.

    ``target``: a successful trial whose target reaches the value (at or
    above it for a target that rises, at or below for one that falls).
    ``patience`` with ``min_delta``: that many trials in a row -- failed trials
    counted, they improved nothing -- without an improvement of the best by
    more than ``min_delta``; the best moves only on such an improvement, so
    many small steps never reset the count (as Keras's early stopping reads
    ``min_delta``). ``min_delta`` decides when to stop, never what is chosen.
    """

    def __init__(self, stop: t.Mapping[str, t.Any] | None, *, greater_is_better: bool) -> None:
        stop = dict(stop or {})
        self.target = stop.get("target")
        self.patience = stop.get("patience")
        self.min_delta = float(stop.get("min_delta") or 0.0)
        self.greater = greater_is_better
        self.best: float | None = None
        self.waited = 0

    def met(self, score: float | None) -> str | None:
        """Take one visit's target (``None`` for a failed trial) and say which rule it met, or ``None``."""
        if score is not None and self.target is not None:
            reached = score >= float(self.target) if self.greater else score <= float(self.target)
            if reached:
                return "target"
        if self.patience is None:
            return None
        if score is not None and (self.best is None or (
                score > self.best + self.min_delta if self.greater else score < self.best - self.min_delta)):
            self.best, self.waited = score, 0
        else:
            self.waited += 1
            if self.waited >= int(self.patience):
                return "patience"
        return None


def _default_setting_id(candidate: t.Mapping[str, t.Any]) -> str:
    """A setting's 16-hex hash where no consumer names one: the run tree's hash rule over the candidate itself."""
    from riseup.models.io import runs

    return runs.h16(dict(candidate))


def _finite(value: t.Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def run_search(
    search: t.Any,
    objective: t.Callable[[dict, t.Any], t.Mapping[str, float]],
    *,
    target: Target,
    seed: int,
    record: SearchRecord,
    deadline: float | None = None,
    context_factory: t.Callable[[int, dict], t.Any] | None = None,
    setting_id: t.Callable[[dict], str] | None = None,
    visit_extra: t.Callable[[int, dict], t.Mapping[str, t.Any]] | None = None,
) -> SearchResult:
    """The search service: try the candidates one at a time, record each, choose the best.

    Knows nothing of tasks, sets or models: the objective fits a candidate
    and scores it on data it was not fitted on, and this function decides
    which candidates are tried, in which order, when the search ends, and
    which trial won. Consumers: a table rung's and an array rung's job
    (``models/fit.py``), and pre-training at toy scale.

    Parameters
    ----------
    search : dict or None
        A checked search (:func:`check_search`'s normalised form; a search
        file or mapping is normalised first), or ``None`` for a learner with
        nothing to choose: one trial of the empty setting, recorded as a grid
        of one.
    objective : callable
        ``objective(setting, context) -> {name: value}``: fits the candidate
        (its names dotted; :func:`merge_setting`) and returns **every scalar
        it measured**, the target among them, keyed by the names it measured
        them under (the experiment's ``selection.metric`` and
        ``metrics.report`` for a supervised rung; a loss's registered name,
        ``val/loss``, in pre-training). Raises :class:`TrialFailed` for a
        failed trial; a non-finite target is a failed trial too; a
        ``MemoryError`` pauses the search (:class:`SearchOutOfMemory`).
        Called once per trial, sequentially.
    target : Target
        What is optimised, with its direction.
    seed : int
        The rung's seed: it draws among trials tied at the best score.
        The search's own ``seed`` decides which candidates are tried.
    record : SearchRecord
        Where the search is recorded after every trial. A record already
        there of **this** search resumes it: its finished trials are skipped
        (``bayes`` replays them), and a finished search is returned without a
        call; a record of another search or target at the path is refused.
    deadline : float, optional
        A ``time.monotonic()`` instant: a trial is not started past it, and
        the search pauses with ``stopped_by: "paused"`` (``--search-hours``).
    context_factory : callable, optional
        ``(trial, setting) -> TrialContext`` for each trial's objective call,
        for a consumer whose objective reports what it measures itself (a
        library caller of the service, whose objective is handed a context);
        ``None`` hands every trial a ``NullContext``. The consumers built here
        do not read it: ``fit.py``'s objectives fit rounds, each of which
        takes its own context from ``fit_round``, and the pre-training
        consumer's objective hands ``pretrain.pretrain`` its own.
    setting_id : callable, optional
        ``setting -> 16-hex hash`` recorded as the visit's ``setting`` (the run
        tree's setting hash, for a fit); the hash of the candidate itself by default.
    visit_extra : callable, optional
        ``(trial, setting) -> mapping`` added to a finished trial's visit
        (``runs.VISIT_OPTIONAL_FIELDS``: the rounds that fitted it).

    Returns
    -------
    SearchResult
        ``stopped_by`` says how it ended; ``"paused"`` with nothing chosen when
        the deadline fell.

    Raises
    ------
    ValueError
        A record of another search or target at ``record.path``; a record whose
        trial's setting is not the one the search draws there; an objective
        that returned no value for the target.
    SearchFailed
        Every trial failed: nothing can be chosen.
    SearchOutOfMemory
        A trial ran out of memory (a ``MemoryError``): the search is paused
        there, recorded ``stopped_by: "paused"`` without that trial, and the
        next run continues it.
    Exception
        Whatever else the objective raised that is not a :class:`TrialFailed`:
        a bug stops the search, the trial it hit unrecorded.
    """
    from riseup.models.train import context as trial_context

    normalised = None if search is None else _normalised(search)
    greater = bool(target.greater_is_better)
    target_record = {"name": target.name, "greater_is_better": greater}
    if record.fresh:
        record.discard()
    existing = record.read()
    if existing is not None:
        if existing["search"] != normalised:
            raise ValueError(f"the record at {record.path} holds another search (its normalised block differs); "
                             "a rerun resumes the search it recorded, never another")
        if existing["target"] != target_record:
            raise ValueError(f"the record at {record.path} holds a search of target {existing['target']!r}, not "
                             f"{target_record!r}; a rerun resumes the search it recorded, never another")
    visits: list[dict] = list(existing["visits"]) if existing is not None else []
    finished = existing is not None and existing["stopped_by"] not in (None, "paused")
    hashed = _default_setting_id if setting_id is None else setting_id
    stream = _Stream(normalised, greater_is_better=greater)
    rule = _StopRule(None if normalised is None else normalised.get("stop"), greater_is_better=greater)
    candidates: list[dict] = []
    stopped_by: str | None = None

    def write(stop: str | None, chosen: dict | None) -> None:
        record.write({"search": None if normalised is None else dict(normalised), "target": dict(target_record),
                      "outer_round": record.outer_round, "visits": list(visits), "stopped_by": stop,
                      "chosen": chosen, "n_failed": sum(v["status"] != "ok" for v in visits)})

    index = 0
    while True:
        replaying = index < len(visits)
        if not replaying and finished:
            break
        if not replaying and deadline is not None and time.monotonic() >= deadline:
            stopped_by = "paused"
            write(stopped_by, None)
            break
        candidate = stream.next()
        if candidate is None:
            stopped_by = stream.exhausted_by
            break
        candidates.append(dict(candidate))
        setting_hash = hashed(dict(candidate))
        if replaying:
            visit = visits[index]
            if visit["setting"] != setting_hash:
                raise ValueError(f"the record at {record.path} holds trial {index} of setting {visit['setting']}, "
                                 f"and this search draws {setting_hash} there: the record is another search's")
            stream.tell(visit["score"] if visit["status"] == "ok" else None)
        else:
            try:
                visit = _run_trial(objective, index, dict(candidate), target, setting_hash,
                                   context=trial_context.NullContext() if context_factory is None
                                   else context_factory(index, dict(candidate)))
            except MemoryError as error:
                # The machine's, not the setting's: paused, this trial unrecorded, so a rerun tries it again rather
                # than a smaller machine choosing among fewer settings than a larger one.
                write("paused", None)
                raise SearchOutOfMemory(record.path, index) from error
            if visit_extra is not None:
                visit = {**visit, **dict(visit_extra(index, dict(candidate)))}
            visits.append(visit)
            stream.tell(visit["score"] if visit["status"] == "ok" else None)
            write(None, None)
        index += 1
        met = rule.met(visit["score"] if visit["status"] == "ok" else None)
        if met is not None:
            stopped_by = met
            break

    if stopped_by == "paused":
        return SearchResult(chosen=None, chosen_trial=None, score=None, tied=(), trials=tuple(visits),
                            candidates=tuple(candidates), stopped_by="paused", n_failed=sum(
                                v["status"] != "ok" for v in visits))
    if stopped_by is None:  # a finished record: how it ended is recorded
        stopped_by = existing["stopped_by"]
    ok = [v for v in visits if v["status"] == "ok"]
    n_failed = len(visits) - len(ok)
    if not ok:
        if existing is None or existing["stopped_by"] != stopped_by or existing["chosen"] is not None:
            write(stopped_by, None)
        reasons = "; ".join(dict.fromkeys(str(v["reason"]) for v in visits))
        result = SearchResult(chosen=None, chosen_trial=None, score=None, tied=(), trials=tuple(visits),
                              candidates=tuple(candidates), stopped_by=stopped_by, n_failed=n_failed)
        raise SearchFailed(NO_SUCCESSFUL_TRIAL.format(path=record.path, n=len(visits), reasons=reasons), result=result)
    chosen_in_ok, tied_in_ok = choose([v["score"] for v in ok], greater_is_better=greater, seed=seed)
    chosen_trial = int(ok[chosen_in_ok]["trial"])
    tied = tuple(int(ok[i]["trial"]) for i in tied_in_ok)
    recorded = None if existing is None else existing["chosen"]
    if (recorded is not None and existing["stopped_by"] == stopped_by and len(existing["visits"]) == len(visits)
            and int(recorded["trial"]) in tied):
        # A finished record keeps its choice while it is still one of the best: the rounds after it were fitted
        # under that setting, so a rule that widens a tie (scores equal up to rounding) moves it only when the
        # search runs afresh (``--overwrite``), never on a replay or a rescore.
        chosen_trial = int(recorded["trial"])
        tied = tuple(int(i) for i in recorded.get("tied") or ()) or (chosen_trial,)
        chosen = recorded
    else:
        chosen = {"setting": ok[chosen_in_ok]["setting"], "trial": chosen_trial,
                  "score": float(ok[chosen_in_ok]["score"]), "tied": sorted(tied) if len(tied) > 1 else []}
    if existing is None or existing["stopped_by"] != stopped_by or existing["chosen"] != chosen \
            or len(existing["visits"]) != len(visits):
        write(stopped_by, chosen)
    return SearchResult(chosen=dict(candidates[chosen_trial]), chosen_trial=chosen_trial, score=chosen["score"],
                        tied=tied, trials=tuple(visits), candidates=tuple(candidates), stopped_by=stopped_by,
                        n_failed=n_failed)


def _run_trial(objective, index: int, candidate: dict, target: Target, setting_hash: str, *, context) -> dict:
    """One trial: the objective called, its scalars kept, a failure recorded as such; a ``MemoryError`` is
    raised to :func:`run_search`, which pauses."""
    started = time.perf_counter()
    status, reason, scalars, score = "ok", None, {}, None
    try:
        measured = objective(candidate, context)
    except TrialFailed as failed:
        status, reason = "failed", failed.reason or "the trial failed"
    else:
        if not isinstance(measured, t.Mapping):
            raise ValueError(f"trial {index}: the objective returns a mapping of scalars, got "
                             f"{type(measured).__name__}")
        if target.name not in measured:
            raise ValueError(f"trial {index}: the objective returned no value for the target {target.name!r}; it "
                             f"returned {sorted(measured)}")
        scalars = {str(k): _finite(v) for k, v in measured.items()}
        score = scalars[target.name]
        if score is None:
            status, reason = "failed", TARGET_NOT_FINITE.format(target=target.name, value=measured[target.name])
    return {"trial": int(index), "setting": setting_hash, "status": status, "reason": reason, "score": score,
            "inner_scores": None, "scalars": scalars, "seconds": time.perf_counter() - started}
