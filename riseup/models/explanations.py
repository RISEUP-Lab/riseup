"""Explaining a kept model: what it relies on, over everyone and for each unit, as a run of its own.

A researcher has run an experiment, and each rung has
kept its deployable model (``models.kept``). An **explanation** asks the kept
model three questions, with established methods wrapped by ``models.explain``:

- **which inputs matter, over everyone** (*global importance*, one number per
  input or group of inputs): permutation importance for every model
  (``explain.permutation``), the mean absolute SHAP value for a tree model, the
  coefficient on the standardised input for a linear one;
- **how much each input pushes one unit's prediction** (*local attribution*):
  SHAP for a tree model (``explain.trees``), coefficient times standardised
  value for a linear one (``explain.linear``);
- **for a network on the arrays, which days, hours and channels drive it**:
  integrated gradients (``explain.gradients``), summed per channel, hour of
  the day, day of the window and person.

What this module adds to the methods is **which model, on whom**, and
the run that holds the answers. It reuses ``models.apply``'s way of
reading a kept model (``apply.check_inputs``, ``apply.table_inputs``,
``apply.array_inputs``): one definition of what a kept model reads.

On whom
-------
**The kept round's evaluation people by default** (``subset="evaluate"``),
which explaining may read because explaining chooses nothing: only
``task_select`` chooses, and an explanation writes nothing into
an experiment's records and moves no id of a run it reads.

- A ``single_split`` kept model (its refit, or its chosen select round without
  one) is explained on ``task_evaluate``, which neither its fit nor its choice
  read.
- A ``nested_cv`` kept model is its **final round**, fitted on every part: it
  has no evaluation people of its own. Where every outer round's chosen select
  round kept its weights (a rung's ``keep_weights``; ``inner: "holdout"``), the
  caller names them (``outer_rounds``, read from the experiment's record by
  ``riseup.run.explain``) and each outer round's model is explained on its own
  evaluate part -- a select round of outer round *k* was fitted on neither part
  *k* nor its select part -- and the parts are pooled; a network's inputs are
  standardised with the statistics its own round was fitted with, kept with its
  weights (``model/spec.json``), never the final round's. Otherwise the final
  round is explained **in sample**, on every part.
- ``subset`` ``select``, ``fit`` or ``all`` explains those people instead
  (``single_split``: ``task_select``, ``task_fit``, all three; ``nested_cv``:
  ``all``, every part); anything but ``evaluate`` is in sample.

In sample is **marked**: the manifest's ``in_sample`` and its reason, and every
figure's sidecar (``riseup.run.explain``) say "in sample: these people were
fitted" (:data:`IN_SAMPLE`).

**Another root** (``root`` not the one the model was kept on) is explained
through ``models.apply.plan``, its checks and domain warnings included: its
units are built from the kept task's unit over the root's coverage, without a
split, and its labelled units (where it holds the task's labels) are explained.
``subset`` is the kept root's split's and is refused there.

**A floor** (``registry.NO_INPUT_MODELS``) reads no input, so it has nothing to
permute: the method's check that a model ignoring its inputs loses nothing is
shown by explaining it against another kept model's inputs (``inputs_of``),
whose losses are then exactly zero.

The run
-------
``<root>/runs/explain-<h16>/``, through ``models.io.runs`` under its own run
marker: ``manifest.json``, ``importance.parquet``, ``attributions.parquet``
(``explain.tables``), ``metrics.json`` (the model's score on the people
explained, for context; ``null`` without labels). Its id hashes the kept
model's id, the people explained (the subset, the split, a fingerprint of
their ids, the rounds explaining them), the methods and their settings (the
scoring of permutation importance, its repeats and seed; the integrated
gradients' ``n_steps``) and the inputs as found. A complete run is read back,
never redone, unless ``overwrite``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import time
import typing as t

import numpy as np
import pandas as pd

from riseup.models import apply as apply_mod
from riseup.models import kept as kept_mod
from riseup.models import registry, schema
from riseup.models.explain import ExplainRefused
from riseup.models.explain import gradients as gradients_mod
from riseup.models.explain import linear as linear_mod
from riseup.models.explain import permutation, tables
from riseup.models.explain import trees as trees_mod
from riseup.models.io import runs
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import budget, paths, run_marker
from riseup.preprocessing.outcomes import splits as split_rules

__all__ = [
    "DEFAULT_N_STEPS",
    "IN_SAMPLE",
    "SUBSETS",
    "Explanation",
    "ExplainPlan",
    "Piece",
    "Scoring",
    "explain",
    "input_groups",
    "methods_for",
    "plan",
    "run",
]

_PID = pre_schema.PARTICIPANT_ID_COLUMN
_KEY = list(schema.UNIT_KEY)

#: Whom ``subset`` names: the kept round's evaluation people, its selection people, its fit people, everyone.
SUBSETS: tuple[str, ...] = ("evaluate", "select", "fit", "all")
#: ``single_split``'s task set for each named subset: the outcome contract's own names.
_TASK_SET: dict[str, str] = split_rules.TASK_SET_SHORT_NAMES

#: Integrated gradients' points along the path when none is asked for: Captum's own default.
DEFAULT_N_STEPS: int = 50

#: The mark of an explanation of people the model was fitted on, in the manifest and every figure's sidecar.
IN_SAMPLE: str = "in sample: these people were fitted"

#: The methods needing a package of the extra ``riseup[explain]``, and the package.
_EXTRA_MODULES: dict[str, str] = {"shap": "shap", "integrated_gradients": "captum"}

# --- which methods ---------------------------------------------------------------------------------


def methods_for(model_key: str, record_inputs: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The methods that apply to a kept model, in ``tables.METHODS``' order.

    Every model: permutation importance. A tree model (``trees.TREE_MODELS``)
    also SHAP; a linear one (``linear.LINEAR_MODELS``) also the linear reading;
    an array network also integrated gradients. A floor
    (``registry.NO_INPUT_MODELS``) and any other model permutation only.
    """
    found = ["permutation"]
    if model_key in registry.NO_INPUT_MODELS:
        return tuple(found)
    if record_inputs.get("kind") == "array":
        found.append("integrated_gradients")
    elif model_key in trees_mod.TREE_MODELS:
        found.append("shap")
    elif model_key in linear_mod.LINEAR_MODELS:
        found.append("linear")
    return tuple(m for m in tables.METHODS if m in found)


def input_groups(inputs: t.Any) -> dict[str, list[str]]:
    """The input groups of a table model's assembled inputs (``data.tabular.TableInputs``), in its column order.

    A ``features`` source gives one group per feature family it reads,
    named as a source reading that family alone
    (``features:<store>[<family>]``); every other source is one group, named by
    its text (``calendar``, ``window_qc:<store>``, ``demographics[...]``,
    ``covariates:<set>``, ``nights:<set>``, ``embeddings:<run>``).
    """
    from riseup.models.data import tabular

    groups: dict[str, list[str]] = {}
    for text, columns in inputs.source_columns.items():
        columns = [c for c in columns if c in inputs.columns]
        if not columns:
            continue
        source = tabular.parse_source(text)
        if source.kind != "features":
            groups[text] = list(columns)
            continue
        for column in columns:
            feature = column.split("__", 1)[1] if "__" in column else column
            family = tabular.FEATURE_FAMILY_OF.get(feature)
            name = f"features:{source.name}[{family}]" if family else text
            groups.setdefault(name, []).append(column)
    return groups


# --- the plan --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Scoring:
    """How permutation importance is scored: the metric and its level, the units' aggregation, the draws.

    Attributes
    ----------
    metric : str
        A registered metric of the task's kind, reading scores (``riseup.analysis``'s registry).
    level : str
        ``analysis.selection.LEVELS``.
    aggregation : str
        The units' aggregation to a scoring key.
    n_draws, seed : int
        The people-resampling draws of the interval, and their seed.
    source : str
        Where they come from: ``"experiment <analysis_id>"`` (its ``selection`` and ``bootstrap``), or
        ``"default"``.
    """

    metric: str
    level: str
    aggregation: str
    n_draws: int
    seed: int
    source: str

    def record(self) -> dict[str, t.Any]:
        """What the run's id hashes of it: every field but ``source``."""
        return {"metric": self.metric, "level": self.level, "aggregation": self.aggregation,
                "n_draws": int(self.n_draws), "seed": int(self.seed)}


@dataclasses.dataclass(frozen=True)
class Piece:
    """Some of the units explained, and the round whose model explains them.

    Attributes
    ----------
    round_id : str
        The round holding the model (the kept round, or an outer round's chosen select round).
    units : pandas.DataFrame
        Their observation columns and, where labelled, their targets.
    part : int or None
        The outer part they are, when an outer round's model explains its own evaluate part.
    """

    round_id: str
    units: pd.DataFrame
    part: int | None = None


@dataclasses.dataclass(frozen=True)
class ExplainPlan:
    """One explanation, decided before anything is written (:func:`plan`).

    Attributes
    ----------
    root, filesystem
        The root whose people are explained.
    kept : kept.KeptModel
    task : tasks.spec.TaskSpec
    pieces : tuple of Piece
    subset : str
    in_sample : bool
    in_sample_reason : str or None
    methods : tuple of str
    n_repeats, seed, n_steps : int
    scoring : Scoring or None
        With permutation importance.
    inputs : dict
        The model's inputs as found on the root (``apply.check_inputs``).
    inputs_record : dict
        ``kept.json``'s ``inputs`` the explained units are assembled from: the kept model's own, or for a floor
        ``inputs_of``'s.
    inputs_of : kept.KeptModel or None
    labelled : bool
        Whether the units carry targets (permutation importance and ``metrics.json`` need them).
    spec : runs.RunSpec
    run_id : str
    directory : Path or str
    state : str
    priced : dict
    notes : list of str
        Said by the runner, written into the manifest.
    domain : dict
        Another root's domain comparison (``apply.ApplicationPlan.domain``); empty on the kept root.
    same_cohort : str or None
    """

    root: t.Any
    filesystem: t.Any
    kept: kept_mod.KeptModel
    task: t.Any
    pieces: tuple[Piece, ...]
    subset: str
    in_sample: bool
    in_sample_reason: str | None
    methods: tuple[str, ...]
    n_repeats: int
    seed: int
    n_steps: int
    scoring: Scoring | None
    inputs: dict
    inputs_record: dict
    inputs_of: kept_mod.KeptModel | None
    labelled: bool
    spec: runs.RunSpec
    run_id: str
    directory: t.Any
    state: str
    priced: dict
    notes: list[str] = dataclasses.field(default_factory=list)
    domain: dict = dataclasses.field(default_factory=dict)
    same_cohort: str | None = None

    @property
    def units(self) -> pd.DataFrame:
        """Every unit explained, the pieces' in order."""
        return pd.concat([p.units for p in self.pieces], ignore_index=True)

    @property
    def n_units(self) -> int:
        return int(sum(len(p.units) for p in self.pieces))

    @property
    def n_people(self) -> int:
        return int(self.units[_PID].nunique()) if self.pieces else 0

    @property
    def model_key(self) -> str:
        return str(self.kept.record["learner"]["model"])

    def estimate(self) -> dict[str, int]:
        """What the run will compute, before it runs: model predictions and metric evaluations for permutation
        importance (each input and group, ``n_repeats`` times, plus the baselines; each scored over everyone and
        under each draw), the attribution rows written.

        A table model's groups are counted one per source here; a ``features`` source reading several families
        gives one group per family (:func:`input_groups`), known only once its inputs are assembled, so for
        such a source the two permutation counts are lower bounds.
        """
        out = {"n_units": self.n_units, "n_people": self.n_people}
        inputs = self.inputs_record
        if inputs.get("kind") == "array":
            n_inputs, n_groups = 0, len(inputs.get("channels") or [])
        else:
            n_inputs, n_groups = len(inputs.get("columns") or []), len(inputs.get("sources") or [])
        if "permutation" in self.methods:
            calls = _permutation_predictions(inputs.get("kind"), n_inputs, n_groups, self.n_repeats)
            out["n_predictions"] = calls
            out["n_metric_evaluations"] = calls * (1 + (self.scoring.n_draws if self.scoring else 0))
        n_outputs = max(len(self.task.class_names) if len(self.task.class_names) > 2 else 1, 1)
        rows = 0
        if {"shap", "linear"} & set(self.methods):
            rows += self.n_units * n_inputs * n_outputs
        if "integrated_gradients" in self.methods:
            channels = len(inputs.get("channels") or [])
            days, per_day = self.task.unit.length, 24
            rows += self.n_units * channels * (1 + per_day + days) * n_outputs
            rows += self.n_people * channels * days * per_day * n_outputs
        out["n_attribution_rows"] = rows
        return out


def _permutation_predictions(kind: str | None, n_inputs: int, n_groups: int, n_repeats: int) -> int:
    """The model predictions permutation importance makes: an array model's baseline and each channel's
    shuffles (``permutation.channels``); a table model's baseline twice (``permutation.single``'s own and
    scikit-learn's) and each column's shuffles, then, where there are groups, a baseline and each group's."""
    if kind == "array":
        return 1 + n_groups * n_repeats
    calls = 2 + n_inputs * n_repeats if n_inputs else 1
    return calls + (1 + n_groups * n_repeats if n_groups else 0)


def _same_root(a: t.Any, b: t.Any) -> bool:
    """Whether two roots are one: a bucket URI by its text, a local path resolved (a round directory named by its
    absolute path sits under a root given as a relative one)."""
    a, b = paths.as_location(a), paths.as_location(b)
    if isinstance(a, str) or isinstance(b, str):
        return str(a).rstrip("/") == str(b).rstrip("/")
    return a.resolve() == b.resolve()


def _check_extras(methods: t.Iterable[str]) -> None:
    from riseup.models import explain

    for method in methods:
        module = _EXTRA_MODULES.get(method)
        if module is not None and importlib.util.find_spec(module) is None:
            raise ExplainRefused(f"method {method!r} needs {module!r}, which is not installed: install the optional "
                                 f"extra {explain.EXTRA} (pip install '{explain.EXTRA}')")


def _resolve_methods(asked: t.Sequence[str] | None, applicable: tuple[str, ...], *, labelled: bool,
                     notes: list[str]) -> tuple[str, ...]:
    if asked is None:
        chosen = list(applicable)
        if not labelled and "permutation" in chosen:
            chosen.remove("permutation")
            notes.append("permutation importance needs labels, and these units have none: left out")
        return tuple(chosen)
    unknown = [m for m in asked if m not in tables.METHODS]
    if unknown:
        raise ExplainRefused(f"unknown method(s) {unknown}; the methods are {list(tables.METHODS)}")
    stray = [m for m in asked if m not in applicable]
    if stray:
        raise ExplainRefused(f"method(s) {stray} do not apply to this model; the ones that do are "
                             f"{list(applicable)}: ask for those")
    if "permutation" in asked and not labelled:
        raise ExplainRefused("permutation importance scores the model's predictions against their labels, and "
                             "these units have none")
    return tuple(m for m in tables.METHODS if m in asked)


def _own_root_pieces(root, found: kept_mod.KeptModel, task, *, subset: str, outer_rounds, filesystem, byte_budget,
                     force_full_read) -> tuple[list[Piece], bool, str | None, str]:
    """The pieces on the root the model was kept on, whether in sample and why, and the labelling's id."""
    from riseup.models.tasks import support

    record = found.record
    provenance = record.get("provenance") or {}
    protocol, role = provenance.get("protocol"), provenance.get("role")
    built = support.build_task(root, dataclasses.replace(task, matched=False), filesystem=filesystem,
                               byte_budget=byte_budget, force_full_read=force_full_read)
    units = built.units
    if protocol == "single_split":
        if "task_set" not in units.columns:
            raise ExplainRefused(f"the kept model is single_split's, and split {task.split!r} carries no task "
                                 "sets on this root: whom it was evaluated on cannot be told")
        chosen = units if subset == "all" else units.loc[(units["task_set"] == _TASK_SET[subset]).to_numpy()]
        if subset == "evaluate":
            return [Piece(found.round_id, chosen.reset_index(drop=True))], False, None, built.labelling_id
        what = "chosen on" if (subset == "select" and role == "select") else "fitted"
        return ([Piece(found.round_id, chosen.reset_index(drop=True))], True,
                f"{IN_SAMPLE} (subset {subset!r}: the kept round's model was {what} on them)", built.labelling_id)
    if protocol == "nested_cv":
        if subset in ("select", "fit"):
            raise ExplainRefused(f"a nested_cv kept model is its final round, fitted on every part: it has no {subset} "
                                 "people of its own. Explain it on its outer rounds' evaluate parts (--subset "
                                 "evaluate) or on every part (--subset all)")
        everyone = [Piece(found.round_id, units.reset_index(drop=True))]
        if subset == "all":
            return (everyone, True, f"{IN_SAMPLE} (subset 'all': the final round was fitted on every part)",
                    built.labelling_id)
        reason = _outer_unavailable(found, outer_rounds)
        if reason is not None:
            return everyone, True, f"{IN_SAMPLE} ({reason})", built.labelling_id
        pieces = []
        for part, round_id in sorted(outer_rounds.items()):
            mine = units.loc[(units["outer_fold"] == int(part)).fillna(False).to_numpy(dtype=bool)]
            pieces.append(Piece(round_id, mine.reset_index(drop=True), part=int(part)))
        return pieces, False, None, built.labelling_id
    raise ExplainRefused(f"the kept model's protocol is {protocol!r}; an explanation knows whom single_split and "
                         "nested_cv kept models were evaluated on")


def _outer_unavailable(found: kept_mod.KeptModel, outer_rounds) -> str | None:
    """Why a nested_cv final round's outer rounds cannot explain their own parts; ``None`` when they can."""
    if (found.record.get("provenance") or {}).get("inner") != "holdout":
        return ("under inner 'cv' an outer round's choice is made by several inner models, none of them the "
                "outer round's own: the final round was fitted on every part")
    if not outer_rounds:
        return "the final round was fitted on every part, and its outer rounds' weights were not kept (keep_weights)"
    missing = [part for part, round_id in sorted(outer_rounds.items())
               if not kept_mod.holds_model(found.root, round_id, filesystem=found.filesystem)]
    if missing:
        return (f"the final round was fitted on every part, and outer round(s) {missing} kept no weights for their "
                "chosen setting (keep_weights)")
    return None


def _priced(root, inputs_record: t.Mapping[str, t.Any], task, *, filesystem) -> dict:
    """What the inputs' reads cost (as ``apply.plan`` prices them)."""
    from riseup.models.data import tabular

    if inputs_record.get("kind") == "array":
        return {"epochs": budget.table_bytes(root, table="epochs", filesystem=filesystem,
                                             epoch_length_s=int(inputs_record["epoch_length_s"]))}
    sources = [tabular.parse_source(s) for s in inputs_record.get("sources") or []]
    return tabular.price_sources(root, sources, filesystem=filesystem, epoch_length_s=task.unit.epoch_length_s) \
        if sources else {}


def plan(
    root: paths.StorePath,
    kept: t.Any,
    *,
    kept_root: t.Any = None,
    subset: str = "evaluate",
    methods: t.Sequence[str] | None = None,
    n_repeats: int = permutation.MIN_REPEATS,
    seed: int = 0,
    n_steps: int = DEFAULT_N_STEPS,
    scoring: Scoring | None = None,
    outer_rounds: t.Mapping[int, str] | None = None,
    inputs_of: t.Any = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> ExplainPlan:
    """Find the kept model, decide whom it is explained on and how, price the reads, name the run. Writes nothing.

    Parameters
    ----------
    root : Path or str
        The root whose people are explained: the one the model was kept on, or another (through ``models.apply``).
    kept : str or kept.KeptModel
        A kept reference (``<analysis_id>/<rung>`` or a round's directory), or a model found already.
    kept_root : Path or str, optional
        Where ``<analysis_id>/<rung>`` is resolved; ``root`` when ``None``.
    subset : str
        :data:`SUBSETS` (module docstring).
    methods : sequence of str, optional
        ``tables.METHODS`` to run; every one that applies when ``None`` (:func:`methods_for`).
    n_repeats, seed : int
        Permutation importance's repeats (at least ``permutation.MIN_REPEATS``) and its seed.
    n_steps : int
        Integrated gradients' points along the path.
    scoring : Scoring, optional
        Required with permutation importance: how it is scored (``riseup.run.explain`` reads it from the
        experiment naming the model).
    outer_rounds : mapping, optional
        A ``nested_cv`` kept model's outer rounds: part -> the round whose model explains it (each outer
        round's chosen select round, read from the experiment's record).
    inputs_of : str or kept.KeptModel, optional
        A floor only: the kept model whose inputs it is explained against.
    filesystem, byte_budget, force_full_read
        As for every priced read.

    Raises
    ------
    explain.ExplainRefused
        A method that does not apply, a missing extra, people that cannot be explained (module docstring).
    kept.KeptRefused
        As ``models.apply`` refuses a kept model's inputs on a root.
    tasks.support.NotSupported
        The kept task's units cannot be built on the root.
    ValueError
        The reads over the byte budget; fewer repeats than allowed; permutation without its scoring.
    """
    if subset not in SUBSETS:
        raise ExplainRefused(f"subset is one of {list(SUBSETS)}, got {subset!r}")
    if int(n_repeats) < permutation.MIN_REPEATS:
        raise ValueError(f"permutation importance is computed over at least {permutation.MIN_REPEATS} repeats, got "
                         f"{n_repeats}")
    if int(n_steps) < 1:
        raise ValueError(f"integrated gradients take at least one step, got {n_steps}")
    found = kept if isinstance(kept, kept_mod.KeptModel) else kept_mod.resolve(
        kept, kept_root=kept_root, target_root=root, filesystem=filesystem)
    record = found.record
    model_key = str(record["learner"]["model"])
    task = apply_mod.kept_task(found)
    notes: list[str] = []
    reference = None
    if inputs_of is not None:
        if model_key not in registry.NO_INPUT_MODELS:
            raise ExplainRefused(f"inputs_of is for a floor (a model reading no input, {list(registry.NO_INPUT_MODELS)}); "
                                 f"{model_key!r} reads its own inputs")
        reference = inputs_of if isinstance(inputs_of, kept_mod.KeptModel) else kept_mod.resolve(
            inputs_of, kept_root=kept_root, target_root=root, filesystem=filesystem)
        apply_mod.check_task(task, apply_mod.kept_task(reference))
    elif model_key in registry.NO_INPUT_MODELS:
        notes.append("the model reads no input: it has nothing to permute (name another kept model's inputs with "
                     "inputs_of to show that it loses nothing on them)")
    inputs_record = dict((reference or found).record["inputs"])
    embedded = [s for s in inputs_record.get("sources") or [] if _source_kind(s) == "embeddings"]
    if embedded:
        raise ExplainRefused(
            f"the model is a probe over a foundation model's embeddings ({embedded}): its inputs are embedding "
            "dimensions, not interpretable one by one, and its global reading -- each channel permuted through the "
            "frozen embedder -- is not built yet")
    cohort = runs.require_cohort(root, filesystem=filesystem)
    domain, same_cohort = {}, None
    if _same_root(found.root, root):
        checked = apply_mod.check_inputs(root, {"inputs": inputs_record}, task, filesystem=filesystem)
        pieces, in_sample, reason, labelling_id = _own_root_pieces(
            root, found, task, subset=subset, outer_rounds=outer_rounds, filesystem=filesystem,
            byte_budget=byte_budget, force_full_read=force_full_read)
        labelled = True
    else:
        if subset != "evaluate":
            raise ExplainRefused(f"subset {subset!r} names people of the split the model was kept under, on the root "
                                 "it was kept on; on another root its units are an application's (models.apply)")
        if reference is not None:
            raise ExplainRefused("a floor is explained against another kept model's inputs on the root it was kept "
                                 "on only")
        application = apply_mod.plan(root, found, filesystem=filesystem, byte_budget=byte_budget,
                                     force_full_read=force_full_read)
        checked = {k: v for k, v in application.spec.data["inputs"].items()}
        checked["columns"] = list(inputs_record.get("columns") or [])
        labelled = application.units.labelled is not None
        chosen = application.units.labelled if labelled else application.units.units
        pieces = [Piece(found.round_id, chosen.reset_index(drop=True))]
        in_sample, reason = False, None
        labelling_id = None if application.units.labelling is None else application.units.labelling.labelling_id
        domain, same_cohort = dict(application.domain), application.same_cohort
        notes.append("explained on another root's people: the units of an application of the model (models.apply)")
        if same_cohort:
            notes.append(same_cohort)
    if not any(len(p.units) for p in pieces):
        raise ExplainRefused(f"no unit to explain: subset {subset!r} holds none on this root")
    chosen_methods = _resolve_methods(methods, methods_for(model_key, record["inputs"]), labelled=labelled,
                                      notes=notes)
    _check_extras(chosen_methods)
    if "permutation" in chosen_methods and scoring is None:
        raise ValueError("permutation importance is scored by a metric riseup.analysis lends: pass its scoring")
    priced = _priced(root, inputs_record, task, filesystem=filesystem)
    total = None if any(v is None for v in priced.values()) else int(sum(priced.values()))
    message = budget.refusal(total, force=force_full_read, budget=byte_budget,
                             hint="explain fewer people, or raise the budget", root=root)
    if message is not None:
        raise ValueError(message)
    from riseup.preprocessing.io import canonical

    build_id = canonical.complete_build_id(root, filesystem=filesystem)
    explained = pd.concat([p.units[_PID] for p in pieces]).astype(str)
    settings: dict[str, t.Any] = {}
    if "permutation" in chosen_methods:
        settings["permutation"] = {"n_repeats": int(n_repeats), "seed": int(seed), "scoring": scoring.record()}
    if "integrated_gradients" in chosen_methods:
        settings["integrated_gradients"] = {"n_steps": int(n_steps), "baseline": "zero_standardised"}
    data = {"unit": dataclasses.asdict(task.unit), "level": task.level, "classes": [list(c) for c in task.classes],
            "positive_class": task.positive_class, "subset": subset, "split": task.split,
            "people": runs.people_fingerprint(explained.unique()), "n_units": int(len(explained)),
            "methods": list(chosen_methods), "settings": settings,
            "inputs": {k: v for k, v in checked.items() if k != "columns"}}
    if task.target_kind != "classes":
        data["target_kind"] = task.target_kind
    source = {"kept_id": found.kept_id, "rounds": [p.round_id for p in pieces]}
    if found.weights_sha256:
        # Other weights make another explanation; an older kept model keeps its explanations' ids.
        source["weights_sha256"] = dict(found.weights_sha256)
    if reference is not None:
        source["inputs_of"] = reference.kept_id
    spec = runs.RunSpec(verb="explain", model={"key": model_key}, cohort=cohort,
                        canonical_build_id=build_id,
                        labelling_id=labelling_id, source=source, data=data,
                        seed=int(seed) if "permutation" in chosen_methods else 0)
    run_id = runs.compute_run_id(spec)
    directory = runs.run_dir(root, run_id)
    return ExplainPlan(root=root, filesystem=filesystem, kept=found, task=task, pieces=tuple(pieces), subset=subset,
                       in_sample=in_sample, in_sample_reason=reason, methods=chosen_methods,
                       n_repeats=int(n_repeats), seed=int(seed), n_steps=int(n_steps), scoring=scoring,
                       inputs=checked, inputs_record=inputs_record, inputs_of=reference, labelled=labelled,
                       spec=spec, run_id=run_id, directory=directory,
                       state=runs.run_state(directory, filesystem=filesystem), priced=priced, notes=notes,
                       domain=domain, same_cohort=same_cohort)


def _source_kind(text: str) -> str:
    """A source's kind (``data.tabular.SOURCE_KINDS``)."""
    from riseup.models.data import tabular

    return tabular.parse_source(text).kind


# --- running ---------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Explanation:
    """What :func:`run` did: an explanation in ``<root>/runs/explain-<h16>/``.

    Attributes
    ----------
    run_id, directory : str
    state : str
        ``"explained"`` (this call wrote it) or ``"skipped"`` (complete already).
    importance, attributions : pandas.DataFrame
        On ``explain.tables``' contracts.
    metrics : dict or None
    manifest : dict
    plan : ExplainPlan
    """

    run_id: str
    directory: str
    state: str
    importance: pd.DataFrame
    attributions: pd.DataFrame
    metrics: dict | None
    manifest: dict
    plan: ExplainPlan


@dataclasses.dataclass
class _Loaded:
    """One piece's model and inputs, ready to predict."""

    model: t.Any
    keys: pd.DataFrame
    units: pd.DataFrame
    table: t.Any = None          # data.tabular.TableInputs (a table model, or a floor against a table's inputs)
    X: pd.DataFrame | None = None
    arrays: t.Any = None         # data.arrays.ArrayInputs (a network, or a floor against a network's inputs)


def _concat_arrays(parts: list[t.Any]) -> t.Any:
    """Several ``ArrayInputs`` of one level and shape as one, rows in order."""
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    stack = (lambda name: None if getattr(first, name) is None
             else np.concatenate([getattr(p, name) for p in parts], axis=0))
    return dataclasses.replace(first, values=stack("values"), mask=stack("mask"),
                               index=pd.concat([p.index for p in parts], ignore_index=True),
                               unit_mask=stack("unit_mask"), day_offset=stack("day_offset"), members=None)


def _observed(units: pd.DataFrame) -> pd.DataFrame:
    """The units' observation columns (``tasks.units.OBSERVATION_COLUMNS``): what an input is assembled over, never
    a target."""
    from riseup.models.tasks import units as task_units

    return units[[c for c in task_units.OBSERVATION_COLUMNS if c in units.columns]]


def _load(plan_: ExplainPlan, piece: Piece, *, device: str, byte_budget, force_full_read) -> _Loaded:
    from riseup.models.io import artifacts

    is_array_model = plan_.kept.record["inputs"].get("kind") == "array"
    model_dir = kept_mod.model_dir(plan_.kept.root, piece.round_id)
    loading = {}
    if is_array_model:
        from riseup.models.train import device as devices

        loading["device"] = str(devices.resolve_device(device))
    if piece.round_id == plan_.kept.round_id:
        # The kept model: held to its checksum (kept.load_model).
        model = kept_mod.load_model(plan_.kept, **loading)
    else:
        # An outer round's model, read for its own evaluate part: no kept model, so nothing to hold it to.
        model = artifacts.load_model(model_dir, filesystem=plan_.kept.filesystem, **loading)
    inputs = plan_.inputs_record
    if inputs.get("kind") == "array":
        record = (plan_.inputs_of or plan_.kept).record
        if is_array_model and piece.round_id != plan_.kept.round_id:
            # An outer round's network decides with the statistics fitted on its own fit parts, saved with its
            # weights in its model/spec.json; the final round's were fitted on every part, this evaluate part's too.
            # A round whose spec.json records none is refused by array_inputs, naming the round.
            own = artifacts.read_spec(model_dir, filesystem=plan_.kept.filesystem).get("normalisation")
            record = {**record, "normalisation": own}
        arrays = apply_mod.array_inputs(record, _observed(piece.units), plan_.root, round_id=piece.round_id,
                                        filesystem=plan_.filesystem, byte_budget=byte_budget,
                                        force_full_read=force_full_read)
        keys = arrays.index[_KEY].reset_index(drop=True)
        return _Loaded(model=model, keys=keys, units=piece.units, arrays=arrays)
    table = apply_mod.table_inputs(inputs, _observed(piece.units), plan_.root, unit=plan_.task.unit,
                                   filesystem=plan_.filesystem, byte_budget=byte_budget,
                                   force_full_read=force_full_read)
    scorable = table.scorable(piece.units)
    units = piece.units.loc[scorable].reset_index(drop=True)
    return _Loaded(model=model, keys=units[_KEY].reset_index(drop=True), units=units, table=table,
                   X=table.take(units).reset_index(drop=True))


def _output_kind(plan_: ExplainPlan, model: t.Any) -> str:
    declared = registry.MODELS.get(plan_.model_key).spec.output_kind
    return declared if declared is not None else model.output_kind


def _targets(plan_: ExplainPlan) -> list[int]:
    """Each explained output's column in a model's predictions: a binary task's positive class is column 1."""
    class_names = list(plan_.task.class_names)
    if not class_names:
        return [0]
    if len(class_names) == 2:
        return [1]
    return list(range(len(class_names)))


def run(
    plan_: ExplainPlan,
    *,
    scorer: t.Any = None,
    overwrite: bool = False,
    device: str = "auto",
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    progress: bool = True,
) -> Explanation:
    """Write the explanation :func:`plan` named, or read it back when it is complete.

    Parameters
    ----------
    plan_ : ExplainPlan
    scorer : callable, optional
        The lent score, ``riseup.analysis.importance.ImportanceScorer``: scored rows -> ``{"score", "draw_*"}``
        (greater is better), with ``interval`` and ``report``. Required with permutation importance; with labels,
        also what ``metrics.json`` holds.
    overwrite : bool
        Write a complete explanation again rather than read it back.
    device : str
        Where a network computes (its predictions and gradients).
    command : str, optional
        Recorded in the manifest and the run marker.
    byte_budget, force_full_read
        As for every priced read.
    progress : bool
        Show ``tqdm`` bars over permutation importance's scored predictions, the integrated gradients' batches
        and the people mapped.

    Raises
    ------
    ValueError
        Permutation importance without a scorer; predictions that are not finite.
    kept.KeptRefused, artifacts.UntrustedModel
        As ``models.apply.run``.
    run_marker.RunInProgress
        Another process is writing this explanation (exit 4).
    """
    from riseup.models import experiment, fit

    root, filesystem = plan_.root, plan_.filesystem
    state = runs.run_state(plan_.directory, filesystem=filesystem)
    if state == "complete" and not overwrite:
        manifest = runs.read_manifest(plan_.directory, filesystem=filesystem) or {}
        runs.warn_version_drift(manifest, reused="a complete explanation")
        return Explanation(run_id=plan_.run_id, directory=str(plan_.directory), state="skipped",
                           importance=runs.read_importance(root, plan_.run_id, filesystem=filesystem),
                           attributions=runs.read_attributions(root, plan_.run_id, filesystem=filesystem),
                           metrics=runs.read_explain_metrics(root, plan_.run_id, filesystem=filesystem),
                           manifest=manifest, plan=plan_)
    if "permutation" in plan_.methods and scorer is None:
        raise ValueError("permutation importance needs the lent scorer (riseup.analysis.importance)")
    started = time.perf_counter()
    notes = list(plan_.notes)
    loaded = [_load(plan_, piece, device=device, byte_budget=byte_budget, force_full_read=force_full_read)
              for piece in plan_.pieces]
    task = plan_.task
    class_names, positive = list(task.class_names), task.positive_class
    outputs = fit.output_names(class_names, positive)
    output_kind = _output_kind(plan_, loaded[0].model)
    is_array_model = plan_.kept.record["inputs"].get("kind") == "array"
    is_floor = plan_.model_key in registry.NO_INPUT_MODELS
    keys = pd.concat([piece.keys for piece in loaded], ignore_index=True)
    units = pd.concat([piece.units for piece in loaded], ignore_index=True)
    offsets = np.cumsum([0] + [len(piece.keys) for piece in loaded])

    def predict_piece(piece: _Loaded, inputs: t.Any) -> np.ndarray:
        if is_array_model:
            return fit.array_outputs(piece.model, inputs, output_kind=output_kind)
        if is_floor:  # reads no column: only the units' keys (the random floor's draw)
            return np.asarray(piece.model.predict(pd.DataFrame(index=range(len(piece.keys))), keys=piece.keys),
                              dtype="float64")
        return np.asarray(piece.model.predict(inputs, keys=piece.keys), dtype="float64")

    def predict(inputs: t.Any) -> np.ndarray:
        """Every unit's predictions, each piece's rows by its own model."""
        out = []
        for i, piece in enumerate(loaded):
            rows = slice(int(offsets[i]), int(offsets[i + 1]))
            part = inputs.iloc[rows].reset_index(drop=True) if isinstance(inputs, pd.DataFrame) else \
                _slice_arrays(inputs, rows)
            out.append(predict_piece(piece, part))
        proba = np.concatenate(out, axis=0)
        if not np.isfinite(proba).all():
            raise ValueError(f"the kept model predicted {int((~np.isfinite(proba)).sum())} value(s) that are not finite")
        return proba

    level = "sequence" if plan_.kept.record["inputs"].get("level") == "sequence" else "unit"

    def rows_of(proba: np.ndarray) -> pd.DataFrame:
        predictions = fit._predictions_frame(plan_.run_id, keys, proba, outputs, class_names, positive)
        rows, _ = experiment.scored_rows_for_round(
            predictions, rung=plan_.kept.kept_id, output_kind=output_kind, outputs=outputs, unmatched_units=units,
            matched_units=None, level=level,
            block_aggregation=plan_.kept.record["decision_rule"].get("block_aggregation") or "mean", fold=0,
            target_kind=task.target_kind)
        return rows

    pieces_inputs = ([piece.arrays for piece in loaded] if plan_.inputs_record.get("kind") == "array"
                     else [piece.X for piece in loaded])
    pooled = (_concat_arrays(pieces_inputs) if plan_.inputs_record.get("kind") == "array"
              else pd.concat(pieces_inputs, ignore_index=True))
    n_people = int(keys[_PID].nunique())
    n_units = int(len(keys))
    importance_parts: list[pd.DataFrame] = []
    attribution_parts: list[pd.DataFrame] = []
    checks: dict[str, t.Any] = {}
    baseline = predict(pooled)
    metrics = scorer.report(rows_of(baseline)) if (scorer is not None and plan_.labelled) else None

    if "permutation" in plan_.methods:
        from tqdm.auto import tqdm

        array = plan_.inputs_record.get("kind") == "array"
        groups = {} if array else input_groups(loaded[0].table)
        n_columns = 0 if array else int(pooled.shape[1])
        total = _permutation_predictions(plan_.inputs_record.get("kind"), n_columns,
                                         len(pooled.channels) if array else len(groups), plan_.n_repeats)
        bar = tqdm(total=total, desc="permutation", unit="prediction", disable=not progress)

        def score(proba: np.ndarray) -> dict[str, float]:
            """The lent score of these units' predictions, one bar step per prediction of every unit."""
            bar.update(1)
            return scorer(rows_of(proba))

        output = outputs[0] if len(outputs) == 1 else tables.ALL_OUTPUTS
        found: list[tuple[str, permutation.Losses]] = []
        if array:
            found.append(("group", permutation.channels(predict, pooled, score=score, n_repeats=plan_.n_repeats,
                                                        seed=plan_.seed)))
        else:
            found.append(("input", permutation.single(predict, pooled, score=score, n_repeats=plan_.n_repeats,
                                                      seed=plan_.seed)))
            if groups:
                found.append(("group", permutation.grouped(predict, pooled, groups, score=score,
                                                           n_repeats=plan_.n_repeats, seed=plan_.seed)))
        for kind, losses in found:
            summary = permutation.summarise(losses, interval=scorer.interval)
            importance_parts.append(summary.assign(
                method="permutation", kind=kind, output=output, statistic="loss_of_score",
                scale=plan_.scoring.metric, n_people=n_people, n_units=n_units))
        bar.close()
        checks["permutation_baseline"] = float(found[0][1].baseline) if found else None

    if {"shap", "linear"} & set(plan_.methods):
        from riseup.models.explain import frames

        method = "shap" if "shap" in plan_.methods else "linear"
        per_piece = []
        errors = []
        for i, piece in enumerate(loaded):
            if method == "shap":
                found_ = trees_mod.tree_attributions(piece.model, piece.X, outputs=outputs)
                raw = trees_mod.raw_output(piece.model, piece.X, n_outputs=len(outputs))
            else:
                found_ = linear_mod.linear_attributions(piece.model, piece.X, outputs=outputs)
                raw = linear_mod.output(piece.model, piece.X, n_outputs=len(outputs))
            errors.append(float(np.abs(found_.values.sum(axis=1) + found_.expected - raw).max(initial=0.0)))
            per_piece.append(found_)
        joined = frames.Attributions(
            values=np.concatenate([a.values for a in per_piece], axis=0), expected=per_piece[0].expected,
            inputs=pd.concat([a.inputs for a in per_piece], ignore_index=True), names=per_piece[0].names,
            outputs=per_piece[0].outputs, scale=per_piece[0].scale)
        checks["additivity_max_error"] = max(errors)
        groups = input_groups(loaded[0].table)
        importance_parts.append(frames.mean_abs_rows(joined, method=method, groups=groups, n_people=n_people))
        attribution_parts.append(frames.local_rows(joined, keys, method=method, raw_inputs=pooled))
        if method == "linear":
            coefficients = pd.concat([linear_mod.coefficients(piece.model, list(piece.X.columns), outputs=outputs)
                                      for piece in loaded], ignore_index=True)
            mean = coefficients.groupby(["input", "output"], sort=False)["value"].mean().reset_index()
            importance_parts.append(mean.assign(method="linear", kind="input", statistic="coefficient",
                                                scale=tables.COEFFICIENT_SCALE, ci_low=np.nan, ci_high=np.nan,
                                                n_people=n_people, n_units=n_units))
            if len(loaded) > 1:
                notes.append("each coefficient is the mean of the outer rounds' models' coefficients")

    if "integrated_gradients" in plan_.methods:
        per_piece = []
        for piece in loaded:
            per_piece.append(gradients_mod.integrated_gradients(
                piece.model, piece.arrays, output_kind=output_kind, outputs=outputs, targets=_targets(plan_),
                n_steps=plan_.n_steps, progress=progress))
        joined = gradients_mod.GradientAttributions(
            values={o: np.concatenate([g.values[o] for g in per_piece], axis=0) for o in outputs}, outputs=outputs,
            scale=per_piece[0].scale, delta=max(g.delta for g in per_piece), n_steps=plan_.n_steps)
        checks["completeness_max_delta"] = joined.delta
        importance_parts.append(gradients_mod.mean_abs_rows(joined, pooled, n_people=n_people))
        attribution_parts.append(gradients_mod.unit_rows(joined, pooled))
        attribution_parts.append(gradients_mod.person_rows(joined, pooled, progress=progress))
        notes.append("a masked slot (no measurement, a gap day) gets no attribution: its cells are NaN and "
                           "the figures blank them")

    importance = (pd.concat([p[tables.IMPORTANCE_COLUMNS] for p in importance_parts], ignore_index=True)
                  .astype(tables.IMPORTANCE_DTYPES) if importance_parts else tables.empty_importance())
    attributions = (pd.concat(attribution_parts, ignore_index=True).astype(tables.ATTRIBUTION_DTYPES)
                    if attribution_parts else tables.empty_attributions())
    tables.assert_importance(importance)
    tables.assert_attributions(attributions)
    if state == "complete":
        paths.remove_tree(plan_.directory, filesystem)
    paths.mkdir(plan_.directory, filesystem)
    with run_marker.hold(plan_.directory, command=command or "explain", filesystem=filesystem):
        manifest = runs.start_manifest(
            spec=plan_.spec, command=command, data_root=str(root),
            source={"kept": plan_.kept.reference, "kept_id": plan_.kept.kept_id, "round": plan_.kept.round_id,
                    "root": str(plan_.kept.root), "rung": plan_.kept.rung,
                    "inputs_of": None if plan_.inputs_of is None else plan_.inputs_of.reference},
            model=plan_.model_key, task=task.to_dict(), output_kind=output_kind, outputs=outputs,
            subset=plan_.subset, in_sample=bool(plan_.in_sample), in_sample_reason=plan_.in_sample_reason,
            pieces=[{"round": p.round_id, "part": p.part, "n_units": int(len(p.units)),
                     "n_people": int(p.units[_PID].nunique())} for p in plan_.pieces],
            methods=list(plan_.methods), scoring=None if plan_.scoring is None else {
                **plan_.scoring.record(), "source": plan_.scoring.source,
                "greater_is_better": bool(getattr(scorer, "greater_is_better", True))},
            domain=dict(plan_.domain), same_cohort=plan_.same_cohort)
        runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
        status, exit_code = "failed", 1
        try:
            runs.write_importance(root, plan_.run_id, importance, filesystem=filesystem)
            runs.write_attributions(root, plan_.run_id, attributions, filesystem=filesystem)
            runs.write_explain_metrics(root, plan_.run_id, metrics, filesystem=filesystem)
            status, exit_code = "complete", 0
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            manifest = runs.finish_manifest(
                manifest, status=status, exit_code=exit_code, seconds=time.perf_counter() - started,
                n_units=n_units, n_participants=n_people, n_importance_rows=int(len(importance)),
                n_attribution_rows=int(len(attributions)), checks=checks, notes=notes)
            runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
    return Explanation(run_id=plan_.run_id, directory=str(plan_.directory), state="explained", importance=importance,
                       attributions=attributions, metrics=metrics, manifest=manifest, plan=plan_)


def _slice_arrays(inputs: t.Any, rows: slice) -> t.Any:
    """The array rows ``rows`` of ``inputs`` (a view of the pooled arrays, for one piece's model)."""
    pick = (lambda name: None if getattr(inputs, name) is None else getattr(inputs, name)[rows])
    return dataclasses.replace(inputs, values=inputs.values[rows], mask=inputs.mask[rows],
                               index=inputs.index.iloc[rows], unit_mask=pick("unit_mask"),
                               day_offset=pick("day_offset"), members=None)


def explain(root: paths.StorePath, kept: t.Any, *, scorer: t.Any = None, overwrite: bool = False,
            device: str = "auto", command: str | None = None, **planning: t.Any) -> Explanation:
    """Explain a kept model: :func:`plan` (with ``planning``'s keywords), then :func:`run`."""
    planned = plan(root, kept, **planning)
    return run(planned, scorer=scorer, overwrite=overwrite, device=device, command=command,
               byte_budget=planning.get("byte_budget"), force_full_read=planning.get("force_full_read", False))
