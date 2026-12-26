"""Explaining a kept model: what it relies on, over everyone and for each unit, as a run of its own.

A researcher has run an experiment, and each rung has
kept its deployable model (``models.kept``). An **explanation** asks the kept
model these questions, with established methods wrapped by ``models.explain``:

- **which inputs matter, over everyone** (*global importance*, one number per
  input or group of inputs): permutation importance for every model
  (``explain.permutation``), the mean absolute SHAP value for a tree model, the
  coefficient on the standardised input for a linear one;
- **how much each input pushes one unit's prediction** (*local attribution*):
  SHAP for a tree model (``explain.trees``), coefficient times standardised
  value for a linear one (``explain.linear``);
- **for a network on the arrays, which days, hours and channels drive it**:
  integrated gradients (``explain.gradients``), summed per channel, hour of
  the day, day of the window and person; block occlusion
  (``explain.occlusion``), each channel, hour of the day and day of the window
  marked missing in turn;
- **for a table model, which way an input moves the prediction** (*feature
  effects*, ``explain.effects``): its accumulated local effects (ALE), their
  spread in each bin, and centred ICE lines for a sample of units, in
  ``effects.parquet``.

What this module adds to the methods is **which model, on whom**, and
the run that holds the answers. It reuses ``models.apply``'s way of
reading a kept model (``apply.check_inputs``, ``apply.table_inputs``,
``apply.array_inputs``): one definition of what a kept model reads.

On whom
-------
**The people the model held out by default** (``subset="evaluate"``), which
explaining may read because explaining chooses nothing: only ``task_select``
chooses, and an explanation writes nothing into an experiment's records and
moves no id of a run it reads. What is explained is named in the run
(:data:`EXPLANANDA`):

- A ``single_split`` kept model (its refit, or its chosen select round without
  one) is explained on ``task_evaluate``, which neither its fit nor its choice
  read (``held_out``).
- A ``nested_cv`` kept model is its **final round**, fitted on every part: it
  has no held-out people of its own. The first of these that holds is
  explained:

  1. **the scoring rounds** (``scoring_rounds``): every outer round's refit
     holds its model (the experiment kept the models it scored), and each is
     explained on the part its round held out (``scoring_rounds``, read from
     the experiment's record by ``riseup.run.explain``);
  2. **the chosen select rounds** (``select_rounds``): under an inner hold-out,
     every outer round's chosen select round kept its weights (a rung's
     ``keep_weights``), each explained on its round's evaluate part, which it
     was fitted on neither; these are not the models the experiment scored, and
     the run says so;
  3. **in sample** (``in_sample``): the final round on every part.

  A network's inputs are standardised with the statistics its own round was
  fitted with, kept with its weights (``model/spec.json``), never the final
  round's.
- ``subset`` ``select``, ``fit`` or ``all`` explains those people instead
  (``single_split``: ``task_select``, ``task_fit``, all three; ``nested_cv``:
  ``all``, every part); anything but ``evaluate`` is in sample.

In sample is **marked**: the manifest's ``in_sample`` and its reason, and every
figure's sidecar (``riseup.run.explain``) say "in sample: these people were
fitted" (:data:`IN_SAMPLE`).

**Another root** (``root`` not the one the model was kept on; ``another_root``)
is explained through ``models.apply.plan``, its checks and domain warnings
included: its units are built from the kept task's unit over the root's
coverage, without a split, and its labelled units (where it holds the task's
labels) are explained. ``subset`` is the kept root's split's and is refused
there.

**A permutation control** (``control``) is explained in its rung's place, the
same way: its scoring rounds on their parts (``nested_cv``), or its scoring
round on ``task_evaluate`` (``single_split``), on the rung's people, scored on
the **shuffled labels it was fitted on**, drawn again as the experiment drew
them (``models.experiment.permute_targets``, with the seed, part column and
scheme its round specs record), so its baseline is the experiment's score for
it, one draw of chance; the rung's kept model is the template for the task and
the inputs. Only scoring reads labels: its attributions and ALE are what they
would be on the true ones.

**A floor** (``registry.NO_INPUT_MODELS``) reads no input, so it has nothing to
permute: the method's check that a model ignoring its inputs loses nothing is
shown by explaining it against another kept model's inputs (``inputs_of``),
whose losses are then exactly zero.

**A clustering model** is refused, whatever its experiment chose it on: its
outputs are cluster assignments, never the probabilities or scores an
explanation reads, and explaining one is not built.

One piece at a time, pooled as the experiment pools
---------------------------------------------------
A **piece** is one model explained on one set of units (:class:`Piece`). An
explanation of several (an outer round's model on each part) is **pooled**.
:func:`run` handles the pieces in turn: it loads one, explains it, writes its
reduced rows into the run (``pieces/<round>/``, ``models.io.runs.write_explain_piece``)
and lets it go, so it never holds two pieces' arrays, nor every piece's rows.
The pooled rows are read from what the pieces wrote, so a run stopped part-way
and resumed gives the files a run never stopped gives.

- **Permutation importance** runs on each piece's units alone, so an input's
  values move only among the people that round held out, scored by a scorer of
  its own (``score_for(stream)``, the outer part its stream of people draws).
  Each round's row is today's single-piece reading of its part. The pooled row
  (``round`` ``"all"``) is the mean of the rounds' values, with the interval of
  the per-draw means over rounds (``pool``, lent:
  ``analysis.bootstrap.mean_of_rounds``), as the experiment pools its folds:
  each round's model is calibrated on its own, so a score is never computed on
  several models' predictions at once. A round whose baseline score is
  undefined (one class among its people) refuses the pooled reading: at
  planning, from the rounds' targets, and again as each round's score is read,
  whichever methods run.
- **The local attributions** (:data:`SAMPLED_METHODS`) read a seeded sample of
  at most ``max_people`` people per piece, with all their units
  (:func:`sample_people`); their ``mean_abs`` rows are over that sample, and the
  pooled row is the mean over rounds. A linear model's pooled coefficient is the
  mean of its rounds' coefficients. ``n_people`` and ``n_units`` of a pooled row
  are the sums over rounds.
- **The effects** (ALE, ``explain.effects``) read the pieces again once the
  pooled importance exists: their inputs are chosen by the pooled permutation
  losses (or named), one grid per input is drawn over every unit explained,
  then each round's model is read on its own part. Each round's curve, and the
  pooled curve of the cross-fitted predictor, are written.
- **The checks** are computed per round: SHAP's additivity, integrated
  gradients' completeness, and **reproduction**: where the explained round
  holds its own predictions of the units explained (``scoring_rounds``,
  ``held_out``), the loaded model's predictions are joined to them unit by unit
  (:func:`reproduction_error`); another set of units refuses, a table model
  further than :data:`TABLE_REPRODUCTION_TOLERANCE` refuses, and a network
  further than :data:`NETWORK_REPRODUCTION_TOLERANCE` is marked
  ``reproduced: false``. ``reproduced: true`` only where every round was
  compared; a round without its recorded predictions leaves it null.

The run
-------
``<root>/runs/explain-<h16>/``, through ``models.io.runs`` under its own run
marker: ``manifest.json``, ``importance.parquet``, ``attributions.parquet``,
``effects.parquet`` (``explain.tables``), ``metrics.json`` (the model's score
on the people explained, for context, each round's beside the mean over rounds
when pooled; ``null`` without labels). The manifest names the explanandum, the
control, the pieces (each round's checksum, whether its model was fitted again,
its reproduction error), the people sample, the checks and the version of what
it writes (:data:`CONTRACT`). Its id hashes that version, the kept model's id
and checksum, each round's checksum, the control, the people explained (the
subset, the split, a fingerprint of their ids, the rounds explaining them), the
methods and their settings (the scoring of permutation importance, its repeats
and seed; the integrated gradients' ``n_steps``; ALE's bins, its c-ICE people
and the rule choosing its inputs, never the inputs it picks; occlusion's
blocks; ``max_people``) and the inputs as found. A complete run is read back,
never redone, unless ``overwrite``.

The run marker and a ``running`` manifest are written before the first piece,
and each piece's rows as it completes. A run stopped or failed part-way (a
crash, Ctrl-C, the computer running out of memory) leaves its manifest
``stopped`` or ``failed`` and its finished pieces; the same call without
``overwrite`` starts at the first piece not finished (the pieces before it are
not explained again), and ``overwrite`` starts afresh. The effects (ALE) read
the pieces again after the last one, and are computed again on a resume.
``attributions.parquet`` is gathered from the pieces' rows one piece at a time
(``models.io.runs.write_attributions_from_pieces``), and the pieces are deleted
once the run is complete. An unfinished run that no call can resume any more,
because its kept model or one of its rounds was fitted again since (its id
holds their checksums), has its pieces removed, under its own run marker,
when the next explanation of the same kept model starts.

Memory
------
A round holds its arrays once. Permutation importance shuffles a channel in
the arrays themselves and puts it back (``explain.permutation.channels``), and
the local methods read the arrays themselves when every person of the round is
sampled. What standardising the arrays holds beside them while ``models.apply``
assembles them is priced at planning (``ExplainPlan.arrays``).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import time
import typing as t
import warnings

import numpy as np
import pandas as pd

from riseup.models import apply as apply_mod
from riseup.models import kept as kept_mod
from riseup.models import registry, schema
from riseup.models.explain import ExplainRefused
from riseup.models.explain import effects as effects_mod
from riseup.models.explain import gradients as gradients_mod
from riseup.models.explain import linear as linear_mod
from riseup.models.explain import occlusion as occlusion_mod
from riseup.models.explain import permutation, tables
from riseup.models.explain import trees as trees_mod
from riseup.models.io import runs
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import budget, paths, run_marker
from riseup.preprocessing.outcomes import splits as split_rules

__all__ = [
    "ATTRIBUTION_GB_PER_MILLION_ROWS",
    "CONTRACT",
    "DEFAULT_MAX_ATTRIBUTION_ROWS",
    "DEFAULT_MAX_PEOPLE",
    "DEFAULT_N_STEPS",
    "EXPLANANDA",
    "IN_SAMPLE",
    "NETWORK_REPRODUCTION_TOLERANCE",
    "OCCLUSION_REMOVAL",
    "PIECE_VERSION_FIELDS",
    "SAMPLED_METHODS",
    "SUBSETS",
    "TABLE_REPRODUCTION_TOLERANCE",
    "Explanation",
    "ExplainPlan",
    "Piece",
    "Scoring",
    "explain",
    "input_groups",
    "methods_for",
    "plan",
    "reproduction_error",
    "run",
    "sample_people",
    "sweep_pieces",
    "timing_rows",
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

#: What an explanation is about: the models the experiment scored, each on the part its round held out
#: (``scoring_rounds``); each outer round's chosen select model, on the part its round held out (``select_rounds``);
#: a ``single_split`` kept model on ``task_evaluate`` (``held_out``); people the model was fitted on
#: (``in_sample``); another root's people (``another_root``).
EXPLANANDA: tuple[str, ...] = ("scoring_rounds", "select_rounds", "held_out", "in_sample", "another_root")
#: The explananda whose rounds hold their own predictions of the units explained, so each loaded model is checked
#: against them (reproduction).
_REPRODUCED: tuple[str, ...] = ("scoring_rounds", "held_out")

#: The methods reading a sample of each piece's people (local attributions); the others read everyone.
SAMPLED_METHODS: tuple[str, ...] = ("shap", "linear", "integrated_gradients", "occlusion")
#: The most people per piece whose units the local attributions read, when none is asked for.
DEFAULT_MAX_PEOPLE: int = 200
#: The most attribution rows an explanation writes, when no other ceiling is asked for: about 4 GB to write and as
#: much again to read back (:data:`ATTRIBUTION_GB_PER_MILLION_ROWS`), within the ~10 GB one operation may take on an
#: 8-vCPU cloud app.
DEFAULT_MAX_ATTRIBUTION_ROWS: int = 8_000_000
#: The memory attribution rows take, in GB per million rows, both to write them (each piece's rows held, joined,
#: gated) and again to read them back and gate them: about 0.5 each way, measured on the run's own path.
ATTRIBUTION_GB_PER_MILLION_ROWS: float = 0.5

#: How far a loaded table model's predictions may sit from its round's recorded ones before the explanation is
#: refused: room for XGBoost's float32 arithmetic across machines, never for other inputs.
TABLE_REPRODUCTION_TOLERANCE: float = 1e-6
#: How far a loaded network's may, before the explanation says it does not reproduce them (``reproduced: false``).
NETWORK_REPRODUCTION_TOLERANCE: float = 1e-4

#: The version of what an explanation run writes (its tables, manifest and ``metrics.json``), in its identity and its
#: manifest: a run written under another version is never read back as complete, and a reader lists one under any
#: other (or none) as made by another version. 3: a permutation control is scored on the shuffled labels it was
#: fitted on.
CONTRACT: int = 3

#: The methods needing a package of the extra ``riseup[explain]``, and the package.
_EXTRA_MODULES: dict[str, str] = {"shap": "shap", "integrated_gradients": "captum", "occlusion": "captum"}
#: The output kinds whose feature effects ``effects.parquet`` holds (``tables.EFFECT_SCALES``): a probability, or
#: a value in the target's units. A classifier giving scores alone (``decision_function``) has neither.
_EFFECT_SCALE_OF: dict[str, str] = {"probability": "probability", "regression": "target_units"}
#: How occlusion removes a block (the identity's ``occlusion`` settings, beside its blocks): marked missing through
#: the mask, as a gap is.
OCCLUSION_REMOVAL: str = "mask"

# --- which methods ---------------------------------------------------------------------------------


def methods_for(model_key: str, record_inputs: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The methods that apply to a kept model, in ``tables.METHODS``' order.

    Every model: permutation importance. A table model also ALE (its spread
    and c-ICE lines come with it); a tree model (``trees.TREE_MODELS``) also
    SHAP; a linear one (``linear.LINEAR_MODELS``) also the linear reading. An
    array network also integrated gradients, and a unit-level one block
    occlusion (a sequence network's blocks would span several units). A floor
    (``registry.NO_INPUT_MODELS``) permutation only.
    """
    found = ["permutation"]
    if model_key in registry.NO_INPUT_MODELS:
        return tuple(found)
    if record_inputs.get("kind") == "array":
        found.append("integrated_gradients")
        if record_inputs.get("level") != "sequence":
            found.append("occlusion")
    else:
        found.append("ale")
        if model_key in trees_mod.TREE_MODELS:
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
        The round holding the model (the kept round, an outer round's scoring model, or its chosen select round).
    units : pandas.DataFrame
        Their observation columns and, where labelled, their targets.
    part : int or None
        The outer part they are, when an outer round's model explains its own part.
    weights_sha256 : dict or None
        The round's model's checksum as it was written (``artifacts.weights_checksum``); ``None`` when unknown.
    model_fitted_again : bool
        Whether the round's model was written after its fit, by fitting the same rows and seed again (its
        manifest's ``model_fitted_again``): a sibling of the model the experiment scored, not that model.
    """

    round_id: str
    units: pd.DataFrame
    part: int | None = None
    weights_sha256: dict | None = None
    model_fitted_again: bool = False


@dataclasses.dataclass(frozen=True)
class ExplainPlan:
    """One explanation, decided before anything is written (:func:`plan`).

    Attributes
    ----------
    root, filesystem
        The root whose people are explained.
    kept : kept.KeptModel
        The kept model named; for a control, the rung's, the template for the task and the inputs.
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
    explanandum : str
        What the explanation is about (:data:`EXPLANANDA`).
    control : str or None
        The permutation control explained in the rung's place (``<control>@seed<k>``), or ``None``.
    max_people : int
        The most people per piece the local attributions read (:data:`SAMPLED_METHODS`).
    sample : tuple of tuple of str
        Per piece, in order: the people its local attributions read, a seeded draw of at most ``max_people``.
    control_kept : bool or None
        Whether the rung's permutation control kept its scoring models, so that ``control`` can be explained;
        ``None`` where the rung has no control, or it is not known.
    max_attribution_rows : int
        The ceiling on the attribution rows (:meth:`estimate`).
    ale : dict or None
        With ALE, its settings as the identity holds them: ``n_bins``, ``min_bin_units``, ``ice_people``,
        ``inputs_rule`` (``{"by": "permutation", "n", "per_group"}`` or ``{"named": [...]}``) and ``seed``.
    arrays : dict or None
        On a network's inputs, the largest piece's arrays as ``data.arrays.assemble`` will price them
        (:func:`_price_arrays`): ``n_bytes``, ``limit`` (the memory ceiling, in bytes), ``round`` (that piece's
        :meth:`label`) and ``statement``, and beside them ``gathered_bytes`` (the gathered arrays, values and mask)
        and ``standardise_bytes`` (what standardising them holds on top, at most); ``None`` on a table's.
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
    explanandum: str = "held_out"
    control: str | None = None
    max_people: int = 0
    sample: tuple[tuple[str, ...], ...] = ()
    control_kept: bool | None = None
    max_attribution_rows: int = 0
    ale: dict | None = None
    arrays: dict | None = None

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

    @property
    def pooled(self) -> bool:
        """Whether the explanation is pooled over rounds: each piece an outer round's model on its own part."""
        return any(p.part is not None for p in self.pieces)

    def label(self, piece: Piece) -> str:
        """A piece's ``round`` in the tables: its outer part (``tables.round_label``) when pooled, else
        ``tables.ROUND_ALL``."""
        return tables.round_label(piece.part) if self.pooled else tables.ROUND_ALL

    @property
    def reproducible(self) -> bool:
        """Whether each piece's round holds its predictions of the units explained, so the loaded model is checked
        against them: the models the experiment scored (``scoring_rounds``, ``held_out``)."""
        return self.explanandum in _REPRODUCED

    def sample_record(self) -> dict[str, t.Any]:
        """The manifest's ``sample``: ``max_people`` and the people each piece's local attributions read, by
        :meth:`label`."""
        return {"max_people": int(self.max_people),
                "n_people": {self.label(p): len(s) for p, s in zip(self.pieces, self.sample)}}

    def pieces_record(self) -> list[dict[str, t.Any]]:
        """Each piece as the manifest and the dry run's record name it (beside what only a run knows)."""
        return [{"round": p.round_id, "part": p.part, "n_units": int(len(p.units)),
                 "n_people": int(p.units[_PID].nunique()), "model_fitted_again": bool(p.model_fitted_again),
                 "weights_sha256": None if p.weights_sha256 is None else dict(p.weights_sha256)}
                for p in self.pieces]

    def _sampled(self) -> tuple[int, int]:
        """(units, people) the local attributions read, over every piece."""
        units = people = 0
        for piece, chosen in zip(self.pieces, self.sample):
            units += int(piece.units[_PID].astype(str).isin(set(chosen)).sum())
            people += len(chosen)
        return units, people

    def reads_per_piece(self) -> int:
        """How many times each piece's inputs are assembled (each one a read of its rows): once to explain it, and
        with ALE once more for a single piece (its values, then held) or twice more for several (their values, then
        each round's sums and c-ICE lines: ``_second_visit``)."""
        if "ale" not in self.methods or self.ale is None:
            return 1
        return 2 if len(self.pieces) == 1 else 3

    def estimate(self) -> dict[str, int]:
        """What the run will compute, before it runs: for permutation importance, ``n_predictions``, the
        predictions of each piece's units by its own model (each input and group, ``n_repeats`` times, plus the
        baselines), each scored once by the lent scorer, so also the scorer calls per piece; and
        ``n_metric_evaluations``, those calls over every piece times the metric evaluations each call makes (over
        everyone, and under each of the scoring's ``n_draws`` draws); the units and people the local attributions
        read (the sample), the attribution rows written, and with ALE (``n_ale_predictions``) and occlusion
        (``n_occlusion_forwards``) their unit predictions, at most; on a network's inputs, the memory the largest
        piece's arrays hold (``n_array_bytes``, :attr:`arrays`). Each piece's score for ``metrics.json`` (two
        calls more per piece) is not counted.

        A table model's groups are counted one per source here; a ``features`` source reading several families
        gives one group per family (:func:`input_groups`), known only once its inputs are assembled, so for
        such a source the two permutation counts are lower bounds.
        """
        out = {"n_units": self.n_units, "n_people": self.n_people, "n_pieces": len(self.pieces)}
        inputs = self.inputs_record
        if inputs.get("kind") == "array":
            n_inputs, n_groups = 0, len(inputs.get("channels") or [])
        else:
            n_inputs, n_groups = len(inputs.get("columns") or []), len(inputs.get("sources") or [])
        if "permutation" in self.methods:
            calls = _permutation_predictions(inputs.get("kind"), n_inputs, n_groups, self.n_repeats)
            out["n_predictions"] = calls
            out["n_metric_evaluations"] = calls * (1 + (self.scoring.n_draws if self.scoring else 0)) * len(
                self.pieces)
        sampled_units, sampled_people = self._sampled()
        out["n_sampled_units"], out["n_sampled_people"] = sampled_units, sampled_people
        n_outputs = max(len(self.task.class_names) if len(self.task.class_names) > 2 else 1, 1)
        rows = 0
        if {"shap", "linear"} & set(self.methods):
            rows += sampled_units * n_inputs * n_outputs
        if "integrated_gradients" in self.methods:
            channels = len(inputs.get("channels") or [])
            days, per_day = self.task.unit.length, 24
            rows += sampled_units * channels * (1 + per_day + days) * n_outputs
            rows += sampled_people * channels * days * per_day * n_outputs
        if "occlusion" in self.methods:
            from riseup.preprocessing.windowing import dense

            channels, days = len(inputs.get("channels") or []), self.task.unit.length
            per_day = dense.epochs_per_day(int(inputs.get("epoch_length_s") or self.task.unit.epoch_length_s))
            hours = gradients_mod._hours(per_day)[0]
            out["n_occlusion_forwards"] = occlusion_mod.forward_passes(
                sampled_units, n_channels=channels, epochs_per_day=per_day, window_len=days, n_outputs=n_outputs)
            rows += sampled_units * channels * (1 + hours + days) * n_outputs
        if "ale" in self.methods and self.ale is not None:
            named = self.ale["inputs_rule"].get("named")
            n_effects = len(named) if named else min(int(self.ale["inputs_rule"]["n"]), n_inputs)
            ice_units = sum(min(int(self.ale["ice_people"]), int(p.units[_PID].nunique())) for p in self.pieces)
            out["n_ale_predictions"] = effects_mod.ale_predictions(
                self.n_units, n_inputs=n_effects, n_ice_units=ice_units, n_bins=int(self.ale["n_bins"]))
        out["n_attribution_rows"] = rows
        if self.arrays is not None:
            out["n_array_bytes"] = int(self.arrays["n_bytes"])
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


def _table_output_kind(found: kept_mod.KeptModel) -> str | None:
    """What a kept table model outputs: its registry entry's declared kind, else (the generic ``sklearn`` rung,
    which reads its estimator) its round's manifest's ``output_kind``; ``None`` where neither says."""
    declared = registry.MODELS.get(str(found.record["learner"]["model"])).spec.output_kind
    if declared is not None:
        return str(declared)
    manifest = runs.read_manifest(runs.run_dir(found.root, found.round_id), filesystem=found.filesystem) or {}
    kind = manifest.get("output_kind")
    return None if kind is None else str(kind)


def _effects_rule(found: kept_mod.KeptModel, chosen: tuple[str, ...], *, asked: t.Sequence[str] | None,
                  effect_inputs: t.Sequence[str] | None, columns: list[str],
                  notes: list[str]) -> tuple[tuple[str, ...], dict | None]:
    """ALE's place in the methods, and the rule choosing its inputs (the identity's ``inputs_rule``).

    ALE is left out of a default run (``asked`` ``None``), with a note, where it cannot be read: on a classifier
    giving scores alone (``effects.parquet`` holds a probability or a value in the target's units), or where no
    permutation importance runs to choose its inputs and none is named (units without labels). Asked for by name,
    or with its inputs named, either is refused.
    """
    named = None
    if effect_inputs is not None:
        named = list(dict.fromkeys(str(c).strip() for c in effect_inputs if str(c).strip()))
        if not named:
            raise ExplainRefused("the effect inputs name no input: name the model's columns, or leave them out to "
                                 "choose them by permutation importance")
        if "ale" not in chosen:
            raise ExplainRefused(f"effect inputs name the inputs of ALE, which this explanation does not run (its "
                                 f"methods: {list(chosen)})")
        unknown = [c for c in named if c not in columns]
        if unknown:
            raise ExplainRefused(f"effect input(s) {unknown} are not inputs of the model; its inputs are its "
                                 f"{len(columns)} columns, such as {columns[:5]}")
    if "ale" not in chosen:
        return chosen, None
    reason = None
    kind = _table_output_kind(found)
    if kind is not None and kind not in _EFFECT_SCALE_OF:
        reason = (f"ALE reads a probability or a value in the target's units, and this model outputs {kind}s "
                  "(a classifier without predict_proba)")
    elif named is None and "permutation" not in chosen:
        reason = ("ALE's default inputs are chosen by their pooled permutation loss, and permutation importance "
                  "does not run in this explanation: name the inputs (--effect-inputs), or run permutation "
                  "importance beside it")
    if reason is None:
        rule = {"named": named} if named is not None else {
            "by": "permutation", "n": effects_mod.DEFAULT_EFFECT_INPUTS,
            "per_group": effects_mod.DEFAULT_EFFECT_PER_GROUP}
        return chosen, rule
    if asked is not None or named is not None:
        raise ExplainRefused(reason)
    notes.append(f"{reason}: ALE left out")
    return tuple(m for m in chosen if m != "ale"), None


@dataclasses.dataclass(frozen=True)
class _Whom:
    """On whom an explanation on its own root reads, and why (:func:`_own_root_pieces`)."""

    pieces: list[Piece]
    in_sample: bool
    reason: str | None
    labelling_id: str
    explanandum: str
    notes: tuple[str, ...] = ()


def _parts_of(units: pd.DataFrame, rounds: t.Mapping[int, str]) -> list[Piece]:
    """One piece per outer part: the round's model on the units of its part."""
    pieces = []
    for part, round_id in sorted(rounds.items()):
        mine = units.loc[(units["outer_fold"] == int(part)).fillna(False).to_numpy(dtype=bool)]
        pieces.append(Piece(str(round_id), mine.reset_index(drop=True), part=int(part)))
    return pieces


def _control_targets(units: pd.DataFrame, built, task, found: kept_mod.KeptModel, control_rounds) -> pd.DataFrame:
    """The units with the targets the permutation control was fitted and scored on: its people's shuffled labels,
    drawn again as the experiment drew them.

    The experiment draws a control's targets once per rung, over its whole units table
    (``models.experiment.permute_targets``: the control rung's seed, the part column it permutes within, the
    task's target kind and level), and fits and scores every round of the control on that draw. The draw is read
    from the control's round specs (``permute_targets``, ``seed``, ``permute_within``, ``permute_scheme``), made
    again on the same units, occasions joined where the label file groups sessions into occasions, and only the
    target columns are taken from it. Only scoring reads labels, so only the baseline and permutation importance
    change; the attributions and ALE read none.

    Raises
    ------
    ExplainRefused
        A round's record missing or not a permutation control's; rounds that do not agree on the draw; a draw
        made under another scheme than this version's (an earlier version drew a value task's targets otherwise),
        which cannot be drawn again; units without the part column the draw permutes within.
    """
    from riseup.models import experiment
    from riseup.models.tasks import units as task_units

    named = sorted(control_rounds.values()) if isinstance(control_rounds, t.Mapping) else [str(control_rounds)]
    draws = set()
    for round_id in named:
        manifest = runs.read_manifest(runs.run_dir(found.root, round_id), filesystem=found.filesystem)
        spec = (manifest or {}).get("spec") or {}
        if not spec.get("permute_targets"):
            raise ExplainRefused(f"round {round_id} is not a permutation control's (its record names no "
                                 "permute_targets): the labels it was fitted on cannot be drawn again")
        draws.add((spec.get("seed"), spec.get("permute_within"), spec.get("permute_scheme")))
    if len(draws) != 1:
        raise ExplainRefused(f"the control's rounds record {len(draws)} different draws of its labels "
                             f"(seed, part column, scheme: {sorted(draws, key=repr)}); the experiment draws one")
    [(seed, within, scheme)] = draws
    value = task.target_kind == "value"
    expected = experiment.PERSON_DONORS if value or built.several_states is not None else None
    if scheme != expected:
        raise ExplainRefused(f"the control's labels were drawn under scheme {scheme!r}, and this version draws "
                             f"them under {expected!r}: the labels it was fitted on cannot be drawn again; run the "
                             "experiment again")
    if not isinstance(seed, int) or within not in units.columns:
        raise ExplainRefused(f"the control's draw (seed {seed!r}, within {within!r}) cannot be made on these units")
    frame = units if built.occasions is None else task_units.with_occasions(units, built.occasions)
    drawn = experiment.permute_targets(frame, seed=seed, within=str(within), target_kind=task.target_kind,
                                       level=task.level)
    out = units.copy()
    for column in (["target_value"] if value else ["target", "label_state"]):
        out[column] = drawn[column].to_numpy()
    return out.astype({c: units[c].dtype for c in (["target_value"] if value else ["target", "label_state"])})


def _own_root_pieces(root, found: kept_mod.KeptModel, task, *, subset: str, outer_rounds, scoring_rounds,
                     control_rounds, filesystem, byte_budget, force_full_read) -> _Whom:
    """On whom an explanation on the root the model was kept on reads, in the order the module docstring gives:
    the scoring rounds, the chosen select rounds, in sample."""
    from riseup.models.tasks import support

    record = found.record
    provenance = record.get("provenance") or {}
    protocol, role = provenance.get("protocol"), provenance.get("role")
    built = support.build_task(root, dataclasses.replace(task, matched=False), filesystem=filesystem,
                               byte_budget=byte_budget, force_full_read=force_full_read)
    units, labelling = built.units, built.labelling_id
    if control_rounds is not None:
        # A permutation control is scored on the shuffled labels it was fitted on, drawn again as the experiment drew
        # them over every unit, before any piece takes its part.
        units = _control_targets(units, built, task, found, control_rounds)
    if protocol == "single_split":
        if "task_set" not in units.columns:
            raise ExplainRefused(f"the kept model is single_split's, and split {task.split!r} carries no task "
                                 "sets on this root: whom it was evaluated on cannot be told")
        chosen = units if subset == "all" else units.loc[(units["task_set"] == _TASK_SET[subset]).to_numpy()]
        if control_rounds is not None:
            return _Whom([Piece(str(control_rounds), chosen.reset_index(drop=True))], False, None, labelling,
                         "held_out")
        if subset == "evaluate":
            return _Whom([Piece(found.round_id, chosen.reset_index(drop=True))], False, None, labelling, "held_out")
        what = "chosen on" if (subset == "select" and role == "select") else "fitted"
        return _Whom([Piece(found.round_id, chosen.reset_index(drop=True))], True,
                     f"{IN_SAMPLE} (subset {subset!r}: the kept round's model was {what} on them)", labelling,
                     "in_sample")
    if protocol == "nested_cv":
        if subset in ("select", "fit"):
            raise ExplainRefused(f"a nested_cv kept model is its final round, fitted on every part: it has no {subset} "
                                 "people of its own. Explain it on its outer rounds' evaluate parts (--subset "
                                 "evaluate) or on every part (--subset all)")
        if control_rounds is not None:
            return _Whom(_parts_of(units, control_rounds), False, None, labelling, "scoring_rounds")
        everyone = [Piece(found.round_id, units.reset_index(drop=True))]
        if subset == "all":
            return _Whom(everyone, True, f"{IN_SAMPLE} (subset 'all': the final round was fitted on every part)",
                         labelling, "in_sample")
        unscored = _scoring_unavailable(found, scoring_rounds)
        if unscored is None:
            return _Whom(_parts_of(units, scoring_rounds), False, None, labelling, "scoring_rounds")
        unselected = _outer_unavailable(found, outer_rounds)
        if unselected is None:
            note = (f"each outer round's chosen select model is explained, on the part its round held out: not the "
                    f"model the experiment scored ({unscored})")
            return _Whom(_parts_of(units, outer_rounds), False, None, labelling, "select_rounds", (note,))
        return _Whom(everyone, True, f"{IN_SAMPLE} (the final round was fitted on every part: {unscored}; "
                                     f"{unselected})", labelling, "in_sample")
    raise ExplainRefused(f"the kept model's protocol is {protocol!r}; an explanation knows whom single_split and "
                         "nested_cv kept models were evaluated on")


def _scoring_unavailable(found: kept_mod.KeptModel, scoring_rounds) -> str | None:
    """Why a nested_cv kept model's scoring rounds cannot explain their own parts; ``None`` when they can."""
    if not scoring_rounds:
        return ("the models the experiment scored were not kept (run the experiment with --keep-scoring-models to "
                "keep them)")
    missing = [part for part, round_id in sorted(scoring_rounds.items())
               if not kept_mod.holds_model(found.root, round_id, filesystem=found.filesystem)]
    if missing:
        return (f"outer round(s) {missing} kept no model of what the experiment scored (run the experiment with "
                "--keep-scoring-models to keep them)")
    return None


def _outer_unavailable(found: kept_mod.KeptModel, outer_rounds) -> str | None:
    """Why a nested_cv final round's chosen select rounds cannot explain their own parts; ``None`` when they can."""
    if (found.record.get("provenance") or {}).get("inner") != "holdout":
        return "under inner 'cv' an outer round's choice is made by several inner models, none of them the outer round's"
    if not outer_rounds:
        return "its outer rounds' chosen select rounds kept no weights (keep_weights)"
    missing = [part for part, round_id in sorted(outer_rounds.items())
               if not kept_mod.holds_model(found.root, round_id, filesystem=found.filesystem)]
    if missing:
        return f"outer round(s) {missing} kept no weights for their chosen setting (keep_weights)"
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


def _with_weights(piece: Piece, root, filesystem) -> Piece:
    """The piece with its round's model's checksum and whether that model was fitted again after its fit."""
    from riseup.models import fit
    from riseup.models.io import artifacts

    manifest = runs.read_manifest(runs.run_dir(root, piece.round_id), filesystem=filesystem) or {}
    return dataclasses.replace(
        piece, weights_sha256=artifacts.weights_checksum(kept_mod.model_dir(root, piece.round_id),
                                                         filesystem=filesystem),
        model_fitted_again=manifest.get(fit.MODEL_FITTED_AGAIN) is True)


def sample_people(units: pd.DataFrame, *, max_people: int, seed: int, part: int | None) -> tuple[str, ...]:
    """The people a piece's local attributions read: everyone when they are at most ``max_people``, else a draw of
    ``max_people`` of them, seeded by ``seed`` and the piece's outer part, sorted.

    The draw depends on the people and these numbers alone, so the same explanation draws the same people.
    """
    people = sorted(units[_PID].astype(str).unique())
    if len(people) <= int(max_people):
        return tuple(people)
    rng = np.random.default_rng([int(seed), 0 if part is None else int(part) + 1])
    chosen = np.sort(rng.choice(len(people), size=int(max_people), replace=False))
    return tuple(people[i] for i in chosen)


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
    scoring_rounds: t.Mapping[int, str] | None = None,
    control: str | None = None,
    control_rounds: t.Mapping[int, str] | str | None = None,
    control_kept: bool | None = None,
    max_people: int = DEFAULT_MAX_PEOPLE,
    max_attribution_rows: int = DEFAULT_MAX_ATTRIBUTION_ROWS,
    effect_inputs: t.Sequence[str] | None = None,
    ale_bins: int = effects_mod.DEFAULT_ALE_BINS,
    min_bin_units: int = effects_mod.DEFAULT_MIN_BIN_UNITS,
    ice_people: int = effects_mod.DEFAULT_ICE_PEOPLE,
    inputs_of: t.Any = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    memory_limit_bytes: int | None = None,
) -> ExplainPlan:
    """Find the kept model, decide whom it is explained on and how, price the reads and a network's arrays, name the
    run. Writes nothing.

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
        Permutation importance's repeats (at least ``permutation.MIN_REPEATS``) and its seed; ``seed`` also
        draws the people sample.
    n_steps : int
        Integrated gradients' points along the path.
    scoring : Scoring, optional
        Required with permutation importance: how it is scored (``riseup.run.explain`` reads it from the
        experiment naming the model).
    outer_rounds : mapping, optional
        A ``nested_cv`` kept model's chosen select rounds: part -> the round whose model explains it (read from the
        experiment's record).
    scoring_rounds : mapping, optional
        A ``nested_cv`` kept model's scoring rounds: part -> the outer round's refit, the model the experiment
        scored on that part (read from the experiment's record).
    control : str, optional
        Explain the rung's permutation control (``<control>@seed<k>``) in its place, on the rung's people, scored on
        the shuffled labels it was fitted on (drawn again as the experiment drew them); ``kept`` is then the rung's
        kept model, the template for the task and the inputs.
    control_rounds : mapping or str, optional
        With ``control``: its scoring rounds (part -> round) under ``nested_cv``, its scoring round under
        ``single_split``.
    control_kept : bool, optional
        Whether the rung's control kept its scoring models (said by the plan; ``None`` where unknown).
    max_people : int
        The most people per piece whose units the local attributions read (:data:`SAMPLED_METHODS`).
    max_attribution_rows : int
        The ceiling on the attribution rows (:meth:`ExplainPlan.estimate`).
    effect_inputs : sequence of str, optional
        The inputs (the model's columns) whose ALE is read. By default up to ``effects.DEFAULT_EFFECT_INPUTS``,
        chosen by their pooled permutation losses (``effects.default_inputs``), which needs permutation importance
        in the same explanation.
    ale_bins, min_bin_units : int
        ALE's grid: at most ``ale_bins`` bins, cut to the smallest round's observed units over ``min_bin_units``
        (``effects.grid``).
    ice_people : int
        The most people per piece whose c-ICE lines are drawn, one unit each, drawn with ``seed``.
    inputs_of : str or kept.KeptModel, optional
        A floor only: the kept model whose inputs it is explained against.
    filesystem, byte_budget, force_full_read
        As for every priced read.
    memory_limit_bytes : int, optional
        A network's arrays' ceiling for one piece (``models.data.memory.MEMORY_LIMIT_BYTES`` by default): every
        piece's arrays are priced against it here, as ``data.arrays.assemble`` prices them when the piece is reached
        (:func:`_price_arrays`). A property of the machine, in no identity.

    Raises
    ------
    explain.ExplainRefused
        A method that does not apply, a missing extra, people that cannot be explained (module docstring), a
        clustering model (its outputs are cluster assignments, which no explanation reads), a control that cannot
        be explained (its scoring models not kept, another root, another subset); a pooled reading of a labelled
        classification where an outer round's people hold fewer than two classes; ALE asked for without
        permutation importance to choose its inputs and none named, effect inputs without ALE, or naming no input
        of the model; ALE asked for on a classifier giving scores alone.
    kept.KeptRefused
        As ``models.apply`` refuses a kept model's inputs on a root.
    tasks.support.NotSupported
        The kept task's units cannot be built on the root.
    ValueError
        The reads over the byte budget; the attribution rows over the ceiling; fewer repeats than allowed;
        permutation without its scoring; fewer than one person sampled.
    models.data.arrays.MemoryLimitExceeded
        A piece's arrays on a network's inputs above ``memory_limit_bytes`` (a ``MemoryError``, said as a refusal),
        naming the round and the remedy, before any model is read.
    """
    if subset not in SUBSETS:
        raise ExplainRefused(f"subset is one of {list(SUBSETS)}, got {subset!r}")
    if int(n_repeats) < permutation.MIN_REPEATS:
        raise ValueError(f"permutation importance is computed over at least {permutation.MIN_REPEATS} repeats, got "
                         f"{n_repeats}")
    if int(n_steps) < 1:
        raise ValueError(f"integrated gradients take at least one step, got {n_steps}")
    if int(max_people) < 1:
        raise ValueError(f"local attributions read at least one person per round, got max_people {max_people}")
    if int(ale_bins) < 1 or int(min_bin_units) < 1 or int(ice_people) < 1:
        raise ValueError(f"ALE's bins, its fewest units per bin and its c-ICE people are each at least 1, got "
                         f"{ale_bins}, {min_bin_units} and {ice_people}")
    found = kept if isinstance(kept, kept_mod.KeptModel) else kept_mod.resolve(
        kept, kept_root=kept_root, target_root=root, filesystem=filesystem)
    record = found.record
    model_key = str(record["learner"]["model"])
    task = apply_mod.kept_task(found)
    notes: list[str] = []
    reference = None
    if control is not None:
        if control_rounds is None:
            raise ExplainRefused(f"control {control!r} is explained through its scoring rounds, and none was named")
        if subset != "evaluate":
            raise ExplainRefused("a permutation control is explained on the people its rounds held out (--subset "
                                 f"evaluate), never {subset!r}")
        if inputs_of is not None:
            raise ExplainRefused("a permutation control is explained against its own inputs, never another model's")
        if not _same_root(found.root, root):
            raise ExplainRefused("a permutation control is explained on the root it was fitted on only")
        named = control_rounds.values() if isinstance(control_rounds, t.Mapping) else [control_rounds]
        lacking = [r for r in named if not kept_mod.holds_model(found.root, r, filesystem=found.filesystem)]
        if lacking:
            raise ExplainRefused(f"control {control!r} kept no model of what the experiment scored in {len(lacking)} "
                                 "round(s): run the experiment with --keep-scoring-models to keep them")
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
        whom = _own_root_pieces(
            root, found, task, subset=subset, outer_rounds=outer_rounds, scoring_rounds=scoring_rounds,
            control_rounds=control_rounds, filesystem=filesystem, byte_budget=byte_budget,
            force_full_read=force_full_read)
        pieces, in_sample, reason, labelling_id = whom.pieces, whom.in_sample, whom.reason, whom.labelling_id
        explanandum = whom.explanandum
        notes.extend(whom.notes)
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
        in_sample, reason, explanandum = False, None, "another_root"
        labelling_id = None if application.units.labelling is None else application.units.labelling.labelling_id
        domain, same_cohort = dict(application.domain), application.same_cohort
        notes.append("explained on another root's people: the units of an application of the model (models.apply)")
        if same_cohort:
            notes.append(same_cohort)
    if task.clustering:
        # After the pieces, so a kept model whose protocol no explanation knows is refused naming its protocol.
        raise ExplainRefused("the kept model is a clustering model, and explaining one is not built: its outputs are "
                             "cluster assignments, never the probabilities or scores an explanation reads")
    if not any(len(p.units) for p in pieces):
        raise ExplainRefused(f"no unit to explain: subset {subset!r} holds none on this root")
    if labelled and scoring is not None:
        _refuse_one_class_rounds(pieces, task, metric=scoring.metric)
    pieces = [_with_weights(p, found.root, found.filesystem) for p in pieces]
    chosen_methods = _resolve_methods(methods, methods_for(model_key, record["inputs"]), labelled=labelled,
                                      notes=notes)
    chosen_methods, inputs_rule = _effects_rule(found, chosen_methods, asked=methods, effect_inputs=effect_inputs,
                                                columns=list(inputs_record.get("columns") or []), notes=notes)
    _check_extras(chosen_methods)
    if "permutation" in chosen_methods and scoring is None:
        raise ValueError("permutation importance is scored by a metric riseup.analysis lends: pass its scoring")
    sample = tuple(sample_people(p.units, max_people=max_people, seed=seed, part=p.part) for p in pieces)
    if set(SAMPLED_METHODS) & set(chosen_methods) and any(
            len(s) < p.units[_PID].nunique() for p, s in zip(pieces, sample)):
        notes.append(f"local attributions read a seeded sample of at most {int(max_people)} people per round, with "
                     "all their units; permutation importance reads everyone")
    priced = _priced(root, inputs_record, task, filesystem=filesystem)
    total = None if any(v is None for v in priced.values()) else int(sum(priced.values()))
    message = budget.refusal(total, force=force_full_read, budget=byte_budget,
                             hint="explain fewer people, or raise the budget", root=root)
    if message is not None:
        raise ValueError(message)
    arrays = _price_arrays(root, inputs_record, pieces, pooled=any(p.part is not None for p in pieces),
                           filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                           memory_limit_bytes=memory_limit_bytes)
    from riseup.preprocessing.io import canonical

    build_id = canonical.complete_build_id(root, filesystem=filesystem)
    explained = pd.concat([p.units[_PID] for p in pieces]).astype(str)
    settings: dict[str, t.Any] = {"max_people": int(max_people)}
    if "permutation" in chosen_methods:
        settings["permutation"] = {"n_repeats": int(n_repeats), "seed": int(seed), "scoring": scoring.record()}
    if "integrated_gradients" in chosen_methods:
        settings["integrated_gradients"] = {"n_steps": int(n_steps), "baseline": "zero_standardised"}
    ale = None
    if "ale" in chosen_methods:
        ale = {"n_bins": int(ale_bins), "min_bin_units": int(min_bin_units), "ice_people": int(ice_people),
               "inputs_rule": inputs_rule, "seed": int(seed)}
        settings["ale"] = ale
    if "occlusion" in chosen_methods:
        settings["occlusion"] = {"blocks": list(occlusion_mod.BLOCKS), "removal": OCCLUSION_REMOVAL}
    data = {"contract": CONTRACT, "unit": dataclasses.asdict(task.unit), "level": task.level,
            "classes": [list(c) for c in task.classes],
            "positive_class": task.positive_class, "subset": subset, "split": task.split,
            "people": runs.people_fingerprint(explained.unique()), "n_units": int(len(explained)),
            "methods": list(chosen_methods), "settings": settings,
            "inputs": {k: v for k, v in checked.items() if k != "columns"}}
    if task.target_kind != "classes":
        data["target_kind"] = task.target_kind
    source = {"kept_id": found.kept_id, "rounds": [p.round_id for p in pieces],
              "rounds_weights": {p.round_id: None if p.weights_sha256 is None else dict(p.weights_sha256)
                                 for p in pieces}}
    if found.weights_sha256:
        # Other weights make another explanation.
        source["weights_sha256"] = dict(found.weights_sha256)
    if reference is not None:
        source["inputs_of"] = reference.kept_id
    if control is not None:
        source["control"] = str(control)
    spec = runs.RunSpec(verb="explain", model={"key": model_key}, cohort=cohort,
                        canonical_build_id=build_id,
                        labelling_id=labelling_id, source=source, data=data,
                        seed=int(seed))
    run_id = runs.compute_run_id(spec)
    directory = runs.run_dir(root, run_id)
    planned = ExplainPlan(
        root=root, filesystem=filesystem, kept=found, task=task, pieces=tuple(pieces), subset=subset,
        in_sample=in_sample, in_sample_reason=reason, methods=chosen_methods, n_repeats=int(n_repeats),
        seed=int(seed), n_steps=int(n_steps), scoring=scoring, inputs=checked, inputs_record=inputs_record,
        inputs_of=reference, labelled=labelled, spec=spec, run_id=run_id, directory=directory,
        state=runs.run_state(directory, filesystem=filesystem), priced=priced, notes=notes, domain=domain,
        same_cohort=same_cohort, explanandum=explanandum, control=None if control is None else str(control),
        max_people=int(max_people), sample=sample, control_kept=control_kept,
        max_attribution_rows=int(max_attribution_rows), ale=ale, arrays=arrays)
    rows = planned.estimate()["n_attribution_rows"]
    if rows > int(max_attribution_rows):
        raise ValueError(f"this explanation would write ~{rows:,} attribution rows, above the ceiling of "
                         f"{int(max_attribution_rows):,}: read fewer people per round (--max-people, now "
                         f"{int(max_people)}), or fewer methods (--methods)")
    return planned


def _standardise_bytes(gathered_bytes: int, *, n_channels: int, n_rows: int | None = None) -> int:
    """The most ``data.arrays.standardise`` holds beside gathered arrays of ``gathered_bytes`` (values and mask, as
    ``preprocessing.windowing.dense.allocation_bytes`` counts them), as ``models.apply.array_inputs`` calls it: in
    place (``in_place=True``), so the standardised values take the native ones' place and no second copy is held,
    one channel at a time, ``data.arrays._GATHER_CHUNK`` rows at a time. What it holds on top is one chunk's
    observed values of that channel gathered, and its float64 working arrays (the transform's and the
    z-scoring's): at most four float64 values and one native value per slot, every slot observed.

    ``n_rows`` is the arrays' rows (one per unit at the unit level), every row holding as many slots; without it
    (the sequence level, whose rows the plan does not count) a chunk is priced as the whole channel, a bound.
    Checked against the function's own allocations (``tests/models/explain/test_explanations.py``).
    """
    from riseup.models.data import arrays as arrays_mod

    value = np.dtype(arrays_mod.VALUE_DTYPE).itemsize
    slots = int(gathered_bytes) // (value + np.dtype(np.bool_).itemsize)  # every slot of every channel
    per_channel = slots // max(int(n_channels), 1)
    chunk = per_channel
    if n_rows:
        chunk = min(per_channel, -(-per_channel // int(n_rows)) * arrays_mod._GATHER_CHUNK)
    working = value + 4 * np.dtype(np.float64).itemsize  # per observed slot of the chunk being standardised
    return chunk * working


def _price_arrays(root, inputs_record: t.Mapping[str, t.Any], pieces: t.Sequence[Piece], *, pooled: bool,
                  filesystem, byte_budget, force_full_read, memory_limit_bytes: int | None) -> dict | None:
    """Every piece's arrays on a network's inputs, priced at planning as ``data.arrays.assemble`` prices them when
    the piece is loaded (``data.arrays.price_units``, over the units ``models.apply.array_inputs`` assembles), and the
    largest kept for the plan (:attr:`ExplainPlan.arrays`); ``None`` on a table's inputs.

    An explanation holds one piece's arrays at a time, over every unit of that piece (permutation importance reads
    them all, whatever ``max_people`` samples), so a piece above the ceiling is refused here, naming the largest
    round and its price, rather than when it is reached, after the pieces before it were explained. The price is of
    the arrays alone, the quantity ``assemble`` holds to the same ceiling. Beside it are kept the gathered arrays'
    bytes (``gathered_bytes``, values and mask) and what standardising them holds on top
    (``standardise_bytes``, :func:`_standardise_bytes`): the most a round holds beyond its arrays while they are
    standardised. Permutation importance moves one channel in place (``permutation.channels``) and the local
    methods read the arrays themselves when every person is sampled (:func:`_take_arrays`), so neither holds a
    second copy. Where the largest is close to the memory the process may use, it is said once, here; ``_load``
    does not say it again.

    Raises
    ------
    models.data.arrays.MemoryLimitExceeded
        A piece's arrays above the ceiling, with the remedy: a larger limit on a machine with the room.
    """
    if inputs_record.get("kind") != "array" or not pieces:
        return None
    from riseup.models.data import arrays as arrays_mod
    from riseup.models.data import memory

    level = inputs_record.get("level") or "unit"
    limit = memory.MEMORY_LIMIT_BYTES if memory_limit_bytes is None else int(memory_limit_bytes)
    largest: dict | None = None
    over = False
    for piece in pieces:
        try:
            n_bytes, statement, gathered = arrays_mod.price_units(
                _observed(piece.units), root, channels=list(inputs_record["channels"]),
                epoch_length_s=int(inputs_record["epoch_length_s"]), level=level,
                sequence_max_gap_days=inputs_record.get("sequence_max_gap_days") if level == "sequence" else None,
                filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                memory_limit_bytes=limit, warn_near=False)
        except arrays_mod.MemoryLimitExceeded as error:
            n_bytes, statement, gathered, over = int(error.n_bytes), str(error.statement), None, True
        if largest is None or n_bytes > largest["n_bytes"]:
            largest = {"n_bytes": int(n_bytes), "round": tables.round_label(piece.part) if pooled else tables.ROUND_ALL,
                       "statement": statement, "limit": int(limit),
                       "gathered_bytes": None if gathered is None else int(gathered),
                       "standardise_bytes": None if gathered is None else _standardise_bytes(
                           int(gathered), n_channels=len(inputs_record["channels"]),
                           n_rows=len(_observed(piece.units)) if level == "unit" else None)}
    if over:
        which = f"the largest round's arrays (outer round {largest['round']}'s)" if pooled else "its arrays"
        raise arrays_mod.MemoryLimitExceeded(
            f"{which} would hold {largest['statement']}, above the limit of {budget.human(limit)}: an explanation "
            "holds one round's arrays at a time, over every unit of the round (permutation importance reads them "
            "all), and nothing was explained. Raise the limit on a machine with the room (--memory-limit-gib on "
            "riseup.run.explain; memory_limit_bytes in Python).",
            n_bytes=largest["n_bytes"], limit=int(limit), statement=largest["statement"])
    from riseup.preprocessing.io import processes

    what = "the largest round's arrays of this explanation" if pooled else "this explanation's arrays"
    close = processes.memory_warning(largest["n_bytes"], what=what)
    if close is not None:
        warnings.warn(close, RuntimeWarning, stacklevel=3)
    return largest


def _refuse_one_class_rounds(pieces: t.Sequence[Piece], task: t.Any, *, metric: str) -> None:
    """Refuse a pooled reading of a labelled classification where an outer round's people hold fewer than two
    classes: its baseline score is undefined, and a mean over fewer rounds is refused, as the experiment refuses a
    headline over fewer folds. Checked on the pieces' targets, before any model is read; :func:`run` holds the
    same rule on each round's score as it is read (a class the metric compares missing among several, say).

    Raises
    ------
    explain.ExplainRefused
        Naming the rounds and the classes each holds.
    """
    if not any(p.part is not None for p in pieces) or task.target_kind != "classes":
        return
    short = []
    for piece in pieces:
        held = sorted(set(piece.units["target"].dropna().astype(str))) if "target" in piece.units.columns else []
        if len(held) < 2:
            short.append(f"outer round {piece.part} ({piece.round_id}): {held or 'no class'}")
    if short:
        named = "; ".join(short)
        raise ExplainRefused(
            f"the baseline score ({metric}) of {len(short)} outer round(s) is undefined on the people it held out, "
            f"who hold fewer than two classes ({named}): a pooled reading over fewer rounds is refused, as the "
            "experiment refuses a headline over fewer folds")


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
    importance : pandas.DataFrame
        On ``explain.tables``' contract.
    metrics : dict or None
    manifest : dict
    plan : ExplainPlan
    effects : pandas.DataFrame
        On ``explain.tables``' contract; empty where no effect was computed.
    attributions : pandas.DataFrame
        On ``explain.tables``' contract: read from the run's ``attributions.parquet`` when first asked for
        (``models.io.runs.read_attributions``), then kept, so a caller that never draws them never holds them.
        The manifest's ``n_attribution_rows`` counts them.
    """

    run_id: str
    directory: str
    state: str
    importance: pd.DataFrame
    metrics: dict | None
    manifest: dict
    plan: ExplainPlan
    effects: pd.DataFrame = dataclasses.field(default_factory=tables.empty_effects)
    _attributions: pd.DataFrame | None = dataclasses.field(default=None, repr=False)

    @property
    def attributions(self) -> pd.DataFrame:
        if self._attributions is None:  # read once, then kept (the dataclass is frozen: set past its guard)
            object.__setattr__(self, "_attributions", runs.read_attributions(
                self.plan.root, self.run_id, filesystem=self.plan.filesystem))
        return self._attributions


@dataclasses.dataclass
class _Loaded:
    """One piece's model and inputs, ready to predict."""

    model: t.Any
    keys: pd.DataFrame
    units: pd.DataFrame
    table: t.Any = None          # data.tabular.TableInputs (a table model, or a floor against a table's inputs)
    X: pd.DataFrame | None = None
    arrays: t.Any = None         # data.arrays.ArrayInputs (a network, or a floor against a network's inputs)


def _observed(units: pd.DataFrame) -> pd.DataFrame:
    """The units' observation columns (``tasks.units.OBSERVATION_COLUMNS``): what an input is assembled over, never
    a target."""
    from riseup.models.tasks import units as task_units

    return units[[c for c in task_units.OBSERVATION_COLUMNS if c in units.columns]]


def _load(plan_: ExplainPlan, piece: Piece, *, device: str, byte_budget, force_full_read,
          memory_limit_bytes: int | None = None) -> _Loaded:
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
        # An outer round's model, read for its own part: held to the checksum its round recorded, which the
        # explanation's identity holds too.
        model = artifacts.load_model(model_dir, filesystem=plan_.kept.filesystem,
                                     expected_sha256=piece.weights_sha256, **loading)
    inputs = plan_.inputs_record
    if inputs.get("kind") == "array":
        record = (plan_.inputs_of or plan_.kept).record
        if is_array_model and piece.round_id != plan_.kept.round_id:
            # An outer round's network decides with the statistics fitted on its own fit parts, saved with its
            # weights in its model/spec.json; the final round's were fitted on every part, this part's too.
            # A round whose spec.json records none is refused by array_inputs, naming the round.
            own = artifacts.read_spec(model_dir, filesystem=plan_.kept.filesystem).get("normalisation")
            record = {**record, "normalisation": own}
        with warnings.catch_warnings():
            # Said once, for the largest round, at planning (_price_arrays): not again for each round loaded.
            warnings.filterwarnings("ignore", message="assembling these arrays would hold about",
                                    category=RuntimeWarning)
            arrays = apply_mod.array_inputs(record, _observed(piece.units), plan_.root, round_id=piece.round_id,
                                            memory_limit_bytes=memory_limit_bytes,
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


def _visit(plan_: ExplainPlan, *, device: str, byte_budget, force_full_read, progress: bool,
           memory_limit_bytes: int | None = None,
           desc: str) -> t.Iterator[tuple[int, Piece, _Loaded]]:
    """The pieces in turn, each loaded and handed over with its position: ``(i, piece, loaded)``.

    The generator lets go of a piece before it loads the next, so two pieces' arrays are never held at once
    provided the caller lets go of its own reference too (``del loaded`` at the end of its loop's body).
    """
    from tqdm.auto import tqdm

    for i in tqdm(range(len(plan_.pieces)), desc=desc, unit="round", disable=not progress or len(plan_.pieces) < 2):
        piece = plan_.pieces[i]
        loaded = _load(plan_, piece, device=device, byte_budget=byte_budget, force_full_read=force_full_read,
                       memory_limit_bytes=memory_limit_bytes)
        yield i, piece, loaded
        del loaded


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


#: What a piece records of where it was made (``piece.json``), beside what pooling reads: the code and package
#: versions (``models.io.runs.code_version``, ``package_versions``) and the device a network computed on.
PIECE_VERSION_FIELDS: tuple[str, ...] = ("code_version", "packages", "device")


def _made_here(plan_: ExplainPlan, device: str) -> dict[str, t.Any]:
    """This process's :data:`PIECE_VERSION_FIELDS`: the device is the one a network is loaded on (``_load``), and
    ``None`` for a table model, which computes on the processor whatever is asked."""
    used = None
    if plan_.kept.record["inputs"].get("kind") == "array":
        from riseup.models.train import device as devices

        used = str(devices.resolve_device(device))
    return {"code_version": runs.code_version(), "packages": runs.package_versions(), "device": used}


def _piece_drift(record: t.Mapping[str, t.Any], here: t.Mapping[str, t.Any]) -> list[str]:
    """What differs between the versions a finished piece was made under and this process's, one line each:
    ``models.io.runs.version_drift``'s code and packages, and the device where the piece recorded one."""
    drift = runs.version_drift(record)
    if "device" in record and record["device"] != here["device"]:
        drift.append(f"device {record['device']} -> {here['device']}")
    return drift


def _drop_pieces(plan_: ExplainPlan) -> None:
    """Remove a complete explanation's pieces, best effort: the run is complete whatever happens here, so a removal
    that fails is said, not raised, and the next call on the explanation removes them (:func:`sweep_pieces`)."""
    try:
        runs.remove_explain_pieces(plan_.root, plan_.run_id, filesystem=plan_.filesystem)
    except OSError as error:
        warnings.warn(f"explanation {plan_.run_id} is complete, but its pieces could not be removed ({error}); "
                      "the next call on it removes them", RuntimeWarning, stacklevel=2)


def sweep_pieces(plan_: ExplainPlan) -> bool:
    """Remove what pieces a complete explanation still holds (a process that died between its complete manifest
    and their removal), under the run marker; ``True`` when there were some.

    Nothing is done where the explanation is not complete, holds no pieces, or another process holds its marker.
    Best effort, as :func:`run`'s own removal: a removal that fails is said, not raised.
    """
    root, filesystem = plan_.root, plan_.filesystem
    if not runs.explain_pieces_left(root, plan_.run_id, filesystem=filesystem):
        return False
    try:
        with run_marker.hold(plan_.directory, command="explain: removing a complete explanation's pieces",
                             filesystem=filesystem):
            if runs.recorded_state(plan_.directory, filesystem=filesystem) != "complete":
                return False
            _drop_pieces(plan_)
            return True
    except run_marker.RunInProgress:
        return False


def _orphaned(plan_: ExplainPlan, manifest: t.Mapping[str, t.Any]) -> bool:
    """Whether the explanation ``manifest`` records is one of this plan's kept model that no plan can name again: a
    checksum its id holds (the kept model's own, or one of its rounds', ``spec.source``) is no longer the one
    :func:`plan` reads now (``KeptModel.weights_sha256``, :func:`_with_weights`), so a round was fitted again since.

    ``False`` for another kept model's, for one whose kept model was found on another root (its weights are not the
    ones read here), and where its checksums are those of today's weights: that one is resumed by the same call.
    ``False`` too where a round's checksum is unknown on disk now (``written.json`` absent while the round is being
    written again): unknown is not different, and a refit that writes the same bytes leaves the run resumable.

    Raises
    ------
    ValueError
        A round the manifest names that is no round id (``models.io.runs.run_dir``).
    """
    from riseup.models.io import artifacts

    found = plan_.kept
    source = (manifest.get("spec") or {}).get("source") or {}
    if source.get("kept_id") != found.kept_id:
        return False
    kept_root = (manifest.get("source") or {}).get("root")
    if kept_root is None or not _same_root(kept_root, found.root):
        return False
    if source.get("weights_sha256") != (dict(found.weights_sha256) if found.weights_sha256 else None):
        return True
    for round_id, recorded in (source.get("rounds_weights") or {}).items():
        today = artifacts.weights_checksum(kept_mod.model_dir(found.root, round_id), filesystem=found.filesystem)
        if today is not None and recorded != today:  # unknown (a round being written again) is not "different"
            return True
    return False


def _sweep_orphans(plan_: ExplainPlan) -> list[str]:
    """Remove the pieces of this plan's kept model's unfinished explanations that no call can resume any more
    (:func:`_orphaned`), each under its own run marker; return the ids of those swept.

    An unfinished explanation is resumed by the call that names it again, and its id holds its rounds' checksums:
    once a round is fitted again no plan names it, and its pieces, rows about individual people, would stay for
    good. So when an explanation of the same kept model starts, they are removed, each said in one line. Its
    manifest stays, so the run is still listed as it ended.

    Never touched: this plan's own run; a complete explanation (its tables are kept, and listed as made from
    another version of the model); one whose checksums are today's (the same call resumes it); one whose record
    cannot be read. One whose marker is live, or was written on another machine, is left as it is, said in one
    line. A removal that fails is said, not raised: the explanation that started goes on.
    """
    root, filesystem = plan_.root, plan_.filesystem
    swept = []
    for run_id in runs.list_runs(root, filesystem=filesystem):
        if not run_id.startswith(f"{plan_.spec.verb}-") or run_id == plan_.run_id:
            continue
        directory = runs.run_dir(root, run_id)
        try:
            if not runs.explain_pieces_left(root, run_id, filesystem=filesystem):
                continue
            manifest = runs.read_manifest(directory, filesystem=filesystem)
            if manifest is None or manifest.get("status") == "complete" or not _orphaned(plan_, manifest):
                continue
        except (ValueError, OSError):
            continue  # a record that cannot be read says nothing of whose run it is
        why = "its model was fitted again since it started, so no call resumes it"
        try:
            with run_marker.hold(directory, command="explain: removing the pieces of an explanation whose model was "
                                                    "fitted again", filesystem=filesystem):
                if runs.recorded_state(directory, filesystem=filesystem) == "complete":
                    continue
                runs.remove_explain_pieces(root, run_id, filesystem=filesystem)
        except run_marker.RunInProgress as held:
            holder = (f"process {held.marker.get('pid')} on this machine holds its marker"
                      if held.state == run_marker.LIVE else
                      f"its marker was written on {held.marker.get('host')!r}, which cannot be checked from here")
            warnings.warn(f"explanation {run_id} keeps its unfinished pieces: {why}, but {holder}",
                          RuntimeWarning, stacklevel=2)
            continue
        except OSError as error:
            warnings.warn(f"explanation {run_id}'s unfinished pieces could not be removed ({error}): {why}",
                          RuntimeWarning, stacklevel=2)
            continue
        swept.append(run_id)
        warnings.warn(f"removed the unfinished pieces of explanation {run_id}: {why}", RuntimeWarning, stacklevel=2)
    return swept


def _read_back(plan_: ExplainPlan) -> Explanation:
    """A complete explanation, read back as it was written."""
    root, filesystem = plan_.root, plan_.filesystem
    manifest = runs.read_manifest(plan_.directory, filesystem=filesystem) or {}
    runs.warn_version_drift(manifest, reused="a complete explanation")
    return Explanation(run_id=plan_.run_id, directory=str(plan_.directory), state="skipped",
                       importance=runs.read_importance(root, plan_.run_id, filesystem=filesystem),
                       metrics=runs.read_explain_metrics(root, plan_.run_id, filesystem=filesystem),
                       manifest=manifest, plan=plan_,
                       effects=runs.read_effects(root, plan_.run_id, filesystem=filesystem))


def _take_arrays(inputs: t.Any, rows: np.ndarray) -> t.Any:
    """The array rows ``rows`` (positions) of ``inputs``: copies of them, or, where ``rows`` is every row in order
    (a piece whose people are all sampled), ``inputs``' own arrays, which the local methods only read, so a round
    never holds its arrays twice."""
    if len(rows) == len(inputs) and np.array_equal(rows, np.arange(len(inputs))):
        return dataclasses.replace(inputs, index=inputs.index.reset_index(drop=True), members=None)
    pick = (lambda name: None if getattr(inputs, name) is None else getattr(inputs, name)[rows])
    return dataclasses.replace(inputs, values=inputs.values[rows], mask=inputs.mask[rows],
                               index=inputs.index.iloc[rows].reset_index(drop=True), unit_mask=pick("unit_mask"),
                               day_offset=pick("day_offset"), members=None)


_REPRODUCTION_KEY: list[str] = ["participant_id", "window_start", "window_end", "output"]


def reproduction_error(explained: pd.DataFrame, recorded: pd.DataFrame, *, within_recorded: bool = False) -> float:
    """The largest absolute difference between a loaded model's predictions and its round's own, unit by unit.

    Both are prediction frames (``models.schema.PREDICTION_COLUMNS``), joined on ``participant_id``,
    ``window_start``, ``window_end`` and ``output``. The unit sets must be equal: a unit in one and not the other
    means the wrong inputs or the wrong store. ``within_recorded``: the round predicted more units than are
    explained, and only a unit explained but not predicted refuses (a floor, which reads no input, explained
    against another model's inputs, on the units those inputs cover).

    Raises
    ------
    explain.ExplainRefused
        A unit in one frame and not the other.
    """
    explained = explained[_REPRODUCTION_KEY + ["value"]].astype({"participant_id": "string", "output": "string"})
    recorded = recorded[_REPRODUCTION_KEY + ["value"]].astype({"participant_id": "string", "output": "string"})
    joined = explained.merge(recorded, on=_REPRODUCTION_KEY, how="outer", suffixes=("_explained", "_recorded"),
                             indicator=True)
    only_explained = int((joined["_merge"] == "left_only").sum())
    only_recorded = 0 if within_recorded else int((joined["_merge"] == "right_only").sum())
    if only_explained or only_recorded:
        raise ExplainRefused(
            f"the units explained are not the units the round predicted ({only_explained} prediction(s) explained "
            f"that the round did not make, {only_recorded} it made that are not explained): the inputs or the store "
            "are not the ones the round was scored on")
    both = joined.loc[joined["_merge"] == "both"]
    if both.empty:
        return 0.0
    return float(np.abs(both["value_explained"].to_numpy(dtype="float64")
                        - both["value_recorded"].to_numpy(dtype="float64")).max())


@dataclasses.dataclass
class _Reading:
    """What one piece gave, its arrays let go: its rows, its permutation losses and scorer, its checks."""

    label: str
    part: int | None
    n_units: int
    n_people: int
    importance: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    attributions: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    losses: list[tuple[str, permutation.Losses]] = dataclasses.field(default_factory=list)
    scorer: t.Any = None
    metric: tuple[float, np.ndarray, bool] | None = None
    report: dict | None = None
    baseline: float | None = None
    additivity: float | None = None
    completeness: float | None = None
    reproduction: float | None = None
    shap_expected: dict[str, float] | None = None


def _scored_rows(plan_: ExplainPlan, keys: pd.DataFrame, units: pd.DataFrame, proba: np.ndarray, *,
                 output_kind: str, outputs: list[str], level: str) -> pd.DataFrame:
    """Predictions of a piece's units as the scored rows the lent scorer reads: the fit's predictions frame
    (``fit._predictions_frame``) joined to the units and their labels (``experiment.scored_rows_for_round``), as the
    experiment scores a round."""
    from riseup.models import experiment, fit

    task = plan_.task
    predictions = fit._predictions_frame(plan_.run_id, keys, proba, outputs, list(task.class_names),
                                         task.positive_class)
    rows, _ = experiment.scored_rows_for_round(
        predictions, rung=plan_.kept.kept_id, output_kind=output_kind, outputs=outputs, unmatched_units=units,
        matched_units=None, level=level,
        block_aggregation=plan_.kept.record["decision_rule"].get("block_aggregation") or "mean", fold=0,
        target_kind=task.target_kind)
    return rows


def timing_rows(plan_: ExplainPlan, *, seed: int = 0) -> tuple[Piece, pd.DataFrame] | None:
    """The largest piece, and scored rows of its units with made-up scores: what one call of permutation
    importance's lent scorer reads, for ``riseup.run.explain`` to time before anything runs.

    The units, their keys and their labels are the piece's own, so the rows are as many, over as many people and
    classes, as the run's; each prediction is drawn at random (a probability per class, or a value), seeded by
    ``seed``, so no model is read. Each row is a unit (a sequence network's rows, one per unit too, are as many).
    ``None`` without permutation importance or without labels: nothing is scored.
    """
    if "permutation" not in plan_.methods or not plan_.labelled or not plan_.pieces:
        return None
    from riseup.models import fit

    task = plan_.task
    piece = max(plan_.pieces, key=lambda p: len(p.units))
    units = piece.units.reset_index(drop=True)
    keys = units[_KEY].reset_index(drop=True)
    outputs = fit.output_names(list(task.class_names), task.positive_class)
    rng = np.random.default_rng(int(seed))
    n_classes = len(task.class_names)
    proba = (rng.dirichlet(np.ones(n_classes), size=len(units)) if n_classes else
             rng.normal(size=(len(units), 1)))
    declared = registry.MODELS.get(plan_.model_key).spec.output_kind
    output_kind = str(declared) if declared is not None else ("probability" if n_classes else "regression")
    return piece, _scored_rows(plan_, keys, units, proba, output_kind=output_kind, outputs=outputs, level="unit")


def _read_piece(plan_: ExplainPlan, piece: Piece, loaded: _Loaded, *, sample: tuple[str, ...], score_for,
                output_kind: str, outputs: list[str], progress: bool) -> _Reading:
    """One piece explained with its own model on its own units: the baseline and its reproduction, permutation
    importance over everyone in it, local attributions and block occlusion over its sampled people, each reduced
    to rows."""
    from riseup.models import fit

    task = plan_.task
    class_names, positive = list(task.class_names), task.positive_class
    is_array_model = plan_.kept.record["inputs"].get("kind") == "array"
    is_floor = plan_.model_key in registry.NO_INPUT_MODELS
    array = plan_.inputs_record.get("kind") == "array"
    keys, units = loaded.keys, loaded.units
    label = plan_.label(piece)
    reading = _Reading(label=label, part=piece.part, n_units=int(len(keys)), n_people=int(keys[_PID].nunique()))

    def predict(inputs: t.Any) -> np.ndarray:
        """This piece's units' predictions, by its own model."""
        if is_array_model:
            proba = fit.array_outputs(loaded.model, inputs, output_kind=output_kind)
        elif is_floor:  # reads no column: only the units' keys (the random floor's draw)
            proba = np.asarray(loaded.model.predict(pd.DataFrame(index=range(len(keys))), keys=keys),
                               dtype="float64")
        else:
            proba = np.asarray(loaded.model.predict(inputs, keys=keys), dtype="float64")
        if not np.isfinite(proba).all():
            raise ValueError(f"the model of round {piece.round_id} predicted {int((~np.isfinite(proba)).sum())} "
                             "value(s) that are not finite")
        return proba

    level = "sequence" if plan_.kept.record["inputs"].get("level") == "sequence" else "unit"

    def rows_of(proba: np.ndarray) -> pd.DataFrame:
        return _scored_rows(plan_, keys, units, proba, output_kind=output_kind, outputs=outputs, level=level)

    inputs = loaded.arrays if array else loaded.X
    baseline = predict(inputs)
    if plan_.reproducible:
        recorded_path = paths.join(runs.run_dir(plan_.kept.root, piece.round_id), runs.PREDICTIONS_NAME)
        if paths.exists(recorded_path, plan_.kept.filesystem):
            recorded = runs.read_predictions(plan_.kept.root, piece.round_id, filesystem=plan_.kept.filesystem)
            reading.reproduction = reproduction_error(
                fit._predictions_frame(piece.round_id, keys, baseline, outputs, class_names, positive), recorded,
                within_recorded=plan_.inputs_of is not None)
            if not is_array_model and reading.reproduction > TABLE_REPRODUCTION_TOLERANCE:
                cause = ("its model was written by a second fit of the same rows and seed after the round was "
                         "scored (model_fitted_again), and that fit did not give the model scored"
                         if piece.model_fitted_again else "the inputs are not the ones it was scored on")
                raise ExplainRefused(
                    f"round {piece.round_id}'s model, loaded, predicts its units up to {reading.reproduction:.3g} "
                    f"away from the predictions the round recorded (a table model reproduces them within "
                    f"{TABLE_REPRODUCTION_TOLERANCE:g}): {cause}")

    scorer = None
    if score_for is not None and plan_.labelled:
        scorer = score_for(piece.part if plan_.pooled else None)
        reading.scorer = scorer
        scored = rows_of(baseline)
        reading.report = scorer.report(scored)
        reading.metric = scorer.reading(scored)
        if plan_.pooled and not np.isfinite(reading.metric[0]):
            # The plan refused a round whose people hold one class; this holds the rule on the score itself,
            # whichever methods run (a class the metric compares missing among several, say).
            metric = plan_.scoring.metric if plan_.scoring is not None else "the score"
            raise ExplainRefused(
                f"outer round {piece.part}'s baseline score ({metric}) is undefined on the people it held out (a "
                "class the metric compares missing among them, say): a pooled reading over fewer rounds is "
                "refused, as the experiment refuses a headline over fewer folds")

    if "permutation" in plan_.methods:
        from tqdm.auto import tqdm

        groups = {} if array else input_groups(loaded.table)
        n_columns = 0 if array else int(inputs.shape[1])
        total = _permutation_predictions(plan_.inputs_record.get("kind"), n_columns,
                                         len(inputs.channels) if array else len(groups), plan_.n_repeats)
        bar = tqdm(total=total, desc=f"permutation (round {label})" if plan_.pooled else "permutation",
                   unit="prediction", disable=not progress)

        def score(proba: np.ndarray) -> dict[str, float]:
            """The lent score of these units' predictions, one bar step per prediction of every unit."""
            bar.update(1)
            return scorer(rows_of(proba))

        if array:
            reading.losses.append(("group", permutation.channels(predict, inputs, score=score,
                                                                 n_repeats=plan_.n_repeats, seed=plan_.seed)))
        else:
            reading.losses.append(("input", permutation.single(predict, inputs, score=score,
                                                               n_repeats=plan_.n_repeats, seed=plan_.seed)))
            if groups:
                reading.losses.append(("group", permutation.grouped(predict, inputs, groups, score=score,
                                                                    n_repeats=plan_.n_repeats, seed=plan_.seed)))
        bar.close()
        reading.baseline = float(reading.losses[0][1].baseline) if reading.losses else None
        output = outputs[0] if len(outputs) == 1 else tables.ALL_OUTPUTS
        for kind, losses in reading.losses:
            summary = permutation.summarise(losses, interval=scorer.interval)
            reading.importance.append(summary.assign(
                method="permutation", kind=kind, output=output, statistic="loss_of_score", round=label,
                scale=plan_.scoring.metric, n_people=reading.n_people, n_units=reading.n_units))

    sampled = keys[_PID].astype(str).isin(set(sample)).to_numpy(dtype=bool)
    rows = np.flatnonzero(sampled)
    n_sampled_people = int(keys.loc[sampled, _PID].nunique())
    if {"shap", "linear"} & set(plan_.methods):
        from riseup.models.explain import frames

        method = "shap" if "shap" in plan_.methods else "linear"
        X = loaded.X.iloc[rows].reset_index(drop=True)
        sampled_keys = keys.iloc[rows].reset_index(drop=True)
        if method == "shap":
            found = trees_mod.tree_attributions(loaded.model, X, outputs=outputs)
            raw = trees_mod.raw_output(loaded.model, X, n_outputs=len(outputs))
            reading.shap_expected = {o: float(found.expected[i]) for i, o in enumerate(outputs)}
        else:
            found = linear_mod.linear_attributions(loaded.model, X, outputs=outputs)
            raw = linear_mod.output(loaded.model, X, n_outputs=len(outputs))
        reading.additivity = float(np.abs(found.values.sum(axis=1) + found.expected - raw).max(initial=0.0))
        groups = input_groups(loaded.table)
        reading.importance.append(frames.mean_abs_rows(found, method=method, groups=groups,
                                                       n_people=n_sampled_people, round_=label))
        reading.attributions.append(frames.local_rows(found, sampled_keys, method=method, raw_inputs=X))
        if method == "linear":
            coefficients = linear_mod.coefficients(loaded.model, list(loaded.X.columns), outputs=outputs)
            reading.importance.append(coefficients.assign(
                method="linear", kind="input", statistic="coefficient", round=label,
                scale=tables.COEFFICIENT_SCALE, ci_low=np.nan, ci_high=np.nan, n_people=reading.n_people,
                n_units=reading.n_units))

    if "integrated_gradients" in plan_.methods:
        arrays = _take_arrays(loaded.arrays, rows)
        found = gradients_mod.integrated_gradients(
            loaded.model, arrays, output_kind=output_kind, outputs=outputs, targets=_targets(plan_),
            n_steps=plan_.n_steps, progress=progress)
        reading.completeness = float(found.delta)
        reading.importance.append(gradients_mod.mean_abs_rows(found, arrays, n_people=n_sampled_people,
                                                              round_=label))
        reading.attributions.append(gradients_mod.unit_rows(found, arrays))
        reading.attributions.append(gradients_mod.person_rows(found, arrays, progress=progress))

    if "occlusion" in plan_.methods:
        arrays = _take_arrays(loaded.arrays, rows)
        blocked = occlusion_mod.occlusion(loaded.model, arrays, output_kind=output_kind, outputs=outputs,
                                          targets=_targets(plan_), progress=progress)
        reading.importance.append(occlusion_mod.mean_abs_rows(blocked, arrays, n_people=n_sampled_people,
                                                              round_=label))
        reading.attributions.append(occlusion_mod.unit_rows(blocked, arrays))
    return reading


def _refuse_lacking_rounds(lacking: list[tuple[t.Any, list[str]]], *, what: str) -> None:
    """Refuse pooled keys that lack some round's row, naming the first few and the rounds each lacks."""
    if not lacking:
        return
    shown = "; ".join(f"{key} lacks round(s) {rounds}" for key, rounds in lacking[:_LACKING_SHOWN])
    raise ExplainRefused(f"{len(lacking)} {what} lack a round's row, so their pooled row would be a mean over fewer "
                         f"rounds: {shown}" + (" ..." if len(lacking) > _LACKING_SHOWN else ""))


#: The pooled keys a refusal names before it says how many more there are.
_LACKING_SHOWN: int = 5


def _pooled_importance(readings: list[_Reading], *, pool, metric: str | None) -> list[pd.DataFrame]:
    """The pooled (``round`` ``"all"``) rows: each the mean of its rounds' rows (the module docstring's rule);
    a permutation row's interval is the lent ``pool``'s over the rounds' draws, its people and units the sums.

    Every pooled key holds a row from every round: one lacking a round is refused, never pooled over fewer.

    Raises
    ------
    explain.ExplainRefused
        A key (an attribution's ``mean_abs`` or a coefficient; a permutation input or group) without a row of
        every round, naming it and the rounds it lacks.
    """
    out: list[pd.DataFrame] = []
    base = [c for c in tables.IMPORTANCE_KEY if c != "round"]
    labels = [r.label for r in readings]
    per_round = pd.concat([f for r in readings for f in r.importance], ignore_index=True) \
        if any(r.importance for r in readings) else None
    if per_round is None:
        return out
    attributed = per_round.loc[per_round["method"] != "permutation"]
    if len(attributed):
        held = attributed.groupby(base + ["scale"], sort=False, dropna=False)["round"].agg(
            lambda rounds: set(rounds.astype(str)))
        _refuse_lacking_rounds([(key, [r for r in labels if r not in rounds]) for key, rounds in held.items()
                                if not set(labels) <= rounds], what="attribution or coefficient key(s)")
        mean = attributed.groupby(base + ["scale"], sort=False, dropna=False).agg(
            value=("value", "mean"), n_people=("n_people", "sum"), n_units=("n_units", "sum")).reset_index()
        out.append(mean.assign(round=tables.ROUND_ALL, ci_low=np.nan, ci_high=np.nan))
    if any(r.losses for r in readings):
        named: dict[tuple[str, str], set[str]] = {}
        for reading in readings:
            for kind, losses in reading.losses:
                for name in losses.names:
                    named.setdefault((kind, name), set()).add(reading.label)
        _refuse_lacking_rounds([(key, [r for r in labels if r not in rounds]) for key, rounds in named.items()
                                if not set(labels) <= rounds], what="permutation input(s) or group(s)")
        rows = []
        output = per_round.loc[per_round["method"] == "permutation", "output"].iloc[0]
        for k, (kind, first) in enumerate(readings[0].losses):
            for name in first.names:
                estimates, draws, varies = [], [], []
                for reading in readings:
                    losses = dict(reading.losses)[kind]
                    i = losses.names.index(name)
                    estimates.append(float(losses.point[i].mean()))
                    draws.append(losses.draws[i].mean(axis=0) if losses.draws.shape[-1] else np.empty(0))
                    varies.append(reading.scorer.varies)
                value, low, high = pool(estimates, draws, varies, readings[0].scorer.alpha)
                rows.append({"method": "permutation", "kind": kind, "input": name, "output": output,
                             "statistic": "loss_of_score", "round": tables.ROUND_ALL, "scale": metric,
                             "value": value, "ci_low": low, "ci_high": high,
                             "n_people": sum(r.n_people for r in readings),
                             "n_units": sum(r.n_units for r in readings)})
        out.append(pd.DataFrame(rows))
    return out


def _pooled_metrics(readings: list[_Reading], *, pool) -> dict | None:
    """``metrics.json``: a single piece's score as it reads; a pooled explanation's mean over rounds with
    ``pool``'s interval, each round's own beside it (``rounds``)."""
    if not readings or readings[0].report is None:
        return None
    if len(readings) == 1 and readings[0].part is None:
        return readings[0].report
    estimate, low, high = pool([r.metric[0] for r in readings], [r.metric[1] for r in readings],
                               [r.metric[2] for r in readings], readings[0].scorer.alpha)
    first = readings[0].report
    return {"metric": first["metric"], "level": first["level"], "value": float(estimate),
            "ci_low": None if np.isnan(low) else float(low), "ci_high": None if np.isnan(high) else float(high),
            "n_people": int(sum(r.report["n_people"] for r in readings)),
            "n_units": int(sum(r.report["n_units"] for r in readings)),
            "rounds": {r.label: {k: r.report[k] for k in runs.EXPLAIN_ROUND_FIELDS} for r in readings}}


def _maximum(values: t.Iterable[float | None]) -> float | None:
    found = [float(v) for v in values if v is not None]
    return max(found) if found else None


def _checks(plan_: ExplainPlan, readings: list[_Reading]) -> dict[str, t.Any]:
    """The manifest's ``checks``: the maxima over rounds, permutation's baseline, SHAP's expected values, and each
    round's own where the explanation is pooled."""
    checks: dict[str, t.Any] = {
        "additivity_max_error": _maximum(r.additivity for r in readings),
        "completeness_max_delta": _maximum(r.completeness for r in readings),
        "reproduction_max_error": _maximum(r.reproduction for r in readings),
        "permutation_baseline": (None if any(r.baseline is None for r in readings) or not readings
                                 else float(np.mean([r.baseline for r in readings]))),
        "shap_expected": ({r.label: r.shap_expected for r in readings}
                          if any(r.shap_expected is not None for r in readings) else None),
    }
    if plan_.pooled:
        checks["rounds"] = {r.label: {"additivity_max_error": r.additivity, "completeness_max_delta": r.completeness,
                                      "reproduction_max_error": r.reproduction} for r in readings}
    return checks


def _reproduced(plan_: ExplainPlan, readings: list[_Reading]) -> bool | None:
    """``true`` only where every round's model was compared with its recorded predictions and reproduces them (a
    network within :data:`NETWORK_REPRODUCTION_TOLERANCE`; a table model above its tolerance was refused);
    ``false`` where a compared network does not; ``null`` otherwise: nothing recorded to compare, or a round
    without its recorded predictions, so what was not compared is never said to reproduce."""
    if not plan_.reproducible or not readings:
        return None
    compared = [r.reproduction for r in readings if r.reproduction is not None]
    if any(error > NETWORK_REPRODUCTION_TOLERANCE for error in compared):
        return False
    return True if len(compared) == len(readings) else None


@dataclasses.dataclass(frozen=True)
class _RecordedScorer:
    """What pooling and the manifest read of a piece's lent scorer, as its record keeps it (:func:`_piece_files`)."""

    varies: bool | None
    alpha: float
    greater_is_better: bool


def _piece_files(reading: _Reading, *, output_kind: str | None) -> tuple[dict, pd.DataFrame, pd.DataFrame, t.Any]:
    """One piece's reading as ``models.io.runs.write_explain_piece`` keeps it: its record (every scalar pooling, the
    checks and the manifest read), its importance rows, its attributions, and its permutation losses reduced to what
    pooling reads of them (per input or group, the mean loss over repeats and the mean of each draw's loss over
    repeats: ``_pooled_importance``)."""
    import pyarrow as pa

    importance = (pd.concat([f[tables.IMPORTANCE_COLUMNS] for f in reading.importance], ignore_index=True)
                  .astype(tables.IMPORTANCE_DTYPES) if reading.importance else tables.empty_importance())
    attributions = (pd.concat(reading.attributions, ignore_index=True).astype(tables.ATTRIBUTION_DTYPES)
                    if reading.attributions else tables.empty_attributions())
    kinds, names, estimates, draws = [], [], [], []
    for kind, losses in reading.losses:
        for i, name in enumerate(losses.names):
            kinds.append(kind)
            names.append(str(name))
            estimates.append(float(losses.point[i].mean()))
            draws.append(np.asarray(losses.draws[i].mean(axis=0) if losses.draws.shape[-1] else np.empty(0),
                                    dtype="float64"))
    offsets = np.concatenate([[0], np.cumsum([len(d) for d in draws], dtype="int64")]).astype("int32")
    flat = np.concatenate(draws) if draws else np.empty(0, dtype="float64")
    losses_table = pa.table({
        "kind": pa.array(kinds, pa.string()), "name": pa.array(names, pa.string()),
        "estimate": pa.array(np.asarray(estimates, dtype="float64"), pa.float64()),
        "draws": pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(flat, pa.float64()))})
    scorer = reading.scorer
    record = {
        "label": reading.label, "part": reading.part, "n_units": reading.n_units, "n_people": reading.n_people,
        "output_kind": output_kind, "baseline": reading.baseline, "additivity": reading.additivity,
        "completeness": reading.completeness, "reproduction": reading.reproduction,
        "shap_expected": reading.shap_expected, "report": reading.report,
        "metric": None if reading.metric is None else {
            "estimate": float(reading.metric[0]), "draws": [float(v) for v in np.asarray(reading.metric[1])],
            "varies": bool(reading.metric[2])},
        "scorer": None if scorer is None else {
            "varies": None if scorer.varies is None else bool(scorer.varies), "alpha": float(scorer.alpha),
            "greater_is_better": bool(getattr(scorer, "greater_is_better", True))},
        "losses": [{"kind": kind, "baseline": float(losses.baseline)} for kind, losses in reading.losses],
    }
    return record, importance, attributions, losses_table


def _recorded_reading(record: t.Mapping[str, t.Any], importance: pd.DataFrame, losses_table: t.Any) -> _Reading:
    """A piece's reading rebuilt from what it kept (:func:`_piece_files`): what pooling, the checks and the manifest
    read, each number as it was computed. Its losses hold one repeat, the mean over the repeats, and each draw's
    mean, which pool to the numbers the full losses pool to; its attributions stay on disk."""
    kinds = losses_table.column("kind").to_pylist()
    names = losses_table.column("name").to_pylist()
    estimates = losses_table.column("estimate").to_numpy()
    draws = losses_table.column("draws").combine_chunks()
    lengths = np.diff(draws.offsets.to_numpy())
    n_draws = int(lengths[0]) if len(lengths) else 0
    values = draws.flatten().to_numpy().reshape(len(names), n_draws)
    losses = []
    for item in record["losses"]:
        rows = np.flatnonzero(np.asarray([k == item["kind"] for k in kinds], dtype=bool))
        losses.append((item["kind"], permutation.Losses(
            names=[names[i] for i in rows], point=estimates[rows][:, None], draws=values[rows][:, None, :],
            baseline=float(item["baseline"]))))
    metric = record["metric"]
    scorer = record["scorer"]
    return _Reading(
        label=record["label"], part=record["part"], n_units=int(record["n_units"]), n_people=int(record["n_people"]),
        importance=[importance] if len(importance) else [], losses=losses,
        scorer=None if scorer is None else _RecordedScorer(**scorer),
        metric=None if metric is None else (float(metric["estimate"]), np.asarray(metric["draws"], dtype="float64"),
                                            bool(metric["varies"])),
        report=record["report"], baseline=record["baseline"], additivity=record["additivity"],
        completeness=record["completeness"], reproduction=record["reproduction"],
        shap_expected=record["shap_expected"])


#: The c-ICE draw's stream, beside the people sample's (:func:`sample_people`), so the two draws are independent.
_ICE_STREAM: int = 1


def _effect_predict(loaded: _Loaded, targets: list[int]) -> t.Callable[[pd.DataFrame], np.ndarray]:
    """A piece's table model on some of its units, handed with their index (their position in the piece), at the
    explained outputs' columns: what ``explain.effects`` reads."""

    def predict(frame: pd.DataFrame) -> np.ndarray:
        proba = np.asarray(loaded.model.predict(frame, keys=loaded.keys.loc[frame.index].reset_index(drop=True)),
                           dtype="float64")
        return proba[:, targets]

    return predict


def _second_visit(plan_: ExplainPlan, importance: pd.DataFrame, *, visit: t.Callable[[], t.Iterator],
                  progress: bool) -> tuple[pd.DataFrame, dict | None]:
    """The methods that read the pieces again once the pooled importance exists: ALE (``explain.effects``), its
    rows for ``effects.parquet`` and the manifest's ``effects``; the empty table and ``None`` without it.

    ``visit()`` hands each piece over loaded, one at a time. The first visit chooses the inputs (named, or by the
    pooled permutation losses and the input groups, ``effects.default_inputs``) and collects every piece's values
    of them, from which each input's grid is drawn (``effects.grid``). The second reads each round's model on its
    own part: its local effects reduced to per-bin sums (``effects.round_sums``), and the c-ICE lines of a seeded
    sample of its people (``effects.ice_sample``, ``effects.ice_rows``). A single piece is loaded once.
    """
    if "ale" not in plan_.methods or plan_.ale is None:
        return tables.empty_effects(), None
    from riseup.models import fit

    settings, rule = plan_.ale, plan_.ale["inputs_rule"]
    outputs = fit.output_names(list(plan_.task.class_names), plan_.task.positive_class)
    targets = _targets(plan_)
    chosen: list[str] | None = list(rule["named"]) if rule.get("named") else None
    single = len(plan_.pieces) == 1
    values: list[pd.DataFrame] = []
    held = None
    for _, _, loaded in visit():
        if chosen is None:
            chosen = effects_mod.default_inputs(importance, input_groups(loaded.table), n=int(rule["n"]),
                                                per_group=int(rule["per_group"]))
        values.append(loaded.X[chosen].copy())
        held = loaded if single else None
        del loaded
    grids = {c: effects_mod.grid([v[c] for v in values], n_bins=int(settings["n_bins"]),
                                 min_bin_units=int(settings["min_bin_units"])) for c in chosen}
    del values
    sums: dict[str, dict[int | None, effects_mod.BinSums]] = {c: {} for c in chosen}
    ice: list[pd.DataFrame] = []
    scale = None
    for _, piece, loaded in ([(0, plan_.pieces[0], held)] if single else visit()):
        kind = _output_kind(plan_, loaded.model)
        scale = _EFFECT_SCALE_OF.get(kind)
        if scale is None:
            raise ExplainRefused(f"ALE reads a probability or a value in the target's units, and round "
                                 f"{piece.round_id}'s model outputs {kind}s: explain it without ALE (--methods)")
        predict = _effect_predict(loaded, targets)
        part = piece.part if plan_.pooled else None
        for column, found in effects_mod.round_sums(predict, loaded.X, grids, outputs=outputs,
                                                    progress=progress).items():
            sums[column][part] = found
        rows = effects_mod.ice_sample(loaded.keys, n_people=int(settings["ice_people"]),
                                      seed=[int(settings["seed"]), 0 if part is None else int(part) + 1, _ICE_STREAM])
        ice.append(effects_mod.ice_rows(predict, loaded.X.iloc[rows], loaded.keys.iloc[rows], grids,
                                        outputs=outputs, part=part, scale=scale, progress=progress))
        del loaded
    held = None
    ale = effects_mod.ale_rows(sums, scale=scale)
    return effects_mod.concat_rows([ale.rows, *ice]), {"inputs_rule": dict(rule), "inputs": ale.inputs}


def run(
    plan_: ExplainPlan,
    *,
    score_for: t.Callable[[int | None], t.Any] | None = None,
    pool: t.Callable[..., tuple[float, float, float]] | None = None,
    overwrite: bool = False,
    device: str = "auto",
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    progress: bool = True,
    memory_limit_bytes: int | None = None,
) -> Explanation:
    """Write the explanation :func:`plan` named, or read it back when it is complete.

    The pieces are explained in turn (module docstring, *One piece at a time*): each is loaded, explained by its
    own model on its own units, reduced to rows, written into the run as it completes, and let go; a pooled
    explanation's ``"all"`` rows are then the means over its rounds, read from what the pieces wrote.

    The run marker is taken and a ``running`` manifest written before the first piece. A run stopped or failed
    part-way keeps its finished pieces under a ``stopped`` or ``failed`` manifest, and the same call without
    ``overwrite`` explains only the pieces not finished (module docstring, *The run*). Before the first piece, the
    pieces of the same kept model's unfinished explanations that no call can resume any more (a round fitted again
    since) are removed, each under its own marker and said in one line (:func:`_sweep_orphans`).

    Parameters
    ----------
    plan_ : ExplainPlan
    score_for : callable, optional
        The lent scorer factory: ``score_for(stream)`` returns ``riseup.analysis.importance.ImportanceScorer``
        (scored rows -> ``{"score", "draw_*"}``, greater is better, with ``interval``, ``report``, ``reading``,
        ``varies`` and ``alpha``), its people draws a stream of their own per round (the outer part; ``None`` for
        a single piece). Required with permutation importance; with labels, also what ``metrics.json`` holds.
    pool : callable, optional
        The lent mean over rounds, ``analysis.bootstrap.mean_of_rounds``: required for a pooled explanation that
        scores anything.
    overwrite : bool
        Write a complete explanation again, or an unfinished one from its first piece, rather than read it back or
        resume it. It is discarded only once this call holds the run marker, and what the directory holds then
        decides (``runs.recorded_state``; ``runs.clear_run_dir``): a refusal before that point, or another run
        taking the marker first, leaves it whole.
    device : str
        Where a network computes (its predictions and gradients).
    command : str, optional
        Recorded in the manifest and the run marker.
    byte_budget, force_full_read
        As for every priced read.
    progress : bool
        Show ``tqdm`` bars over the pieces, permutation importance's scored predictions, the integrated gradients'
        batches, the people mapped, occlusion's blocks, and ALE's and c-ICE's inputs.
    memory_limit_bytes : int, optional
        A network's arrays' ceiling for one piece (``models.data.arrays.assemble``); its default by default.

    Raises
    ------
    ValueError
        Permutation importance without a scorer, a pooled score without its pool; predictions that are not finite.
    explain.ExplainRefused
        A round's predictions that do not reproduce (a table model) or another unit set; a pooled reading with a
        round whose baseline score is undefined, whichever methods run (the plan refuses the case it can see, a
        round whose people hold one class).
    kept.KeptRefused, artifacts.UntrustedModel
        As ``models.apply.run``.
    models.data.arrays.MemoryLimitExceeded
        A network's arrays for one piece above ``memory_limit_bytes`` (``models.data.memory.MEMORY_LIMIT_BYTES`` by
        default; ``--memory-limit-gib`` on ``riseup.run.explain``): a ``MemoryError``, said as a refusal. The plan
        priced every piece against the limit it was given (:func:`_price_arrays`); this is the backstop, for a run
        given a lower one.
    run_marker.RunInProgress
        Another process is writing this explanation (exit 4).
    """
    root, filesystem = plan_.root, plan_.filesystem
    if runs.run_state(plan_.directory, filesystem=filesystem) == "complete" and not overwrite:
        sweep_pieces(plan_)
        return _read_back(plan_)
    if "permutation" in plan_.methods and score_for is None:
        raise ValueError("permutation importance needs the lent scorer (riseup.analysis.importance)")
    if plan_.pooled and score_for is not None and plan_.labelled and pool is None:
        raise ValueError("a pooled explanation's score is the mean over its rounds: it needs the lent pool "
                         "(riseup.analysis.bootstrap.mean_of_rounds)")
    from tqdm.auto import tqdm

    from riseup.models import fit

    started = time.perf_counter()
    task = plan_.task
    outputs = fit.output_names(list(task.class_names), task.positive_class)
    labels = [plan_.label(piece) for piece in plan_.pieces]
    loading = dict(device=device, byte_budget=byte_budget, force_full_read=force_full_read, progress=progress,
                   memory_limit_bytes=memory_limit_bytes)
    paths.mkdir(plan_.directory, filesystem)
    with run_marker.hold(plan_.directory, command=command or "explain", filesystem=filesystem):
        # Read again under the marker, which no other run can now hold: one completed meanwhile is read back.
        state = runs.recorded_state(plan_.directory, filesystem=filesystem)
        if state == "complete" and not overwrite:
            if runs.explain_pieces_left(root, plan_.run_id, filesystem=filesystem):
                _drop_pieces(plan_)  # left by a process that died after its complete manifest
            return _read_back(plan_)
        _sweep_orphans(plan_)
        here = _made_here(plan_, device)
        done: set[str] = set()
        if state == "resumable" and not overwrite:
            done = set(runs.explain_pieces_done(root, plan_.run_id, filesystem=filesystem)) & set(labels)
            for label in (label for label in labels if label in done):
                # Each piece says what it was made under: attempts under other versions may have made them.
                drift = _piece_drift(runs.read_explain_piece_record(root, plan_.run_id, label,
                                                                    filesystem=filesystem), here)
                if drift:
                    what = f"outer round {label}'s reading" if plan_.pooled else "its reading"
                    warnings.warn(f"{what}, finished by an earlier attempt at this explanation, is reused as it is, "
                                  f"and was made under other versions than this process's ({'; '.join(drift)}); "
                                  "a fresh run (--overwrite) may give other numbers", runs.VersionDrift,
                                  stacklevel=2)
        else:
            # An overwrite, or no manifest: at most what a clear killed midway left; the clear is finished.
            runs.clear_run_dir(plan_.directory, filesystem=filesystem)
        first = next((label for label in labels if label in done), None)
        output_kind: str | None = None if first is None else runs.read_explain_piece(
            root, plan_.run_id, first, filesystem=filesystem)[0]["output_kind"]
        manifest = runs.start_manifest(
            spec=plan_.spec, command=command, data_root=str(root),
            source={"kept": plan_.kept.reference, "kept_id": plan_.kept.kept_id, "round": plan_.kept.round_id,
                    "root": str(plan_.kept.root), "rung": plan_.kept.rung,
                    "inputs_of": None if plan_.inputs_of is None else plan_.inputs_of.reference,
                    "control": plan_.control},
            model=plan_.model_key, task=task.to_dict(), output_kind=output_kind, outputs=outputs,
            subset=plan_.subset, in_sample=bool(plan_.in_sample), in_sample_reason=plan_.in_sample_reason,
            explanandum=plan_.explanandum, control=plan_.control, reproduced=None,
            pieces=[{**record, "reproduction_max_error": None} for record in plan_.pieces_record()],
            sample=plan_.sample_record(), effects=None,
            methods=list(plan_.methods), scoring=None if plan_.scoring is None else {
                # Which way the lent metric is better: the scorer's, said once the first piece is scored.
                **plan_.scoring.record(), "source": plan_.scoring.source, "greater_is_better": None},
            domain=dict(plan_.domain), same_cohort=plan_.same_cohort, contract=CONTRACT)
        runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
        status, exit_code = "failed", 1
        finished: dict[str, t.Any] = {}
        try:
            todo = [i for i, label in enumerate(labels) if label not in done]
            for i in tqdm(todo, desc="rounds explained", unit="round", disable=not progress or len(labels) < 2):
                piece = plan_.pieces[i]
                loaded = _load(plan_, piece, device=device, byte_budget=byte_budget,
                               force_full_read=force_full_read, memory_limit_bytes=memory_limit_bytes)
                output_kind = output_kind or _output_kind(plan_, loaded.model)
                reading = _read_piece(plan_, piece, loaded, sample=plan_.sample[i], score_for=score_for,
                                      output_kind=output_kind, outputs=outputs, progress=progress)
                del loaded
                record, importance_rows, attribution_rows, losses = _piece_files(reading, output_kind=output_kind)
                del reading
                record.update(here)
                runs.write_explain_piece(root, plan_.run_id, labels[i], record=record, importance=importance_rows,
                                         attributions=attribution_rows, losses=losses, filesystem=filesystem)
                del record, importance_rows, attribution_rows, losses
            # Every number pooled is read from what the pieces wrote, whichever run wrote them.
            kept_pieces = [runs.read_explain_piece(root, plan_.run_id, label, filesystem=filesystem)
                           for label in labels]
            readings = [_recorded_reading(*kept) for kept in kept_pieces]
            made = {label: {field: kept[0].get(field) for field in PIECE_VERSION_FIELDS}
                    for label, kept in zip(labels, kept_pieces)}
            del kept_pieces
            notes = list(plan_.notes)
            if "integrated_gradients" in plan_.methods:
                notes.append("a masked slot (no measurement, a gap day) gets no attribution: its cells are NaN and "
                             "the figures blank them")
            if "linear" in plan_.methods and plan_.pooled:
                notes.append("each pooled coefficient is the mean of the outer rounds' models' coefficients")
            if "occlusion" in plan_.methods:
                notes.append("occlusion marks each block missing through the mask, as a gap is: a channel removed "
                             "alone shows the network an input it met only as often as that channel went missing "
                             "alone in training")
            if "ale" in plan_.methods:
                notes.append("ALE reads each round's model only across a bin around each unit's own value; a c-ICE "
                             "line reads it on combinations of values no one may have")
            parts = [f for r in readings for f in r.importance]
            if plan_.pooled:
                parts += _pooled_importance(readings, pool=pool,
                                            metric=None if plan_.scoring is None else plan_.scoring.metric)
            importance = (pd.concat([p[tables.IMPORTANCE_COLUMNS] for p in parts], ignore_index=True)
                          .astype(tables.IMPORTANCE_DTYPES) if parts else tables.empty_importance())
            metrics = _pooled_metrics(readings, pool=pool)
            checks = _checks(plan_, readings)
            reproduced = _reproduced(plan_, readings)
            effects, effects_record = _second_visit(
                plan_, importance, visit=lambda: _visit(plan_, desc="rounds read again", **loading),
                progress=progress)
            tables.assert_importance(importance)
            tables.assert_effects(effects)
            scorer = readings[0].scorer if readings else None
            manifest.update(
                output_kind=output_kind, reproduced=reproduced, effects=effects_record,
                pieces=[{**record, "reproduction_max_error": reading.reproduction}
                        for record, reading in zip(plan_.pieces_record(), readings)])
            if manifest["scoring"] is not None:
                manifest["scoring"]["greater_is_better"] = bool(getattr(scorer, "greater_is_better", True))
            if any(versions != here for versions in made.values()):
                # Some pieces were made by an earlier attempt under other versions: which, under what.
                manifest["piece_versions"] = made
            runs.write_importance(root, plan_.run_id, importance, filesystem=filesystem)
            n_attribution_rows = runs.write_attributions_from_pieces(root, plan_.run_id, labels,
                                                                     filesystem=filesystem)
            runs.write_effects(root, plan_.run_id, effects, filesystem=filesystem)
            runs.write_explain_metrics(root, plan_.run_id, metrics, filesystem=filesystem)
            finished = dict(n_units=int(sum(r.n_units for r in readings)),
                            n_participants=int(sum(r.n_people for r in readings)),
                            n_importance_rows=int(len(importance)), n_attribution_rows=int(n_attribution_rows),
                            checks=checks, notes=notes)
            status, exit_code = "complete", 0
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            manifest = runs.finish_manifest(manifest, status=status, exit_code=exit_code,
                                            seconds=time.perf_counter() - started, **finished)
            runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
        _drop_pieces(plan_)
    return Explanation(run_id=plan_.run_id, directory=str(plan_.directory), state="explained", importance=importance,
                       metrics=metrics, manifest=manifest, plan=plan_, effects=effects)


def explain(root: paths.StorePath, kept: t.Any, *, score_for: t.Any = None, pool: t.Any = None,
            overwrite: bool = False, device: str = "auto", command: str | None = None,
            **planning: t.Any) -> Explanation:
    """Explain a kept model: :func:`plan` (with ``planning``'s keywords), then :func:`run`."""
    planned = plan(root, kept, **planning)
    return run(planned, score_for=score_for, pool=pool, overwrite=overwrite, device=device, command=command,
               byte_budget=planning.get("byte_budget"), force_full_read=planning.get("force_full_read", False),
               memory_limit_bytes=planning.get("memory_limit_bytes"))
