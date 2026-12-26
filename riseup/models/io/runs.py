"""THE run store -- ``<root>/runs/``: the run tree of fit rounds, and the flat pre-training and prediction runs.

A run directory is to modelling what a canonical table is to preprocessing: the thing other
code reads instead of importing the code that made it.
``models`` produces exactly two things -- a fitted artifact and a run directory
of outputs -- and this module owns the second's *record* and its *tables*.
Checkpoints and logs are written into the same directory by
``train/checkpoint.py`` and ``train/logging/local.py``; the artifact by
``io/artifacts.py``. No scientific metric is computed here; that is
``analysis``'s job, and the separation is what lets one implementation of
"compare N runs" serve the dummy baseline, gradient boosting and a fine-tuned
foundation model alike.

The run tree (fit rounds)
-------------------------

Every **fit round** -- one model fitted once on some people -- lives at four
levels below ``runs/``, each directory a readable label plus its level's hash::

    <root>/runs/
      task-<labelling>-<h16>/              the data: what is learned, on which people
        task.json
        learner-<model>-<h16>/             a registered model and its inputs
          learner.json
          searches/search-<h16>.json       one record per search and outer round (write_search)
          kept/                            the kept-model pointers (models/kept.py)
          setting-<h16>/                   the resolved hyperparameters
            setting.json
            round-[o<k>-]<role>-<h16>/     one fit: role select | inner | refit | final | describe | stream
              manifest.json                what was fitted on what, the parts it scored, the ledger
              select_predictions.parquet   the part the round is chosen on (select, inner)
              predictions.parquet          the part it is evaluated on
              _RUNNING.json                held while the round is fitted (io/run_marker)
              metrics.json                 its scores on its selection data, one entry per scoring (select, inner, stream)
              history.parquet  tensorboard/  wandb/   what its fit reported (train/logging/recording.py)
              model/  kept.json            a kept round's model and its record of purpose (models/kept.py)
              plots/                       figure data, by plot_path's rule (nothing writes it yet)

**Where each field is hashed** -- :data:`FIELD_LEVELS` places every field of
:class:`RunSpec` at exactly one level:

- **task**: the kind (``verb``), the cohort, the task (the task spec, the
  split's name and fingerprints, the label file's version, the units hash),
  ``labelling_id``, ``split_id``, the canonical build, and pre-training's
  ``data``;
- **learner**: the model's key, its inputs (resolved sources with each store's
  configuration, or channels), the weighting, the input level, the permutation,
  pre-training's objective;
- **setting**: the model's resolved parameters, the optimiser, the scheduler,
  the run length, the gradient clip;
- **round**: the fit only -- its role, the fingerprints of the people it is
  fitted on and (``select``/``inner`` rounds, always) chosen on, the seed, the
  target and level when the fit reads them, a refit's iteration count, the
  normalisation. **The parts a round scores are outputs**, listed in its
  manifest and hashed nowhere.

So the protocol's name is in no level (a round reached by two protocols is one
round), rung names and file paths are in no level, and a change moves its own
level and what lies below it, never a level above. Experiments are
records under ``analysis/`` that point at the rounds they read, never a level.
The per-level JSON files are views of the hashed content, never the source of
truth: the round's manifest is.

A round's id is its path below ``runs/`` (:func:`round_id`; ``schema.ROUND_ID_PATTERN``),
and :func:`run_dir` addresses it as it addresses a flat id. ``o<k>`` is the
outer round's label, readable and not hashed.

The flat runs
-------------

``runs/pretrain-<h16>/`` and ``runs/predict-<h16>/`` (the embedding runs of
``models/foundation`` among them) stay flat, as does ``runs/apply-<h16>/``,
a kept model applied to a root (``models/apply.py``; its ``scored_rows.parquet``,
:func:`write_scored_rows`, where the root holds labels), and ``runs/explain-<h16>/``,
a kept model explained on some people (``models/explain/explanations.py``):
its ``importance.parquet``, ``attributions.parquet`` and ``effects.parquet``
(:func:`write_importance`, :func:`write_attributions`, :func:`write_effects`,
gated by ``models.explain.tables``) and its ``metrics.json``, the model's score on
those people, with each round's beside it when the explanation is pooled over
rounds (:func:`write_explain_metrics`)::

    <root>/runs/<run_id>/
        manifest.json        what ran: the spec, the configs, split, normalisation,
                             build, code version, ledger, status
        predictions.parquet  per (participant_id, window_start, window_end, output)
        embeddings/          part-00000.parquet ... -- a frozen embedder's vectors,
                             one row per window (output_kind "embedding"; models/foundation)
        scores.parquet       per (participant_id, date, output) -- the online task
        scalars.jsonl        the scalar record        tensorboard/   event files
        checkpoints/         latest.pt (the last weights)  best.pt  step_*.pt
        model.safetensors    the artifact's weights -- best.pt's when the run
                             validated -- and spec.json, its input spec
        _RUNNING.json        held while the run is live (io/run_marker)

🛑 **Everything in ``runs/`` is individual-level data**. Predictions,
scores and checkpoints stay inside the governed perimeter; only ``analysis/``
output is a candidate for leaving it, and then only through an explicit export
step that holds every stratum to the floor the dataset declares.

Two refusals at the store's edge
--------------------------------

- **A bucket root needs its filesystem.** ``pathlib.Path("gs://b/k")`` is the
  relative local path ``gs:/b/k``, so a store handed a bucket URI with no
  ``filesystem=`` would write a directory named ``gs:`` on the machine's own
  disk and report success: individual-level data outside the bucket.
  Every function here that reads, writes or lists calls
  ``paths.location`` on its path first, which refuses that URI, as every
  preprocessing store does. ``tests/models/io/test_store_guards.py`` holds
  every such function, here and in ``io/artifacts.py``, to it.
- **A row names the run it is written into.** ``run_id`` is the directory and
  a column of every predictions and scores row; the table gate checks the
  column's form, which another run's well-formed id passes, and ``analysis``
  attributes rows by the column. A writer refuses rows naming another run
  (:func:`_check_rows`).

The run id
----------

A flat id is ``<verb>-<16 hex characters>``, the hash over the run *spec* --
what the run is, not how it ran. :class:`RunSpec` is the field list, and every
one of its fields that is not ``None`` is hashed (so an optional field can be
added without re-identifying a run: :class:`RunSpec`). A round's id is the same
idea taken level by level (:func:`level_hashes`). Two consequences worth stating here:

- **Resuming is not a separate mode.** The same spec produces the same id, so
  running it twice addresses the same directory. What happens then is
  :func:`run_state`: a complete run is refused rather than silently redone (a
  complete round is skipped), a crashed or stopped one is resumed, a live one
  is a conflict.
- **A timestamp would not do.** Two identical runs would get different ids and
  nothing could tell they were the same, which is exactly the question a
  comparison needs answered before it will compare anything.

Where this deviates from the preprocessing runners, and why
------------------------------------------------------------

Their run marker is ``<root>/_RUNNING.json`` -- *one run writes a dataset at a
time* -- because two preprocessing runs writing one canonical store would
corrupt it. 🛑 **That does not transfer.** Two model runs write two different
directories and cannot collide, and a dataset-level lock would serialise a
hyperparameter sweep for no reason. So the marker moves down, into the run
directory -- **one marker per round** in the tree, since two experiments may
write one learner -- keeping the same JSON shape, the same host and
PID, and the same exit codes. Liveness is the marker's to answer
(``run_marker.marker_state``), never a PID the manifest carries: on a bucket
root two machines share one run store, and only the marker knows which host
wrote it. What the dataset-level marker protects -- the canonical tables -- a
model run only reads.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import functools
import hashlib
import importlib.metadata
import io
import json
import os
import re
import secrets
import socket
import sys
import time
import typing as t
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from riseup.models import schema
from riseup.models.io import artifacts
from riseup.preprocessing import build_settings
from riseup.preprocessing.io import paths, run_marker
from riseup.preprocessing.io.processes import peak_rss_bytes  # the one definition, below models: re-exported

RUNS_DIRNAME: str = paths.RUNS_DIRNAME
MANIFEST_NAME = "manifest.json"

#: Table filenames. Declared and specific -- a new kind of output gets
#: its own file and its own gate, never a new nullable column on an existing one.
PREDICTIONS_NAME = "predictions.parquet"
SCORES_NAME = "scores.parquet"

#: A round's predictions of the part it is **chosen on** (its selection data:
#: the select part, or an inner round's), beside ``predictions.parquet``, the
#: part it is evaluated on. The same contract; a separate file so the scored
#: part's table never holds a row of another part. What a round's selection
#: score and a tuned threshold are computed from.
SELECT_PREDICTIONS_NAME = "select_predictions.parquet"

#: An application's predictions joined to the target root's labels (``models.apply``; the
#: scored-rows contract, ``models.schema.SCORED_ROW_COLUMNS``), beside its ``predictions.parquet``,
#: written only where the target root holds the kept task's label file.
SCORED_ROWS_NAME = "scored_rows.parquet"

#: An explanation run's tables (``models.explain.explanations``), each with its gate in
#: ``models.explain.tables``: how much the model relies on each input or group over everyone explained, each
#: unit's local attributions, and how the prediction moves with an input (feature effects).
IMPORTANCE_NAME = "importance.parquet"
ATTRIBUTIONS_NAME = "attributions.parquet"
EFFECTS_NAME = "effects.parquet"
#: The attribution columns dictionary-encoded in ``attributions.parquet`` (``models.explain.tables.ATTRIBUTION_COLUMNS``):
#: the words, the windows and the positions, a few distinct values each repeated on many rows. The two value columns
#: (``value``, ``input_value``) are written plain: numbers that rarely repeat, on which a dictionary costs more than
#: it saves (as on the embeddings' columns, :func:`write_embeddings_part`). How the bytes are laid out, never what
#: they say: a file written either way reads as the same frame.
ATTRIBUTION_DICTIONARY_COLUMNS: tuple[str, ...] = ("method", "participant_id", "window_start", "window_end", "output",
                                                   "input", "axis", "position", "n_observed")
#: The columns whose every change starts a new row group in a gathered ``attributions.parquet``
#: (:func:`write_attributions_from_pieces`): a piece's rows come method by method, axis by axis, so each row group
#: holds one method, axis and output, and a figure's slice (:func:`read_attributions` with those filters) reads only
#: its own row groups. Layout only: the rows, their order and their values are the table's.
ATTRIBUTION_ROW_GROUP_COLUMNS: tuple[str, ...] = ("method", "axis", "output")
#: What :func:`attribution_index` keeps of ``attributions.parquet``: which methods, axes, outputs, inputs and people
#: its rows hold (``items``), and each unit's window (``units``); never a value.
ATTRIBUTION_INDEX_COLUMNS: tuple[str, ...] = ("method", "axis", "output", "input", "participant_id")
ATTRIBUTION_UNIT_COLUMNS: tuple[str, ...] = ("participant_id", "window_start", "window_end")
#: How many rows of ``attributions.parquet`` :func:`attribution_index` reads at a time: it holds one batch and the
#: distinct values found so far, never the index's columns whole, whatever the size of the file or its row groups.
ATTRIBUTION_INDEX_BATCH_ROWS: int = 65_536
#: An unfinished explanation's pieces (:func:`write_explain_piece`): ``pieces/<round>/``, one directory per piece
#: explained, its record (:data:`EXPLAIN_PIECE_NAME`, written last) and its rows. Deleted once the run is complete.
EXPLAIN_PIECES_DIRNAME = "pieces"
EXPLAIN_PIECE_NAME = "piece.json"
#: A piece's permutation losses: per input or group, the estimate and its draws (:func:`write_explain_piece`).
EXPLAIN_LOSSES_NAME = "losses.parquet"

#: A pre-training run's scalar record, one JSON object per line beside its
#: ``tensorboard/`` (:data:`TENSORBOARD_DIRNAME`), written by ``train/logging/local.py``.
SCALARS_NAME = "scalars.jsonl"

#: A rung's trials in one outer round, as ``models.fit`` returns them and the
#: experiment record keeps them in its ``runs`` entries: one row per (trial,
#: inner round) -- the candidate setting as JSON, its score on that round's
#: selection data (null without a search), the iteration count early stopping
#: kept (``None`` without it), the seconds the round's fit took, and the round
#: directory (its path below ``runs/``) that holds the fit. Built in memory;
#: leaderboard (a) is read from the search records instead (:func:`write_search`,
#: ``analysis.leaderboard.trials_table``).
TRIALS_COLUMNS: tuple[str, ...] = ("trial", "inner_round", "params", "score", "chosen_iteration", "seconds",
                                   "round")
TRIALS_DTYPES: dict[str, str] = {"trial": "int64", "inner_round": "int64", "params": "string",
                                 "score": "float64", "chosen_iteration": "Int64", "seconds": "float64",
                                 "round": "string"}

# --- the run tree -------------------------------------------------------------

#: The four levels of the run tree, in order.
LEVELS: tuple[str, ...] = ("task", "learner", "setting", "round")

#: A round's roles: ``select`` (fitted on the fit
#: parts, chosen on the select part), ``inner`` (an inner round of ``inner:
#: "cv"``), ``refit`` (the chosen setting on the fit and select parts, scoring
#: the evaluate part), ``final`` (``nested_cv``'s model on every part),
#: ``describe`` (the descriptive mode's one round) and ``stream`` (a novelty
#: detector's round: one setting scoring every ``pretrain_held_out`` person on their own past).
ROLES: tuple[str, ...] = schema.ROUND_ROLES

#: The roles whose rounds may hold :data:`SELECT_PREDICTIONS_NAME` (``models.fit.fit_round`` writes it from a fit's
#: selection predictions): ``select`` and ``inner`` (the part they are chosen on), ``final`` (the outer rounds'
#: selection predictions, pooled) and ``refit`` (a clustering refit's, on its select part). A ``describe`` round
#: predicts its people only, and a ``stream`` round writes score tables instead. Measured on real rounds by
#: ``tests/models/io/test_run_path_length.py``.
SELECT_PREDICTION_ROLES: tuple[str, ...] = ("select", "inner", "refit", "final")

#: A novelty detector's round, which holds its score tables in parts (:data:`SCORE_TABLES`, :func:`write_score_part`)
#: and no predictions table (``models.novelty.experiment.ROLE`` is an alias).
STREAM_ROLE: str = "stream"

#: The level each :class:`RunSpec` field is hashed at -- every field at exactly
#: one (``level`` sits at the learner: it is the **input** level, ``unit``
#: or ``sequence:<gap>``; the task's level is inside ``task``). ``model``
#: sits at the learner, where its ``key`` is hashed; its parameters are
#: lowered to the setting (:func:`level_contents`).
FIELD_LEVELS: dict[str, str] = {
    "verb": "task",
    "cohort": "task",
    "task": "task",
    "labelling_id": "task",
    "split_id": "task",
    "canonical_build_id": "task",
    "unfinished_build_id": "task",
    "data": "task",
    "model": "learner",
    "inputs": "learner",
    "feature_config": "learner",
    "source": "learner",
    "weighting": "learner",
    "level": "learner",
    "permute_targets": "learner",
    "permute_within": "learner",
    "permute_scheme": "learner",
    "objective": "learner",
    "optimiser": "setting",
    "scheduler": "setting",
    "max_steps": "setting",
    "grad_clip": "setting",
    "role": "round",
    "folds": "round",
    "inner": "round",
    "refit": "round",
    "seed": "round",
    "selection": "round",
    "normalisation": "round",
}

#: Each level's file: the hashed content plus readable labels, a view of the
#: directory's identity (never the source of truth).
LEVEL_FILES: dict[str, str] = {"task": "task.json", "learner": "learner.json", "setting": "setting.json"}

#: Names under the tree: the search records (:func:`write_search`) and the
#: kept-model pointers under a learner; a round's selection metrics
#: (:func:`write_metrics`), the history and event files its fit reported and
#: its W&B run (``train/logging/recording.py``), figure data (:func:`plot_path`),
#: a kept round's model and record of purpose (``models/kept.py``) and an array
#: fit's checkpoints, removed when its round completes. :data:`RESERVED_NAMES`
#: holds the ones no step writes yet: none (``plots/`` has its path rule,
#: :func:`plot_path`, and nothing writes there yet).
SEARCHES_DIRNAME = "searches"
KEPT_DIRNAME = "kept"
METRICS_NAME = "metrics.json"
HISTORY_NAME = "history.parquet"
KEPT_NAME = "kept.json"
MODEL_DIRNAME = "model"
PLOTS_DIRNAME = "plots"
TENSORBOARD_DIRNAME = "tensorboard"
#: The host name a TensorBoard event file under ``runs/`` carries (:func:`event_file_name`) and W&B records
#: (``train/logging/wandb_sink.NEUTRAL_HOST``, an alias) instead of the machine's: a constant, so no machine is named.
NEUTRAL_HOST: str = "riseup"
#: How many random hexadecimal characters end an event file's name (:func:`event_file_name`).
EVENT_TOKEN_CHARS: int = 8
WANDB_DIRNAME = "wandb"
CHECKPOINTS_DIRNAME = "checkpoints"
RESERVED_NAMES: tuple[str, ...] = ()

#: The embeddings table is written in parts, one per batch of windows, so a
#: cohort-scale embedding run holds one batch in memory and resumes at the part
#: it died on. Part ``k`` is ``part-<k:05d>.parquet``; the run's manifest says
#: how many parts a complete run has, so a directory missing one is never read
#: as a smaller table.
EMBEDDINGS_DIRNAME = "embeddings"
#: An embedding run whose embedder declares a fitted input step (``foundation.base.Embedder.FITTED_INPUT``) keeps the
#: statistics it embedded every window with beside its parts: they decide its vectors, so they live and die with it.
STANDARDISATION_FILENAME = "standardisation.parquet"
EMBEDDING_PART_PATTERN = re.compile(r"^part-(\d{5})\.parquet$")

#: Statuses a manifest may carry. ``running`` is written before the first
#: destructive step, so a crash leaves it behind and is distinguishable from a
#: clean finish; ``stopped`` is a SIGTERM (exit 143), resumable like a crash.
STATUSES: tuple[str, ...] = ("running", "complete", "stopped", "failed")

#: What :func:`run_state` returns.
STATES: tuple[str, ...] = ("absent", "complete", "running", "resumable")

#: The manifest field of a round whose fit failed as a **trial** (``models.search.TrialFailed``: a model that
#: diverged, more clusters than keys): the reason, beside status ``failed``. A settled outcome, as a failed trial
#: of a search record is: read by :func:`failed_trial`, never fitted again but under ``--overwrite``.
TRIAL_FAILED_FIELD: str = "trial_failed"


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


# --- the spec and the id -----------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """What a run *is*, as opposed to how it ran. Every field is hashed.

    A field that would make two otherwise-identical runs produce different
    numbers belongs here; a field that only affects throughput belongs in the
    manifest (so ``batch_size`` is kept out, and so is ``code_version``: a
    changed commit that computes the same numbers is the same run).

    🛑 **Adding a field.** :meth:`payload` leaves out every top-level field
    whose value is ``None``, so a new field changes no existing id **provided**
    it defaults to ``None`` and ``None`` means *the behaviour before the field
    existed*. A field whose natural default is anything else re-identifies
    every run, and should be argued for as such.
    Only the top level: inside ``model``, ``objective`` and the other parameter
    dicts an explicit ``None`` and an absent key can mean different things (an
    absent parameter takes the builder's default), so they are hashed as given.

    Attributes
    ----------
    verb : str
        One of ``schema.VERBS``; also the id's prefix.
    model : dict
        The registry key and **only the parameters that model consumes**
        (``registry.Entry.params``), so a flag a model ignores cannot change
        its identity.
    objective, optimiser, scheduler : dict
        The registry key and its parameters. Empty where the verb has none
        (``predict`` has no optimiser).
    max_steps : int or None
        The run length, and the horizon of a cosine schedule.
    grad_clip : float or None
        Changes every update it clips.
    seed : int
        Seeds per configuration are in the manifest.
    data : dict
        The window shape: epoch length, channels in order and their transforms,
        window length, step, gap budget, session rule, target spans, and the
        shard bound.
    normalisation : dict
        The slug and the shards the statistics were fitted over -- the inputs
        that decide the statistics, not the statistics.
    split_id : str
        ``outcomes.splits.split_id`` -- a hash of the split **rule**, so a cohort
        that gains participants under the ``hash`` strategy keeps its id; or,
        for a frozen split, ``outcomes.splits.frozen_split_id`` -- its name, frozen
        membership and filter. The realised membership hash is in the manifest.
    cohort : str
        The cohort's *identity*, not its path -- the declared acronym
        (:func:`require_cohort`, which refuses a root declaring none; the
        default ``"unknown"`` is only what an old record may hold). A bucket URI and a local directory may hold the same
        cohort, and a run that read one is comparable with a run that read the
        other.
    labelling_id : str or None
        ``labels.labelling_id``: the label file's ``label_source_version``
        together with the states kept, so two selections of one file are two
        ids. ``None`` for a run that reads no labels (pre-training).
    canonical_build_id : str or None
        Which build of the canonical tables was read, when that build had
        recorded itself as finished; ``None`` is *unknown*, never *out of date*.
    unfinished_build_id : str or None
        Which build was read when it had **not** recorded itself as finished
        (its tables whole, its record left open: ``canonical.epochs_await_build``),
        beside a ``None`` ``canonical_build_id``; ``None`` otherwise, so a run
        on a finished build, or on a store with no build record, keeps its id
        (:func:`read_build`). Hashed at the task level with the build, so the
        same rounds read from two such builds are two rounds.
    feature_config : str or None
        The ``features/<slug>/`` read, where one was.
    source : dict
        ``predict`` only: the run whose artifact was scored, the split it was
        scored on, and which checkpoint. Empty otherwise.
    selection : dict or None
        How validation chose the shipped weights and when the run may stop:
        ``val_every``, the resolved ``val_shards``, ``val_windows_per_participant``,
        ``patience``, ``min_delta`` and how ``val/loss`` aggregates. In the hash
        because the artifact is the best-validation weights, so these change
        what a run produces. ``None`` when there
        is no validation, and for ``predict``.
    task : dict or None
        ``fit`` only, the task level's content beside ``cohort``,
        ``labelling_id``, ``split_id`` and ``canonical_build_id``: the task
        spec (``TaskSpec.to_dict``, which names the labelling and the split)
        with its hash, the ``units_hash`` of the units the round was drawn
        from -- always the **unmatched** units, since the matched reading is
        a way of scoring the same predictions (``models/fit.py``) -- the label
        file's ``label_source_version`` and the split's fingerprints
        (``models.fit.task_content``).
    folds : dict or None
        ``fit`` only, a round's people: ``{"fit": <fingerprint>}`` and, for a
        ``select`` or ``inner`` round, ``"select": <fingerprint>`` -- the
        people it is fitted on and the people it is chosen on
        (:func:`people_fingerprint`), always for a round that has selection
        data. The parts a round **scores** are outputs, in its manifest
        and in no hash.
    role : str or None
        ``fit`` only: the round's role, one of :data:`ROLES`.
    weighting : str or None
        ``fit`` only: ``"per_person"`` or ``"none"``.
    level : str or None
        ``fit`` only: the input level, ``"unit"`` or ``"sequence"``, and for a
        sequence model the gap budget its sequences were cut with
        (``"sequence:7"``); a clustering rung's ``"key:<pool>"``
        (``models.data.tabular.POOLS``) and a novelty rung's ``"stream"``.
        Hashed at the learner; the task's level
        (participant, session, occasion) is inside ``task``.
    inputs : list or None
        ``fit`` only: what the model read -- per table source its text and the
        configuration of the store it read, or an array model's channels -- so
        a rebuilt feature store is a new run.
    inner : list or None
        Reserved at the round level. In the run tree every inner round is a
        round of its own (role ``inner``), so this is ``None`` on every round;
        it stays a field, placed by :data:`FIELD_LEVELS` like every other.
    refit : dict or None
        ``fit`` only, a ``refit`` or ``final`` round: ``{"iterations": n}``
        when it runs for an iteration count chosen on selection data (a
        select round's early stopping; the median over inner rounds). ``None``
        for a round that is no refit, and for a refit at the setting's own
        count.
    permute_targets : str or None
        ``fit`` only: ``"persons"`` when the run is a permutation control,
        fitted and scored on each person's class permuted within their outer
        fold or task set,
        drawn with ``seed``. ``None``: the real targets, the
        behaviour before the field, so a twin never shares a fit run with its
        original.
    permute_within : str or None
        With ``permute_targets``: the column the classes are permuted within
        (``"outer_fold"`` under ``nested_cv``, ``"task_set"`` under
        ``single_split``). The draw, and so the targets a control is fitted
        on, differ by it, so the same people under the two protocols are two
        learners. ``None`` for the real targets.
    permute_scheme : str or None
        With ``permute_targets`` on a **value** task, or on a class task where
        someone's class varies across their scoring keys: ``"person_donors"``,
        the draw that gives each person a donor's targets
        (``models.experiment.permute_targets``), which
        replaced the draw moving each scoring key's value on its own; the old
        rounds are another learner, never reused. ``None`` everywhere else,
        where the draw is unchanged, so no existing run id moves.
    """

    verb: str
    model: dict
    objective: dict = dataclasses.field(default_factory=dict)
    optimiser: dict = dataclasses.field(default_factory=dict)
    scheduler: dict = dataclasses.field(default_factory=dict)
    max_steps: int | None = None
    grad_clip: float | None = None
    seed: int = 0
    data: dict = dataclasses.field(default_factory=dict)
    normalisation: dict = dataclasses.field(default_factory=dict)
    split_id: str = ""
    cohort: str = "unknown"
    labelling_id: str | None = None
    canonical_build_id: str | None = None
    unfinished_build_id: str | None = None
    feature_config: str | None = None
    source: dict = dataclasses.field(default_factory=dict)
    selection: dict | None = None
    task: dict | None = None
    folds: dict | None = None
    weighting: str | None = None
    level: str | None = None
    inputs: list | None = None
    inner: list | None = None
    refit: dict | None = None
    permute_targets: str | None = None
    permute_within: str | None = None
    permute_scheme: str | None = None
    role: str | None = None

    def __post_init__(self) -> None:
        if self.verb not in schema.VERBS:
            raise ValueError(f"verb must be one of {schema.VERBS}, got {self.verb!r}")
        if "key" not in self.model:
            raise ValueError("model must name its registry key")
        if self.role is not None and self.role not in ROLES:
            raise ValueError(f"a round's role is one of {ROLES}, got {self.role!r}")

    def payload(self) -> dict:
        """The hashed content, as plain JSON-able data: every field that is not ``None``.

        A ``None`` field is absent rather than ``null``, which is what lets an
        optional field be added without re-identifying every run (class
        docstring). :meth:`from_payload` restores it from the default.
        """
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None}

    @classmethod
    def from_payload(cls, payload: t.Mapping[str, t.Any]) -> "RunSpec":
        """Rebuild from a manifest's ``spec``; hashes to the same id (a test holds it)."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in payload.items() if k in names})


#: The fields hashed into the ``run_id``: all of them, by construction (each one
#: that is not ``None``; :meth:`RunSpec.payload`).
SPEC_KEYS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(RunSpec))

if set(FIELD_LEVELS) != set(SPEC_KEYS):  # pragma: no cover -- a field added without its level
    raise RuntimeError(f"FIELD_LEVELS must place every RunSpec field: {sorted(set(SPEC_KEYS) ^ set(FIELD_LEVELS))}")


class NoCohort(ValueError):
    """A root that declares no ``Acronym``, or a blank one: a run on it would record no cohort."""


def require_cohort(root: paths.StorePath, *, filesystem=None) -> str:
    """The cohort a run on *root* records (``RunSpec.cohort``): its declared ``Acronym``. The one check.

    Every pre-training run, embedding run, fit run and analysis id records
    which cohort it read, so a root whose ``dataset_description.json``
    declares no ``Acronym`` is refused rather than recorded as a cohort called
    ``"unknown"``: absence must not look like data. A blank one (empty, or
    spaces) names no cohort either and is refused the same way, by the build's
    own rule (``provenance.compose_source`` composes no source from it), as the
    folder check does (``datasets.compliance``). Reads that one small file
    only, so it runs before any data is read.

    Raises
    ------
    NoCohort
        The root declares no ``Acronym``, or a blank one.
    """
    from riseup.preprocessing import provenance
    from riseup.preprocessing.io import canonical

    cohort = canonical.dataset_acronym(root, filesystem=filesystem)
    if cohort is None or provenance.compose_source(cohort, None) is None:
        blank = "" if cohort is None else " (the one there is empty)"
        raise NoCohort(
            f"the dataset folder declares no Acronym in {canonical.DESCRIPTION_NAME}{blank}: every run and analysis "
            "records which cohort it is, so declare one (a short lower-case token, e.g. \"mystudy\")")
    return cohort


class BuildRead(t.NamedTuple):
    """The build of the canonical tables something made from them records, as :func:`read_build` reads it.

    Attributes
    ----------
    canonical_build_id : str or None
        The build's id when it recorded itself as finished (``canonical.complete_build_id``).
    unfinished_build_id : str or None
        The build's id when it did not: its tables may be whole and read (``canonical.epochs_await_build``), its
        record left open. Recorded under a key of its own (``io.features.UNFINISHED_BUILD_KEY``, the name
        :class:`RunSpec`'s field carries too), so nothing made on a finished build moves.
    """

    canonical_build_id: str | None
    unfinished_build_id: str | None

    @property
    def current(self) -> str | None:
        """The last recorded build, finished or not; ``None`` without a record (unknown, never out of date).

        What a reader compares a recorded build with (``canonical.is_other_build``), as the sweep does before it
        resumes a feature set: compared with the finished build alone, every earlier build would read as the same
        one while a build is unfinished.
        """
        return self.canonical_build_id or self.unfinished_build_id

    def since(self) -> str:
        """How a refusal names this build as the one made since what it refuses was read: rebuilt where it finished,
        started (the sweep's words) where it has not."""
        if self.canonical_build_id:
            return f"the tables have since been rebuilt (build {self.canonical_build_id})"
        return f"another build of the tables has been started since (build {self.unfinished_build_id})"

    def unfinished(self) -> dict[str, str]:
        """``{UNFINISHED_BUILD_KEY: id}`` for an unfinished build, else empty: what a record adds beside its
        ``canonical_build_id``, so a record made on a finished build holds what it held before the key existed."""
        from riseup.preprocessing.io import features

        return {} if self.unfinished_build_id is None else {features.UNFINISHED_BUILD_KEY: self.unfinished_build_id}


def read_build(root: paths.StorePath, *, filesystem=None) -> BuildRead:
    """The build of *root*'s canonical tables that a run, an experiment or normalisation statistics record. The one
    reading.

    A finished build is recorded as ``canonical_build_id``; a build that never recorded itself as finished as
    ``unfinished_build_id`` beside a ``None`` ``canonical_build_id``; a store with no build record as neither, its
    build unknown. One reading of the build record (``canonical.last_build``), so the two ids cannot come from two
    states of it. An open record naming no id (an empty one) is unknown too, never an id to hash; a finished one is
    read as ``canonical.complete_build_id`` reads it.
    """
    from riseup.preprocessing.io import canonical

    last = canonical.last_build(root, filesystem=filesystem)
    if last.state == canonical.BUILD_FINISHED:
        return BuildRead(last.build_id, None)
    return BuildRead(None, last.build_id if last.unfinished and last.build_id else None)


def _canonical_json(value: t.Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def h16(value: t.Any) -> str:
    """BLAKE2b, 8 bytes, over the canonical JSON of ``value``: the run store's one hash rule.

    Every run id, level hash, scoring key and search record id here, and the
    ids ``models/kept.py`` and ``models/search.py`` derive (a kept model's id,
    a keeping's record, a setting with no consumer to name it) and the
    results store's ``an-`` and ``ex-`` ids (``analysis/io/results.py``), so
    two modules never hash alike things two ways.
    """
    return hashlib.blake2b(_canonical_json(value).encode("utf-8"), digest_size=8).hexdigest()


def compute_run_id(spec: RunSpec, *, outer: int | str | None = None) -> str:
    """The deterministic id for a run spec: a flat id, or a fit round's path in the tree (:func:`round_id`).

    Canonical JSON -- sorted keys, no whitespace -- so key order cannot change
    an id, and a spec rebuilt from a manifest hashes to the same value.
    ``outer`` is a round's readable label (its outer round), in no hash.
    """
    if spec.verb == "fit":
        return round_id(spec, outer=outer)
    run_id = f"{spec.verb}-{h16(spec.payload())}"
    if not schema.RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"computed an invalid run_id {run_id!r}")
    return run_id


def people_fingerprint(participant_ids: t.Iterable[str]) -> str:
    """The fingerprint of a set of people: 16 hex characters over their sorted distinct ids.

    What a round hashes about the people it is fitted on and chosen on
    (:class:`RunSpec`, ``folds``): the same people under two part numbers, or
    two subset names, are one fit.
    """
    ids = sorted({str(p) for p in participant_ids})
    if not ids:
        raise ValueError("a round's people fingerprint needs at least one participant")
    return hashlib.blake2b("\n".join(ids).encode("utf-8"), digest_size=8).hexdigest()


def level_contents(spec: RunSpec) -> dict[str, dict[str, t.Any]]:
    """The hashed content of each level for a spec: its non-``None`` fields, placed by :data:`FIELD_LEVELS`.

    ``model`` is split: its ``key`` names the learner, the rest are the
    setting's ``params``. Everything else is the field as the spec holds it.
    """
    out: dict[str, dict[str, t.Any]] = {level: {} for level in LEVELS}
    for name, value in spec.payload().items():
        if name == "model":
            out["learner"]["model"] = value["key"]
            out["setting"]["params"] = {k: v for k, v in value.items() if k != "key"}
        else:
            out[FIELD_LEVELS[name]][name] = value
    return out


def level_hashes(spec: RunSpec) -> dict[str, str]:
    """Each level's 16-hex hash: BLAKE2b (8 bytes) over the canonical JSON of its content."""
    return {level: h16(content) for level, content in level_contents(spec).items()}


def _label(text: t.Any, fallback: str) -> str:
    """A readable directory label: path-safe characters only, never empty."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("_")
    return cleaned or fallback


#: The readable label's word for a clustering task: ``<labelling>.clustering``, or
#: ``clustering`` alone for a task with no labelling. A prediction task's label is its labelling, as before.
CLUSTERING_LABEL: str = "clustering"


def level_labels(spec: RunSpec) -> dict[str, str]:
    """The readable labels of the task (its labelling) and the learner (its model's key).

    A clustering task's (its spec's ``question`` ``"clustering"``) is
    ``<labelling>.clustering`` -- or ``clustering`` with no labelling -- so its
    folder never reads as a supervised task's over the same labelling. Labels
    are in no hash.
    """
    task = spec.task or {}
    content = (task.get("spec") or {}) if isinstance(task, dict) else {}
    labelling = content.get("labelling")
    if content.get("question") == CLUSTERING_LABEL:
        labelling = CLUSTERING_LABEL if labelling is None else f"{labelling}.{CLUSTERING_LABEL}"
    return {"task": _label(labelling, "pretraining" if spec.verb == "pretrain" else "task"),
            "learner": _label(spec.model.get("key"), "model")}


def round_id(spec: RunSpec, *, outer: int | str | None = None) -> str:
    """A fit round's id: its path below ``runs/`` through the four levels.

    ``task-<labelling>-<h16>/learner-<model>-<h16>/setting-<h16>/round-[o<k>-]<role>-<h16>``:
    each hash is its level's (:func:`level_hashes`), each label readable and
    in no hash. ``outer`` is the outer round the round belongs to (``o<k>``),
    left out when ``None`` or :data:`FINAL` (the final round of ``nested_cv``).

    Raises
    ------
    ValueError
        A spec that is no round (no ``role``), or a path that does not match
        ``schema.ROUND_ID_PATTERN``.
    """
    if spec.verb != "fit" or spec.role is None:
        raise ValueError("a round id needs a fit spec with a role; the flat verbs keep their flat ids")
    hashes, labels = level_hashes(spec), level_labels(spec)
    prefix = "" if outer is None or outer == FINAL else f"o{int(outer)}-"
    path = "/".join([
        f"task-{labels['task']}-{hashes['task']}",
        f"learner-{labels['learner']}-{hashes['learner']}",
        f"setting-{hashes['setting']}",
        f"round-{prefix}{spec.role}-{hashes['round']}",
    ])
    if not schema.ROUND_ID_PATTERN.fullmatch(path):
        raise ValueError(f"computed an invalid round id {path!r}")
    return path


#: The final round's ``outer`` label, the one definition of "final" (``experiment.FINAL_ROUND`` is an alias):
#: no ``o<k>`` in its directory name.
FINAL: str = "final"


def find_round(base: paths.StorePath, spec: RunSpec, *, outer: int | str | None = None, filesystem=None) -> str:
    """The round's id on this root: the directory holding this fit, whatever its outer label; else a fresh id.

    A round is found by its ``<role>-<h16>``: the
    ``o<k>`` label names the outer round that first wrote it and is in no
    hash, so a round reached again under another label -- ``single_split``'s
    round 0 on subsets that are the parts of a ``nested_cv`` round *k* -- is
    that round, reused, never refitted. A new round takes the fresh label
    (:func:`round_id`). The **one resolver** every reader and writer of a
    round's path goes through (``models.fit.fit_round``, the planner's state;
    ``metrics.json`` and the search records address a round by the id this
    returns). Reads the setting directory's listing only.
    """
    paths.location(base, filesystem)
    fresh = round_id(spec, outer=outer)
    names = split_round_id(fresh)
    setting_dir = paths.join(runs_dir(base), names["task"], names["learner"], names["setting"])
    if not paths.exists(setting_dir, filesystem):
        return fresh
    wanted = re.compile(rf"^round-(?:o\d+-)?{spec.role}-{level_hashes(spec)['round']}$")
    found = sorted(name for name, is_file in paths.list_dir(setting_dir, filesystem)
                   if not is_file and wanted.fullmatch(name))
    if not found or names["round"] in found:
        return fresh
    return "/".join([names["task"], names["learner"], names["setting"], found[0]])


def split_round_id(run_id: str) -> dict[str, str]:
    """A round id's four directory names, by level; the flat verbs' ids are refused."""
    if not schema.ROUND_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"{run_id!r} is not a round id ({schema.ROUND_ID_PATTERN.pattern})")
    return dict(zip(LEVELS, run_id.split("/")))


# --- the directory ----------------------------------------------------------


def runs_dir(base: paths.StorePath) -> paths.StorePath:
    return paths.join(base, RUNS_DIRNAME)


def run_dir(base: paths.StorePath, run_id: str) -> paths.StorePath:
    """``<base>/runs/<run_id>``, without creating it: a flat run's directory, or a round's in the tree.

    ``base`` is the dataset root unless the caller chose another. Refuses a
    name that is neither a run id nor a round id (``schema.is_run_id``): it
    becomes a path, the same discipline ``ID_PATTERN`` enforces."""
    if not schema.is_run_id(run_id):
        raise ValueError(
            f"{run_id!r} does not match {schema.RUN_ID_PATTERN.pattern} and is not a round's path "
            f"({schema.ROUND_ID_PATTERN.pattern}); it becomes a directory name"
        )
    return paths.join(runs_dir(base), *run_id.split("/"))


def level_dirs(base: paths.StorePath, run_id: str) -> dict[str, paths.StorePath]:
    """A round's four directories, by level (``task`` ... ``round``)."""
    out, where = {}, runs_dir(base)
    for level, name in split_round_id(run_id).items():
        where = paths.join(where, name)
        out[level] = where
    return out


#: A figure's name in :func:`plot_path`: one path component of plain characters, never a dot-file.
PLOT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


def plot_path(round_dir: paths.StorePath, epoch: int, figure: str) -> paths.StorePath:
    """Where a round keeps one figure's data at one epoch: ``<round>/plots/epoch-<n:05d>/<figure>.parquet``.

    The path rule only: a figure is
    kept as the table it is drawn from, never as an image, one folder per
    epoch (five digits at least, so the folders sort), and nothing writes
    there yet. Pure path algebra: it creates nothing, and a bucket round stays
    a URI (``paths.join``).

    Parameters
    ----------
    round_dir : Path or str
        The round's directory (:func:`run_dir` of its round id).
    epoch : int
        The epoch the figure describes, from 0.
    figure : str
        The figure's name, one file name without its suffix
        (:data:`PLOT_NAME_PATTERN`): ``calibration``, ``roc``.

    Raises
    ------
    ValueError
        An epoch that is not a whole number at least 0, or a figure name that
        would leave its epoch's folder (a separator, ``..``, an empty or
        dot-prefixed name).
    """
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"a figure's epoch is a whole number from 0, got {epoch!r}")
    if not isinstance(figure, str) or not PLOT_NAME_PATTERN.fullmatch(figure):
        raise ValueError(f"a figure's name is one plain file name ({PLOT_NAME_PATTERN.pattern}), got {figure!r}")
    return paths.join(round_dir, PLOTS_DIRNAME, f"epoch-{epoch:05d}", f"{figure}.parquet")


def event_file_name(*, seconds: int | None = None, pid: int | None = None, token: str | None = None) -> str:
    """The name of a TensorBoard event file under ``runs/``: a round's, or a pre-training run's, in its ``tensorboard/``
    (``train/logging/recording.EventFile``, which ``train/logging/local.py`` writes through too).

    TensorBoard's pattern, ``events.out.tfevents.<seconds>.<host>.<process id>.<token>``, with
    :data:`NEUTRAL_HOST` for the host and :data:`EVENT_TOKEN_CHARS` random hexadecimal characters: TensorBoard
    finds a file by ``tfevents`` in its name. ``seconds``, ``pid`` and ``token`` default to now, this process and
    a fresh draw; :func:`longest_round_path` passes the widest of each.
    """
    seconds = int(time.time()) if seconds is None else int(seconds)
    pid = os.getpid() if pid is None else int(pid)
    token = secrets.token_hex(EVENT_TOKEN_CHARS // 2) if token is None else token
    return f"events.out.tfevents.{seconds:010d}.{NEUTRAL_HOST}.{pid}.{token}"


@dataclasses.dataclass(frozen=True)
class RoundShape:
    """One kind of round an experiment writes, as far as its path's length goes (:func:`longest_round_path`).

    Attributes
    ----------
    model : str
        The model's registry key: the learner's readable label.
    role : str
        One of :data:`ROLES`.
    outer : int, str or None
        The outer round's label the round is written under (``o<k>``; :data:`FINAL` or ``None``: none).
    kept_format : str
        The format its ``model/`` would hold, one of ``artifacts.MODEL_FORMATS`` (``artifacts.kept_format``).
    curve : bool
        Whether its model reports a training curve, so the round may hold TensorBoard's event file
        (``registry.ModelSpec.reports_curve``).
    """

    model: str
    role: str
    outer: int | str | None
    kept_format: str
    curve: bool


def round_files(role: str, *, kept_format: str, curve: bool) -> list[tuple[str, ...]]:
    """Every file a round of ``role`` may hold, as path parts below its directory, each at its longest name on disk.

    Every round: its manifest, marker, ``metrics.json``, history and, kept, ``kept.json`` and the files of its
    ``model/`` in ``kept_format`` (``artifacts.FORMAT_FILES``, with ``written.json``). Every round but a
    :data:`STREAM_ROLE` one holds its predictions, a round of :data:`SELECT_PREDICTION_ROLES` its selection
    predictions too, a stream round its score tables in parts (:data:`SCORE_TABLES`), and a round of a model that
    reports a curve (``curve``) TensorBoard's event file (:func:`event_file_name`), opened in place. Everything
    else is written through a temporary name (``paths.write_bytes``), counted at its longest
    (``paths.longest_temporary_name``). A file a round of this role may hold is never left out; one it may not is
    never counted. W&B's own folder (``wandb/``, with ``--wandb``) is W&B's layout and is not counted.
    """
    if role not in ROLES:
        raise ValueError(f"a round's role is one of {ROLES}, got {role!r}")
    names = [MANIFEST_NAME, run_marker.MARKER, METRICS_NAME, HISTORY_NAME, KEPT_NAME]
    if role != STREAM_ROLE:
        names.append(PREDICTIONS_NAME)
    if role in SELECT_PREDICTION_ROLES:
        names.append(SELECT_PREDICTIONS_NAME)
    out = [(paths.longest_temporary_name(name),) for name in names]
    kept = (*artifacts.FORMAT_FILES[kept_format], artifacts.WRITTEN_NAME)
    out += [(MODEL_DIRNAME, paths.longest_temporary_name(name)) for name in kept]
    if role == STREAM_ROLE:
        out += [(table, paths.longest_temporary_name(_embedding_part_name(99_999))) for table in SCORE_TABLES]
    if curve:
        out.append((TENSORBOARD_DIRNAME, event_file_name(seconds=10**10 - 1, pid=10**paths.PID_DIGITS_MAX - 1,
                                                         token="f" * EVENT_TOKEN_CHARS)))
    return out


def longest_round_path(
    base: paths.StorePath,
    *,
    labelling: str | None,
    question: str | None,
    rounds: t.Iterable[RoundShape],
) -> str:
    """The longest path an experiment's rounds write below ``base``, as text: the deepest file of its deepest round.

    Built with the run tree's own builders (:func:`round_id`, :func:`run_dir`) on a stand-in spec carrying the real
    names: the task's readable label (its label file's name, with ``.clustering`` for a clustering task:
    :func:`level_labels`), the model's key and the outer round's label, the parts of a round's path whose length
    the user chooses. Each hash is 16 characters whatever it hashes, so the lengths are the real ones. Each kind of
    round the experiment writes (``rounds``: ``models.experiment.round_shapes`` lists a plan's) is tried with every
    file it may hold (:func:`round_files`), each at its longest name: the path returned is the longest one the
    experiment can write, never shorter, and no longer than its rounds' own files make it. The learner's
    ``searches/`` and ``kept/`` sit two levels above a round, and the flat runs (``runs/predict-<h16>/`` ...) hold
    no name of the user's, so neither is longer.

    Parameters
    ----------
    base : Path or str
        The dataset root.
    labelling : str or None
        The task's label file (``TaskSpec.labelling``); ``None`` for a task with none.
    question : str or None
        The task's question (``TaskSpec.question``); :data:`CLUSTERING_LABEL` lengthens the task's label.
    rounds : iterable of RoundShape
        The kinds of round the experiment writes.

    Raises
    ------
    ValueError
        No round.

    Examples
    --------
    Nested cross-validation of a label file named ``status``, with ``dummy_prior`` and ``logreg``: its deepest
    file is ``<base>/runs/task-status-<h16>/learner-dummy_prior-<h16>/setting-<h16>/round-o0-select-<h16>/
    .select_predictions.parquet.<process id>.<8 characters>.tmp``.
    """
    task = {"spec": {"labelling": labelling, "question": question}}
    longest = ""
    for shape in dict.fromkeys(rounds):
        spec = RunSpec(verb="fit", model={"key": shape.model}, task=task, role=shape.role)
        directory = run_dir(base, round_id(spec, outer=shape.outer))
        for parts in round_files(shape.role, kept_format=shape.kept_format, curve=shape.curve):
            text = str(paths.join(directory, *parts))
            if len(text) > len(longest):
                longest = text
    if not longest:
        raise ValueError("the longest path of an experiment's rounds needs the rounds it writes")
    return longest


def write_level_files(base: paths.StorePath, spec: RunSpec, *, outer: int | str | None = None,
                      filesystem=None) -> str:
    """Write a round's ``task.json``, ``learner.json`` and ``setting.json`` where absent; return the round id.

    Each file holds exactly its level's hashed content (``content``, whose
    hash is the directory's) plus readable labels: a view of the identity,
    never its source, so an existing file is left as it is.
    """
    paths.location(base, filesystem)
    run_id = round_id(spec, outer=outer)
    contents, hashes, labels = level_contents(spec), level_hashes(spec), level_labels(spec)
    for level, directory in level_dirs(base, run_id).items():
        if level not in LEVEL_FILES:
            continue
        path = paths.join(directory, LEVEL_FILES[level])
        if paths.exists(path, filesystem):
            continue
        paths.mkdir(directory, filesystem)
        body = {"level": level, "hash": hashes[level], "label": labels.get(level), "content": contents[level]}
        paths.write_bytes(path, json.dumps(body, indent=2, sort_keys=True, default=str).encode("utf-8"),
                          filesystem)
    return run_id


def read_level_file(directory: paths.StorePath, level: str, *, filesystem=None) -> dict | None:
    """One level's file (``task.json`` ...), or ``None`` where there is none."""
    paths.location(directory, filesystem)
    path = paths.join(directory, LEVEL_FILES[level])
    if not paths.exists(path, filesystem):
        return None
    return json.loads(paths.read_text(path, filesystem))


@functools.cache
def code_version() -> str | None:
    """The package's git commit (``build_settings.code_version``, the one definition), read once per process.

    Once, because the code a process runs is the code it imported: a commit
    made while it runs is not its code. Recorded in every run's manifest
    (:func:`start_manifest`), never hashed; compared by :func:`version_drift`.
    """
    return build_settings.code_version()


#: The packages whose versions every run's manifest records (``packages``,
#: :func:`start_manifest`): those that decide a fit's, a prediction's or an
#: explanation's numbers, where installed.
RECORDED_PACKAGES: tuple[str, ...] = ("riseup", "numpy", "pandas", "scikit-learn", "xgboost", "torch", "optuna",
                                      "pyarrow", "shap", "captum")


@functools.cache
def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_versions(extra: t.Iterable[str] = ()) -> dict[str, str]:
    """The installed versions of :data:`RECORDED_PACKAGES`, and of ``extra``, those present, each read once per process.

    ``extra`` is a run's own libraries by distribution name (an embedding
    run's embedder's, ``foundation.catalogue.LIBRARIES``). Recorded, never
    hashed. Once per process, as :func:`code_version`: a package upgraded
    while a process runs is not the one it imported.
    """
    names = dict.fromkeys([*RECORDED_PACKAGES, *extra])
    return {name: version for name in names if (version := _installed_version(name)) is not None}


class VersionDrift(UserWarning):
    """A complete result reused under other code or package versions than it was made with (:func:`version_drift`)."""


def version_drift(manifest: t.Mapping[str, t.Any]) -> list[str]:
    """What differs between the versions a run's manifest recorded and those of this process, one line each.

    The code version (``code_version``: the git commit) when both are known,
    and each recorded package (``packages``: :data:`RECORDED_PACKAGES` and a
    run's own libraries) whose installed version now differs or which is no
    longer installed. Empty when nothing differs or
    nothing was recorded (a manifest from before ``packages`` was recorded
    compares its code version only). The versions are in no identity
    (``docs/developer/models/developer-guide/identity.md``): a difference is reported
    (:func:`warn_version_drift`), never refused, since any commit would
    otherwise re-identify every result.
    """
    drift = []
    recorded, current = manifest.get("code_version"), code_version()
    if recorded and current and recorded != current:
        drift.append(f"code {recorded} -> {current}")
    packages = manifest.get("packages") or {}
    installed = package_versions(packages)  # a run's own libraries too, wherever it recorded them
    for name, version in sorted(packages.items()):
        now = installed.get(name)
        if version is not None and now != version:
            drift.append(f"{name} {version} -> {now or 'not installed'}")
    return drift


def warn_version_drift(manifest: t.Mapping[str, t.Any], *, reused: str) -> list[str]:
    """Warn (:class:`VersionDrift`) when a complete result is reused under other versions (:func:`version_drift`).

    ``reused`` says what kind of result, never which one ("a complete fit
    round"), so the same difference reads the same for every result. The
    warning is raised at the caller's line (``stacklevel=2``: in
    ``fit.fit_round``, for a reused round). Python's default filter shows a
    warning once per text and line only until the warning filters next
    change: a ``warnings.catch_warnings``, ``filterwarnings`` or
    ``simplefilter`` call anywhere in the process clears that memory (each
    module's ``__warningregistry__``). pandas makes such calls on ordinary
    reads (``read_parquet``, dtype checks), so the experiment runner, which
    reads between one reused round and the next, prints the line once per
    reused round. Returns the differences.
    """
    drift = version_drift(manifest)
    if drift:
        warnings.warn(f"{reused} is reused as it is, and was made under other versions than this process's "
                      f"({'; '.join(drift)}); a fresh run may give other numbers", VersionDrift, stacklevel=2)
    return drift


def peak_device_bytes() -> int | None:
    """Peak accelerator memory where torch is loaded and a backend reports one; ``None`` otherwise."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return int(torch.mps.driver_allocated_memory())
    except Exception:  # noqa: BLE001 -- a ledger value; never fails a round
        return None
    return None


# --- the manifest -----------------------------------------------------------


def read_manifest(directory: paths.StorePath, *, filesystem=None) -> dict | None:
    """One run's manifest, or ``None`` when there is none."""
    paths.location(directory, filesystem)
    path = paths.join(directory, MANIFEST_NAME)
    if not paths.exists(path, filesystem):
        return None
    return json.loads(paths.read_text(path, filesystem))


def write_manifest(
    directory: paths.StorePath, manifest: t.Mapping[str, t.Any], *, filesystem=None
) -> None:
    """Replace the manifest whole (atomic locally, whole-object on a bucket)."""
    if manifest.get("status") not in STATUSES:
        raise ValueError(f"manifest status must be one of {STATUSES}, got {manifest.get('status')!r}")
    paths.location(directory, filesystem)
    paths.mkdir(directory, filesystem)
    text = json.dumps(manifest, indent=2, default=str)
    paths.write_bytes(paths.join(directory, MANIFEST_NAME), text.encode(), filesystem)


def start_manifest(*, spec: RunSpec, command: str | None, outer: int | str | None = None,
                   **fields: t.Any) -> dict:
    """A ``running`` manifest: the spec (hashed) first, then everything the spec
    deliberately excludes but the record needs -- the code and package
    versions (:func:`code_version`, :func:`package_versions`), the compute
    ledger, ``batch_size``, the device, and any deviation from a
    published recipe. ``outer`` is a round's label (:func:`round_id`)."""
    return {
        "run_id": compute_run_id(spec, outer=outer),
        "verb": spec.verb,
        "status": "running",
        "spec": spec.payload(),
        **({"outer": outer} if spec.verb == "fit" else {}),
        "created_utc": _utc_now().isoformat(timespec="seconds"),
        "finished_utc": None,
        "command": command,
        "code_version": code_version(),
        "packages": package_versions(),
        **fields,
    }


def finish_manifest(manifest: t.Mapping[str, t.Any], *, status: str, **fields: t.Any) -> dict:
    return {
        **manifest,
        "status": status,
        "finished_utc": _utc_now().isoformat(timespec="seconds"),
        **fields,
    }


def run_state(directory: paths.StorePath, *, filesystem=None) -> str:
    """What running into ``directory`` now would mean.

    Returns
    -------
    str
        ``"absent"`` -- no manifest: nothing there, or only a stale marker
        left by a run that died before writing one; run it.
        ``"complete"`` -- 🛑 the result already exists. Refuse rather than
        silently redo it: a re-run that overwrites a finished result destroys
        the thing a comparison was pointing at.
        ``"running"`` -- a live marker, or one written on another machine that
        cannot be checked from here. Refuse (exit 4); ``run_marker.hold`` says
        which and how old it is.
        ``"resumable"`` -- a manifest that is not ``complete`` (``failed``,
        ``stopped``, or a crashed run's beside its stale marker). A crash, not
        a conflict.
    """
    paths.location(directory, filesystem)
    marker = run_marker.read_marker(directory, filesystem)
    if marker is not None and run_marker.marker_state(marker) != run_marker.STALE:
        return "running"
    return recorded_state(directory, filesystem=filesystem)


def recorded_state(directory: paths.StorePath, *, filesystem=None) -> str:
    """What ``directory``'s manifest says, whoever holds its marker: ``"absent"``, ``"complete"`` or ``"resumable"``.

    :func:`run_state`'s answer once its marker is set aside: what a process holding the marker reads to re-check
    the directory before it discards or continues anything (``pretrain.pretrain``), since :func:`run_state` reads
    its own marker as ``"running"``.
    """
    paths.location(directory, filesystem)
    manifest = read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        return "absent"
    if manifest.get("status") == "complete":
        return "complete"
    return "resumable"


def clear_run_dir(directory: paths.StorePath, *, filesystem=None) -> None:
    """Delete everything in a run directory but its marker (``run_marker.MARKER``): an overwrite's clean slate.

    Called by the process holding the marker, so the run is discarded only once nothing else can be writing it, and
    the marker stays to the end of the run that replaces it. A missing directory is not an error.

    The records that vouch for the rest go first, in :data:`_VOUCHING_RECORDS`' order: the manifest, which makes the
    run read ``complete`` (:func:`recorded_state`), then ``kept.json``, which says the round keeps a model. A clear
    killed midway then leaves a run that reads ``absent``, never a ``complete`` manifest over half its files.
    """
    paths.location(directory, filesystem)
    if not paths.exists(directory, filesystem):
        return
    for name in _VOUCHING_RECORDS:
        paths.remove_file(paths.join(directory, name), filesystem)
    for name, is_file in paths.list_dir(directory, filesystem):
        if name == run_marker.MARKER or name in _VOUCHING_RECORDS:
            continue
        target = paths.join(directory, name)
        if is_file:
            paths.remove_file(target, filesystem)
        else:
            paths.remove_tree(target, filesystem)


#: The files of a run directory whose presence vouches for the rest, in the order :func:`clear_run_dir` removes them
#: before anything else: the manifest (``status`` ``complete`` is what :func:`run_state` and :func:`recorded_state`
#: read as a finished run), then ``kept.json`` (what ``models.kept`` reads as a kept model beside its ``model/``).
_VOUCHING_RECORDS: tuple[str, ...] = (MANIFEST_NAME, KEPT_NAME)


def failed_trial(directory: paths.StorePath, *, filesystem=None) -> str | None:
    """The reason a round's fit failed as a trial (:data:`TRIAL_FAILED_FIELD`), or ``None``.

    Such a round is ``resumable`` to :func:`run_state` (its manifest says ``failed``), and settled to a fit: the
    same rows and seed fail the same way, so ``fit.fit_round`` raises the recorded failure again rather than
    fitting it, a rescore included, and the planner counts its job settled. ``None`` for any other round: a
    crash or a stop is fitted again.
    """
    manifest = read_manifest(directory, filesystem=filesystem)
    if manifest is None or manifest.get("status") != "failed":
        return None
    reason = manifest.get(TRIAL_FAILED_FIELD)
    return None if reason is None else str(reason)


# --- the tables --------------------------------------------------------------


def _write_table(
    directory: paths.StorePath,
    name: str,
    df: pd.DataFrame,
    gate: t.Callable[[pd.DataFrame], None],
    filesystem,
    *,
    parquet_options: t.Mapping[str, t.Any] | None = None,
) -> paths.StorePath:
    """Validate, then write. Never the other way round.

    The gate runs **before any bytes are written**, the same order
    ``io/canonical.write_canonical_tables`` uses: a half-written store that
    fails validation is worse than no store, because it looks like a smaller one.
    ``parquet_options`` go to ``pyarrow.parquet.write_table``: how the bytes are
    laid out, never what they say.
    """
    paths.location(directory, filesystem)
    gate(df)
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, **dict(parquet_options or {}))
    path = paths.join(directory, name)
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    return path


def _read_table(
    directory: paths.StorePath, name: str, gate: t.Callable[[pd.DataFrame], None] | None, filesystem
) -> pd.DataFrame:
    paths.location(directory, filesystem)
    path = paths.join(directory, name)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no {name} at {path}")
    df = pd.read_parquet(io.BytesIO(paths.read_bytes(path, filesystem)))
    if gate is not None:
        gate(df)
    return df


def _check_rows(df: pd.DataFrame, run_id: str, name: str) -> None:
    """Refuse rows whose ``run_id`` names another run than the one they are written into.

    The column exists so that several runs' rows, concatenated, stay
    self-describing, which holds only if each row names the run it is in; the
    table gate checks the column's form alone, which another run's id passes.

    Raises
    ------
    schema.SchemaError
        A row names another run.
    """
    if "run_id" not in df.columns or not len(df):
        return
    foreign = sorted(set(df["run_id"].dropna().astype(str).unique()) - {run_id})
    if foreign:
        raise schema.SchemaError(
            f"{name}: rows carry run_id {foreign} but are written into run {run_id!r}; the column and the "
            "directory must agree, because a table is read back by its rows, not by its path"
        )


def write_predictions(
    base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None
) -> paths.StorePath:
    """Write ``predictions.parquet``, validating it first."""
    _check_rows(df, run_id, PREDICTIONS_NAME)
    return _write_table(run_dir(base, run_id), PREDICTIONS_NAME, df, schema.assert_predictions, filesystem)


def write_select_predictions(
    base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None
) -> paths.StorePath:
    """Write ``select_predictions.parquet`` (the part a round is chosen on), validating it first."""
    _check_rows(df, run_id, SELECT_PREDICTIONS_NAME)
    return _write_table(run_dir(base, run_id), SELECT_PREDICTIONS_NAME, df, schema.assert_predictions, filesystem)


def read_select_predictions(
    base: paths.StorePath, run_id: str, *, validate: bool = True, filesystem=None
) -> pd.DataFrame:
    """Read a round's selection predictions back."""
    return _read_table(
        run_dir(base, run_id), SELECT_PREDICTIONS_NAME, schema.assert_predictions if validate else None, filesystem
    )


def write_scored_rows(
    base: paths.StorePath, run_id: str, df: pd.DataFrame, *, level: str, filesystem=None,
    target_kind: str = "classes", task_kind: str | None = None,
) -> paths.StorePath:
    """Write ``scored_rows.parquet``: an application's predictions joined to the target root's labels
    (``models.schema.scored_row_columns`` of the task's ``target_kind``, gated by ``schema.assert_scored_rows``
    at the task's ``level``; ``task_kind`` ``clustering`` admits the clustering pair of output kinds)."""
    return _write_table(run_dir(base, run_id), SCORED_ROWS_NAME, df,
                        lambda frame: schema.assert_scored_rows(frame, level=level, target_kind=target_kind,
                                                                task_kind=task_kind),
                        filesystem)


def read_scored_rows(base: paths.StorePath, run_id: str, *, level: str, filesystem=None,
                     target_kind: str = "classes", task_kind: str | None = None) -> pd.DataFrame:
    """Read an application's ``scored_rows.parquet`` back, gated at the task's ``level``.

    Parameters
    ----------
    base : Path or str
        The root the application lives under (``<base>/runs/<run_id>/``).
    run_id : str
        The application's id (``apply-<h16>``).
    level : str
        The task's level (``models.schema.LEVELS``), which the scored-rows gate checks.
    filesystem : pyarrow.fs.FileSystem, optional
    target_kind : str
        The task's target kind (``models.schema.TARGET_COLUMNS``): which target columns the rows carry.
    task_kind : str, optional
        The task's kind: ``clustering`` admits a clustering model's pair of output kinds.

    Returns
    -------
    pandas.DataFrame
        ``models.schema.scored_row_columns(target_kind)``.

    Raises
    ------
    FileNotFoundError
        No scored rows in the application (a target root without labels).
    """
    return _read_table(run_dir(base, run_id), SCORED_ROWS_NAME,
                       lambda frame: schema.assert_scored_rows(frame, level=level, target_kind=target_kind,
                                                               task_kind=task_kind),
                       filesystem)


def assert_trials(df: pd.DataFrame) -> None:
    """The trials table's gate: its columns, in order, each setting JSON, one row per (trial, inner round).

    Raises
    ------
    schema.SchemaError
    """
    if list(df.columns) != list(TRIALS_COLUMNS):
        raise schema.SchemaError(f"trials columns must be {list(TRIALS_COLUMNS)}, got {list(df.columns)}")
    if df.empty:
        raise schema.SchemaError("a trials table records at least one trial")
    if df.duplicated(["trial", "inner_round"]).any():
        raise schema.SchemaError("a trials table holds one row per (trial, inner round)")
    for text in df["params"]:
        try:
            if not isinstance(json.loads(text), dict):
                raise ValueError
        except (TypeError, ValueError):
            raise schema.SchemaError(f"a trial's params are a JSON object, got {text!r}") from None


def trials_frame(rows: t.Sequence[t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """The trials table from its rows, on its dtypes and gated (:data:`TRIALS_COLUMNS`)."""
    table = pd.DataFrame(list(rows), columns=list(TRIALS_COLUMNS)).astype(TRIALS_DTYPES)
    assert_trials(table)
    return table


# --- adding to a complete round ------------------------------------------------

#: :func:`amend_round`'s waits for a marker another process holds: this many tries, this many seconds apart,
#: on a local root (about a second in all: a local read-modify-write takes milliseconds).
AMEND_ATTEMPTS: int = 5
AMEND_WAIT_S: float = 0.2

#: The same on a remote root (``gs://``, or any root reached through a filesystem): about ten seconds in
#: all, since a bucket's read-modify-write of a round's file takes several round trips.
AMEND_ATTEMPTS_REMOTE: int = 20
AMEND_WAIT_S_REMOTE: float = 0.5


def amend_budget(directory: paths.StorePath, filesystem=None) -> tuple[int, float]:
    """:func:`amend_round`'s ``(attempts, seconds between them)`` for a round's directory: the remote budget
    for a URI or a root reached through a filesystem, the local one otherwise. The constants are the knob."""
    remote = filesystem is not None or isinstance(paths.as_location(directory), str)
    return (AMEND_ATTEMPTS_REMOTE, AMEND_WAIT_S_REMOTE) if remote else (AMEND_ATTEMPTS, AMEND_WAIT_S)


class RoundNotComplete(ValueError):
    """A round asked to be amended that is not complete (absent, running, failed, stopped)."""


@contextlib.contextmanager
def amend_round(directory: paths.StorePath, *, filesystem=None, command: str = "amend") -> t.Iterator[dict]:
    """Hold a **complete** round's marker while a file is added to it; yield its manifest, re-read under the marker.

    The one sanctioned way to write into a round after it is complete: an
    experiment reusing the round adds its ``metrics.json`` entry
    (:func:`write_metrics`), a later step its kept weights and record of
    purpose. The round's marker (``_RUNNING.json``, ``io/run_marker``) is held
    for the write, so two writers -- two experiments, two processes -- take
    turns, and a read-modify-write under it loses nothing. A marker another
    live process holds is waited for (:data:`AMEND_ATTEMPTS` tries,
    :data:`AMEND_WAIT_S` seconds apart on a local root;
    :data:`AMEND_ATTEMPTS_REMOTE` and :data:`AMEND_WAIT_S_REMOTE` on a remote
    one, :func:`amend_budget`), then refused. Under the marker the
    manifest is read again: a round that is no longer complete (being refitted,
    failed) is refused.

    Raises
    ------
    run_marker.RunInProgress
        Another process still holds the round's marker after the waits (exit
        code 4, as for a round being fitted).
    RoundNotComplete
        The round's manifest, read under the marker, is not ``complete``.
    """
    paths.location(directory, filesystem)
    held = None
    attempts, wait_s = amend_budget(directory, filesystem)
    for attempt in range(attempts):
        holding = run_marker.hold(directory, command=command, filesystem=filesystem)
        try:
            holding.__enter__()
        except run_marker.RunInProgress:
            if attempt == attempts - 1:
                raise
            time.sleep(wait_s)
            continue
        held = holding
        break
    try:
        manifest = read_manifest(directory, filesystem=filesystem)
        if manifest is None or manifest.get("status") != "complete":
            raise RoundNotComplete(
                f"round {directory} is {None if manifest is None else manifest.get('status')!r}, not complete: only a "
                "complete round is amended (a round being fitted writes its own files)")
        yield manifest
    except BaseException:
        held.__exit__(*sys.exc_info())
        raise
    else:
        held.__exit__(None, None, None)


def _held_here(directory: paths.StorePath, filesystem) -> bool:
    """Whether this process holds the round's marker (it is fitting the round)."""
    paths.location(directory, filesystem)
    marker = run_marker.read_marker(directory, filesystem)
    return bool(marker) and marker.get("pid") == os.getpid() and marker.get("host") == socket.gethostname()


def _write_into_round(directory: paths.StorePath, write: t.Callable[[], t.Any], *, what: str, filesystem) -> t.Any:
    """Run ``write`` under the round's marker: :func:`amend_round` for a complete round, else only in the process
    fitting it (which holds the marker already)."""
    manifest = read_manifest(directory, filesystem=filesystem)
    if manifest is not None and manifest.get("status") == "complete":
        with amend_round(directory, filesystem=filesystem, command=f"amend {what}"):
            return write()
    if _held_here(directory, filesystem):
        return write()
    raise RoundNotComplete(
        f"{what} is written into a complete round, or by the process fitting it; round {directory} is "
        f"{None if manifest is None else manifest.get('status')!r} and this process holds no marker on it")


# --- metrics.json: a round's scores on its selection data -------------------------

#: The fields of one scoring of a round's selection data, beside ``key`` and ``scoring``.
METRICS_FIELDS: tuple[str, ...] = ("part", "level", "target", "metrics", "n", "threshold", "status", "reason")

#: The fields a ``metrics.json`` entry holds only when they say something: ``undefined``, each tracked metric
#: undefined on the selection data (null in ``metrics``) and why, in a scoring whose target succeeded; and
#: ``downstream``, a stream round's every downstream configuration calibrated and the one it scores.
METRICS_OPTIONAL_FIELDS: tuple[str, ...] = ("undefined", "downstream")

#: A round's scoring outcome: ``ok``, or ``failed`` with its reason (the target could not be computed).
METRICS_STATUSES: tuple[str, ...] = ("ok", "failed")

#: The threshold policies whose value a scoring configuration carries (the declared one); a computed
#: value (``train_prevalence``) or none per trial (``tuned``) is ``None`` there.
_DECLARED_THRESHOLD = "fixed"

#: The unit aggregations that decide at the threshold: ``riseup.analysis.aggregate``'s aggregators whose
#: ``needs_threshold`` is true (``tests/analysis/test_aggregate.py`` holds the two equal; ``models`` imports nothing
#: from ``analysis``). Under one, every selection score reads the aggregation and its cut-off, so the aggregation
#: enters the scoring configuration (:func:`metrics_scoring`) and an array rung's select round
#: (``models.experiment._round_selection``); under every other aggregation neither holds it, so no key moves.
VOTE_AGGREGATIONS: tuple[str, ...] = ("majority_vote",)


def metrics_scoring(*, target: str, level: str, tracked: t.Iterable[str],
                    threshold: t.Mapping[str, t.Any] | None,
                    downstream: t.Mapping[str, t.Any] | None = None,
                    aggregation: str | None = None) -> dict[str, t.Any]:
    """A **scoring configuration**: what a round's selection data are scored with. The one definition.

    ``{"target", "level", "tracked", "threshold"}``: the experiment's
    ``selection.metric`` and ``selection.level``, its ``metrics.report``
    (sorted, each once) and its threshold policy as declared --
    ``{"policy", "value"}`` with the value under ``fixed`` and ``None`` under
    ``train_prevalence`` (computed per round) and ``tuned`` (none per
    trial); ``None`` without a policy. Two experiments that score a round alike
    share its entry in ``metrics.json`` (:func:`write_metrics`), and a search's
    identity holds it (:func:`search_id`).

    A stream round's also holds ``downstream``, the 16-hex hash of what
    its selection score is read through: the downstream grid (budget, *M*, the alarm policies), the
    false-alarm population, the quiet period, the threshold rule and the selection subsets.
    Only then, so every other round's entry keeps its key; two experiments with other downstream settings
    never share an entry or a search record.

    ``aggregation`` is the experiment's unit aggregation (``level_aggregation.units``). It is held, as
    ``aggregation``, only when it decides at the threshold (:data:`VOTE_AGGREGATIONS`): a vote's selection scores
    are read on each key's share of units at the cut-off, so a vote and a mean under one policy never share an
    entry or a search record, and every other experiment's entry keeps its key.
    """
    policy = None
    if threshold:
        name = str(threshold["policy"])
        value = threshold.get("value") if name == _DECLARED_THRESHOLD else None
        policy = {"policy": name, "value": None if value is None else float(value)}
    out = {"target": str(target), "level": str(level), "tracked": sorted({str(n) for n in tracked}),
           "threshold": policy}
    if downstream is not None:
        out["downstream"] = h16(dict(downstream))
    if aggregation in VOTE_AGGREGATIONS:
        out["aggregation"] = str(aggregation)
    return out


def scoring_key(scoring: t.Mapping[str, t.Any]) -> str:
    """The 16-hex key of a scoring configuration (:func:`metrics_scoring`) in ``metrics.json``."""
    _check_scoring(scoring)
    return h16(dict(scoring))


def _is_number(value: t.Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_threshold(value: t.Any, where: str) -> None:
    if value is None:
        return
    if not isinstance(value, t.Mapping) or set(value) != {"policy", "value"}:
        raise ValueError(f"{where} is null or {{'policy', 'value'}}, got {value!r}")
    if not isinstance(value["policy"], str) or not (value["value"] is None or _is_number(value["value"])):
        raise ValueError(f"{where}: a policy's name and a number or null, got {value!r}")


def _check_scoring(scoring: t.Any) -> None:
    if not isinstance(scoring, t.Mapping) or not (
            {"target", "level", "tracked", "threshold"} <= set(scoring)
            <= {"target", "level", "tracked", "threshold", "downstream", "aggregation"}):
        raise ValueError("a scoring configuration is {'target', 'level', 'tracked', 'threshold'} and, for a stream "
                         "round, 'downstream', under a vote, 'aggregation' (runs.metrics_scoring), "
                         f"got {scoring!r}")
    if "aggregation" in scoring and scoring["aggregation"] not in VOTE_AGGREGATIONS:
        raise ValueError(f"a scoring configuration holds an aggregation only for a vote ({list(VOTE_AGGREGATIONS)}), "
                         f"got {scoring['aggregation']!r}")
    if "downstream" in scoring and not (isinstance(scoring["downstream"], str)
                                        and re.fullmatch(r"[0-9a-f]{16}", scoring["downstream"])):
        raise ValueError(f"a scoring configuration's downstream is a 16-hex hash, got {scoring['downstream']!r}")
    if not isinstance(scoring["target"], str) or not isinstance(scoring["level"], str):
        raise ValueError(f"a scoring configuration's target and level are names, got {scoring!r}")
    tracked = scoring["tracked"]
    if not isinstance(tracked, list) or not all(isinstance(n, str) for n in tracked):
        raise ValueError(f"a scoring configuration's tracked metrics are a list of names, got {tracked!r}")
    _check_threshold(scoring["threshold"], "scoring.threshold")


def _check_metrics_payload(payload: t.Any) -> None:
    """``metrics.json``'s gate: one scoring of a round's selection data, its declared fields plus ``scoring``."""
    if not isinstance(payload, t.Mapping):
        raise ValueError(f"a metrics.json entry is a mapping, got {type(payload).__name__}")
    expected = {"scoring", *METRICS_FIELDS}
    missing = sorted(expected - set(payload))
    extra = sorted(set(payload) - expected - set(METRICS_OPTIONAL_FIELDS))
    if missing or extra:
        raise ValueError(f"a metrics.json entry holds exactly {sorted(expected)} (its key is computed); "
                         f"missing {missing}, unexpected {extra}")
    _check_scoring(payload["scoring"])
    status = payload["status"]
    if status not in METRICS_STATUSES:
        raise ValueError(f"metrics.json status is one of {list(METRICS_STATUSES)}, got {status!r}")
    reason = payload["reason"]
    if status == "failed" and not (isinstance(reason, str) and reason):
        raise ValueError("a failed scoring says why: its reason is a non-empty text")
    if status == "ok" and reason is not None:
        raise ValueError(f"a scoring that succeeded has no reason, got {reason!r}")
    target = payload["target"]
    if not isinstance(target, t.Mapping) or set(target) != {"name", "value"}:
        raise ValueError(f"metrics.json target is {{'name', 'value'}}, got {target!r}")
    if not isinstance(target["name"], str):
        raise ValueError(f"metrics.json target's name is a metric's name, got {target['name']!r}")
    if status == "ok" and not _is_number(target["value"]):
        raise ValueError(f"a scoring that succeeded has the target's value, got {target['value']!r}")
    if status == "failed" and target["value"] is not None:
        raise ValueError("a failed scoring has no target value")
    metrics = payload["metrics"]
    if not isinstance(metrics, t.Mapping) or not all(
            isinstance(k, str) and (v is None or _is_number(v)) for k, v in metrics.items()):
        raise ValueError(f"metrics.json metrics map names to numbers (or null), got {metrics!r}")
    if "undefined" in payload:
        undefined = payload["undefined"]
        if (status != "ok" or not isinstance(undefined, t.Mapping) or not undefined
                or not all(isinstance(k, str) and isinstance(v, str) and v and metrics.get(k, 0) is None
                           for k, v in undefined.items())):
            raise ValueError("metrics.json undefined maps each tracked metric that is null in a scoring that "
                             f"succeeded to the reason it is undefined, got {undefined!r}")
    n = payload["n"]
    if (not isinstance(n, t.Mapping) or set(n) != {"scoring_keys", "per_class"}
            or not isinstance(n["scoring_keys"], int) or isinstance(n["scoring_keys"], bool)
            or not isinstance(n["per_class"], t.Mapping)
            or not all(isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
                       for k, v in n["per_class"].items())):
        raise ValueError(f"metrics.json n is {{'scoring_keys': int, 'per_class': {{class: int}}}}, got {n!r}")
    if not (isinstance(payload["part"], str) or (isinstance(payload["part"], int)
                                                 and not isinstance(payload["part"], bool))):
        raise ValueError(f"metrics.json part is a task set's name or a part's number, got {payload['part']!r}")
    if not isinstance(payload["level"], str):
        raise ValueError(f"metrics.json level is the selection level as written, got {payload['level']!r}")
    _check_threshold(payload["threshold"], "metrics.json threshold")


def _read_metrics_document(directory: paths.StorePath, filesystem) -> dict:
    paths.location(directory, filesystem)
    path = paths.join(directory, METRICS_NAME)
    if not paths.exists(path, filesystem):
        return {"entries": []}
    document = json.loads(paths.read_text(path, filesystem))
    if not isinstance(document, dict) or set(document) != {"entries"} or not isinstance(document["entries"], list):
        raise ValueError(f"{path} is not a metrics.json ({{'entries': [...]}})")
    return document


def write_metrics(round_dir: paths.StorePath, payload: t.Mapping[str, t.Any], *, filesystem=None) -> dict:
    """Add (or replace) one scoring's entry in a round's ``metrics.json``; return the entry. The one writer.

    ``metrics.json`` lives only in a round with selection data (``select``,
    ``inner``) and holds one entry per **scoring configuration**, since
    rounds are shared by experiments that may score them differently::

        {"entries": [{"key": <h16>, "scoring": {"target", "level", "tracked", "threshold"},
                      "part", "level", "target": {"name", "value"}, "metrics": {name: value},
                      "n": {"scoring_keys", "per_class": {class: n}}, "threshold": {...} | null,
                      "status": "ok" | "failed", "reason"}]}

    ``payload`` is an entry without its ``key``, which is :func:`scoring_key`
    of its ``scoring``; an entry with the same key is replaced. The payload is
    gated first, and nothing is written when it is off the shape. A complete
    round is written under :func:`amend_round`; a round being fitted only by
    the process fitting it.

    Raises
    ------
    ValueError
        A payload off the shape (naming what is wrong).
    RoundNotComplete
        The round is neither complete nor being fitted by this process.
    run_marker.RunInProgress
        Another process holds the round's marker past :func:`amend_round`'s waits.
    """
    paths.location(round_dir, filesystem)
    _check_metrics_payload(payload)
    entry = {"key": scoring_key(payload["scoring"]), **json.loads(json.dumps(dict(payload), default=str))}

    def write() -> dict:
        document = _read_metrics_document(round_dir, filesystem)
        kept = [e for e in document["entries"] if e.get("key") != entry["key"]]
        body = json.dumps({"entries": [*kept, entry]}, indent=2, sort_keys=True).encode("utf-8")
        paths.write_bytes(paths.join(round_dir, METRICS_NAME), body, filesystem)
        return entry

    return _write_into_round(round_dir, write, what=METRICS_NAME, filesystem=filesystem)


def read_metrics(round_dir: paths.StorePath, *, scoring: t.Mapping[str, t.Any], filesystem=None) -> dict | None:
    """A round's ``metrics.json`` entry for one scoring configuration (:func:`metrics_scoring`), or ``None``."""
    key = scoring_key(scoring)
    for entry in _read_metrics_document(round_dir, filesystem)["entries"]:
        if entry.get("key") == key:
            return entry
    return None


# --- the search records: searches/search-<h16>.json under a learner ---------------------

#: A search record's fields; each visit's, and what may end a search.
SEARCH_FIELDS: tuple[str, ...] = ("search", "target", "outer_round", "visits", "stopped_by", "chosen", "n_failed")
VISIT_FIELDS: tuple[str, ...] = ("trial", "setting", "status", "reason", "score", "inner_scores", "scalars", "seconds")
#: A visit may also list the rounds that fitted it (paths below ``runs/``, one per inner round), so a
#: reader reaches each trial's fits (``analysis.leaderboard.trials_table`` reads their iteration counts).
VISIT_OPTIONAL_FIELDS: tuple[str, ...] = ("rounds",)
VISIT_STATUSES: tuple[str, ...] = schema.TRIAL_STATUSES
STOPPED_BY: tuple[str, ...] = ("grid", "n_trials", "target", "patience", "paused")
_H16 = re.compile(r"^[0-9a-f]{16}$")
SEARCH_ID_PATTERN = re.compile(
    r"^task-[A-Za-z0-9._-]+-[0-9a-f]{16}/learner-[A-Za-z0-9._-]+-[0-9a-f]{16}/searches/search-[0-9a-f]{16}\.json$")


def _learner_path(spec: RunSpec) -> str:
    """``task-<labelling>-<h16>/learner-<model>-<h16>``: a rung's learner directory below ``runs/``."""
    hashes, labels = level_hashes(spec), level_labels(spec)
    return f"task-{labels['task']}-{hashes['task']}/learner-{labels['learner']}-{hashes['learner']}"


def search_id(spec: RunSpec, *, search: t.Mapping[str, t.Any] | None, scoring: t.Mapping[str, t.Any],
              roles: t.Mapping[str, t.Any]) -> str:
    """A search record's id: its path below ``runs/``, ``<learner>/searches/search-<h16>.json``.

    The hash covers what decides the record's visits: the rung's base
    spec (``fit.plan_fit``: its task, learner, setting and the round content it
    fixes -- the seed, what a fit reads -- by their level hashes), the
    normalised search (``None`` for a learner with nothing to choose),
    the scoring configuration (:func:`metrics_scoring`) and the outer round's
    roles (the people fingerprints it fits and chooses on, by inner round). The
    outer round's number is a label in the record, in no hash.
    """
    if spec.role is not None:
        raise ValueError("a search's id is computed from a rung's base spec (fit.plan_fit), not a round's")
    _check_scoring(scoring)
    content = {"spec": level_hashes(spec), "search": None if search is None else dict(search),
               "scoring": dict(scoring), "roles": dict(roles)}
    out = f"{_learner_path(spec)}/{SEARCHES_DIRNAME}/search-{h16(content)}.json"
    if not SEARCH_ID_PATTERN.fullmatch(out):  # pragma: no cover -- built from the same rules
        raise ValueError(f"computed an invalid search id {out!r}")
    return out


def search_path(base: paths.StorePath, search_id_: str) -> paths.StorePath:
    """``<base>/runs/<search id>``, without creating it."""
    if not SEARCH_ID_PATTERN.fullmatch(search_id_):
        raise ValueError(f"{search_id_!r} is not a search record's id ({SEARCH_ID_PATTERN.pattern})")
    return paths.join(runs_dir(base), *search_id_.split("/"))


def _check_search_record(record: t.Any) -> None:
    """The search record's gate: its fields, each visit's, the choice. A record in progress (nothing
    chosen, nothing stopped yet) passes: it is the resume state, written after every trial."""
    if not isinstance(record, t.Mapping):
        raise ValueError(f"a search record is a mapping, got {type(record).__name__}")
    missing, extra = sorted(set(SEARCH_FIELDS) - set(record)), sorted(set(record) - set(SEARCH_FIELDS))
    if missing or extra:
        raise ValueError(f"a search record holds exactly {list(SEARCH_FIELDS)}; missing {missing}, unexpected {extra}")
    if record["search"] is not None and not isinstance(record["search"], t.Mapping):
        raise ValueError("a search record's search is the normalised block, or null for a learner with nothing to "
                         "choose")
    target = record["target"]
    if (not isinstance(target, t.Mapping) or set(target) != {"name", "greater_is_better"}
            or not isinstance(target["name"], str) or not isinstance(target["greater_is_better"], bool)):
        raise ValueError(f"a search record's target is {{'name', 'greater_is_better'}}, got {target!r}")
    outer = record["outer_round"]
    if not (outer == FINAL or (isinstance(outer, int) and not isinstance(outer, bool) and outer >= 0)):
        raise ValueError(f"a search record's outer_round is a round's number or {FINAL!r}, got {outer!r}")
    if record["stopped_by"] is not None and record["stopped_by"] not in STOPPED_BY:
        raise ValueError(f"a search record's stopped_by is one of {list(STOPPED_BY)} (null while it runs), got "
                         f"{record['stopped_by']!r}")
    visits = record["visits"]
    if not isinstance(visits, list):
        raise ValueError("a search record's visits are a list")
    trials = []
    for visit in visits:
        if not isinstance(visit, t.Mapping):
            raise ValueError(f"a visit is a mapping, got {visit!r}")
        missing = sorted(set(VISIT_FIELDS) - set(visit))
        extra = sorted(set(visit) - set(VISIT_FIELDS) - set(VISIT_OPTIONAL_FIELDS))
        if missing or extra:
            raise ValueError(f"a visit holds {list(VISIT_FIELDS)} (and optionally {list(VISIT_OPTIONAL_FIELDS)}); "
                             f"missing {missing}, unexpected {extra}")
        if not isinstance(visit["trial"], int) or isinstance(visit["trial"], bool):
            raise ValueError(f"a visit's trial is its number, got {visit['trial']!r}")
        if not isinstance(visit["setting"], str) or not _H16.fullmatch(visit["setting"]):
            raise ValueError(f"a visit's setting is its 16-hex hash, got {visit['setting']!r}")
        if visit["status"] not in VISIT_STATUSES:
            raise ValueError(f"a visit's status is one of {list(VISIT_STATUSES)}, got {visit['status']!r}")
        if visit["status"] == "ok" and not _is_number(visit["score"]):
            raise ValueError(f"trial {visit['trial']} succeeded without a score")
        if visit["status"] == "failed" and not (isinstance(visit["reason"], str) and visit["reason"]):
            raise ValueError(f"failed trial {visit['trial']} says no reason")
        inner = visit["inner_scores"]
        if inner is not None and not (isinstance(inner, list) and all(v is None or _is_number(v) for v in inner)):
            raise ValueError(f"a visit's inner_scores are null or a list of numbers, got {inner!r}")
        if not isinstance(visit["scalars"], t.Mapping) or not all(
                isinstance(k, str) and (v is None or _is_number(v)) for k, v in visit["scalars"].items()):
            raise ValueError(f"a visit's scalars map names to numbers, got {visit['scalars']!r}")
        if visit["seconds"] is not None and not _is_number(visit["seconds"]):
            raise ValueError(f"a visit's seconds are a number, got {visit['seconds']!r}")
        rounds = visit.get("rounds")
        if rounds is not None and not (isinstance(rounds, list) and all(
                isinstance(r, str) and schema.ROUND_ID_PATTERN.fullmatch(r) for r in rounds)):
            raise ValueError(f"a visit's rounds are round ids (paths below runs/), got {rounds!r}")
        trials.append(visit["trial"])
    if len(set(trials)) != len(trials):
        raise ValueError("a search record holds one visit per trial")
    if not isinstance(record["n_failed"], int) or isinstance(record["n_failed"], bool):
        raise ValueError(f"a search record's n_failed is a count, got {record['n_failed']!r}")
    chosen = record["chosen"]
    if chosen is None:
        return
    if not isinstance(chosen, t.Mapping) or set(chosen) != {"setting", "trial", "score", "tied"}:
        raise ValueError(f"a search record's chosen is {{'setting', 'trial', 'score', 'tied'}}, got {chosen!r}")
    if chosen["trial"] not in trials:
        raise ValueError(f"the chosen trial {chosen['trial']!r} is no visit of the record")
    tied = chosen["tied"]
    if not isinstance(tied, list) or (tied and chosen["trial"] not in tied) or not set(tied) <= set(trials):
        raise ValueError(f"a choice's tied trials are visits, the chosen one among them when any tie, got {tied!r}")


def write_search(path: paths.StorePath, record: t.Mapping[str, t.Any], *, filesystem=None) -> paths.StorePath:
    """Write a search record whole, gated first: the one writer of ``searches/``.

    Each write is the whole record so far (written after every trial),
    replacing the one before. ``path`` is :func:`search_path` of the search's
    id (:func:`search_id`), or any path ending ``searches/search-<h16>.json``.
    """
    paths.location(path, filesystem)
    _check_search_record(record)
    paths.mkdir(paths.parent(path), filesystem)
    body = json.dumps(record, indent=2, sort_keys=True, default=str).encode("utf-8")
    paths.write_bytes(path, body, filesystem)
    return path


def read_search(path: paths.StorePath, *, filesystem=None) -> dict:
    """Read a search record back, gated: the reader every consumer of ``searches/`` meets.

    Raises
    ------
    FileNotFoundError
        No record at ``path``.
    ValueError
        A record off :data:`SEARCH_FIELDS`' shape, naming what is wrong.
    """
    paths.location(path, filesystem)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no search record at {path}")
    record = json.loads(paths.read_text(path, filesystem))
    _check_search_record(record)
    return record


def write_importance(base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None) -> paths.StorePath:
    """Write an explanation run's ``importance.parquet``, gated first (``explain.tables.assert_importance``)."""
    from riseup.models.explain import tables

    return _write_table(run_dir(base, run_id), IMPORTANCE_NAME, df, tables.assert_importance, filesystem)


def read_importance(base: paths.StorePath, run_id: str, *, filesystem=None) -> pd.DataFrame:
    """Read an explanation run's ``importance.parquet`` back, gated."""
    from riseup.models.explain import tables

    return _read_table(run_dir(base, run_id), IMPORTANCE_NAME, tables.assert_importance, filesystem)


def write_attributions(base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None) -> paths.StorePath:
    """Write an explanation run's ``attributions.parquet``, gated first (``explain.tables.assert_attributions``)."""
    from riseup.models.explain import tables

    return _write_table(run_dir(base, run_id), ATTRIBUTIONS_NAME, df, tables.assert_attributions, filesystem)


def read_attributions(base: paths.StorePath, run_id: str, *, filesystem=None, columns: t.Sequence[str] | None = None,
                      filters: t.Sequence[tuple[str, str, t.Any]] | None = None) -> pd.DataFrame:
    """Read an explanation run's ``attributions.parquet`` back, gated: whole, or only the slice asked for.

    ``filters`` (``pyarrow``'s, ANDed: ``[("method", "==", "shap"), ("axis", "in", ["hour", "day"])]``) and
    ``columns`` are applied as the file is read: it is opened in place through ``filesystem`` (local or a bucket),
    never fetched whole, so only the columns asked for are read, of the row groups whose statistics a filter cannot
    rule out, and only the slice is held as a frame: the rows kept in the file's order, each column as the whole
    read holds it. A file written whole (one ``to_parquet``) and one written piece by piece
    (:func:`write_attributions_from_pieces`) read alike; the second's row groups each hold one method, axis and
    output, so a filter on those reads only its own. The slice is gated as the whole table is, which a slice of a
    gated table passes; with ``columns``, each column is held to its dtype only.
    """
    from riseup.models.explain import tables

    directory = run_dir(base, run_id)
    if columns is None and filters is None:
        return _read_table(directory, ATTRIBUTIONS_NAME, tables.assert_attributions, filesystem)
    paths.location(directory, filesystem)
    path = paths.join(directory, ATTRIBUTIONS_NAME)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no {ATTRIBUTIONS_NAME} at {path}")
    unknown = sorted({*(columns or ()), *(f[0] for f in filters or ())} - set(tables.ATTRIBUTION_COLUMNS))
    if unknown:
        raise ValueError(f"{ATTRIBUTIONS_NAME} holds {tables.ATTRIBUTION_COLUMNS}, not {unknown}")
    df = pd.read_parquet(str(paths.fs_path(path, filesystem)), filesystem=filesystem,
                         columns=None if columns is None else list(columns),
                         filters=None if not filters else [tuple(f) for f in filters])
    if columns is None:
        tables.assert_attributions(df)
    else:
        schema._assert_frame(df, list(columns), {c: tables.ATTRIBUTION_DTYPES[c] for c in columns},
                             f"{ATTRIBUTIONS_NAME} (columns {list(columns)})")
    return df


def read_attribution_slice(base: paths.StorePath, run_id: str, *, filesystem=None,
                           columns: t.Sequence[str] | None = None,
                           **equal: str | t.Sequence[str] | None) -> pd.DataFrame:
    """The rows of an explanation run's ``attributions.parquet`` whose columns hold the values given, and of them only
    ``columns`` (every column where ``None``): :func:`read_attributions` with ``filters``, gated, in the file's order.

    Each keyword names a column of ``models.explain.tables.ATTRIBUTION_COLUMNS``: a string keeps the rows holding
    it, a list, tuple or set the rows holding any of its values, and ``None`` leaves the column free
    (``method="shap", axis="input", input=["steps", "sleep"]``). This is the one place a value asked of the table
    becomes a filter, so a figure's slice is read alike by ``riseup.experiments.readers.Explanation`` and the
    dashboard's cache. Nothing asked reads the whole table.
    """
    filters = []
    for column, value in equal.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            filters.append((column, "in", sorted(value)))
        else:
            filters.append((column, "==", value))
    return read_attributions(base, run_id, filesystem=filesystem, columns=columns, filters=filters or None)


class AttributionIndex(t.NamedTuple):
    """Which rows an explanation's ``attributions.parquet`` holds, without the rows (:func:`attribution_index`).

    Attributes
    ----------
    items : pandas.DataFrame
        Each distinct :data:`ATTRIBUTION_INDEX_COLUMNS` of its rows, sorted: which methods, axes, outputs, inputs
        and people it holds.
    units : pandas.DataFrame
        Each distinct unit (:data:`ATTRIBUTION_UNIT_COLUMNS`) of its rows that carry a window, sorted. A person's
        day-by-hour map (axis ``person_day_hour``) carries none and is no unit.
    """

    items: pd.DataFrame
    units: pd.DataFrame


def attribution_index(base: paths.StorePath, run_id: str, *, filesystem=None) -> AttributionIndex:
    """Which rows an explanation run's ``attributions.parquet`` holds (:class:`AttributionIndex`), read without
    holding them.

    Only the columns the index names are read, the words as dictionaries, and only each distinct combination is
    kept: a few thousand rows where the table holds millions. A page needs no more before it draws (which views
    apply, the outputs, the people), and ``riseup.experiments.readers`` checks each person's round against it; the
    rows a figure draws are read as a slice (:func:`read_attribution_slice`). The file is opened in place through
    ``filesystem``, as :func:`read_attributions` opens it, and read :data:`ATTRIBUTION_INDEX_BATCH_ROWS` rows at a
    time, each batch's distinct values folded into those found before: what is held is one batch and the index,
    never the index's columns whole, whatever the file's size or its row groups'.

    Raises
    ------
    FileNotFoundError
        The run holds no ``attributions.parquet``.
    models.schema.SchemaError
        A column of the index off its dtype.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from riseup.models.explain import tables

    directory = run_dir(base, run_id)
    paths.location(directory, filesystem)
    path = paths.join(directory, ATTRIBUTIONS_NAME)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no {ATTRIBUTIONS_NAME} at {path}")
    words, unit = list(ATTRIBUTION_INDEX_COLUMNS), list(ATTRIBUTION_UNIT_COLUMNS)

    def distinct(table, columns: list[str]):
        # Each distinct row of ``columns``, the words plain strings again, so batches whose dictionaries differ
        # concatenate and group as one.
        found = table.select(columns).group_by(columns, use_threads=False).aggregate([]).select(columns)
        return found.cast(pa.schema([pa.field(f.name, f.type.value_type if pa.types.is_dictionary(f.type) else f.type)
                                     for f in found.schema]))

    held: dict[str, t.Any] = {"items": None, "units": None}
    with pq.ParquetFile(str(paths.fs_path(path, filesystem)), filesystem=filesystem, read_dictionary=words) as file:
        for batch in file.iter_batches(batch_size=ATTRIBUTION_INDEX_BATCH_ROWS,
                                       columns=list(dict.fromkeys([*words, *unit])), use_threads=False):
            read = pa.Table.from_batches([batch])
            for name, table, columns in (("items", read, words),
                                         ("units", read.filter(pc.is_valid(read.column("window_start"))), unit)):
                new = distinct(table, columns)
                held[name] = new if held[name] is None else distinct(pa.concat_tables([held[name], new]), columns)
            del read
    frames = {}
    for name, columns in (("items", words), ("units", unit)):
        dtypes = {c: tables.ATTRIBUTION_DTYPES[c] for c in columns}
        table = held[name]
        frame = (pd.DataFrame({c: pd.Series(dtype=dtypes[c]) for c in columns}) if table is None
                 else table.to_pandas())
        frame = (frame.astype(dtypes)
                 .sort_values(columns, na_position="last", kind="stable").reset_index(drop=True))
        schema._assert_frame(frame, columns, dtypes, f"{ATTRIBUTIONS_NAME} ({name}: {columns})")
        frames[name] = frame
    return AttributionIndex(**frames)


def write_attributions_from_pieces(base: paths.StorePath, run_id: str, labels: t.Sequence[str], *,
                                   filesystem=None) -> int:
    """Write an explanation run's ``attributions.parquet`` from its pieces' rows (:func:`write_explain_piece`), one
    piece at a time, never holding the whole table as a frame; return its rows.

    Each piece's rows passed the table's gate when the piece was written; what no piece can check alone is checked
    here before anything is written: no row key twice across pieces (``tables.ATTRIBUTION_KEY``, whose window
    columns a duplicate must share). The file is the one :func:`write_attributions` writes (its columns, dtypes
    and pandas metadata; the pieces' rows in ``labels``' order), :data:`ATTRIBUTION_DICTIONARY_COLUMNS`
    dictionary-encoded and each piece in row groups of its own, a new one wherever
    :data:`ATTRIBUTION_ROW_GROUP_COLUMNS` change, so a slice of one method, axis or output reads only its own row
    groups (:func:`read_attributions`). The compressed bytes are gathered in memory and written whole, as every
    table here.

    Raises
    ------
    models.schema.SchemaError
        A row key held by two pieces.
    FileNotFoundError
        A piece without its rows.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from riseup.models.explain import tables

    paths.location(base, filesystem)
    sources = [paths.join(explain_piece_dir(base, run_id, label), ATTRIBUTIONS_NAME) for label in labels]
    for source in sources:
        if not paths.exists(source, filesystem):
            raise FileNotFoundError(f"no {ATTRIBUTIONS_NAME} at {source}")
    unit = list(ATTRIBUTION_UNIT_COLUMNS)
    seen = []
    for i, source in enumerate(sources):
        held = pq.read_table(io.BytesIO(paths.read_bytes(source, filesystem)), columns=unit)
        distinct = held.group_by(unit, use_threads=False).aggregate([])
        seen.append(distinct.append_column("piece", pa.array(np.full(distinct.num_rows, i, dtype="int64"))))
    if len(seen) > 1:
        counted = pa.concat_tables(seen).group_by(unit, use_threads=False).aggregate([("piece", "count")])
        shared = counted.filter(pc.greater(counted["piece_count"], 1))
        if shared.num_rows:
            people = shared.column("participant_id").to_pylist()
            rows = pd.concat([read for source in sources
                              for read in [pd.read_parquet(io.BytesIO(paths.read_bytes(source, filesystem)),
                                                           filters=[("participant_id", "in", people)])]],
                             ignore_index=True)
            schema._assert_unique(rows, tables.ATTRIBUTION_KEY, "attributions")
    target = pa.Schema.from_pandas(tables.empty_attributions(), preserve_index=False)
    buffer = io.BytesIO()
    n_rows = 0
    with pq.ParquetWriter(buffer, target, use_dictionary=list(ATTRIBUTION_DICTIONARY_COLUMNS)) as writer:
        for source in sources:
            piece = pq.read_table(io.BytesIO(paths.read_bytes(source, filesystem))).select(target.names).cast(target)
            for start, stop in _runs_of(piece, ATTRIBUTION_ROW_GROUP_COLUMNS):
                writer.write_table(piece.slice(start, stop - start))
            n_rows += piece.num_rows
            del piece
    paths.write_bytes(paths.join(run_dir(base, run_id), ATTRIBUTIONS_NAME), buffer.getvalue(), filesystem)
    return n_rows


def _runs_of(table, columns: t.Sequence[str]) -> list[tuple[int, int]]:
    """The ``[start, stop)`` row spans of ``table`` over which ``columns`` hold one value each, in order: each a row
    group of its own, so the row group's statistics name that value and a reader filtering on it skips the others
    unread (``pyarrow``'s row-group pruning). The rows and their order are untouched."""
    n = table.num_rows
    if n == 0:
        return []
    change = np.zeros(n - 1, dtype=bool)
    for column in columns:
        codes = table.column(column).combine_chunks().dictionary_encode().indices.to_numpy(zero_copy_only=False)
        change |= codes[1:] != codes[:-1]
    edges = [0, *(np.flatnonzero(change) + 1).tolist(), n]
    return list(zip(edges[:-1], edges[1:]))


def explain_piece_dir(base: paths.StorePath, run_id: str, label: str) -> paths.StorePath:
    """Where one piece of an unfinished explanation keeps what it gave: ``runs/explain-<h16>/pieces/<label>/``,
    ``label`` the piece's round (``models.explain.tables.round_label``)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(label)):
        raise ValueError(f"a piece is named by its round ('all', '0', '1', ...), got {label!r}")
    return paths.join(run_dir(base, run_id), EXPLAIN_PIECES_DIRNAME, str(label))


def write_explain_piece(base: paths.StorePath, run_id: str, label: str, *, record: t.Mapping[str, t.Any],
                        importance: pd.DataFrame, attributions: pd.DataFrame, losses: t.Any,
                        filesystem=None) -> paths.StorePath:
    """Keep one explained piece in an unfinished explanation (``models.explain.explanations.run``), so a run stopped
    later resumes at the next piece.

    The rows go first, each gated: its importance rows (``tables.assert_piece_importance``), its attributions
    (``tables.assert_attributions``, :data:`ATTRIBUTION_DICTIONARY_COLUMNS` dictionary-encoded) and its permutation
    losses (``losses``, a ``pyarrow.Table`` of ``kind``, ``name``, ``estimate`` and ``draws``). Its record
    (:data:`EXPLAIN_PIECE_NAME`: what pooling reads of the piece) is written last: a piece without it was not
    finished, and is explained again (:func:`explain_pieces_done`). Every number round-trips exactly (parquet's
    doubles; JSON's shortest repr).
    """
    import pyarrow.parquet as pq

    from riseup.models.explain import tables

    paths.location(base, filesystem)
    directory = explain_piece_dir(base, run_id, label)
    paths.mkdir(directory, filesystem)
    _write_table(directory, IMPORTANCE_NAME, importance, tables.assert_piece_importance, filesystem)
    _write_table(directory, ATTRIBUTIONS_NAME, attributions, tables.assert_attributions, filesystem,
                 parquet_options={"use_dictionary": list(ATTRIBUTION_DICTIONARY_COLUMNS)})
    if set(losses.column_names) != {"kind", "name", "estimate", "draws"}:
        raise ValueError(f"a piece's losses hold kind, name, estimate and draws, got {losses.column_names}")
    buffer = io.BytesIO()
    pq.write_table(losses, buffer)
    paths.write_bytes(paths.join(directory, EXPLAIN_LOSSES_NAME), buffer.getvalue(), filesystem)
    body = json.dumps(dict(record), indent=2, sort_keys=True, allow_nan=True)
    paths.write_bytes(paths.join(directory, EXPLAIN_PIECE_NAME), body.encode("utf-8"), filesystem)
    return directory


def explain_pieces_done(base: paths.StorePath, run_id: str, *, filesystem=None) -> list[str]:
    """The pieces an unfinished explanation finished (:func:`write_explain_piece`: those holding their record),
    sorted; empty where it kept none."""
    paths.location(base, filesystem)
    directory = paths.join(run_dir(base, run_id), EXPLAIN_PIECES_DIRNAME)
    if not paths.exists(directory, filesystem):
        return []
    return sorted(name for name, is_file in paths.list_dir(directory, filesystem)
                  if not is_file and paths.exists(paths.join(directory, name, EXPLAIN_PIECE_NAME), filesystem))


def read_explain_piece(base: paths.StorePath, run_id: str, label: str, *,
                       filesystem=None) -> tuple[dict, pd.DataFrame, t.Any]:
    """One finished piece's record, importance rows (gated) and losses (a ``pyarrow.Table``), as
    :func:`write_explain_piece` wrote them; its attributions stay on disk for
    :func:`write_attributions_from_pieces`.

    Raises
    ------
    FileNotFoundError
        The piece holds no record: it was not finished.
    """
    import pyarrow.parquet as pq

    from riseup.models.explain import tables

    paths.location(base, filesystem)
    record = read_explain_piece_record(base, run_id, label, filesystem=filesystem)
    directory = explain_piece_dir(base, run_id, label)
    importance = _read_table(directory, IMPORTANCE_NAME, tables.assert_piece_importance, filesystem)
    losses = pq.read_table(io.BytesIO(paths.read_bytes(paths.join(directory, EXPLAIN_LOSSES_NAME), filesystem)))
    return record, importance, losses


def read_explain_piece_record(base: paths.StorePath, run_id: str, label: str, *, filesystem=None) -> dict:
    """One finished piece's record alone (:data:`EXPLAIN_PIECE_NAME`): what pooling reads of it, and the code and
    package versions and the device it was made under.

    Raises
    ------
    FileNotFoundError
        The piece holds no record: it was not finished.
    """
    paths.location(base, filesystem)
    record_path = paths.join(explain_piece_dir(base, run_id, label), EXPLAIN_PIECE_NAME)
    if not paths.exists(record_path, filesystem):
        raise FileNotFoundError(f"no {EXPLAIN_PIECE_NAME} at {record_path}: the piece was not finished")
    return json.loads(paths.read_text(record_path, filesystem))


def explain_pieces_left(base: paths.StorePath, run_id: str, *, filesystem=None) -> bool:
    """Whether an explanation holds any pieces (:data:`EXPLAIN_PIECES_DIRNAME`), finished or not: a complete one
    holds none once its pieces are removed."""
    paths.location(base, filesystem)
    return paths.exists(paths.join(run_dir(base, run_id), EXPLAIN_PIECES_DIRNAME), filesystem)


def explain_piece_attributions(base: paths.StorePath, run_id: str, *,
                               filesystem=None) -> dict[str, paths.StorePath]:
    """The ``attributions.parquet`` each piece of an explanation holds (:func:`write_explain_piece`), finished or
    not, by its round's label, sorted: rows about individual people kept in an unfinished run, or in a complete
    one whose pieces could not be removed, which the list of an experiment's per-person files names
    (``riseup.experiments.places``). Empty where it holds no pieces."""
    paths.location(base, filesystem)
    directory = paths.join(run_dir(base, run_id), EXPLAIN_PIECES_DIRNAME)
    if not paths.exists(directory, filesystem):
        return {}
    found = {name: paths.join(directory, name, ATTRIBUTIONS_NAME)
             for name, is_file in sorted(paths.list_dir(directory, filesystem)) if not is_file}
    return {label: path for label, path in found.items() if paths.exists(path, filesystem)}


def remove_explain_pieces(base: paths.StorePath, run_id: str, *, filesystem=None) -> None:
    """Delete an explanation's pieces (:data:`EXPLAIN_PIECES_DIRNAME`), once its tables and its complete manifest
    are written. Missing pieces are not an error."""
    paths.location(base, filesystem)
    directory = paths.join(run_dir(base, run_id), EXPLAIN_PIECES_DIRNAME)
    if paths.exists(directory, filesystem):
        paths.remove_tree(directory, filesystem)


def write_effects(base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None) -> paths.StorePath:
    """Write an explanation run's ``effects.parquet``, gated first (``explain.tables.assert_effects``); a run
    without effects writes the empty table (``explain.tables.empty_effects``)."""
    from riseup.models.explain import tables

    return _write_table(run_dir(base, run_id), EFFECTS_NAME, df, tables.assert_effects, filesystem)


def read_effects(base: paths.StorePath, run_id: str, *, filesystem=None) -> pd.DataFrame:
    """Read an explanation run's ``effects.parquet`` back, gated."""
    from riseup.models.explain import tables

    return _read_table(run_dir(base, run_id), EFFECTS_NAME, tables.assert_effects, filesystem)


#: An explanation run's ``metrics.json`` (:data:`METRICS_NAME`): the metric, its value on the people
#: explained and its people-resampling interval, the people and units it is over; or ``null`` when the run scored
#: nothing (no labels, or no permutation importance asked for).
EXPLAIN_METRICS_FIELDS: tuple[str, ...] = ("metric", "level", "value", "ci_low", "ci_high", "n_people", "n_units")
#: The field a pooled explanation adds: ``rounds``, each outer part's own score, keyed by ``str(int(part))``
#: (:data:`EXPLAIN_ROUND_FIELDS` each). The top-level ``value`` is then the mean over rounds, and its interval the
#: interval of the per-draw means over rounds (``analysis.bootstrap.mean_of_rounds``).
EXPLAIN_METRICS_OPTIONAL_FIELDS: tuple[str, ...] = ("rounds",)
#: One round's score in ``metrics.json``'s ``rounds``; an interval bound is ``null`` where it is undefined.
EXPLAIN_ROUND_FIELDS: tuple[str, ...] = ("value", "ci_low", "ci_high", "n_people", "n_units")


def _check_explain_rounds(rounds: t.Any) -> None:
    """``metrics.json``'s ``rounds``: outer parts as ``str(int(part))``, each holding exactly its fields."""
    if not isinstance(rounds, t.Mapping) or not rounds:
        raise ValueError("an explanation's metrics.json 'rounds' maps each outer part to its score, and holds one "
                         "at least")
    for part, body in rounds.items():
        if not isinstance(part, str) or not part.isdigit() or part != str(int(part)):
            raise ValueError(f"metrics.json 'rounds' is keyed by the outer part as str(int(part)), got {part!r}")
        if not isinstance(body, t.Mapping) or set(body) != set(EXPLAIN_ROUND_FIELDS):
            raise ValueError(f"metrics.json 'rounds'[{part!r}] holds exactly {list(EXPLAIN_ROUND_FIELDS)}, got "
                             f"{sorted(body) if isinstance(body, t.Mapping) else type(body).__name__}")


def write_explain_metrics(base: paths.StorePath, run_id: str, payload: t.Mapping[str, t.Any] | None, *,
                          filesystem=None) -> paths.StorePath:
    """Write an explanation run's ``metrics.json``: the model's score on the people explained, for context.

    ``payload`` holds exactly :data:`EXPLAIN_METRICS_FIELDS`, and optionally
    :data:`EXPLAIN_METRICS_OPTIONAL_FIELDS` (``rounds``, a pooled explanation's per-round scores).

    Raises
    ------
    ValueError
        A payload whose fields are not :data:`EXPLAIN_METRICS_FIELDS` (and optionally ``rounds``), or a
        ``rounds`` off its shape.
    """
    if payload is not None:
        optional = set(payload) & set(EXPLAIN_METRICS_OPTIONAL_FIELDS)
        if set(payload) - optional != set(EXPLAIN_METRICS_FIELDS):
            raise ValueError(f"an explanation's metrics.json holds exactly {list(EXPLAIN_METRICS_FIELDS)}, and "
                             f"optionally {list(EXPLAIN_METRICS_OPTIONAL_FIELDS)}; got {sorted(payload)}")
        if "rounds" in optional:
            _check_explain_rounds(payload["rounds"])
    paths.location(base, filesystem)
    path = paths.join(run_dir(base, run_id), METRICS_NAME)
    fields = [k for k in (*EXPLAIN_METRICS_FIELDS, *EXPLAIN_METRICS_OPTIONAL_FIELDS) if payload and k in payload]
    body = json.dumps(None if payload is None else {k: payload[k] for k in fields}, indent=2, sort_keys=True)
    paths.write_bytes(path, body.encode("utf-8"), filesystem)
    return path


def read_explain_metrics(base: paths.StorePath, run_id: str, *, filesystem=None) -> dict | None:
    """An explanation run's ``metrics.json``, or ``None`` when it scored nothing.

    Raises
    ------
    FileNotFoundError
        The run holds no ``metrics.json``.
    """
    paths.location(base, filesystem)
    path = paths.join(run_dir(base, run_id), METRICS_NAME)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no {METRICS_NAME} at {path}")
    return json.loads(paths.read_text(path, filesystem))


def write_scores(
    base: paths.StorePath, run_id: str, df: pd.DataFrame, *, filesystem=None
) -> paths.StorePath:
    """Write ``scores.parquet``, validating it first."""
    _check_rows(df, run_id, SCORES_NAME)
    return _write_table(run_dir(base, run_id), SCORES_NAME, df, schema.assert_scores, filesystem)


def read_predictions(
    base: paths.StorePath, run_id: str, *, validate: bool = True, filesystem=None
) -> pd.DataFrame:
    """Read one run's predictions back."""
    return _read_table(
        run_dir(base, run_id), PREDICTIONS_NAME, schema.assert_predictions if validate else None, filesystem
    )


def read_scores(
    base: paths.StorePath, run_id: str, *, validate: bool = True, filesystem=None
) -> pd.DataFrame:
    """Read one run's per-day scores back."""
    return _read_table(
        run_dir(base, run_id), SCORES_NAME, schema.assert_scores if validate else None, filesystem
    )


def _embedding_part_name(part: int) -> str:
    if not 0 <= part < 100_000:
        raise ValueError(f"an embeddings part is numbered 0-99999, got {part}")
    return f"part-{part:05d}.parquet"


def write_embeddings_part(
    base: paths.StorePath, run_id: str, part: int, df: pd.DataFrame, *, d: int, filesystem=None
) -> paths.StorePath:
    """Write one part of a run's embeddings table, validating it first.

    Only the key columns are dictionary-encoded, so a part is about its price
    (``foundation.cache.price``). Parquet's default dictionary-encodes every
    column, and on the ``emb_`` columns, numbers that never repeat, a dictionary
    costs more than it saves (about 1.4 times the price). The values are the
    same either way, and a part written either way reads alike.

    Parameters
    ----------
    base : Path or str
        The dataset root (or the base the run directory lives under).
    run_id : str
    part : int
        The part's number; parts are numbered from 0 in the run's own order.
    df : pd.DataFrame
        ``schema.EMBEDDING_KEY`` plus ``emb_0 ... emb_{d-1}``.
    d : int
        The width the run declared; a part of another width is refused.
    """
    paths.location(base, filesystem)
    directory = paths.join(run_dir(base, run_id), EMBEDDINGS_DIRNAME)
    paths.mkdir(directory, filesystem)
    return _write_table(
        directory,
        _embedding_part_name(part),
        df,
        lambda frame: schema.assert_embeddings(frame, d=d),
        filesystem,
        parquet_options={"use_dictionary": [c for c in df.columns if c in schema.EMBEDDING_KEY]},
    )


def write_standardisation(base: paths.StorePath, run_id: str, df: pd.DataFrame, *,
                          filesystem=None) -> paths.StorePath:
    """Write an embedding run's input statistics fitted on people (:data:`STANDARDISATION_FILENAME`), validated first
    (``schema.assert_standardisation``). Written before the run's first part, so a resume reads them back."""
    paths.location(base, filesystem)
    directory = run_dir(base, run_id)
    paths.mkdir(directory, filesystem)
    return _write_table(directory, STANDARDISATION_FILENAME, df, schema.assert_standardisation, filesystem)


def read_standardisation(base: paths.StorePath, run_id: str, *, filesystem=None) -> pd.DataFrame | None:
    """An embedding run's input statistics, validated; ``None`` where the run holds none."""
    paths.location(base, filesystem)
    directory = run_dir(base, run_id)
    if not paths.exists(paths.join(directory, STANDARDISATION_FILENAME), filesystem):
        return None
    return _read_table(directory, STANDARDISATION_FILENAME, schema.assert_standardisation, filesystem)


def list_embedding_parts(base: paths.StorePath, run_id: str, *, filesystem=None) -> list[int]:
    """The part numbers written so far, sorted. Reads a listing only."""
    paths.location(base, filesystem)
    directory = paths.join(run_dir(base, run_id), EMBEDDINGS_DIRNAME)
    if not paths.exists(directory, filesystem):
        return []
    found = []
    for name, is_file in paths.list_dir(directory, filesystem):
        match = EMBEDDING_PART_PATTERN.fullmatch(name)
        if is_file and match:
            found.append(int(match.group(1)))
    return sorted(found)


def read_embeddings(
    base: paths.StorePath,
    run_id: str,
    *,
    participants: t.Collection[str] | None = None,
    validate: bool = True,
    filesystem=None,
) -> pd.DataFrame:
    """Read a **complete** run's embeddings table back, its parts concatenated.

    Parameters
    ----------
    base : Path or str
    run_id : str
    participants : collection of str, optional
        Keep only these participants' rows (a fold's people, say), so the
        table held in memory is the part a fit needs. Every part's bytes are
        still read: the filter bounds memory, not bytes.
    validate : bool
        Run ``schema.assert_embeddings`` on the result.

    Raises
    ------
    FileNotFoundError
        The run has no manifest.
    ValueError
        The run is not complete, or a part its manifest counts is missing: a
        partial table would read as a smaller one.
    """
    directory = run_dir(base, run_id)
    manifest = read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no run {run_id} under {runs_dir(base)}")
    if manifest.get("status") != "complete" or manifest.get("output_kind") != "embedding":
        raise ValueError(
            f"run {run_id} is not a complete embedding run (status {manifest.get('status')!r}, "
            f"output_kind {manifest.get('output_kind')!r}); a partial table would read as a smaller one"
        )
    d = int(manifest["d"])
    expected = list(range(int(manifest["n_parts"])))
    present = list_embedding_parts(base, run_id, filesystem=filesystem)
    if present != expected:
        missing = sorted(set(expected) - set(present))
        raise ValueError(f"run {run_id}: embeddings part(s) {missing[:5]} missing of {len(expected)}")
    wanted = None if participants is None else set(participants)
    frames = []
    for part in expected:
        frame = _read_table(
            paths.join(directory, EMBEDDINGS_DIRNAME), _embedding_part_name(part), None, filesystem
        )
        if wanted is not None:
            frame = frame.loc[frame["participant_id"].isin(wanted)]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True) if frames else schema.empty_embeddings(d)
    if validate:
        schema.assert_embeddings(table, d=d)
    return table


# --- a stream round's score tables, in parts --------------------------------------------------------------------------

#: The two tables a stream round writes (``models.novelty``): ``scores`` (each day's daily scores, their ``z``
#: and the detector's marks) and ``feature_scores`` (each feature's and domain's score, an ensemble's members'), each
#: a directory of parts on the scores contract (``schema.assert_scores``), one part per canonical shard batch, so no
#: step holds a round's whole table.
SCORE_TABLES: tuple[str, ...] = ("scores", "feature_scores")


def _score_table_dir(base: paths.StorePath, run_id: str, table: str) -> paths.StorePath:
    if table not in SCORE_TABLES:
        raise ValueError(f"a stream round's score table is one of {list(SCORE_TABLES)}, got {table!r}")
    return paths.join(run_dir(base, run_id), table)


#: Rows per parquet row group of a stream round's score table part (:func:`encode_score_part`): the conversion to
#: Arrow then holds one row group's text at a time, never a whole part's (an ensemble part at cohort scale runs to
#: millions of rows, each carrying the round's id).
SCORE_PART_ROW_GROUP: int = 250_000


def encode_score_part(df: pd.DataFrame) -> bytes:
    """A stream round's score table part, gated (``schema.assert_scores``) and then encoded as parquet.

    Encoded :data:`SCORE_PART_ROW_GROUP` rows at a time, each a row group, as ``DataFrame.to_parquet(index=False)``
    encodes a frame otherwise (the same Arrow schema, its pandas metadata included, and snappy compression), so
    it reads back the same; only the memory the encoding holds is bounded.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema.assert_scores(df)
    buffer = io.BytesIO()
    first = pa.Table.from_pandas(df.iloc[:SCORE_PART_ROW_GROUP], preserve_index=False)
    with pq.ParquetWriter(buffer, first.schema, compression="snappy") as writer:
        writer.write_table(first)
        for start in range(SCORE_PART_ROW_GROUP, len(df), SCORE_PART_ROW_GROUP):
            writer.write_table(pa.Table.from_pandas(df.iloc[start:start + SCORE_PART_ROW_GROUP], schema=first.schema,
                                                    preserve_index=False))
    return buffer.getvalue()


def write_score_part(base: paths.StorePath, run_id: str, table: str, part: int, df: pd.DataFrame, *,
                     filesystem=None) -> paths.StorePath:
    """Write one part of a stream round's ``scores`` or ``feature_scores`` table, gated first (:func:`encode_score_part`).

    ``part`` numbers the round's canonical shard batches from 0, in its own order; the round's manifest
    says how many a complete one has (``n_parts``), so a directory missing one is never read as a
    smaller table.
    """
    paths.location(base, filesystem)
    _check_rows(df, run_id, table)
    directory = _score_table_dir(base, run_id, table)
    paths.mkdir(directory, filesystem)
    path = paths.join(directory, _embedding_part_name(part))
    paths.write_bytes(path, encode_score_part(df), filesystem)
    return path


def remove_score_parts(base: paths.StorePath, run_id: str, *, filesystem=None) -> None:
    """Remove every part of a stream round's score tables: a round fitted again writes its parts afresh, so no
    part of an earlier fit is read beside the new ones."""
    paths.location(base, filesystem)
    for table in SCORE_TABLES:
        paths.remove_tree(_score_table_dir(base, run_id, table), filesystem)


def list_score_parts(base: paths.StorePath, run_id: str, table: str, *, filesystem=None) -> list[int]:
    """The parts of a stream round's score table written so far, sorted. Reads a listing only."""
    paths.location(base, filesystem)
    directory = _score_table_dir(base, run_id, table)
    if not paths.exists(directory, filesystem):
        return []
    found = [int(m.group(1)) for name, is_file in paths.list_dir(directory, filesystem)
             if is_file and (m := EMBEDDING_PART_PATTERN.fullmatch(name))]
    return sorted(found)


def iter_round_scores(
    base: paths.StorePath,
    run_id: str,
    table: str,
    *,
    outputs: t.Collection[str] | None = None,
    prefix: str | None = None,
    participants: t.Collection[str] | None = None,
    parts_per_frame: int | None = None,
    filesystem=None,
) -> t.Iterator[pd.DataFrame]:
    """A **complete** stream round's score table, ``parts_per_frame`` parts to a frame (every part in one frame
    when ``None``), only the rows asked for: :func:`read_round_scores`, a few parts at a time.

    A part is one canonical shard's people, so each frame holds whole people (every row of a person), and memory
    holds one frame's rows. The round is checked complete, every part present, before the first frame.

    Raises
    ------
    FileNotFoundError
        The round has no manifest.
    ValueError
        The round is not complete, or a part its manifest counts is missing.
    """
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    paths.location(base, filesystem)
    directory = run_dir(base, run_id)
    manifest = read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no round {run_id} under {runs_dir(base)}")
    n_parts = (manifest.get("n_parts") or {}).get(table)
    if manifest.get("status") != "complete" or n_parts is None:
        raise ValueError(f"round {run_id} is not a complete stream round (status {manifest.get('status')!r}); a "
                         "partial table would read as a smaller one")
    expected = list(range(int(n_parts)))
    present = list_score_parts(base, run_id, table, filesystem=filesystem)
    if present != expected:
        missing = sorted(set(expected) - set(present))
        raise ValueError(f"round {run_id}: {table} part(s) {missing[:5]} missing of {len(expected)}")
    keep = None
    for term in ([] if outputs is None else [ds.field("output").isin(sorted(set(outputs)))]) \
            + ([] if prefix is None else [pc.starts_with(ds.field("output"), pattern=prefix)]) \
            + ([] if participants is None else [ds.field("participant_id").isin(sorted(set(map(str, participants))))]):
        keep = term if keep is None else keep & term
    step = len(expected) if parts_per_frame is None else max(1, int(parts_per_frame))
    for first in range(0, len(expected), max(step, 1)):
        frames = []
        for part in expected[first:first + step]:
            path = paths.join(_score_table_dir(base, run_id, table), _embedding_part_name(part))
            frame = pq.read_table(io.BytesIO(paths.read_bytes(path, filesystem)), filters=keep).to_pandas()
            schema.assert_scores(frame)
            frames.append(frame[["participant_id", "date", "output", "value"]].astype(
                {"participant_id": "category", "output": "category"}))
        block = _score_frame(frames)
        frames = frame = None  # the parts read are let go: only the frame yielded is held while the caller works
        yield block


def _score_frame(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame({"participant_id": pd.Categorical([]), "date": pd.Series(dtype="datetime64[ns]"),
                             "output": pd.Categorical([]), "value": pd.Series(dtype="float64")})
    out = pd.concat(frames, ignore_index=True)
    return out.astype({"participant_id": "category", "output": "category"})


def read_round_scores(
    base: paths.StorePath,
    run_id: str,
    table: str,
    *,
    outputs: t.Collection[str] | None = None,
    prefix: str | None = None,
    participants: t.Collection[str] | None = None,
    filesystem=None,
) -> pd.DataFrame:
    """A **complete** stream round's score table, its parts concatenated, only the rows asked for.

    Each part is narrowed as it is read (``outputs``, the names; ``prefix``, a name's beginning;
    ``participants``), inside the parquet read, before anything becomes a pandas frame, and the rows
    kept are gated (``schema.assert_scores``): everything the evaluation reads passed the scores
    contract, and every part was gated whole when it was written (:func:`encode_score_part`). So
    memory and time follow the rows asked for, never the round's whole table (an ensemble round's
    ``feature_scores`` at cohort scale runs to hundreds of millions of rows). ``participant_id`` and ``output``
    come back as categoricals and ``run_id`` is dropped: the narrow working form the evaluation reads
    (``analysis.novelty``), not the contract's. :func:`iter_round_scores` reads it a few parts at a time.

    Raises
    ------
    FileNotFoundError
        The round has no manifest.
    ValueError
        The round is not complete, or a part its manifest counts is missing.
    """
    frames = list(iter_round_scores(base, run_id, table, outputs=outputs, prefix=prefix, participants=participants,
                                    filesystem=filesystem))
    return frames[0] if frames else _score_frame([])


def list_runs(base: paths.StorePath, *, filesystem=None) -> list[str]:
    """Every flat run id under a base (``pretrain-*``, ``predict-*``), sorted. Reads listings only, opens no file.

    The tree's rounds are listed by :func:`list_rounds`."""
    paths.location(base, filesystem)
    directory = runs_dir(base)
    if not paths.exists(directory, filesystem):
        return []
    return sorted(
        name
        for name, is_file in paths.list_dir(directory, filesystem)
        if not is_file and schema.RUN_ID_PATTERN.fullmatch(name)
    )


#: Each level's directory name in the tree: its word, a readable label (none for a setting) and the level's hash
#: (:func:`round_id`). The one grammar of the tree's directory names, which :func:`list_level` walks by.
LEVEL_DIR_PATTERNS: dict[str, re.Pattern[str]] = {
    "task": re.compile(r"^task-[A-Za-z0-9._-]+-[0-9a-f]{16}$"),
    "learner": re.compile(r"^learner-[A-Za-z0-9._-]+-[0-9a-f]{16}$"),
    "setting": re.compile(r"^setting-[0-9a-f]{16}$"),
    "round": re.compile(rf"^round-(?:o\d+-)?(?:{'|'.join(schema.ROUND_ROLES)})-[0-9a-f]{{16}}$"),
}


def list_level(where: paths.StorePath, level: str, *, filesystem=None) -> list[str]:
    """The directories of one level directly under ``where`` (``runs/`` for ``task``, else the parent level's
    directory), sorted: those named as :data:`LEVEL_DIR_PATTERNS` names the level, so a directory beside them that is
    no level of the tree (a ``learner-notes/``, a ``setting-old/`` copied aside) is never walked. Opens no file."""
    paths.location(where, filesystem)
    return sorted(name for name, is_file in paths.list_dir(where, filesystem)
                  if not is_file and LEVEL_DIR_PATTERNS[level].fullmatch(name))


def list_rounds(base: paths.StorePath, *, filesystem=None) -> list[str]:
    """Every round id in the tree under a base, sorted. Walks the four levels' listings, opens no file."""
    paths.location(base, filesystem)
    directory = runs_dir(base)
    if not paths.exists(directory, filesystem):
        return []
    found = []
    for task in list_level(directory, "task", filesystem=filesystem):
        for learner in list_level(paths.join(directory, task), "learner", filesystem=filesystem):
            for setting in list_level(paths.join(directory, task, learner), "setting", filesystem=filesystem):
                for rnd in list_level(paths.join(directory, task, learner, setting), "round", filesystem=filesystem):
                    found.append("/".join([task, learner, setting, rnd]))
    return found


__all__ = [
    "SCORE_PART_ROW_GROUP",
    "SCORE_TABLES",
    "list_score_parts",
    "AMEND_ATTEMPTS",
    "AMEND_ATTEMPTS_REMOTE",
    "AMEND_WAIT_S",
    "AMEND_WAIT_S_REMOTE",
    "ATTRIBUTIONS_NAME",
    "ATTRIBUTION_DICTIONARY_COLUMNS",
    "ATTRIBUTION_ROW_GROUP_COLUMNS",
    "ATTRIBUTION_INDEX_BATCH_ROWS",
    "ATTRIBUTION_INDEX_COLUMNS",
    "ATTRIBUTION_UNIT_COLUMNS",
    "AttributionIndex",
    "BuildRead",
    "EXPLAIN_LOSSES_NAME",
    "EXPLAIN_PIECES_DIRNAME",
    "EXPLAIN_PIECE_NAME",
    "CHECKPOINTS_DIRNAME",
    "EMBEDDINGS_DIRNAME",
    "STANDARDISATION_FILENAME",
    "EMBEDDING_PART_PATTERN",
    "EFFECTS_NAME",
    "EXPLAIN_METRICS_FIELDS",
    "EXPLAIN_METRICS_OPTIONAL_FIELDS",
    "EXPLAIN_ROUND_FIELDS",
    "FIELD_LEVELS",
    "IMPORTANCE_NAME",
    "FINAL",
    "HISTORY_NAME",
    "KEPT_DIRNAME",
    "KEPT_NAME",
    "LEVELS",
    "LEVEL_DIR_PATTERNS",
    "LEVEL_FILES",
    "MANIFEST_NAME",
    "METRICS_FIELDS",
    "METRICS_NAME",
    "METRICS_STATUSES",
    "MODEL_DIRNAME",
    "PLOTS_DIRNAME",
    "PREDICTIONS_NAME",
    "RECORDED_PACKAGES",
    "RESERVED_NAMES",
    "ROLES",
    "RUNS_DIRNAME",
    "SCALARS_NAME",
    "SCORES_NAME",
    "SCORED_ROWS_NAME",
    "SEARCHES_DIRNAME",
    "SEARCH_FIELDS",
    "SEARCH_ID_PATTERN",
    "SELECT_PREDICTIONS_NAME",
    "SPEC_KEYS",
    "TENSORBOARD_DIRNAME",
    "TRIALS_COLUMNS",
    "TRIALS_DTYPES",
    "STATES",
    "STATUSES",
    "TRIAL_FAILED_FIELD",
    "STOPPED_BY",
    "VISIT_FIELDS",
    "VISIT_OPTIONAL_FIELDS",
    "VISIT_STATUSES",
    "VOTE_AGGREGATIONS",
    "VersionDrift",
    "WANDB_DIRNAME",
    "NoCohort",
    "RoundNotComplete",
    "RunSpec",
    "amend_budget",
    "amend_round",
    "assert_trials",
    "attribution_index",
    "clear_run_dir",
    "explain_piece_dir",
    "explain_pieces_done",
    "read_explain_piece",
    "read_explain_piece_record",
    "explain_pieces_left",
    "explain_piece_attributions",
    "remove_explain_pieces",
    "write_attributions_from_pieces",
    "write_explain_piece",
    "code_version",
    "compute_run_id",
    "failed_trial",
    "find_round",
    "finish_manifest",
    "h16",
    "level_contents",
    "level_dirs",
    "level_hashes",
    "level_labels",
    "list_embedding_parts",
    "read_standardisation",
    "write_standardisation",
    "list_level",
    "list_rounds",
    "list_runs",
    "metrics_scoring",
    "package_versions",
    "peak_device_bytes",
    "peak_rss_bytes",
    "people_fingerprint",
    "read_attribution_slice",
    "read_attributions",
    "read_effects",
    "read_embeddings",
    "read_explain_metrics",
    "read_importance",
    "read_level_file",
    "read_manifest",
    "recorded_state",
    "read_metrics",
    "read_predictions",
    "iter_round_scores",
    "read_round_scores",
    "read_scores",
    "read_scored_rows",
    "read_search",
    "read_select_predictions",
    "remove_score_parts",
    "read_build",
    "require_cohort",
    "round_id",
    "run_dir",
    "run_state",
    "runs_dir",
    "scoring_key",
    "search_id",
    "search_path",
    "split_round_id",
    "start_manifest",
    "trials_frame",
    "version_drift",
    "warn_version_drift",
    "write_attributions",
    "write_embeddings_part",
    "write_effects",
    "write_explain_metrics",
    "write_importance",
    "write_level_files",
    "write_manifest",
    "write_metrics",
    "write_predictions",
    "encode_score_part",
    "write_score_part",
    "write_scores",
    "write_scored_rows",
    "write_search",
    "write_select_predictions",
]
