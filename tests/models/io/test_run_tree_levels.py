"""The level each ``RunSpec`` field is hashed at, and the flat runs that stay flat.

The name it pins: ``runs.FIELD_LEVELS``. What it pins:

- **four levels**, in order: task, learner, setting, round;
- **every ``RunSpec`` field hashed at exactly one level**: ``FIELD_LEVELS``
  maps every field of ``runs.SPEC_KEYS``, and nothing else, to one of ``runs.LEVELS``,
  each level holding at least one;
- **the placements** (``level`` is the **input** level, ``unit`` or ``sequence:<gap>``,
  so it is hashed at the learner; the task's level is inside ``task``): the data (cohort,
  task, label file, split, build, and pre-training's ``data``) at the task; the model's
  key and what it reads (inputs, feature store, source, weighting, the input level, the
  permutation, the objective) at the learner; the
  hyperparameters (optimiser, scheduler, run length, gradient clip) at the setting; the
  fit's own facts (folds, inner rounds, refit, seed, selection, normalisation) at the
  round. ``model`` itself is split (its key at the learner, its parameters at the
  setting), so its one entry is either of the two; the tree tests pin the split by
  behaviour (``tests/models/test_run_tree.py``);
- **the flat runs**: ``runs/pretrain-*`` and ``runs/predict-*`` stay flat, so ``runs.run_dir``,
  ``runs.list_runs`` and the readers keep accepting them (beside a tree:
  ``tests/models/test_run_tree.py``).
"""

from __future__ import annotations

import collections.abc
import dataclasses
import re

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import runs

#: Each ``RunSpec`` field and the level it is hashed at.
PLACED: dict[str, str] = {
    # task: the data -- what is learned, on which people (and pre-training's data)
    "cohort": "task",
    "task": "task",
    "labelling_id": "task",
    "split_id": "task",
    "canonical_build_id": "task",
    "unfinished_build_id": "task",
    "data": "task",
    # learner: a registered model and its inputs (the input level is the learner's)
    "level": "learner",
    "inputs": "learner",
    "feature_config": "learner",
    "source": "learner",
    "weighting": "learner",
    "permute_targets": "learner",
    "objective": "learner",
    # setting: resolved hyperparameters
    "optimiser": "setting",
    "scheduler": "setting",
    "max_steps": "setting",
    "grad_clip": "setting",
    # round: the fit only
    "folds": "round",
    "inner": "round",
    "refit": "round",
    "seed": "round",
    "selection": "round",
    "normalisation": "round",
}


def test_the_four_levels_are_task_learner_setting_round_in_that_order():
    assert runs.LEVELS == ("task", "learner", "setting", "round")


def test_every_run_spec_field_is_hashed_at_exactly_one_level():
    levels = runs.FIELD_LEVELS
    assert isinstance(levels, collections.abc.Mapping)
    fields = {f.name for f in dataclasses.fields(runs.RunSpec)}
    assert set(runs.SPEC_KEYS) == fields
    # Every field once (a mapping holds each key once), and nothing that is not a field.
    assert set(levels) == fields, (sorted(fields - set(levels)), sorted(set(levels) - fields))
    assert {level for level in levels.values()} <= set(runs.LEVELS), dict(levels)
    for name, level in levels.items():
        assert isinstance(level, str) and level in runs.LEVELS, (name, level)
    # Each level hashes something.
    assert set(levels.values()) == set(runs.LEVELS), dict(levels)


@pytest.mark.parametrize("field, level", sorted(PLACED.items()))
def test_each_field_is_hashed_at_the_level_the_spec_places_it(field, level):
    assert field in runs.SPEC_KEYS, f"{field!r} is no longer a RunSpec field"
    assert runs.FIELD_LEVELS[field] == level, (field, runs.FIELD_LEVELS[field])


def test_the_model_field_is_hashed_at_the_learner_or_the_setting():
    """The model's key names the learner, its parameters the setting; the field sits at one of the two."""
    assert runs.FIELD_LEVELS["model"] in ("learner", "setting")


# --- the flat runs stay -----------------------------------------------------------------------


def _spec(**overrides) -> runs.RunSpec:
    base = dict(
        verb="pretrain",
        model={"key": "dummy"},
        objective={"key": "next_token", "loss": "mse"},
        optimiser={"key": "adamw", "lr": 3e-4},
        scheduler={"key": "warmup_cosine"},
        max_steps=100,
        grad_clip=1.0,
        seed=1234,
        data={"window_len": 7, "channels": ["steps", "hr_avg"]},
        normalisation={"slug": "E3600_steps-hr_avg", "shards": [0, 2]},
        split_id="f1a18656fd0545ae",
        cohort="aou",
    )
    base.update(overrides)
    return runs.RunSpec(**base)


def _predictions(run_id: str, n: int = 3) -> pd.DataFrame:
    start = pd.Timestamp("2031-03-01")
    return pd.DataFrame([
        {"run_id": run_id, "participant_id": f"sub-{i:03d}", "window_start": start,
         "window_end": start + pd.Timedelta(7, "D"), "output": "surprise", "value": float(i)}
        for i in range(n)
    ]).astype(schema.PREDICTION_DTYPES)


def _embeddings(n: int = 3, d: int = 2) -> pd.DataFrame:
    start = pd.Timestamp("2031-03-01")
    frame = pd.DataFrame({
        "participant_id": pd.array([f"sub-{i:03d}" for i in range(n)], dtype="string"),
        "window_start": pd.Series([start] * n, dtype="datetime64[ns]"),
        "window_end": pd.Series([start + pd.Timedelta(1, "D")] * n, dtype="datetime64[ns]"),
    })
    for j in range(d):
        frame[f"{schema.EMBEDDING_PREFIX}{j}"] = pd.Series([0.5 + i + j for i in range(n)], dtype="float32")
    return frame


@pytest.mark.parametrize("verb", ["pretrain", "predict"])
def test_a_pretraining_or_prediction_run_keeps_its_flat_id_and_directory(tmp_path, verb):
    """``runs/<verb>-<16 hex>/``, addressed, listed and read as before the tree."""
    spec = _spec(verb=verb, source={"run_id": "pretrain-0123456789abcdef", "split": "pretrain_held_out"} if verb == "predict"
                 else {})
    run_id = runs.compute_run_id(spec)
    assert re.fullmatch(rf"{verb}-[0-9a-f]{{16}}", run_id)
    directory = runs.run_dir(tmp_path, run_id)
    assert str(directory) == str(tmp_path / "runs" / run_id)
    manifest = runs.start_manifest(spec=spec, command="test")
    runs.write_manifest(directory, runs.finish_manifest(manifest, status="complete"))
    runs.write_predictions(tmp_path, run_id, _predictions(run_id))
    assert (tmp_path / "runs" / run_id / runs.MANIFEST_NAME).is_file()
    assert (tmp_path / "runs" / run_id / runs.PREDICTIONS_NAME).is_file()
    assert runs.list_runs(tmp_path) == [run_id]
    assert runs.run_state(directory) == "complete"
    assert runs.read_manifest(directory)["spec"] == spec.payload()
    pd.testing.assert_frame_equal(runs.read_predictions(tmp_path, run_id), _predictions(run_id))


def test_an_embedding_run_stays_a_flat_predict_run(tmp_path):
    """The embedding runs ``foundation/cache.py`` writes live under ``runs/predict-*``, parts and all."""
    spec = _spec(verb="predict", model={"key": "moment_small"}, source={"weights": "published"})
    run_id = runs.compute_run_id(spec)
    runs.write_embeddings_part(tmp_path, run_id, 0, _embeddings(), d=2)
    assert (tmp_path / "runs" / run_id / runs.EMBEDDINGS_DIRNAME / "part-00000.parquet").is_file()
    assert runs.list_embedding_parts(tmp_path, run_id) == [0]
    manifest = runs.start_manifest(spec=spec, command="test", output_kind="embedding", d=2, n_parts=1)
    runs.write_manifest(runs.run_dir(tmp_path, run_id), runs.finish_manifest(manifest, status="complete"))
    table = runs.read_embeddings(tmp_path, run_id)
    assert len(table) == 3 and list(table.columns)[:3] == list(schema.EMBEDDING_KEY)
    assert run_id in runs.list_runs(tmp_path)


def test_the_walker_reads_only_the_directories_the_tree_names(tmp_path):
    """``list_level`` (and ``list_rounds`` through it) walks each level's own directories, never a stray one."""
    h = "0123456789abcdef"
    task, learner, setting, rnd = f"task-status-{h}", f"learner-dummy-{h}", f"setting-{h}", f"round-o0-select-{h}"
    tree = runs.runs_dir(tmp_path)
    (tree / task / learner / setting / rnd).mkdir(parents=True)
    for stray in (tree / "task-notes", tree / task / "learner-notes", tree / task / learner / "setting-old",
                  tree / task / learner / setting / "round-copy"):
        stray.mkdir()
    (tree / task / f"learner-file-{h}").write_text("a file, not a level", encoding="utf-8", newline="\n")
    assert runs.list_level(tree, "task") == [task]
    assert runs.list_level(tree / task, "learner") == [learner]
    assert runs.list_level(tree / task / learner, "setting") == [setting]
    assert runs.list_rounds(tmp_path) == [f"{task}/{learner}/{setting}/{rnd}"]
    assert all(runs.LEVEL_DIR_PATTERNS[level].fullmatch(name)
               for level, name in runs.split_round_id(runs.list_rounds(tmp_path)[0]).items())
