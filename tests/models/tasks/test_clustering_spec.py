"""A clustering task's identity and units.

- ``question`` is an axis each built preset pins: written by ``TaskSpec.to_dict`` only when it is
  not ``prediction``, so no supervised hash moves, and a clustering spec over the same labelling,
  classes, unit and split as a supervised one has another ``task_spec_hash`` and another folder.
- ``labelling: null`` is a clustering task's alone: no class field beside it, target kind
  ``none``, its resolved form loads again.
- ``split: null`` is a clustering task's alone, refused on a root holding a frozen split.
- The label-free unit build is one function (``tasks.units.unlabelled_units``), which ``apply`` calls.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import runs
from riseup.models.tasks import presets
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import targets
from riseup.models.tasks import units as task_units

UNIT = {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}
CLASSES = {"case": ["possible"], "control": ["control_b", "control_a"]}


def _labelled(task="trait_unsupervised", **extra):
    return {"task": task, "labelling": "depressive_trait", "classes": CLASSES, "positive_class": "case",
            "unit": dict(UNIT), "split": "study_v1", "representative": {"column": "subsample", "values": ["random"]},
            **extra}


def test_the_question_is_pinned_and_hashed_only_off_its_default():
    clustering = task_spec.load(_labelled())
    supervised = task_spec.load(_labelled("trait_supervised"))
    assert clustering.question == "clustering" and clustering.clustering and clustering.kind == schema.CLUSTERING
    assert supervised.question == "prediction" and supervised.kind == schema.BINARY
    assert "question" not in supervised.to_dict() and clustering.to_dict()["question"] == "clustering"
    # The same labelling, classes, unit and split, two questions, two identities.
    assert clustering.spec_hash() != supervised.spec_hash()
    # A supervised file may not ask the clustering question, nor the reverse.
    with pytest.raises(task_spec.TaskSpecError, match="pins it to 'prediction'"):
        task_spec.load(_labelled("trait_supervised", question="clustering"))
    with pytest.raises(task_spec.TaskSpecError, match="pins it to 'clustering'"):
        task_spec.load(_labelled(question="prediction"))
    # The resolved form loads again (a kept model's task).
    assert task_spec.load({**clustering.to_dict(), "task": "trait_unsupervised"}) == clustering


def test_a_supervised_spec_resolves_as_before():
    # The default question is never written, so a supervised spec's dict is the one it always was.
    resolved = task_spec.load(_labelled("trait_supervised")).to_dict()
    assert set(resolved) == {"labelling", "level", "labelling_mode", "classes", "positive_class", "target_rule",
                             "unit", "split", "matched", "representative", "report_groups"}


def test_the_task_kind_of_a_clustering_task_is_clustering_whatever_its_classes():
    assert targets.task_kind(2, question="clustering") == schema.CLUSTERING
    assert targets.task_kind(3, question="clustering") == schema.CLUSTERING
    assert targets.task_kind(0, target_kind="none", question="clustering") == schema.CLUSTERING
    with pytest.raises(ValueError, match="clustering task's only"):
        targets.task_kind(0, target_kind="none")
    three = task_spec.load({**_labelled(), "classes": {**CLASSES, "other": ["control"]}, "positive_class": None})
    assert three.kind == schema.CLUSTERING


def test_the_task_folder_reads_as_a_clustering_task():
    labelled = runs.RunSpec(verb="fit", model={"key": "kmeans"},
                            task={"spec": task_spec.load(_labelled()).to_dict()})
    assert runs.level_labels(labelled)["task"] == "depressive_trait.clustering"
    unlabelled = task_spec.load({"task": "trait_unsupervised", "labelling": None, "split": "study_v1", "unit": UNIT})
    assert runs.level_labels(runs.RunSpec(verb="fit", model={"key": "kmeans"},
                                          task={"spec": unlabelled.to_dict()}))["task"] == "clustering"
    supervised = runs.RunSpec(verb="fit", model={"key": "hgb"},
                              task={"spec": task_spec.load(_labelled("trait_supervised")).to_dict()})
    assert runs.level_labels(supervised)["task"] == "depressive_trait"
    assert schema.ROUND_ID_PATTERN.fullmatch(
        f"task-depressive_trait.clustering-{'a' * 16}/learner-kmeans-{'b' * 16}/setting-{'c' * 16}/"
        f"round-describe-{'d' * 16}")


def test_no_labelling_is_a_clustering_task_with_no_target():
    task = task_spec.load({"task": "trait_unsupervised", "labelling": None, "split": "study_v1", "unit": UNIT})
    assert task.target_kind == "none" and not task.labelled and task.classes == () and task.labelling_mode is None
    assert task.kind == schema.CLUSTERING and task.level == "participant"
    assert task_spec.load({**task.to_dict(), "task": "trait_unsupervised"}) == task
    for field, value in (("classes", CLASSES), ("positive_class", "case"), ("representative", "all"),
                         ("labelling_mode", "session"), ("target_rule", "whole_unit_in_one_state"),
                         ("matched", True)):
        with pytest.raises(task_spec.TaskSpecError, match="read a label file"):
            task_spec.load({"task": "trait_unsupervised", "labelling": None, "split": "s", "unit": UNIT,
                            field: value})
    with pytest.raises(task_spec.TaskSpecError, match="only a clustering task reads no labelling"):
        task_spec.load({"task": "trait_supervised", "labelling": None, "split": "s", "unit": UNIT})
    with pytest.raises(task_spec.TaskSpecError, match="occasion"):
        task_spec.load({"task": "trait_unsupervised", "labelling": None, "split": "s", "unit": UNIT,
                        "level": "occasion"})
    with pytest.raises(task_spec.TaskSpecError, match="task with no labelling"):
        task_spec.load({**_labelled(), "target_kind": "none"})


def test_split_null_is_a_clustering_task_alone():
    task = task_spec.load({**_labelled(), "split": None, "representative": "all"})
    assert task.split is None and task.to_dict()["split"] is None
    with pytest.raises(task_spec.TaskSpecError, match="descriptive mode only"):
        task_spec.load({**_labelled("trait_supervised"), "split": None, "representative": "all"})
    with pytest.raises(task_spec.TaskSpecError, match="names a column of the split"):
        task_spec.load({**_labelled(), "split": None})


def test_a_clustering_task_reads_groupings_not_report_groups_or_matched_sets():
    with pytest.raises(task_spec.TaskSpecError, match="refused for a clustering task"):
        task_spec.load({**_labelled(), "report_groups": {"group_b": ["control_b"]}})
    with pytest.raises(task_spec.TaskSpecError, match="refused for a clustering task"):
        task_spec.load({**_labelled(), "matched": True})
    with pytest.raises(task_spec.TaskSpecError, match="a value target is a prediction task's"):
        task_spec.load({"task": "trait_unsupervised", "target_kind": "value", "labelling": "score_total",
                        "labelling_mode": "session", "level": "session", "split": "s", "unit": UNIT})


def test_the_preset_is_built_with_its_descriptive_mode():
    preset = presets.get("trait_unsupervised")
    assert preset.built and not preset.fit_reads_labels and not preset.keep_untargeted
    assert preset.protocols == ("single_split", "nested_cv", "descriptive", "apply")


def _grid():
    return pd.DataFrame({
        "participant_id": pd.array(["b", "a", "a"], dtype="string"),
        "session_id": pd.array(["s1", "s2", "s1"], dtype="string"),
        "window_start": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-01"]),
        "window_end": pd.to_datetime(["2024-01-08", "2024-01-15", "2024-01-08"]),
    })


def test_the_label_free_unit_build_is_one_function():
    units = task_units.unlabelled_units(_grid())
    assert list(units.columns) == task_units.units_columns("none") == task_units.OBSERVATION_COLUMNS
    assert units["participant_id"].tolist() == ["a", "a", "b"] and units["outer_fold"].isna().all()
    assert not units["representative"].any() and units["set_id"].isna().all() and units["role"].isna().all()
    folds = pd.Series([0, 1], index=["a", "b"])
    subsets = pd.Series(["task_fit", "task_select"], index=["a", "b"])
    split = task_units.unlabelled_units(_grid(), task_folds=folds, task_sets=subsets)
    assert split["outer_fold"].tolist() == [0, 0, 1] and split[task_units.TASK_SET_COLUMN].tolist() == [
        "task_fit", "task_fit", "task_select"]
    task_units.assert_units(split, matched=False, level="session", task_folds=folds, task_sets=subsets,
                            target_kind="none")
    assert task_units.units_hash(split, target_kind="none") == task_units.units_hash(split, target_kind="none")


def _apply_units_as_inlined_before(grid: pd.DataFrame) -> pd.DataFrame:
    """``models.apply.application_units``' inline build at the base commit, copied verbatim."""
    from riseup.preprocessing import schema as pre_schema

    grid = grid.reset_index(drop=True)
    units = pd.DataFrame({
        "participant_id": grid["participant_id"].astype(pre_schema.ID_DTYPE),
        pre_schema.SESSION_COLUMN: grid[pre_schema.SESSION_COLUMN].astype(pre_schema.ID_DTYPE),
        "window_start": grid["window_start"].astype("datetime64[ns]"),
        "window_end": grid["window_end"].astype("datetime64[ns]"),
        "outer_fold": pd.array([pd.NA] * len(grid), dtype="Int64"),
    })
    units["representative"] = pd.array([False] * len(units), dtype="boolean")
    units["set_id"] = pd.array([pd.NA] * len(units), dtype="Int64")
    units["role"] = pd.array([pd.NA] * len(units), dtype="string")
    return units[task_units.OBSERVATION_COLUMNS].sort_values(list(schema.UNIT_KEY), kind="stable").reset_index(
        drop=True)


def test_apply_builds_its_units_with_the_one_function_byte_for_byte():
    # Moving the build into tasks.units leaves apply's units byte-identical.
    grid = _grid()
    before = _apply_units_as_inlined_before(grid)
    after = task_units.unlabelled_units(grid)
    pd.testing.assert_frame_equal(after, before)
    assert pd.util.hash_pandas_object(after).equals(pd.util.hash_pandas_object(before))
    import inspect

    from riseup.models import apply as apply_mod

    assert "task_units.unlabelled_units(grid)" in inspect.getsource(apply_mod.application_units)
