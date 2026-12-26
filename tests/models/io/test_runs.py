"""The run store, and what a ``run_id`` means."""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import runs
from riseup.preprocessing.io import run_marker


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
    start = pd.Timestamp("2022-03-01")
    return pd.DataFrame(
        [
            {
                "run_id": run_id,
                "participant_id": f"sub-{i:03d}",
                "window_start": start,
                "window_end": start + pd.Timedelta(7, "D"),
                "output": "surprise",
                "value": float(i),
            }
            for i in range(n)
        ]
    ).astype(schema.PREDICTION_DTYPES)


def _scores(run_id: str, n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_id": run_id,
                "participant_id": f"sub-{i:03d}",
                "date": pd.Timestamp("2022-03-01"),
                "output": "surprise",
                "value": float(i),
            }
            for i in range(n)
        ]
    ).astype(schema.SCORE_DTYPES)


# --- the id -------------------------------------------------------------------


def test_a_run_id_is_deterministic_and_carries_its_verb():
    run_id = runs.compute_run_id(_spec())
    assert run_id == runs.compute_run_id(_spec())
    assert run_id.startswith("pretrain-")
    assert schema.RUN_ID_PATTERN.fullmatch(run_id)


def test_key_order_in_the_spec_does_not_change_the_id():
    """Canonical JSON -- sorted keys -- so a dict literal's order is irrelevant."""
    a = _spec(model={"key": "conv", "hidden_dim": 64})
    b = _spec(model={"hidden_dim": 64, "key": "conv"})
    assert runs.compute_run_id(a) == runs.compute_run_id(b)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 999),
        ("split_id", "0000000000000000"),
        ("cohort", "icl"),
        ("model", {"key": "conv"}),
        ("model", {"key": "dummy", "d_model": 32}),
        ("objective", {"key": "masked_reconstruction", "loss": "mse", "mask_ratio": 0.3}),
        ("optimiser", {"key": "adamw", "lr": 1e-3}),
        ("scheduler", {"key": "constant"}),
        ("max_steps", 101),
        ("grad_clip", None),
        ("data", {"window_len": 14, "channels": ["steps", "hr_avg"]}),
        ("normalisation", {"slug": "E3600_steps-hr_avg", "shards": [0, 1]}),
        ("canonical_build_id", "b1"),
        ("unfinished_build_id", "b1"),
        ("labelling_id", "L1"),
        ("feature_config", "E3600_L7_S1_steps"),
        ("source", {"run_id": "pretrain-0123456789abcdef", "split": "pretrain_held_out"}),
    ],
)
def test_anything_that_changes_what_the_run_is_changes_its_id(field, value):
    """🛑 The learning rate, the schedule, the run length and the window shape are
    in: a sweep over any of them must be N runs, not one refused N-1 times."""
    assert runs.compute_run_id(_spec()) != runs.compute_run_id(_spec(**{field: value}))


def test_every_field_of_the_spec_is_hashed_and_nothing_else():
    """What is *out* of the id lives in the manifest, never as an unhashed field here.
    A top-level ``None`` is left out, so it hashes as the field's absence."""
    names = tuple(f.name for f in dataclasses.fields(runs.RunSpec))
    assert runs.SPEC_KEYS == names
    spec = _spec()
    present = {name for name in names if getattr(spec, name) is not None}
    assert set(spec.payload()) == present
    assert {"labelling_id", "canonical_build_id", "unfinished_build_id", "feature_config"} <= set(names) - present


def test_a_build_read_finished_or_not_is_two_fields_and_neither_moves_a_finished_builds_id():
    """``canonical_build_id`` names a finished build, ``unfinished_build_id`` one that never recorded itself as
    finished (the key a feature set's ``config.json`` uses for it). A run read from a finished build holds no second
    field, so its id is what it was; the same run read from an unfinished build of the same id is another run."""
    from riseup.preprocessing.io import features

    assert features.UNFINISHED_BUILD_KEY == "unfinished_build_id" and features.UNFINISHED_BUILD_KEY in runs.SPEC_KEYS
    finished = runs.BuildRead("b1", None)
    unfinished = runs.BuildRead(None, "b1")
    assert finished.current == unfinished.current == "b1" and runs.BuildRead(None, None).current is None
    assert finished.unfinished() == {} and unfinished.unfinished() == {"unfinished_build_id": "b1"}
    on_finished = _spec(canonical_build_id=finished.canonical_build_id, unfinished_build_id=finished.unfinished_build_id)
    assert "unfinished_build_id" not in on_finished.payload()
    assert runs.compute_run_id(on_finished) == runs.compute_run_id(_spec(canonical_build_id="b1"))
    on_unfinished = _spec(canonical_build_id=None, unfinished_build_id="b1")
    assert runs.compute_run_id(on_unfinished) not in (runs.compute_run_id(on_finished), runs.compute_run_id(_spec()))
    assert features.build_read(on_unfinished.payload()) == features.build_read(on_finished.payload()) == "b1"


def _build_record(root, record: dict | None) -> None:
    from riseup.preprocessing.io import canonical

    path = canonical.build_record_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if record is not None:
        path.write_text(json.dumps(record), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("record, live, read", [
    (None, False, (None, None)),                                    # no record: unknown
    ({"build_id": "b1", "complete": True}, False, ("b1", None)),     # finished
    ({"build_id": "b1", "complete": False}, False, (None, "b1")),    # stopped, its record left open
    ({"build_id": "b1", "complete": False}, True, (None, "b1")),     # running: the same build, unfinished
    ({"build_id": "", "complete": False}, False, (None, None)),      # an open record naming no id: unknown
])
def test_read_build_names_a_finished_build_or_an_unfinished_one_running_or_stopped(tmp_path, record, live, read):
    import os
    import socket

    from riseup.preprocessing.io import canonical, run_marker

    _build_record(tmp_path, record)
    if live:
        run_marker.marker_path(tmp_path).write_text(json.dumps({
            "host": socket.gethostname(), "pid": os.getppid(), "command": "a build"}), encoding="utf-8", newline="\n")
        assert canonical.last_build(tmp_path).state == canonical.BUILD_RUNNING
    built = runs.read_build(tmp_path)
    assert tuple(built) == read and built.current == (read[0] or read[1])


def test_a_refusal_says_rebuilt_for_a_finished_build_and_started_for_an_unfinished_one():
    assert runs.BuildRead("b1", None).since() == "the tables have since been rebuilt (build b1)"
    assert runs.BuildRead(None, "b1").since() == "another build of the tables has been started since (build b1)"


def test_a_new_optional_field_changes_no_existing_id():
    """A field defaulting to None, meaning 'as before', costs no run its id."""
    grown = dataclasses.make_dataclass(
        "GrownSpec", [("init_from", "str | None", dataclasses.field(default=None))],
        bases=(runs.RunSpec,), frozen=True,
    )
    fields = {f.name: getattr(_spec(), f.name) for f in dataclasses.fields(runs.RunSpec)}
    assert runs.compute_run_id(grown(**fields)) == runs.compute_run_id(_spec())
    assert runs.compute_run_id(grown(**fields, init_from="model-x")) != runs.compute_run_id(_spec())


def test_a_none_inside_a_parameter_dict_is_still_hashed():
    """Only the top level drops None: an explicit None parameter may mean 'off'."""
    with_none = _spec(model={"key": "dummy", "dropout": None})
    assert runs.compute_run_id(with_none) != runs.compute_run_id(_spec())


def test_a_spec_rebuilt_from_a_manifest_hashes_to_its_directory_name(tmp_path):
    spec = _spec()
    manifest = runs.start_manifest(spec=spec, command="x")
    rebuilt = runs.RunSpec.from_payload(json.loads(json.dumps(manifest["spec"])))
    assert runs.compute_run_id(rebuilt) == manifest["run_id"]


def test_the_verb_must_be_one_of_the_three():
    with pytest.raises(ValueError, match="verb must be one of"):
        _spec(verb="train")


def test_a_model_without_a_registry_key_is_refused():
    with pytest.raises(ValueError, match="registry key"):
        _spec(model={"d_model": 16})


def test_a_run_directory_refuses_a_name_that_is_not_a_run_id(tmp_path):
    """It becomes a path segment, the same discipline ``ID_PATTERN`` enforces."""
    with pytest.raises(ValueError, match="does not match"):
        runs.run_dir(tmp_path, "../../etc")
    with pytest.raises(ValueError, match="does not match"):
        runs.run_dir(tmp_path, "20260920T194512-causal_transformer-3fa9c1")


# --- the state ----------------------------------------------------------------


def _directory(tmp_path, spec=None):
    return runs.run_dir(tmp_path, runs.compute_run_id(spec or _spec()))


def test_run_state_walks_absent_to_running_to_complete(tmp_path):
    directory = _directory(tmp_path)
    assert runs.run_state(directory) == "absent"
    with run_marker.hold(directory, command="test"):
        runs.write_manifest(directory, runs.start_manifest(spec=_spec(), command="test"))
        assert runs.run_state(directory) == "running"
    manifest = runs.read_manifest(directory)
    runs.write_manifest(directory, runs.finish_manifest(manifest, status="complete"))
    assert runs.run_state(directory) == "complete"


def test_a_stale_marker_is_resumable_not_a_conflict(tmp_path):
    """🛑 A crash and a conflict must not look the same.

    Refusing a dead marker would make every crash need manual cleanup; treating
    a live one as resumable would let two processes write one directory.
    """
    directory = _directory(tmp_path)
    runs.write_manifest(directory, runs.start_manifest(spec=_spec(), command="test"))
    marker = {"host": socket.gethostname(), "pid": 999_999_999, "command": "test"}
    (directory / run_marker.MARKER).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
    assert runs.run_state(directory) == "resumable"


def test_a_marker_from_another_machine_reads_as_running_never_as_resumable(tmp_path):
    """On a bucket root two VMs share one run store; liveness is the marker's to
    answer, and a host it cannot check is a refusal, not a resume."""
    directory = _directory(tmp_path)
    runs.write_manifest(directory, runs.start_manifest(spec=_spec(), command="test"))
    marker = {"host": "some-other-vm", "pid": os.getpid(), "command": "test"}
    (directory / run_marker.MARKER).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
    assert runs.run_state(directory) == "running"


@pytest.mark.parametrize("on_a_bucket", [False, True])
def test_the_process_holding_the_marker_reads_the_manifest_and_clears_all_but_the_marker(tmp_path, on_a_bucket):
    """Under its own marker a run reads ``running`` from ``run_state``; ``recorded_state`` gives what the manifest
    says, and ``clear_run_dir`` deletes every file and folder but the marker, locally and on a bucket."""
    from pyarrow import fs

    if on_a_bucket:
        (tmp_path / "bucket").mkdir()
        filesystem = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
        directory = "gs://bucket/runs/pretrain-0123456789abcdef"
        local = tmp_path / "bucket" / "runs" / "pretrain-0123456789abcdef"
    else:
        filesystem, directory = None, _directory(tmp_path)
        local = directory
    assert runs.recorded_state(directory, filesystem=filesystem) == "absent"
    runs.clear_run_dir(directory, filesystem=filesystem)  # nothing there: no error
    manifest = runs.start_manifest(spec=_spec(), command="test")
    runs.write_manifest(directory, runs.finish_manifest(manifest, status="complete"), filesystem=filesystem)
    (local / "tensorboard").mkdir()
    (local / "tensorboard" / "events.out.tfevents.1.riseup.1.0").write_bytes(b"x")
    (local / "scalars.jsonl").write_text("{}\n", encoding="utf-8", newline="\n")
    with run_marker.hold(directory, command="test", filesystem=filesystem):
        assert runs.run_state(directory, filesystem=filesystem) == "running"
        assert runs.recorded_state(directory, filesystem=filesystem) == "complete"
        runs.clear_run_dir(directory, filesystem=filesystem)
        assert sorted(p.name for p in local.iterdir()) == [run_marker.MARKER]
        assert runs.recorded_state(directory, filesystem=filesystem) == "absent"


def test_a_clear_killed_midway_never_leaves_a_complete_manifest_over_what_it_cleared(tmp_path, monkeypatch):
    """The manifest says a run is complete, and ``kept.json`` that its round keeps a model: each goes before anything
    it vouches for, whatever order the directory lists its entries in, so a clear killed after its first removals
    leaves a run that no longer reads complete, never a ``complete`` manifest over half its files."""
    from riseup.preprocessing.io import paths

    directory = _directory(tmp_path)
    manifest = runs.start_manifest(spec=_spec(), command="test")
    runs.write_manifest(directory, runs.finish_manifest(manifest, status="complete"))
    (directory / runs.KEPT_NAME).write_text("{}", encoding="utf-8", newline="\n")
    (directory / runs.CHECKPOINTS_DIRNAME).mkdir()
    (directory / runs.CHECKPOINTS_DIRNAME / "latest.pt").write_bytes(b"x")
    (directory / "history.parquet").write_bytes(b"x")
    records = (runs.MANIFEST_NAME, runs.KEPT_NAME)
    listed = paths.list_dir
    # The records listed last: the order a directory listing may give them in.
    monkeypatch.setattr(paths, "list_dir", lambda d, f: sorted(listed(d, f), key=lambda e: e[0] in records))
    removed: list[str] = []

    def killed_after_two(remove):
        def removal(target, filesystem):
            if len(removed) == 2:
                raise RuntimeError("killed")
            removed.append(str(target).rsplit("/", 1)[-1].rsplit("\\", 1)[-1])
            remove(target, filesystem)
        return removal

    monkeypatch.setattr(paths, "remove_file", killed_after_two(paths.remove_file))
    monkeypatch.setattr(paths, "remove_tree", killed_after_two(paths.remove_tree))
    with pytest.raises(RuntimeError, match="killed"):
        runs.clear_run_dir(directory)
    assert removed == list(records)
    assert runs.recorded_state(directory) == "absent"
    assert runs.run_state(directory) == "absent"


@pytest.mark.parametrize("status", ["failed", "stopped"])
def test_a_failed_or_stopped_run_is_resumable(tmp_path, status):
    directory = _directory(tmp_path)
    manifest = runs.start_manifest(spec=_spec(), command="test")
    runs.write_manifest(directory, runs.finish_manifest(manifest, status=status))
    assert runs.run_state(directory) == "resumable"


def test_a_stale_marker_with_no_manifest_is_absent(tmp_path):
    """Something wrote the marker and died before the record; a fresh run replaces it."""
    directory = _directory(tmp_path)
    directory.mkdir(parents=True)
    marker = {"host": socket.gethostname(), "pid": 999_999_999, "command": "test"}
    (directory / run_marker.MARKER).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
    assert runs.run_state(directory) == "absent"


# --- the manifest ------------------------------------------------------------


def test_the_manifest_records_the_spec_the_code_version_and_the_ledger(tmp_path):
    """Budget and tuning effort are *measured*, not remembered; the code
    version is recorded beside them, and deliberately not hashed."""
    directory = _directory(tmp_path)
    manifest = runs.start_manifest(spec=_spec(), command="python -m riseup.run.pretrain")
    manifest = runs.finish_manifest(manifest, status="complete", ledger={"gpu": "T4", "wall_s": 91.2})
    runs.write_manifest(directory, manifest)
    read = runs.read_manifest(directory)
    assert read["spec"]["split_id"] == "f1a18656fd0545ae"
    assert read["spec"]["seed"] == 1234
    assert "code_version" in read and "code_version" not in read["spec"]
    assert read["ledger"]["gpu"] == "T4"
    assert read["status"] == "complete" and read["finished_utc"]


def test_every_manifest_records_the_code_and_the_package_versions_read_once_per_process():
    """pre-training, predict, embedding, apply and explain runs too, through
    ``runs.start_manifest``; explanations' libraries are among the recorded packages."""
    manifest = runs.start_manifest(spec=_spec(), command="x")
    assert manifest["packages"] == runs.package_versions() and "numpy" in manifest["packages"]
    assert {"shap", "captum"} <= set(runs.RECORDED_PACKAGES)
    assert "packages" not in manifest["spec"] and "code_version" not in manifest["spec"]
    assert runs.code_version() is runs.code_version() or runs.code_version() is None


@pytest.mark.parametrize("recorded, expected", [
    ({}, []),  # nothing recorded: nothing to compare
    ({"code_version": None, "packages": {}}, []),  # outside a checkout: unknown, never a difference
    ({"code_version": "0" * 40}, ["code " + "0" * 40 + " -> {code}"]),
    ({"packages": {"numpy": "0.0.1"}}, ["numpy 0.0.1 -> {numpy}"]),
    ({"packages": {"not-a-package-here": "1.0"}}, ["not-a-package-here 1.0 -> not installed"]),
])
def test_version_drift_names_each_difference(recorded, expected):
    current = {"code": runs.code_version(), "numpy": runs.package_versions()["numpy"]}
    if current["code"] is None and any("code" in e for e in expected):
        pytest.skip("not a git checkout")
    same = {"code_version": runs.code_version(), "packages": runs.package_versions()}
    assert runs.version_drift(same) == []
    assert runs.version_drift(recorded) == [e.format(**current) for e in expected]


def test_a_runs_own_library_is_compared_by_its_installed_version_not_reported_missing():
    """A library outside ``RECORDED_PACKAGES`` that a run recorded (an embedder's, by distribution name) is read
    where installed: unchanged says nothing, another version is named, one not installed is said so."""
    import importlib.metadata

    pytest.importorskip("safetensors")  # the models extra's
    installed = importlib.metadata.version("safetensors")
    assert "safetensors" not in runs.RECORDED_PACKAGES
    assert runs.package_versions(["safetensors"]) == {**runs.package_versions(), "safetensors": installed}
    assert "a-distribution-installed-nowhere" not in runs.package_versions(["a-distribution-installed-nowhere"])
    assert runs.version_drift({"packages": {"safetensors": installed}}) == []
    assert runs.version_drift({"packages": {"safetensors": "0.0.1"}}) == [f"safetensors 0.0.1 -> {installed}"]


def test_a_reused_result_under_other_versions_warns_naming_the_differences_not_the_result():
    """One wording for every result with the same difference: it names the differences, never the result."""
    import warnings

    old = {"code_version": None, "packages": {**runs.package_versions(), "numpy": "0.0.1"}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            runs.warn_version_drift(dict(old, run_id=f"fit-{_}"), reused="a complete fit round")
        assert runs.warn_version_drift({"packages": runs.package_versions()}, reused="a complete fit round") == []
    drifted = [w for w in caught if issubclass(w.category, runs.VersionDrift)]
    assert len(drifted) == 3 and len({str(w.message) for w in drifted}) == 1
    assert "numpy 0.0.1 -> " in str(drifted[0].message) and "fit-" not in str(drifted[0].message)


def test_an_unknown_status_is_refused(tmp_path):
    with pytest.raises(ValueError, match="status must be one of"):
        runs.write_manifest(_directory(tmp_path), {"status": "probably fine"})


def test_code_version_names_the_checkout_or_nothing():
    version = runs.code_version()
    if version is None:
        pytest.skip("not a git checkout")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8").stdout.strip()
    assert version in (head, head + "-dirty")


# --- the tables --------------------------------------------------------------


def test_predictions_are_validated_before_any_bytes_are_written(tmp_path):
    """🛑 A half-written store is worse than none: it looks like a smaller one."""
    run_id = runs.compute_run_id(_spec())
    bad = _predictions(run_id)
    bad.loc[0, "value"] = None
    with pytest.raises(schema.SchemaError):
        runs.write_predictions(tmp_path, run_id, bad)
    assert not (runs.run_dir(tmp_path, run_id) / runs.PREDICTIONS_NAME).exists()


def test_predictions_round_trip(tmp_path):
    run_id = runs.compute_run_id(_spec())
    written = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, written)
    pd.testing.assert_frame_equal(written, runs.read_predictions(tmp_path, run_id))


def test_scores_round_trip(tmp_path):
    run_id = runs.compute_run_id(_spec())
    written = _scores(run_id)
    runs.write_scores(tmp_path, run_id, written)
    pd.testing.assert_frame_equal(written, runs.read_scores(tmp_path, run_id))


def test_reading_a_table_that_is_not_there_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="predictions.parquet"):
        runs.read_predictions(tmp_path, runs.compute_run_id(_spec()))


def test_list_runs_reports_directories_and_ignores_anything_else(tmp_path):
    for spec in (_spec(), _spec(verb="predict")):
        runs.write_manifest(_directory(tmp_path, spec), runs.start_manifest(spec=spec, command="x"))
    (tmp_path / runs.RUNS_DIRNAME / "notes.txt").write_text("stray", encoding="utf-8", newline="\n")
    (tmp_path / runs.RUNS_DIRNAME / "scratch").mkdir()
    listed = runs.list_runs(tmp_path)
    assert len(listed) == 2
    assert all(schema.RUN_ID_PATTERN.fullmatch(r) for r in listed)


def test_listing_a_root_with_no_runs_is_empty_not_an_error(tmp_path):
    assert runs.list_runs(tmp_path) == []
