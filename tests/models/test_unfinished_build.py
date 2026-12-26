"""What a model reads of a store whose last build never recorded itself as finished.

The epochs table's own state decides (``canonical.unfinished_epochs``), never the build record or the run marker:

- **half-built** (part-written, or being rebuilt beside an earlier build's file): refused at planning, the dry run
  included, saying to finish the build; nothing is written;
- **whole**: read, and so is a store with no record. The marker is not this rule's: while another run holds it, the
  table still passes planning, and the model run is refused when it registers as reading the dataset.

What is made from a whole table of such a build names that build under a field of its own (``unfinished_build_id``,
``runs.read_build``): the same experiment on two such builds is two experiments sharing no round, and one planned on a
finished build keeps the ids it had (pinned).
"""

from __future__ import annotations

import json
import os
import socket

import pytest

pytest.importorskip("torch")

from riseup.models.io import runs  # noqa: E402
from riseup.models.tasks import support  # noqa: E402
from riseup.preprocessing.io import canonical, run_marker  # noqa: E402
from riseup.run import _entry  # noqa: E402
from riseup.run import predict as predict_runner  # noqa: E402
from riseup.run import pretrain as pretrain_runner  # noqa: E402
from tests.models import _helpers  # noqa: E402
from tests.models.test_predict_runner import _argv as _predict_argv  # noqa: E402
from tests.models.test_predict_runner import _pretrained  # noqa: E402
from tests.models.test_pretrain_runner import _argv  # noqa: E402

E = 3600
FINISH = "run it again without --overwrite"


def _half_built(root) -> None:
    """A rebuild that stopped before its last batch: the epochs and coverage tables lack a shard and their marker."""
    canonical.start_build(root, command="a rebuild", overwrite=True)
    for table in canonical.PER_RESOLUTION_TABLES:
        directory = canonical.canonical_shard_dir(root, table, epoch_length_s=E)
        (directory / canonical.COMPLETE_MARKER).unlink()
        (directory / "shard_00001.parquet").unlink()
        assert canonical.canonical_table_state(root, table, epoch_length_s=E) == canonical.STATE_PARTIAL


def _runs(root) -> list[str]:
    directory = root / runs.RUNS_DIRNAME
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


@pytest.mark.parametrize("extra", [("--dry-run",), ("--max-steps", "2")])
def test_pretraining_over_a_half_built_store_is_refused_at_planning(tmp_path, capsys, extra):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    _half_built(root)
    assert pretrain_runner.main(_argv(root, *extra, model="dummy")) == 2
    assert FINISH in capsys.readouterr().err
    assert _runs(root) == []


def test_pretraining_over_a_store_emptied_by_a_stopped_rebuild_is_refused_at_planning(tmp_path, capsys):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    canonical.start_build(root, command="a rebuild", overwrite=True)
    canonical.discard_for_rebuild(root, [E])
    assert pretrain_runner.main(_argv(root, "--dry-run", model="dummy")) == 2
    assert "epochs: neither" in capsys.readouterr().err


def test_another_file_missing_at_planning_is_not_called_a_bad_configuration(tmp_path, monkeypatch):
    from riseup.models.data import reader

    def missing(*args, **kwargs):
        raise FileNotFoundError("another file")

    root = _helpers.store(tmp_path / "store", n_participants=8)
    monkeypatch.setattr(reader, "resolve_split", missing)
    with pytest.raises(FileNotFoundError, match="another file"):
        pretrain_runner.main(_argv(root, "--dry-run", model="dummy"))


@pytest.mark.parametrize("extra", [("--dry-run",), ()])
def test_predicting_over_a_half_built_store_is_refused_at_planning(tmp_path, capsys, extra):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    source = _pretrained(root)
    _half_built(root)
    assert predict_runner.main(_predict_argv(root, source, *extra)) == 2
    assert FINISH in capsys.readouterr().err
    assert _runs(root) == [source]


def test_a_task_over_a_half_built_store_is_told_to_finish_the_build_not_to_derive_coverage(tmp_path):
    """Planning an experiment, applying a kept model, explaining one and embedding read coverage first. Deriving it
    would find nothing to do until the epochs are whole."""
    root = _helpers.store(tmp_path / "store", n_participants=8)
    _half_built(root)
    with pytest.raises(support.NotSupported, match=FINISH) as refused:
        support.read_coverage(root, E)
    assert "riseup.run.coverage" not in str(refused.value)


def _another_run_is_live(root) -> None:
    run_marker.marker_path(root).write_text(json.dumps({
        "host": socket.gethostname(), "pid": os.getppid(), "command": "another run"}), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("recorded", [False, True])
def test_a_whole_table_is_read_whatever_its_build_record_says(tmp_path, recorded):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    if recorded:
        canonical.start_build(root, command="a build that never recorded itself as finished", overwrite=True)
    assert canonical.complete_build_id(root) is None
    assert len(support.read_coverage(root, E)) > 0
    assert pretrain_runner.main(_argv(root, "--max-steps", "2", model="dummy")) == 0
    (run,) = _runs(root)
    assert json.loads((root / runs.RUNS_DIRNAME / run / "manifest.json").read_text(encoding="utf-8"))[
        "canonical_build_id"] is None


@pytest.mark.parametrize("recorded", [False, True])
def test_a_whole_table_another_run_holds_passes_planning_and_the_model_run_is_refused_as_a_reader(
        tmp_path, capsys, recorded):
    root = _helpers.store(tmp_path / "store", n_participants=8)
    if recorded:
        canonical.start_build(root, command="a build that never recorded itself as finished", overwrite=True)
    _another_run_is_live(root)
    assert canonical.unfinished_epochs(root, epoch_length_s=E) is None
    assert len(support.read_coverage(root, E)) > 0
    assert pretrain_runner.main(_argv(root, "--max-steps", "2", model="dummy")) == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert _runs(root) == [] and not (root / run_marker.READING).exists()


# --- what an experiment made from a build that never recorded itself as finished is -----------------------------
#
# A build that never recorded itself as finished has no complete id (``canonical.complete_build_id``), so an
# experiment planned on one used to record an unknown build: the same experiment on two such builds was one
# experiment, and its rounds were reused across them. It now names that build under a field of its own
# (``runs.read_build``: ``unfinished_build_id``), and nothing planned on a finished build moves.

#: A finished build, written with a fixed id so the ids planned on it can be pinned.
FINISHED_BUILD = "0123456789abcdef0123456789abcdef"
#: A small experiment planned on :data:`FINISHED_BUILD` (``tests/models/test_run_tree.py``'s root, the ``fixed`` and
#: ``prior`` rungs, ``single_split``): its id and one rung's rounds, as they were before a build that never recorded
#: itself as finished had a field of its own.
FINISHED_EXPERIMENT_ID = "ex-bed1b211676db2da"
FINISHED_FIXED_ROUNDS = {
    "select": ["task-mood_trait-8feb043defc99f29/learner-hgb-22eced8505391ee4/setting-7f701656b243264a/"
               "round-o0-select-63e86e8c9eb83d4c"],
    "refit": "task-mood_trait-8feb043defc99f29/learner-hgb-22eced8505391ee4/setting-7f701656b243264a/"
             "round-o0-refit-66e15c1f9d24dc8d",
}


def _record_finished_build(root, build_id: str = FINISHED_BUILD) -> None:
    canonical.build_record_path(root).write_text(json.dumps({
        "build_id": build_id, "started_utc": "2031-01-01T00:00:00+00:00", "finished_utc": "2031-01-01T01:00:00+00:00",
        "complete": True, "command": "a finished build"}), encoding="utf-8", newline="\n")


def _planned(root, spec):
    """The experiment's plan and the id it will be recorded under (what ``riseup.run.experiment`` computes)."""
    from riseup.analysis.io import results
    from riseup.models import experiment as ex

    plan = ex.plan_experiment(root, ex.load_experiment(spec))
    return plan, results.compute_experiment_id({**ex.identity_fields(plan), "runs": {}})


def _rounds(plan) -> dict[str, dict]:
    return {row["rung"]: row["rounds"] for _, row in plan.jobs.iterrows()}


def test_an_experiment_planned_on_a_finished_build_keeps_its_ids(tmp_path):
    from riseup.models import experiment as ex
    from tests.models.test_run_tree import FIXED, PRIOR, _spec, write_root

    root = write_root(tmp_path / "root")
    _record_finished_build(root)
    plan, analysis_id = _planned(root, _spec(tmp_path / "specs", rungs={"fixed": FIXED, "prior": PRIOR}))
    assert plan.build_id == FINISHED_BUILD and "unfinished_build_id" not in ex.identity_fields(plan)
    assert analysis_id == FINISHED_EXPERIMENT_ID
    assert _rounds(plan)["fixed"] == FINISHED_FIXED_ROUNDS
    assert all("unfinished_build_id" not in spec.payload() for spec in plan.run_specs.values())


def test_an_experiment_run_on_a_finished_build_records_no_unfinished_build(tmp_path):
    """What an experiment writes on a finished build is what it wrote before: neither its record nor a kept round's
    provenance holds the unfinished build's key."""
    from riseup.analysis.io import results
    from tests.models.test_run_tree import FIXED, _run, _spec, write_root

    root = write_root(tmp_path / "root")
    _record_finished_build(root)
    spec = _spec(tmp_path / "specs", rungs={"fixed": FIXED})
    assert _run(root, spec) == 0
    _, analysis_id = _planned(root, spec)
    record = results.read_experiment(root, analysis_id).record
    assert record["canonical_build_id"] == FINISHED_BUILD and "unfinished_build_id" not in record
    kept = [json.loads(path.read_text(encoding="utf-8"))["provenance"] for path in (root / "runs").rglob("kept.json")]
    assert kept and all(p["canonical_build_id"] == FINISHED_BUILD and "unfinished_build_id" not in p for p in kept)


def test_the_same_experiment_on_two_unfinished_builds_is_two_experiments_sharing_no_round(tmp_path):
    from riseup.analysis.io import results
    from tests.models.test_run_tree import FIXED, _run, _spec, write_root

    root = write_root(tmp_path / "root")
    spec = _spec(tmp_path / "specs", rungs={"fixed": FIXED})
    first = canonical.start_build(root, command="a build that never recorded itself as finished", overwrite=True)
    assert _run(root, spec) == 0
    plan, first_id = _planned(root, spec)
    assert plan.build_id is None and plan.unfinished_build_id == first
    assert set(plan.jobs["state"]) == {"complete"}   # the same build: its rounds are found complete
    record = results.read_experiment(root, first_id).record
    assert record["canonical_build_id"] is None and record["unfinished_build_id"] == first
    for round_id in _rounds(plan)["fixed"]["select"]:
        assert runs.read_manifest(runs.run_dir(root, round_id))["spec"]["unfinished_build_id"] == first

    second = canonical.start_build(root, command="another build that never recorded itself as finished",
                                   overwrite=True)
    plan, second_id = _planned(root, spec)
    assert plan.unfinished_build_id == second and second_id != first_id
    # Its rounds are other rounds, none of them found complete from the first build.
    assert set(plan.jobs["state"]) == {"absent"}
    assert not set(_rounds(plan)["fixed"]["select"]) & set(record["runs"]["fixed"][0]["rounds"]["select"])

    # A record without the field (made on such a build before it had one) reads as before: as an unknown build's.
    canonical.build_record_path(root).unlink()
    plan, unknown_id = _planned(root, spec)
    assert plan.build_id is None and plan.unfinished_build_id is None
    old = {key: value for key, value in record.items() if key != "unfinished_build_id"}
    assert results.compute_experiment_id(old) == unknown_id and unknown_id not in (first_id, second_id)
