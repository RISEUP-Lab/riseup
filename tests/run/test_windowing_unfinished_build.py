"""``riseup.run.windowing`` over a store whose last build never recorded itself as finished.

Such a record says nothing about the tables: a rebuild stopped half-way leaves part of the cohort, and a build
stopped after its last table leaves all of it. What is defended, on a single-file store and a sharded one:

- **half-rebuilt** (the epochs table the sweep reads is not complete): refused, exit 1, before a row is read, with a
  step that works; once the build is finished the same command sweeps;
- **whole, the record still open**: swept, its build recorded as unknown, a missing coverage table included (the
  sweep reads none);
- **a resume never blends builds**: a part-written feature set that read another build than the open one is refused
  until it is recomputed, and one that read the same build, or an unknown one, is resumed. A set begun over an open
  record records that build beside ``canonical_build_id``, so it is known from the next one;
- **what changed before the run marker was held**: the build is read again under it, so a sweep planned over tables
  that another run has since rebuilt, or left half-rebuilt, writes nothing;
- a build still running is a run in progress (exit 4); a store with no build record is swept.

The store is the kept-models fixture root (``tests/models/_kept_root``), six people, swept in three batches of two.
"""

from __future__ import annotations

import contextlib
import json

import pytest

from riseup.preprocessing.io import canonical, features, run_marker
from riseup.run import _entry
from riseup.run import windowing
from tests.models import _kept_root as kr

SLUG = kr.STORE
E = 3600


def _argv(root, *extra) -> list[str]:
    return ["--data-root", str(root), "--epoch-length-s", str(E), "--signal-column", "steps",
            "--window-length", "7", "--window-step-size", "7", "--max-gap-days", "1",
            "--descriptive-gate", "observed", "--hourly-wear-rule", "flag_or_signal",
            "--max-signal-value", "15000", "--cosinor-transform", "log1p", "--batch-size", "2", *extra]


def _tables(root) -> dict:
    """The epochs table, the one the fixture root holds and the sweep reads, and the plan dealing the six people to
    three shards."""
    held = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=E, progress=False)
    plan = canonical.plan_shards(kr.people(6), persons_per_shard=2)
    return {"held": held, "plan": plan}


def _write_shards(root, made: dict, shards) -> None:
    for shard in shards:
        members = set(made["plan"].loc[made["plan"]["shard_idx"] == shard, "participant_id"].astype(str))
        canonical.write_canonical_shard(
            {name: t[t["participant_id"].astype(str).isin(members)].reset_index(drop=True)
             for name, t in made["held"].items()},
            root, shard_idx=shard, shard_index=made["plan"], epoch_length_s=E)


def _finalize(root, made: dict) -> None:
    canonical.finalize_canonical_table(root, "epochs", shard_index=made["plan"], epoch_length_s=E)


@pytest.fixture(params=["single-file", "sharded"])
def root(request, tmp_path):
    """The store whole, in each layout, its build recorded as finished."""
    root = kr.write_root(tmp_path / "root", n_people=6, labels=False, split=False)
    build_id = canonical.start_build(root, command="a build", overwrite=True)
    if request.param == "sharded":
        made = _tables(root)
        canonical.discard_for_rebuild(root, [E])
        _write_shards(root, made, range(3))
        _finalize(root, made)
        assert canonical.read_shard_index(root, "epochs", epoch_length_s=E) is not None
    canonical.finish_build(root, build_id)
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=E) == canonical.STATE_COMPLETE
    return root


def _open_record(root) -> str:
    """A build recorded as started and never finished, every table as it was; no run holds the dataset's marker."""
    build_id = canonical.start_build(root, command="a rebuild", overwrite=True)
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    return build_id


def _build_of(root) -> str | None:
    return json.loads((features.config_dir(root, SLUG) / "config.json").read_text(encoding="utf-8"))[
        "canonical_build_id"]


def _complete(root) -> bool:
    return features.is_feature_store_complete(root, SLUG)


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_a_half_rebuilt_store_is_refused_before_a_row_is_read_and_swept_once_the_build_is_finished(
        root, extra, monkeypatch, capsys):
    made = _tables(root)
    build_id = _open_record(root)
    canonical.discard_for_rebuild(root, [E])  # as an --overwrite rebuild does before its first batch
    _write_shards(root, made, [0])
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=E) == canonical.STATE_PARTIAL
    with monkeypatch.context() as patch:
        patch.setattr(windowing, "read_batch", lambda *a, **k: pytest.fail("read a row"))
        assert windowing.main(_argv(root, *extra)) == 1
    err = capsys.readouterr().err
    assert "did not finish" in err and "finish the build first, by running it again without --overwrite" in err
    assert not features.config_dir(root, SLUG).exists()
    _write_shards(root, made, [1, 2])
    _finalize(root, made)
    canonical.finish_build(root, build_id)
    assert windowing.main(_argv(root)) == 0
    assert _complete(root) and _build_of(root) == build_id


def test_a_table_being_rebuilt_beside_an_earlier_builds_file_is_half_rebuilt(tmp_path):
    """The earlier build's single file still reads: the state that reads as success."""
    root = kr.write_root(tmp_path / "root", n_people=6, labels=False, split=False)
    _open_record(root)
    _write_shards(root, _tables(root), [0])
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=E) == canonical.STATE_STALE
    assert windowing.main(_argv(root)) == 1


def test_a_build_stopped_before_its_first_shard_is_half_rebuilt(root):
    _open_record(root)
    canonical.discard_for_rebuild(root, [E])
    assert windowing.main(_argv(root)) == 1


def test_a_whole_store_with_an_open_record_is_swept_with_its_build_unknown(root):
    _open_record(root)
    assert windowing.main(_argv(root)) == 0
    assert _complete(root) and _build_of(root) is None


def test_missing_coverage_does_not_hold_a_sweep_back(root):
    """A build may leave its record open because coverage is still to derive; the sweep reads the epochs alone."""
    from riseup.preprocessing.io import paths

    paths.remove_tree(canonical.table_dir(root, "coverage"), None)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=E) == canonical.STATE_ABSENT
    _open_record(root)
    assert windowing.main(_argv(root)) == 0 and _complete(root)


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_a_length_the_store_never_held_is_said_as_before_not_as_an_unfinished_build(root, extra, capsys):
    """Finishing the build would not bring it, so the refusal must not say to: it is a bad option, in one line."""
    _open_record(root)
    argv = [a if a != str(E) else "60" for a in _argv(root, *extra)]
    assert windowing.main(argv) == _entry.EXIT_BAD_OPTIONS
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == (f"error: --epoch-length-s: the dataset folder {root} holds no epochs table at 60 s; its "
                           f"epochs tables are at {E} s")


def test_a_resume_that_would_blend_two_builds_is_refused_until_the_features_are_recomputed(root, capsys):
    finished = _build_of_a_part_written_set(root)
    _open_record(root)  # another build, started since
    assert windowing.main(_argv(root)) == 1
    err = capsys.readouterr().err
    assert finished in err and "--overwrite" in err and "replaces the features only" in err
    assert not _complete(root)
    tables = canonical.read_build_record(root)
    assert windowing.main(_argv(root, "--overwrite")) == 0
    assert _complete(root) and _build_of(root) is None
    assert canonical.read_build_record(root) == tables  # the tables' build untouched


def test_a_resume_of_a_set_that_read_the_open_build_is_allowed(root):
    finished = _build_of_a_part_written_set(root)
    record = {**canonical.read_build_record(root), "complete": False, "finished_utc": None}
    canonical.build_record_path(root).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    last = canonical.last_build(root)
    assert last.state == canonical.BUILD_STOPPED and last.build_id == finished
    assert windowing.main(_argv(root)) == 0
    assert _complete(root) and _build_of(root) == finished


def _begun_over_an_open_record(root) -> str:
    """One batch of three swept over a whole store whose build never recorded itself as finished; that build's id."""
    build_id = _open_record(root)
    assert windowing.main(_argv(root, "--shards", "0")) == 0
    assert not _complete(root) and _build_of(root) is None
    return build_id


def test_a_set_begun_over_an_open_record_is_not_resumed_once_the_tables_are_rebuilt(root, capsys):
    unfinished = _begun_over_an_open_record(root)
    rebuilt = canonical.start_build(root, command="a rebuild", overwrite=True)
    canonical.finish_build(root, rebuilt)
    assert windowing.main(_argv(root)) == 1
    err = capsys.readouterr().err
    assert unfinished in err and rebuilt in err and not _complete(root)
    assert windowing.main(_argv(root, "--overwrite")) == 0 and _build_of(root) == rebuilt
    assert features.UNFINISHED_BUILD_KEY not in features.read_config(root, SLUG)


@pytest.mark.parametrize("closed", [False, True])
def test_a_set_begun_over_an_open_record_is_resumed_over_the_same_build(root, closed):
    build_id = _begun_over_an_open_record(root)
    if closed:
        canonical.finish_build(root, build_id)
    assert windowing.main(_argv(root)) == 0
    assert _complete(root) and _build_of(root) is None


def test_a_set_that_recorded_no_build_at_all_is_resumed(root):
    """Begun before sets recorded an unfinished build, or over a store with no build record: unknown, never out of
    date."""
    _begun_over_an_open_record(root)
    config = features.read_config(root, SLUG)
    config.pop(features.UNFINISHED_BUILD_KEY, None)
    features.config_path(root, SLUG).write_text(json.dumps(config), encoding="utf-8", newline="\n")
    canonical.finish_build(root, canonical.start_build(root, command="a rebuild", overwrite=True))
    assert windowing.main(_argv(root)) == 0 and _complete(root)


def test_a_model_reads_a_set_by_the_unfinished_build_it_recorded_and_hashes_no_more_than_before(root):
    """The learner id hashes the configuration ``tabular.check_store`` returns: neither the unfinished build's id nor
    the version of RISE UP is in it. The set is refused once the tables are known to be rebuilt, as any set of another build."""
    from riseup.models.data import tabular
    from riseup.models.tasks import spec as task_spec

    build_id = _open_record(root)
    assert windowing.main(_argv(root)) == 0
    stored = features.read_config(root, SLUG)
    assert stored[features.UNFINISHED_BUILD_KEY] == build_id and stored["canonical_build_id"] is None
    unit = task_spec.UnitSpec(epoch_length_s=E, length=7, step_size=7, max_gap_days=1, anchor="calendar")
    read = tabular.check_store(root, SLUG, unit)
    assert read == {k: v for k, v in stored.items() if k not in (features.UNFINISHED_BUILD_KEY, "riseup_version")}
    assert set(stored) - set(read) == set(features.UNHASHED_CONFIG_KEYS)
    canonical.finish_build(root, build_id)
    assert tabular.check_store(root, SLUG, unit) == read
    canonical.finish_build(root, canonical.start_build(root, command="a rebuild", overwrite=True))
    with pytest.raises(ValueError, match=f"swept from build {build_id}"):
        tabular.check_store(root, SLUG, unit)


def _build_of_a_part_written_set(root) -> str:
    """One batch of three swept under the finished build, whose id the set records."""
    assert windowing.main(_argv(root, "--shards", "0")) == 0
    assert not _complete(root)
    recorded = _build_of(root)
    assert recorded and recorded == canonical.complete_build_id(root)
    return recorded


def _before_the_marker(monkeypatch, change) -> None:
    """Have ``change`` happen after the sweep was planned and before it holds the dataset's run marker."""
    real = run_marker.hold

    @contextlib.contextmanager
    def hold(*args, **kwargs):
        change()
        with real(*args, **kwargs) as path:
            yield path

    monkeypatch.setattr(windowing.run_marker, "hold", hold)


def test_tables_rebuilt_after_the_sweep_was_planned_are_not_swept(root, monkeypatch, capsys):
    _before_the_marker(monkeypatch, lambda: canonical.finish_build(
        root, canonical.start_build(root, command="another run", overwrite=True)))
    assert windowing.main(_argv(root)) == 1
    assert "rebuilt while this sweep was being planned" in capsys.readouterr().err
    assert not features.config_dir(root, SLUG).exists()


def test_tables_left_half_rebuilt_after_the_sweep_was_planned_are_not_swept(root, monkeypatch, capsys):
    def a_rebuild_that_stops():
        _open_record(root)
        canonical.discard_for_rebuild(root, [E])

    _before_the_marker(monkeypatch, a_rebuild_that_stops)
    assert windowing.main(_argv(root)) == 1
    assert "finish the build first" in capsys.readouterr().err
    assert not features.config_dir(root, SLUG).exists()


def test_the_build_recorded_is_the_one_read_under_the_marker(root, monkeypatch):
    """A build that only closes its record meanwhile left the same tables: the sweep runs and records it."""
    build_id = _open_record(root)
    _before_the_marker(monkeypatch, lambda: canonical.finish_build(root, build_id))
    assert windowing.main(_argv(root)) == 0
    assert _build_of(root) == build_id


def test_a_resolution_not_written_yet_beside_an_unfinished_one_is_said_as_it_is(root, capsys):
    made = _tables(root)
    _open_record(root)
    canonical.discard_for_rebuild(root, [E])
    _write_shards(root, made, [0])
    assert windowing.main([a if a != str(E) else "60" for a in _argv(root)]) == 1
    err = capsys.readouterr().err
    assert "no 60 s epochs table is there to sweep (only an unfinished one at 3600 s)" in err
    assert "left the 60 s epochs table unfinished" not in err


def test_a_build_still_running_is_a_run_in_progress(root, capsys):
    _open_record(root)
    with run_marker.hold(root, command="a rebuild"):
        assert canonical.last_build(root).state == canonical.BUILD_RUNNING
        assert windowing.main(_argv(root, "--dry-run")) == _entry.EXIT_RUN_IN_PROGRESS
    assert "a run is writing this dataset now" in capsys.readouterr().err


def test_a_store_with_no_build_record_is_swept(tmp_path):
    root = kr.write_root(tmp_path / "root", n_people=6, labels=False, split=False)
    assert canonical.read_build_record(root) is None
    assert windowing.main(_argv(root)) == 0
    assert _build_of(root) is None  # unknown, never out of date


def test_a_feature_set_a_model_run_reads_is_not_swept_under_it_and_another_is(root, capsys):
    """Only the feature set a registered model run reads is refused: a sweep of another configuration runs beside it,
    and the model run reads the canonical tables the sweep only reads."""
    reads = run_marker.parts(tables=True, features=[SLUG])
    with run_marker.reading(root, command="python -m riseup.run.experiment", reads=reads):
        capsys.readouterr()
        assert windowing.main(_argv(root)) == _entry.EXIT_RUN_IN_PROGRESS
        assert (f"REFUSING TO START: A model run is reading feature set {SLUG!r}, which this run would write"
                in capsys.readouterr().err)
        assert not _complete(root)
    with run_marker.reading(root, command="python -m riseup.run.experiment",
                            reads=run_marker.parts(tables=True, features=["another_set"])):
        assert windowing.main(_argv(root)) == 0 and _complete(root)


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_a_length_the_store_does_not_hold_is_refused_in_one_line_before_the_settings(root, extra, capsys):
    """No build is open, so the length is simply not there: one line naming the lengths held, exit 2, nothing printed
    before it and nothing written (the sweep used to print its settings and then raise)."""
    argv = [a if a != str(E) else "60" for a in _argv(root, *extra)]
    assert windowing.main(argv) == _entry.EXIT_BAD_OPTIONS
    out, err = capsys.readouterr()
    assert out == ""
    (line,) = err.strip().splitlines()
    assert line == (f"error: --epoch-length-s: the dataset folder {root} holds no epochs table at 60 s; its epochs "
                    f"tables are at {E} s")
    assert not (root / "features").exists()


def test_a_folder_holding_no_epochs_table_says_so(tmp_path, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8",
                                                     newline="\n")
    assert windowing.main(_argv(folder)) == _entry.EXIT_BAD_OPTIONS
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == (f"error: --epoch-length-s: the dataset folder {folder} holds no epochs table at {E} s; it "
                           "holds no epochs table")


def test_a_length_a_running_build_may_still_write_is_left_to_the_unfinished_builds_refusal(root, capsys):
    """While a build runs, the length may yet appear: it is not refused as a bad option, whatever else refuses it."""
    with run_marker.hold(root, command="a rebuild", writes=run_marker.parts(tables=True)):
        canonical.start_build(root, command="a rebuild", overwrite=True)
        argv = [a if a != str(E) else "60" for a in _argv(root)]
        code = windowing.main(argv)
    assert code != _entry.EXIT_BAD_OPTIONS
    assert "holds no epochs table" not in capsys.readouterr().err


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_a_signal_that_is_no_column_of_the_epochs_table_is_refused_in_one_line(root, extra, capsys):
    """A misspelt signal is a bad option, refused before the settings are printed, listing the table's columns (the
    sweep used to print its settings and raise, or, with the raw transform, fail every batch)."""
    swapped = {"steps": "stepz", "flag_or_signal": "flag", "log1p": "raw"}
    argv = [swapped.get(a, a) for a in _argv(root, *extra)]
    assert windowing.main(argv) == _entry.EXIT_BAD_OPTIONS
    out, err = capsys.readouterr()
    assert out == ""
    (line,) = err.strip().splitlines()
    assert line.startswith("error: --signal-column stepz: not a column of the epochs table, whose columns are "
                           "participant_id, ")
    assert not (root / "features").exists()


@pytest.mark.parametrize("column", ["source", "timestamp", "wear_flag"])
def test_a_column_of_the_epochs_table_that_holds_no_numbers_is_refused_as_a_signal(root, column, capsys):
    """A dry run used to say it would write such a set, and the run then failed every participant (or, for
    ``wear_flag``, swept a flag as if it were a measure)."""
    swapped = {"steps": column, "flag_or_signal": "flag", "log1p": "raw"}
    argv = [swapped.get(a, a) for a in _argv(root, "--dry-run")]
    assert windowing.main(argv) == _entry.EXIT_BAD_OPTIONS
    out, err = capsys.readouterr()
    assert out == ""
    (line,) = err.strip().splitlines()
    assert f"signal_column '{column}' holds no numbers" in line
