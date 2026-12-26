"""``riseup.run.coverage``: plan by default, priced, resumable, read-only when verifying."""

import json
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing.io import canonical, processes, run_marker
from riseup.preprocessing.tables import coverage
from riseup.run.coverage import main

from tests.preprocessing.io.test_canonical import _epochs


def _store_without_coverage(root: Path, *, persons_per_shard=None) -> pd.DataFrame:
    """A sharded or single-file store whose tables were written without a coverage table."""
    (root / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    epochs = pd.concat([_epochs(n=2000, pid=p) for p in (1, 2, 3)], ignore_index=True)
    canonical.write_canonical_tables({"epochs": epochs}, root, persons_per_shard=persons_per_shard)
    for path in (root / "wearables" / "coverage").iterdir():
        if path.is_dir():
            for child in path.iterdir():
                child.unlink()
            path.rmdir()
        else:
            path.unlink()
    return epochs


def _state(root):
    return canonical.canonical_table_state(root, "coverage", epoch_length_s=60)


def test_without_apply_nothing_is_written(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    assert main(["--data-root", str(tmp_path)]) == 0
    assert "DRY RUN" in capsys.readouterr().out
    assert _state(tmp_path) == canonical.STATE_ABSENT


def test_apply_writes_the_coverage_of_the_stored_epochs(tmp_path):
    epochs = _store_without_coverage(tmp_path, persons_per_shard=1)
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    assert _state(tmp_path) == canonical.STATE_COMPLETE
    back = canonical.read_canonical_tables(tmp_path, tables=["coverage"], epoch_length_s=60)["coverage"]
    pd.testing.assert_frame_equal(back, coverage.build_coverage_table(epochs, 60))
    assert main(["--data-root", str(tmp_path), "--verify"]) == 0


def test_a_read_over_the_budget_is_refused_and_chunks_resume(tmp_path, capsys):
    _store_without_coverage(tmp_path, persons_per_shard=1)
    assert main(["--data-root", str(tmp_path), "--apply", "--byte-budget-gib", "0.000001"]) == 2
    assert "--shards" in capsys.readouterr().err
    assert main(["--data-root", str(tmp_path), "--apply", "--shards", "0-1"]) == 0
    assert _state(tmp_path) == canonical.STATE_PARTIAL
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    assert _state(tmp_path) == canonical.STATE_COMPLETE


@pytest.mark.parametrize("value", ["abc", "0-", "5-3"])
def test_a_malformed_shards_value_is_refused_as_bad_arguments(tmp_path, capsys, value):
    _store_without_coverage(tmp_path, persons_per_shard=1)
    with pytest.raises(SystemExit) as stopped:
        main(["--data-root", str(tmp_path), "--apply", "--shards", value])
    assert stopped.value.code == 2 and "argument --shards" in capsys.readouterr().err
    assert _state(tmp_path) == canonical.STATE_ABSENT


def test_it_never_runs_beside_another_run(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    with run_marker.hold(tmp_path, command="a rebuild"):
        assert main(["--data-root", str(tmp_path), "--apply"]) == 4
    assert _state(tmp_path) == canonical.STATE_ABSENT


def test_it_never_runs_while_a_model_run_reads_the_folder(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    command = "python -m riseup.run.experiment --data-root d --experiment e.json"
    reads = run_marker.parts(tables=True, labels=["depression"], features=["classical_7d"])
    with run_marker.reading(tmp_path, command=command, run_directory=tmp_path / "runs", reads=reads):
        assert main(["--data-root", str(tmp_path), "--apply"]) == 4
    err = capsys.readouterr().err
    assert ("REFUSING TO START: A model run is reading the canonical tables, which this run would write, so it may "
            "not start now: ") in err
    assert f"`{command}`, which writes to {tmp_path / 'runs'}" in err
    assert _state(tmp_path) == canonical.STATE_ABSENT
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0  # once it has ended


def test_verify_reports_a_coverage_file_that_disagrees(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    main(["--data-root", str(tmp_path), "--apply"])
    path = canonical.canonical_path(tmp_path, "coverage", epoch_length_s=60)
    frame = pd.read_parquet(path)
    frame.loc[0, "n_epochs"] = frame.loc[0, "n_epochs"] - 1
    frame.to_parquet(path, index=False)
    assert main(["--data-root", str(tmp_path), "--verify"]) == 1
    assert "DIFFERS" in capsys.readouterr().out


def test_a_table_whose_every_shard_is_present_but_unmarked_is_marked(tmp_path, capsys):
    """A run killed between its last shard and the marker: a re-run must finish it without --overwrite."""
    _store_without_coverage(tmp_path, persons_per_shard=1)
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    canonical.complete_marker_path(tmp_path / "wearables" / "coverage" / "coverage_60s").unlink()
    assert _state(tmp_path) == canonical.STATE_PARTIAL

    assert main(["--data-root", str(tmp_path)]) == 0
    assert "not marked complete" in capsys.readouterr().out
    assert _state(tmp_path) == canonical.STATE_PARTIAL          # a dry run writes nothing

    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    assert _state(tmp_path) == canonical.STATE_COMPLETE


def test_coverage_beside_unfinished_epochs_is_not_promised_a_marker(tmp_path, capsys):
    """Every coverage shard present while the epochs table is unfinished (a rebuild killed after its
    last batch): the coverage is marked when the epochs are, so the runner says so rather than
    promising that --apply marks it."""
    _store_without_coverage(tmp_path, persons_per_shard=1)
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    for table in ("coverage", "epochs"):
        canonical.complete_marker_path(canonical.canonical_shard_dir(tmp_path, table, epoch_length_s=60)).unlink()
    capsys.readouterr()

    assert main(["--data-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "once the epochs table is finished" in out and "--apply marks it" not in out
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    assert _state(tmp_path) == canonical.STATE_PARTIAL


def test_verify_is_priced_and_refused_over_the_budget(tmp_path, capsys):
    _store_without_coverage(tmp_path, persons_per_shard=1)
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    assert main(["--data-root", str(tmp_path), "--verify", "--byte-budget-gib", "0.000001"]) == 2
    assert "budget" in capsys.readouterr().err


def test_the_command_every_message_names_is_this_runner(tmp_path):
    argv = canonical.derive_coverage_argv(tmp_path)
    assert canonical.derive_coverage_command(tmp_path).endswith(
        processes.join_for_shell(["-m", "riseup.run.coverage", *argv]))
    _store_without_coverage(tmp_path)
    assert main(argv) == 0
    assert _state(tmp_path) == canonical.STATE_COMPLETE


def test_a_stale_epochs_table_is_refused_in_every_mode(tmp_path, capsys):
    """A single file beside an unmarked shard directory is a rebuild under way or dead. A read
    returns the single file; deriving would follow the shards, so nothing is read or written."""
    epochs = _store_without_coverage(tmp_path)
    rebuild = canonical.canonical_shard_dir(tmp_path, "epochs", epoch_length_s=60)
    rebuild.mkdir()
    epochs[epochs["participant_id"] == epochs["participant_id"].iloc[0]].to_parquet(
        rebuild / "shard_00000.parquet", index=False
    )
    assert canonical.canonical_table_state(tmp_path, "epochs", epoch_length_s=60) == canonical.STATE_STALE

    for mode in ([], ["--apply"], ["--verify"], ["--apply", "--overwrite"]):
        assert main(["--data-root", str(tmp_path), *mode]) == 1  # refused, as every runner's stale refusal
        assert "part-way through a rebuild" in capsys.readouterr().err
    assert _state(tmp_path) == canonical.STATE_ABSENT
    assert not (tmp_path / run_marker.MARKER).exists()

    # Removing the dead rebuild keeps the previous build, and its coverage is then derived.
    for child in rebuild.iterdir():
        child.unlink()
    rebuild.rmdir()
    assert main(["--data-root", str(tmp_path), "--apply"]) == 0
    back = canonical.read_canonical_tables(tmp_path, tables=["coverage"], epoch_length_s=60)["coverage"]
    pd.testing.assert_frame_equal(back, coverage.build_coverage_table(epochs, 60))


# --- plain refusals: one line, never a traceback --------------------------------------------------------------------


def test_a_folder_that_does_not_exist_is_refused(tmp_path, capsys):
    """A local folder that does not exist is a usage error, answered as every command answers it."""
    assert main(["--data-root", str(tmp_path / "absent")]) == 2
    err = capsys.readouterr().err
    assert err == f"error: no such dataset folder: {tmp_path / 'absent'}\n"


def test_a_folder_without_its_description_is_refused(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    (tmp_path / "dataset_description.json").unlink()
    assert main(["--data-root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: ") and "has no dataset_description.json, so it is not a dataset folder" in err


def test_a_description_that_declares_no_format_is_refused_as_the_folder_check_says_it(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    (tmp_path / "dataset_description.json").write_text("{}", encoding="utf-8", newline="\n")
    assert main(["--data-root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: dataset_description.json: declares no TabularFileFormat") and "None" not in err


def test_an_epoch_length_the_folder_does_not_hold_is_refused_as_bad_arguments(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    assert main(["--data-root", str(tmp_path), "--epoch-length-s", "3600", "--apply"]) == 2
    assert "REFUSED: the dataset folder holds no epochs at 3600 s; it holds them at 60 s" in capsys.readouterr().err
    assert _state(tmp_path) == canonical.STATE_ABSENT


@pytest.mark.parametrize("value", ["0", "-60"])
def test_an_epoch_length_that_is_not_above_0_is_refused_as_bad_arguments(tmp_path, capsys, value):
    """``0`` once read as "not given", planning every epoch length the folder holds, and exited 0."""
    _store_without_coverage(tmp_path)
    with pytest.raises(SystemExit) as raised:
        main(["--data-root", str(tmp_path), f"--epoch-length-s={value}", "--apply"])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert f"argument --epoch-length-s: must be a whole number of seconds, 1 or more, not {value}" in err
    assert _state(tmp_path) == canonical.STATE_ABSENT


def test_epochs_without_a_key_column_are_refused_before_anything_is_read(tmp_path, capsys):
    _store_without_coverage(tmp_path)
    path = canonical.canonical_path(tmp_path, "epochs", epoch_length_s=60)
    pd.read_parquet(path).drop(columns="session_id").to_parquet(path, index=False)
    assert main(["--data-root", str(tmp_path)]) == 1
    assert "REFUSED: the epochs table at 60 s has no session_id column" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["off the clock", "repeated"])
def test_apply_refuses_epochs_that_break_a_rule_and_writes_nothing_for_them(tmp_path, capsys, fault):
    _store_without_coverage(tmp_path)
    path = canonical.canonical_path(tmp_path, "epochs", epoch_length_s=60)
    epochs = pd.read_parquet(path)
    if fault == "off the clock":
        epochs.loc[epochs.index[10], "timestamp"] += pd.Timedelta(seconds=30)
    else:
        epochs = pd.concat([epochs, epochs.iloc[[30]]]).sort_values(["participant_id", "timestamp"], kind="stable")
    epochs.to_parquet(path, index=False)
    assert main(["--data-root", str(tmp_path), "--apply"]) == 1
    err = capsys.readouterr().err
    assert "\nREFUSED: the epochs table at 60 s breaks a rule of the canonical tables" in err  # its own line
    assert ("epoch grid" if fault == "off the clock" else "must be unique") in err and "Traceback" not in err
    assert _state(tmp_path) == canonical.STATE_ABSENT
