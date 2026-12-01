"""``riseup.run.labels``: one label file from participants columns, through the one writer."""

from __future__ import annotations

import json
import re
import pathlib
import sys

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import labels
from riseup.run import labels as runner

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

LEVELS = {"zustand": {"Description": "state at the visit", "Levels": {"1": "Euthym", "2": "Episode"}},
          "phase": {"Levels": {"akut": "acute"}}}


def _root(tmp_path, *, visits=False):
    """The stranger root, its participants file rewritten with a coded column (no E4/EP name anywhere)."""
    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")[["participant_id"]]
    n = len(people)
    people["session_id"] = pd.array(["V1" if visits else "ses-01"] * n, dtype="string")
    if visits:
        people["timestamp"] = pd.to_datetime(["2026-01-01 10:00"] * n)
    people["zustand"] = [1.0, 2.0] * (n // 2) + [1.0] * (n % 2)
    people["phase"] = pd.array(["akut", None] * (n // 2) + [None] * (n % 2), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps(LEVELS), encoding="utf-8", newline="\n")
    return root, people


def test_a_dry_run_lists_the_states_and_writes_nothing(tmp_path, capsys):
    root, _ = _root(tmp_path)
    argv = ["--data-root", str(root), "--labelling", "zustand", "--column", "zustand", "--qualifier", "phase",
            "--mode", "session", "--dry-run"]
    assert runner.main(argv) == 0
    out = capsys.readouterr().out
    assert "1/akut" in out and "(Euthym; acute)" in out and "(Episode)" in out
    assert "lack the qualifier 'phase'" in out
    assert not (root / "labels").exists()


def test_the_file_is_written_catalogued_and_read_as_a_task_reads_it(tmp_path, capsys):
    root, _ = _root(tmp_path)
    argv = ["--data-root", str(root), "--labelling", "zustand", "--column", "zustand", "--mode", "session",
            "--description", "state at each visit"]
    assert runner.main(argv) == 0
    read = labels.read_labelling(root, "zustand")
    assert read.mode == "session" and set(read.kept_states) == {"1", "2"}
    entry = read.entry
    assert entry["description"] == "state at each visit" and entry["states"] == ["1", "2"]
    assert entry["state_descriptions"] == {"1": "Euthym", "2": "Episode"}
    assert entry["built_from"]["placed_by"] == labels.PLACED_BY_SESSION_ID
    capsys.readouterr()
    assert runner.main(argv) == 3 and "--overwrite" in capsys.readouterr().err
    assert runner.main([*argv, "--overwrite"]) == 0


def test_a_sessions_table_places_visit_rows_and_gives_occasions(tmp_path):
    root, people = _root(tmp_path, visits=True)
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    store = coverage[["participant_id", "session_id"]].drop_duplicates().reset_index(drop=True)
    mapped = store.assign(participants_session_id="V1",
                          participants_timestamp=pd.Timestamp("2026-01-01 10:00")).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped}, root)
    assert runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand",
                        "--mode", "session"]) == 0
    read = labels.read_labelling(root, "z")
    assert set(read.rows["occasion_id"]) == {"occasion-01"}
    assert read.entry["built_from"]["placed_by"] == labels.PLACED_BY_SESSIONS_TABLE


def test_a_sessions_table_not_describing_the_file_is_refused(tmp_path, capsys):
    root, _ = _root(tmp_path, visits=True)
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    store = coverage[["participant_id", "session_id"]].drop_duplicates().reset_index(drop=True)
    mapped = store.assign(participants_session_id="V9",
                          participants_timestamp=pd.Timestamp("2026-01-01 10:00")).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped}, root)
    assert runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand",
                        "--mode", "session"]) == 1
    assert "name no participants row" in capsys.readouterr().err


@pytest.mark.parametrize("argv, code", [
    (["--labelling", "a b", "--column", "zustand", "--mode", "session"], 2),
    (["--labelling", "z", "--column", "nope", "--mode", "session"], 1),
])
def test_bad_names_are_refused(tmp_path, argv, code):
    root, _ = _root(tmp_path)
    assert runner.main(["--data-root", str(root), *argv]) == code


def test_span_mode_reads_the_reserved_columns(tmp_path):
    root, people = _root(tmp_path)
    # The reserved span columns come with label_state (the participants gate's rule); a label file may
    # still take its states from another column.
    people = people.drop(columns="session_id").assign(
        label_start=pd.Timestamp("2026-01-01"), label_end=pd.Timestamp("2026-01-02"),
        label_state=pd.array(["x"] * len(people), dtype="string")).astype(
            {"label_start": "datetime64[ns]", "label_end": "datetime64[ns]"})
    people.to_parquet(root / "participants.parquet", index=False)
    assert runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "span"]) == 0
    assert labels.read_labelling(root, "z").mode == "span"


def test_an_unfinished_sessions_table_or_no_coverage_is_refused(tmp_path, capsys):
    root, _ = _root(tmp_path, visits=True)
    plan = canonical.plan_shards(["NK-01", "NK-02"], persons_per_shard=1)
    shard = pd.DataFrame({"participant_id": ["NK-01"], "session_id": ["ses-01"], "participants_session_id": ["V1"],
                          "participants_timestamp": pd.to_datetime(["2026-01-01 10:00"])}).astype(
                              schema.SESSIONS_DTYPES)
    canonical.write_canonical_shard({"sessions": shard}, root, shard_idx=0, shard_index=plan)
    argv = ["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "session"]
    assert runner.main(argv) == 1 and "sessions table is partial" in capsys.readouterr().err
    other, _ = _root(tmp_path / "other")
    canonical.canonical_path(other, "coverage", epoch_length_s=60).unlink()
    assert runner.main(["--data-root", str(other), *argv[2:]]) == 1
    assert "coverage table at 60 s is absent" in capsys.readouterr().err


def test_one_unfinished_coverage_table_refuses_session_mode_though_another_is_complete(tmp_path, capsys):
    """A label file is never placed on part of a store: a coverage table missing at one resolution refuses,
    where the label command used to read the complete one and say nothing."""
    root, _ = _root(tmp_path)
    canonical.write_canonical_tables({"epochs": fx.make_epochs(fx.participant_ids(6), epoch_length_s=3600)}, root)
    canonical.canonical_path(root, "coverage", epoch_length_s=3600).unlink()
    argv = ["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "session", "--dry-run"]
    assert runner.main(argv) == 1
    err = capsys.readouterr().err
    assert "coverage table at 3600 s is absent" in err and "-m riseup.run.coverage" in err


def test_counts_are_exact_on_a_root_that_declares_a_floor(tmp_path, capsys):
    root, _ = _root(tmp_path)
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    (root / "dataset_description.json").write_text(json.dumps({**description, "DisclosureFloor": 20}), encoding="utf-8", newline="\n")
    assert runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "session",
                        "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "<20" not in out and "some row" not in out.lower()
    assert re.search(r"participants : \d+ row\(s\) of \d+ participant\(s\) read", out), out


def test_a_dry_run_says_when_the_file_exists(tmp_path, capsys):
    root, _ = _root(tmp_path)
    argv = ["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "session"]
    assert runner.main(argv) == 0
    capsys.readouterr()
    assert runner.main([*argv, "--dry-run"]) == 0
    assert "it exists: pass --overwrite" in capsys.readouterr().out


def test_a_number_that_is_not_finite_in_the_state_column_is_refused_not_raised(tmp_path, capsys):
    root, people = _root(tmp_path)
    people["zustand"] = [1.0] * (len(people) - 1) + [float("inf")]
    people.to_parquet(root / "participants.parquet", index=False)
    argv = ["--data-root", str(root), "--labelling", "zustand", "--column", "zustand", "--mode", "session",
            "--dry-run"]
    assert runner.main(argv) == 1
    assert "not finite" in capsys.readouterr().err


def test_a_label_file_a_first_catalogue_leaves_out_is_named_with_a_command_that_pastes(tmp_path, capsys,
                                                                                       monkeypatch):
    """The command adding it starts with this interpreter and quotes the root, which may hold a space
    (quoted for this machine's shell: ``test_processes``)."""
    from riseup.preprocessing.io import processes

    spaced = tmp_path / "my data"
    spaced.mkdir()
    root, _ = _root(spaced)
    argv = ["--data-root", str(root), "--column", "zustand", "--mode", "session"]
    assert runner.main([*argv, "--labelling", "zustand"]) == 0
    (root / "labels" / labels.CATALOGUE_FILENAME).unlink()  # as if the file were put in labels/ by hand
    capsys.readouterr()
    monkeypatch.setattr(processes, "python_word", lambda: "/opt/my tools/bin/python")
    assert runner.main([*argv, "--labelling", "other", "--dry-run"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("not listed"))
    assert "(zustand)" in line
    assert line.split("it is added: ", 1)[1] == processes.join_for_shell([
        "/opt/my tools/bin/python", "-m", "riseup.run.labels", "--data-root", str(root),
        "--labelling", "<name>", "--from-file", str(root / "labels" / "<name>.parquet")])


def test_a_label_file_not_saved_as_utf8_is_refused_with_how_to_save_it(tmp_path, capsys):
    """Excel's plain "CSV (Comma delimited)" on Windows: a non-ASCII category in cp1252. Refused as the contract
    says (UTF-8), in words a reader can act on; the dashboard shows the runner's own words (``pane.refusal``)."""
    from riseup.preprocessing.tables import participants as participants_table

    root, people = _root(tmp_path)
    ids = people["participant_id"].astype(str).tolist()
    text = "participant_id,session_id,label_state\r\n" + "".join(
        f"{pid},ses-01,{'dépression' if i % 2 else 'euthymie'}\r\n" for i, pid in enumerate(ids))
    supplied = tmp_path / "mine.csv"
    supplied.write_bytes(text.encode("cp1252"))
    argv = ["--data-root", str(root), "--labelling", "mine", "--from-file", str(supplied), "--dry-run"]
    assert runner.main(argv) == 2
    assert capsys.readouterr().err.strip() == f"REFUSED: --from-file: mine.csv {participants_table.NOT_UTF8_WORDS}"
    supplied.write_bytes(text.encode("utf-8-sig"))  # Excel's "CSV UTF-8 (Comma delimited)"
    assert runner.main(argv) == 0
