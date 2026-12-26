"""``riseup.run.labels --from-file``: a label file the study wrote itself, checked and sealed by the one writer.

The file is csv, tsv or parquet, kept anywhere; its mode and kind are read from its columns
(``labeling.label_file_mode``, ``labeling.label_file_kind``); it passes the label gate and whatever
``labels.write_label_file`` enforces, and is written as ``labels/<name>.parquet`` with a catalogue entry recording
the file it was supplied as, by its name only. A file put in ``labels/`` by hand is sealed in place.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import labels
from riseup.run import _entry
from riseup.run import labels as runner

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402


def _root(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    ids = list(pd.read_parquet(root / "participants.parquet")["participant_id"].astype(str))
    return root, ids


def _states(ids) -> pd.DataFrame:
    """A state per recording session, coded: the codes stay text whatever the file's format."""
    return pd.DataFrame({"participant_id": ids, "session_id": ["ses-01"] * len(ids),
                         "label_state": (["2", "10"] * len(ids))[:len(ids)]})


def _outcome(monkeypatch, tmp_path) -> pathlib.Path:
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    return target


def _code(argv) -> int:
    """The runner's exit code, argparse's refusal (a ``SystemExit`` the entry re-raises) included."""
    try:
        return runner.main(argv)
    except SystemExit as stop:
        return stop.code


def _argv(root, path, name="mine", *extra):
    return ["--data-root", str(root), "--labelling", name, "--from-file", str(path), *extra]


def test_a_dry_run_reports_what_it_would_write_and_writes_nothing(tmp_path, monkeypatch, capsys):
    root, ids = _root(tmp_path)
    path = tmp_path / "elsewhere" / "mine.csv"
    path.parent.mkdir()
    _states(ids).to_csv(path, index=False, lineterminator="\n")
    target = _outcome(monkeypatch, tmp_path)
    assert runner.main(_argv(root, path, "mine", "--dry-run")) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    n_two = sum(1 for i in range(len(ids)) if i % 2 == 0)
    assert outcome["dry_run"] is True and (outcome["mode"], outcome["kind"]) == ("session", "state")
    assert outcome["supplied"] == "mine.csv" and outcome["n_rows"] == outcome["n_participants"] == len(ids)
    assert outcome["state_counts"] == [
        {"state": "10", "n_rows": len(ids) - n_two, "n_participants": len(ids) - n_two, "description": None},
        {"state": "2", "n_rows": n_two, "n_participants": n_two, "description": None}]
    out = capsys.readouterr().out
    assert "mine.csv" in out and "session mode" in out and "--dry-run: nothing written" in out
    assert str(path.parent) not in out
    assert not (root / "labels").exists()


def test_the_file_is_written_sealed_and_records_the_file_it_was_supplied_as(tmp_path, capsys):
    root, ids = _root(tmp_path)
    path = tmp_path / "mine.csv"
    _states(ids).to_csv(path, index=False, lineterminator="\n")
    argv = _argv(root, path, "mine", "--description", "the study's state at the visit")
    assert runner.main(argv) == 0
    read = labels.read_labelling(root, "mine")
    assert (read.mode, read.kind, read.kept_states) == ("session", "state", ("10", "2"))
    entry = read.entry
    assert entry["built_by"][labels.SUPPLIED_FROM] == "mine.csv" and "built_from" not in entry
    assert entry["states"] == ["10", "2"] and entry["description"] == "the study's state at the visit"
    assert json.dumps(str(tmp_path))[1:-1] not in json.dumps(entry)  # as JSON writes it: "\\" on Windows
    capsys.readouterr()
    assert runner.main(argv) == _entry.EXIT_ALREADY_COMPLETE and "--overwrite" in capsys.readouterr().err
    assert runner.main([*argv, "--overwrite"]) == 0


def test_a_value_file_is_told_from_its_columns(tmp_path, monkeypatch):
    root, ids = _root(tmp_path)
    path = tmp_path / "hdrs.tsv"
    frame = pd.DataFrame({"participant_id": ids, "session_id": ["ses-01"] * len(ids),
                          "label_value": [3 + i for i in range(len(ids))]})
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")
    target = _outcome(monkeypatch, tmp_path)
    assert runner.main(_argv(root, path, "hdrs")) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["kind"] == "value"
    read = labels.read_labelling(root, "hdrs")
    assert read.kind == "value" and "states" not in read.entry
    assert runner.main(_argv(root, path, "hdrs2", "--dry-run")) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["values"] == f"3 to {2 + len(ids)}" and outcome["state_counts"] == []


def test_a_span_file_is_told_from_its_columns(tmp_path):
    root, ids = _root(tmp_path)
    path = tmp_path / "episodes.parquet"
    pd.DataFrame({"participant_id": ids[:2], "label_start": pd.to_datetime(["2026-01-01", "2026-01-03"]),
                  "label_end": pd.to_datetime(["2026-01-02", "2026-01-05"]),
                  "label_state": ["episode", "euthymic"]}).to_parquet(path, index=False)
    assert runner.main(_argv(root, path, "episodes")) == 0
    assert labels.read_labelling(root, "episodes").mode == "span"


def test_a_file_put_in_labels_by_hand_is_sealed_in_place(tmp_path, capsys):
    """A catalogue exists, so a file it does not list is refused; naming the file itself seals it, no --overwrite."""
    root, ids = _root(tmp_path)
    other = tmp_path / "other.csv"
    _states(ids).to_csv(other, index=False, lineterminator="\n")
    assert runner.main(_argv(root, other, "other")) == 0
    by_hand = root / "labels" / "hand.parquet"
    _states(ids[:4]).astype("string").to_parquet(by_hand, index=False)
    with pytest.raises(ValueError, match="is not in _CATALOGUE.json"):
        labels.read_labelling(root, "hand")
    assert runner.main(_argv(root, by_hand, "hand")) == 0
    read = labels.read_labelling(root, "hand")
    assert read.entry["built_by"][labels.SUPPLIED_FROM] == "hand.parquet" and len(read.rows) == 4
    capsys.readouterr()
    assert runner.main(_argv(root, by_hand, "hand")) == _entry.EXIT_ALREADY_COMPLETE
    assert "--overwrite" in capsys.readouterr().err


def test_writing_the_first_catalogue_names_the_label_files_it_will_leave_out(tmp_path, capsys):
    """Without a catalogue a file in labels/ is read as it is; once one is written, a file it does not list is not."""
    root, ids = _root(tmp_path)
    (root / "labels").mkdir()
    _states(ids).astype("string").to_parquet(root / "labels" / "loose.parquet", index=False)
    path = tmp_path / "mine.csv"
    _states(ids).to_csv(path, index=False, lineterminator="\n")
    assert runner.main(_argv(root, path, "mine", "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "loose" in out and "Use your own file" not in out and "--from-file" in out


@pytest.mark.parametrize("content, message", [
    ("participant_id,session_id,label_state\nsub-001,ses-01,a\nsub-002,ses-01,\n", "have no 'label_state'"),
    ("participant_id,visit,label_state\nsub-001,V1,a\n", "a label file has exactly the columns"),
    ("participant_id,session_id,label_state,label_value\nsub-001,ses-01,a,1\n", "not both"),
])
def test_a_file_the_checks_refuse_is_refused_in_their_words(tmp_path, capsys, content, message):
    root, _ = _root(tmp_path)
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8", newline="\n")
    for extra in (("--dry-run",), ()):
        assert runner.main(_argv(root, path, "bad", *extra)) == 1
        assert message in capsys.readouterr().err
    assert not (root / "labels").exists()


@pytest.mark.parametrize("extra", [
    ["--column", "zustand"], ["--mode", "session"], ["--kind", "value"], ["--bands", "a=:1"],
    ["--qualifier", "phase"],
])
def test_the_column_flags_are_refused_with_a_file(tmp_path, extra):
    root, ids = _root(tmp_path)
    path = tmp_path / "mine.csv"
    _states(ids).to_csv(path, index=False, lineterminator="\n")
    assert _code([*_argv(root, path), *extra]) == 2


def test_a_file_that_cannot_be_read_is_refused_as_a_bad_argument(tmp_path):
    root, _ = _root(tmp_path)
    assert _code(_argv(root, tmp_path / "nowhere.csv")) == 2
    sheet = tmp_path / "mine.xlsx"
    sheet.write_bytes(b"")
    assert _code(_argv(root, sheet)) == 2


def test_a_column_or_a_file_is_required(tmp_path):
    root, _ = _root(tmp_path)
    assert _code(["--data-root", str(root), "--labelling", "x"]) == 2
    assert _code(["--data-root", str(root), "--labelling", "x", "--column", "zustand"]) == 2  # no --mode


def test_a_live_run_is_seen_before_the_file_is_read_and_a_dry_run_sees_it_too(tmp_path, capsys):
    from riseup.preprocessing.io import run_marker

    root, ids = _root(tmp_path)
    missing = tmp_path / "not-there.csv"
    with run_marker.hold(root, command="another run"):
        for extra in ((), ("--dry-run",)):
            assert runner.main(_argv(root, missing, "mine", *extra)) == _entry.EXIT_RUN_IN_PROGRESS
    assert "no such file" not in capsys.readouterr().err
    assert runner.main(_argv(root, missing)) == 2


def test_an_existing_file_is_refused_by_the_commands_own_option(tmp_path, capsys):
    root, ids = _root(tmp_path)
    path = tmp_path / "mine.csv"
    _states(ids).to_csv(path, index=False, lineterminator="\n")
    assert runner.main(_argv(root, path)) == 0
    capsys.readouterr()
    assert runner.main(_argv(root, path)) == 3
    assert capsys.readouterr().err == "\nlabels/mine.parquet exists: pass --overwrite to replace it\n"
    assert runner.main(_argv(root, root / "labels" / "mine.parquet")) == 3
    assert capsys.readouterr().err == (
        "\nlabels/mine.parquet is in the catalogue already: pass --overwrite to seal it again as supplied\n")
