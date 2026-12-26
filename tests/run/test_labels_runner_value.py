"""``riseup.run.labels --kind value``: a value label file from a numeric participants column."""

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

DICTIONARY = {"total": {"Description": "rating total at the visit", "Format": "integer"},
              "zustand": {"Levels": {"1": "Euthym", "2": "Episode"}}}


def _root(tmp_path, *, visits=False, dictionary=DICTIONARY):
    """The stranger root, its participants file given a rating total and a coded column (no E4/EP name)."""
    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")[["participant_id"]]
    n = len(people)
    people["session_id"] = pd.array(["V1" if visits else "ses-01"] * n, dtype="string")
    if visits:
        people["timestamp"] = pd.to_datetime(["2026-01-01 10:00"] * n)
    people["total"] = pd.array([12, 30] * (n // 2) + [None] * (n % 2), dtype="Int64")
    people.loc[0, "total"] = pd.NA  # one visit not rated: no row
    people["zustand"] = [1.0, 2.0] * (n // 2) + [1.0] * (n % 2)
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps(dictionary), encoding="utf-8", newline="\n")
    return root, people


ARGV = ["--labelling", "total", "--column", "total", "--mode", "session", "--kind", "value"]


def test_a_dry_run_prints_rows_participants_and_range_and_writes_nothing(tmp_path, capsys):
    root, _ = _root(tmp_path)
    assert runner.main(["--data-root", str(root), *ARGV, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "session mode, a value file" in out and "value          : total, a number per session (label_value)" in out
    assert "label file     : 5 label row(s), one per session, of 5 participant(s)" in out
    assert "values         : 12 to 30" in out
    assert "1 row(s) of 1 participant(s) hold no value of 'total': no row" in out
    assert "units          : none recorded" in out
    assert not (root / "labels").exists()


def test_the_value_file_is_written_catalogued_and_read_as_a_task_reads_it(tmp_path, capsys):
    root, _ = _root(tmp_path, dictionary={**DICTIONARY, "total": {**DICTIONARY["total"], "Units": "points"}})
    argv = ["--data-root", str(root), *ARGV, "--description", "rating total at each visit"]
    assert runner.main(argv) == 0
    read = labels.read_labelling(root, "total")
    assert (read.kind, read.mode, read.kept_states) == ("value", "session", ())
    assert str(read.rows["label_value"].dtype) == "float64" and len(read.rows) == 5
    entry = read.entry
    assert entry["built_from"]["kind"] == "value" and entry["built_from"]["placed_by"] == labels.PLACED_BY_SESSION_ID
    assert entry["units"] == "points" and entry["description"] == "rating total at each visit"
    assert "states" not in entry and "qualifiers" not in entry["built_from"]
    capsys.readouterr()
    assert runner.main(argv) == 3 and "--overwrite" in capsys.readouterr().err
    assert runner.main([*argv, "--overwrite"]) == 0


def test_a_numeric_column_without_kind_value_is_still_refused_naming_the_flag(tmp_path, capsys):
    root, _ = _root(tmp_path)
    assert runner.main(["--data-root", str(root), "--labelling", "total", "--column", "total",
                        "--mode", "session"]) == 1
    assert "--kind value" in capsys.readouterr().err
    assert not (root / "labels").exists()


def test_kind_value_on_a_coded_column_is_refused(tmp_path, capsys):
    root, _ = _root(tmp_path)
    assert runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand", "--mode", "session",
                        "--kind", "value"]) == 1
    assert "read as categorical" in capsys.readouterr().err


@pytest.mark.parametrize("extra, message", [
    (["--qualifier", "zustand"], "--qualifier qualifies a state"),
    (["--mode", "span"], "not built"),
])
def test_a_qualifier_or_span_mode_with_kind_value_is_refused_before_reading(tmp_path, capsys, extra, message):
    root, _ = _root(tmp_path)
    assert runner.main(["--data-root", str(root), *ARGV, *extra]) == 2
    assert message in capsys.readouterr().err


def test_the_default_kind_is_state(tmp_path):
    assert runner.get_args(["--data-root", "x", "--labelling", "z", "--column", "z", "--mode", "session"]).kind == \
        "state"


def test_a_sessions_table_places_values_and_gives_occasions(tmp_path, capsys):
    root, _ = _root(tmp_path, visits=True)
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    store = coverage[["participant_id", "session_id"]].drop_duplicates().reset_index(drop=True)
    mapped = store.assign(participants_session_id="V1",
                          participants_timestamp=pd.Timestamp("2026-01-01 10:00")).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped}, root)
    assert runner.main(["--data-root", str(root), *ARGV]) == 0
    assert "occasions      : 5 occasion(s)" in capsys.readouterr().out
    read = labels.read_labelling(root, "total")
    assert read.kind == "value" and set(read.rows["occasion_id"]) == {"occasion-01"}
    assert read.entry["built_from"]["placed_by"] == labels.PLACED_BY_SESSIONS_TABLE


def test_on_a_root_declaring_a_floor_the_counts_and_the_range_are_exact(tmp_path, capsys):
    """No floor in riseup/ (data governance): counts and range alike are printed exactly."""
    root, _ = _root(tmp_path)
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    (root / "dataset_description.json").write_text(json.dumps({**description, "DisclosureFloor": 20}), encoding="utf-8", newline="\n")
    assert runner.main(["--data-root", str(root), *ARGV, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "values         : 12 to 30" in out
    assert re.search(r"\d+ label row\(s\), one per session, of \d+ participant\(s\)", out), out
    assert "<20" not in out


def test_a_value_that_is_not_finite_is_refused_not_raised(tmp_path, capsys):
    root, people = _root(tmp_path, dictionary={})
    people["total"] = [1.0] * (len(people) - 1) + [float("inf")]
    people.to_parquet(root / "participants.parquet", index=False)
    assert runner.main(["--data-root", str(root), *ARGV, "--dry-run"]) == 1
    assert "not finite" in capsys.readouterr().err
