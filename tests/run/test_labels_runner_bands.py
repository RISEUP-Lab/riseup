"""``riseup.run.labels --bands``: a numeric participants column cut into states.

Every threshold here is made up: the package holds no band of its own, and a study's thresholds
are its input.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import pytest

from riseup.preprocessing.io import processes
from riseup.preprocessing.outcomes import labels
from riseup.run import _entry
from riseup.run import check_tables
from riseup.run import labels as runner

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

DICTIONARY = {"punkte": {"Description": "a score at the visit", "Format": "number"},
              "zustand": {"Levels": {"1": "Euthym", "2": "Episode"}},
              "phase": {"Levels": {"akut": "acute"}}}

#: Made-up thresholds: below 10 "niedrig", from 20 "hoch"; 10 to 20 in no band.
BANDS = "niedrig=:10,hoch=20:"


def _root(tmp_path, *, values=None):
    """The stranger root, its participants file given a numeric score and a coded column (no study's name)."""
    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")[["participant_id"]]
    n = len(people)
    people["session_id"] = pd.array(["ses-01"] * n, dtype="string")
    # Two below 10 (one on no boundary, one at 9.99), one at 10 (in no band: the high end is exclusive),
    # one at 20 (in hoch: the low end is inclusive), one at 25, the rest missing.
    scores = [5.0, 9.99, 10.0, 20.0, 25.0] if values is None else values
    people["punkte"] = (scores + [None] * n)[:n]
    people["zustand"] = [1.0, 2.0] * (n // 2) + [1.0] * (n % 2)
    people["phase"] = pd.array(["akut", None] * (n // 2) + [None] * (n % 2), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    return root, people


def _argv(root, *extra):
    return ["--data-root", str(root), "--labelling", "punkte_bands", "--column", "punkte", "--bands", BANDS,
            "--mode", "session", *extra]


# --- the definition ----------------------------------------------------------------


def test_parse_bands_reads_open_and_closed_ends_in_the_order_written():
    bands = labels.parse_bands("niedrig=:10, mittel=10:20 ,hoch=20:")
    assert bands == (labels.Band("niedrig", None, 10.0), labels.Band("mittel", 10.0, 20.0),
                     labels.Band("hoch", 20.0, None))
    assert labels.format_bands(bands) == "niedrig=:10,mittel=10:20,hoch=20:"
    assert labels.parse_bands(labels.format_bands(bands)) == bands


def test_a_band_holds_its_low_end_and_not_its_high_end():
    values = pd.Series([9.999, 10.0, 19.999, 20.0, None])
    states = labels.band_states(values, labels.parse_bands("a=10:20,b=20:"))
    assert states.tolist()[:4] == [pd.NA, "a", "a", "b"] and pd.isna(states.iloc[4])


def test_each_band_is_described_by_its_interval():
    low, mid, high = labels.parse_bands("l=:7,m=7:24.5,h=24.5:")
    assert (low.describe("x"), mid.describe("x"), high.describe("x")) == ("x < 7", "7 ≤ x < 24.5", "x ≥ 24.5")


@pytest.mark.parametrize("text, message", [
    ("a=:20,b=10:", "overlap"),
    ("a=0:10,b=5:15", "overlap"),
    ("a=:,b=3:", "overlap"),
    ("a/b=:10", "not a valid state"),
    ("a b=:10", "not a valid state"),
    ("=:10", "not a valid state"),
    ("a=:10,a=20:", "given twice"),
    ("a=10:10", "must be below"),
    ("a=20:10", "must be below"),
    ("a=x:10", "is not a number"),
    ("a=10", "is not name=low:high"),
    ("a:10", "is not name=low:high"),
    ("a=1:2:3", "is not name=low:high"),
    ("a=inf:", "finite"),
    ("", "got nothing"),
])
def test_bands_that_cannot_be_written_are_refused_with_the_reason(text, message):
    with pytest.raises(ValueError, match=message):
        labels.parse_bands(text)


def test_touching_bands_do_not_overlap():
    assert len(labels.parse_bands("a=:10,b=10:20,c=20:")) == 3


# --- the runner ----------------------------------------------------------------------


def test_a_dry_run_prints_the_bands_the_states_and_the_values_in_no_band_and_writes_nothing(tmp_path, capsys):
    root, _ = _root(tmp_path)
    assert runner.main(_argv(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "state          : punkte in bands, niedrig=:10,hoch=20:" in out
    assert "punkte < 10" in out and "punkte ≥ 20" in out
    assert "1 row(s) of 1 participant(s) hold a value in no band: no row" in out
    assert "label file     : 4 label row(s), 2 state(s)" in out
    assert "hoch" in out and "niedrig" in out
    assert not (root / "labels").exists()


def test_the_outcome_record_carries_the_exact_counts_per_state(tmp_path, monkeypatch):
    """What the dashboard's Study design tab reads: exact, no floor, on a floored root too."""
    root, _ = _root(tmp_path)
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    (root / "dataset_description.json").write_text(json.dumps({**description, "DisclosureFloor": 20}), encoding="utf-8", newline="\n")
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(_argv(root, "--dry-run")) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["dry_run"] is True and outcome["exit_code"] == 0
    assert {r["state"]: (r["n_rows"], r["n_participants"], r["description"]) for r in outcome["state_counts"]} == {
        "niedrig": (2, 2, "punkte < 10"), "hoch": (2, 2, "punkte ≥ 20")}
    assert outcome["left_out"]["no_band"] == {"n_rows": 1, "n_participants": 1}
    assert outcome["left_out"]["no_value"]["n_rows"] >= 1


def test_the_file_is_written_with_the_bands_in_its_catalogue_entry(tmp_path):
    root, _ = _root(tmp_path)
    assert runner.main(_argv(root, "--description", "made-up bands")) == 0
    read = labels.read_labelling(root, "punkte_bands")
    assert read.kind == "state" and read.kept_states == ("hoch", "niedrig")
    entry = read.entry
    assert entry["built_from"]["bands"] == [{"state": "niedrig", "low": None, "high": 10.0},
                                            {"state": "hoch", "low": 20.0, "high": None}]
    assert entry["state_descriptions"] == {"hoch": "punkte ≥ 20", "niedrig": "punkte < 10"}
    assert entry["built_from"]["column"] == "punkte" and entry["description"] == "made-up bands"
    assert sorted(read.rows["label_state"]) == ["hoch", "hoch", "niedrig", "niedrig"]


def test_check_tables_reads_the_file_without_complaint(tmp_path):
    root, _ = _root(tmp_path)
    assert runner.main(_argv(root)) == 0
    checks = check_tables.check_label_files(root, participants_conform=True)
    assert [c.status for c in checks] == [check_tables.PASS]
    assert "built from the participants file as it stands" in checks[0].detail


def test_the_bands_enter_the_fingerprint_and_a_file_without_bands_hashes_as_before(tmp_path):
    _, people = _root(tmp_path)
    plain = labels.participants_fingerprint(people, column="zustand", qualifiers=[], dictionary=DICTIONARY)
    assert plain == labels.participants_fingerprint(people, column="zustand", qualifiers=[], dictionary=DICTIONARY,
                                                    bands=None)
    one = labels.participants_fingerprint(people, column="punkte", qualifiers=[], dictionary=DICTIONARY,
                                          bands=labels.parse_bands(BANDS))
    other = labels.participants_fingerprint(people, column="punkte", qualifiers=[], dictionary=DICTIONARY,
                                            bands=labels.parse_bands("niedrig=:11,hoch=20:"))
    as_recorded = labels.participants_fingerprint(people, column="punkte", qualifiers=[], dictionary=DICTIONARY,
                                                  bands=[b.to_dict() for b in labels.parse_bands(BANDS)])
    assert one != other and one == as_recorded


def test_a_changed_score_warns_in_check_tables_naming_the_bands_to_rebuild_with(tmp_path):
    root, people = _root(tmp_path)
    assert runner.main(_argv(root)) == 0
    people["punkte"] = people["punkte"].fillna(3.0)
    people.to_parquet(root / "participants.parquet", index=False)
    (check,) = check_tables.check_label_files(root, participants_conform=True)
    # The bands are one word of the command, quoted for this machine's shell (bare in sh, which reads `=:,` as
    # text; quoted in PowerShell, which reads `,` as an array).
    assert check.status == check_tables.WARN
    assert f"--bands {processes.quote_for_shell(BANDS)} " in " ".join(check.items)


def test_qualifiers_append_to_a_band(tmp_path):
    root, _ = _root(tmp_path)
    assert runner.main(_argv(root, "--qualifier", "phase")) == 0
    read = labels.read_labelling(root, "punkte_bands")
    assert "niedrig/akut" in read.kept_states
    assert read.entry["state_descriptions"]["niedrig/akut"] == "punkte < 10; acute"


def test_span_mode_takes_bands_as_it_takes_a_column(tmp_path):
    root, people = _root(tmp_path)
    # Every dated row holds a value, as --column asks: a dated row with no value is refused as half-filled.
    people["punkte"] = people["punkte"].fillna(30.0)
    people = people.drop(columns="session_id").assign(
        label_start=pd.Timestamp("2026-01-01"), label_end=pd.Timestamp("2026-01-02"),
        label_state=pd.array(["x"] * len(people), dtype="string")).astype(
            {"label_start": "datetime64[ns]", "label_end": "datetime64[ns]"})
    people.to_parquet(root / "participants.parquet", index=False)
    argv = ["--data-root", str(root), "--labelling", "punkte_bands", "--column", "punkte", "--bands", BANDS,
            "--mode", "span"]
    assert runner.main(argv) == 0
    read = labels.read_labelling(root, "punkte_bands")
    # A value in no band gives no row in span mode too, though its row is dated.
    assert read.mode == "span" and len(read.rows) == len(people) - 1


@pytest.mark.parametrize("bands, message", [
    ("a=:20,b=10:", "overlap"),
    ("a.b/c=:10", "not a valid state"),
    ("a=10", "is not name=low:high"),
])
def test_bad_bands_are_refused_before_anything_is_read(tmp_path, capsys, bands, message):
    root, _ = _root(tmp_path)
    argv = ["--data-root", str(root), "--labelling", "x", "--column", "punkte", "--bands", bands, "--mode", "session"]
    assert runner.main(argv) == 2
    assert message in capsys.readouterr().err
    assert not (root / "labels").exists()


def test_bands_on_a_column_not_read_as_numeric_are_refused(tmp_path, capsys):
    root, _ = _root(tmp_path)
    argv = ["--data-root", str(root), "--labelling", "x", "--column", "zustand", "--bands", BANDS, "--mode", "session"]
    assert runner.main(argv) == 1
    err = capsys.readouterr().err
    assert "--bands bands a numeric column" in err and "categorical" in err
    assert not (root / "labels").exists()


def test_bands_with_kind_value_are_refused(tmp_path, capsys):
    root, _ = _root(tmp_path)
    assert runner.main(_argv(root, "--kind", "value")) == 2
    assert "--bands writes a state" in capsys.readouterr().err


def test_every_value_in_no_band_refuses_as_an_empty_file(tmp_path, capsys):
    root, _ = _root(tmp_path, values=[12.0, 13.0, 14.0])
    assert runner.main(_argv(root)) == 1
    assert "nothing to write" in capsys.readouterr().err


def test_a_numeric_column_without_a_kind_or_bands_is_refused_naming_both():
    people = pd.DataFrame({"participant_id": ["sub-1", "sub-2"], "session_id": ["ses-1", "ses-1"],
                           "score": [3.0, 30.0]})
    with pytest.raises(ValueError, match="--kind value.*--bands"):
        labels.label_rows_from_columns(people, column="score", mode="session", dictionary=None)
