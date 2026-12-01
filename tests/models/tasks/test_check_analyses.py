"""``support.check_analyses``: each analysis on a root, from ``check_root``'s reading and each label file's kind.

The small roots are written here: listings and a catalogue are all the check reads, so the epochs and
coverage files are placeholders never opened ("never opened" bytes, as ``test_support.py`` writes them), the
label files are written by the package's own writer and the split by its own freezer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from riseup.models.tasks import analyses, support
from riseup.preprocessing.outcomes import labels, split_files

PEOPLE = [f"p{i}" for i in range(6)]
COLUMNS = ["analysis", "labelling", "supported", "validated", "reason", "needs"]
DTYPES = {"analysis": "string", "labelling": "string", "supported": "bool", "validated": "bool", "reason": "string",
          "needs": "string"}
OFF_THE_PAGE = [k for k, a in analyses.ANALYSES.items() if a.status != "dashboard"]


def _root(path: Path, *, coverage: bool = True, split: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    epochs = path / "wearables" / "epochs"
    epochs.mkdir(parents=True)
    (epochs / "epoch_3600s.parquet").write_bytes(b"never opened")
    if coverage:
        (path / "wearables" / "coverage").mkdir()
        (path / "wearables" / "coverage" / "coverage_3600s.parquet").write_bytes(b"never opened")
    if split:
        frame = pd.DataFrame({"participant_id": PEOPLE, "pretrain_set": ["pretrain_held_out"] * 6, "task_fold": [0, 1, 2, 0, 1, 2]})
        split_files.freeze_split(path, "s_v1", frame, provenance={})
    return path


def _class_file(root: Path, name: str, *, listed: bool) -> None:
    """A session-mode state file; ``listed`` gives its catalogue entry the states, else the entry says nothing."""
    rows = pd.DataFrame({"participant_id": PEOPLE, "session_id": ["ses-1"] * 6, "label_state": ["case", "control"] * 3})
    labels.write_label_file(root, name, rows, mode="session", entry={"states": ["case", "control"]} if listed else None)


def _value_file(root: Path, name: str) -> None:
    rows = pd.DataFrame({"participant_id": PEOPLE, "session_id": ["ses-1"] * 6,
                         "label_value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    labels.write_label_file(root, name, rows, mode="session")


def _rows(report: pd.DataFrame, analysis: str) -> pd.DataFrame:
    return report.loc[report["analysis"] == analysis].reset_index(drop=True)


def _assert_frame(report: pd.DataFrame) -> None:
    assert list(report.columns) == COLUMNS == list(support.ANALYSIS_SUPPORT_COLUMNS)
    assert {c: str(report[c].dtype) for c in COLUMNS} == DTYPES == support.ANALYSIS_SUPPORT_COLUMNS
    assert list(dict.fromkeys(report["analysis"])) == list(analyses.ANALYSES)
    # A supported row has no reason; an unsupported one always has one.
    assert report["reason"].isna().eq(report["supported"]).all()
    # What a row waits for, where a page can make it, is named only on an unsupported row, from the vocabulary.
    assert report.loc[report["supported"], "needs"].isna().all()
    assert set(report["needs"].dropna()) <= set(support.ANALYSIS_NEEDS)


def _assert_off_the_page(report: pd.DataFrame) -> None:
    for key in OFF_THE_PAGE:
        row = _rows(report, key)
        assert len(row) == 1 and row["labelling"].isna().all() and not row["supported"].any()
        assert not row["validated"].any()
        assert row.loc[0, "reason"] == analyses.STATUS_REASONS[analyses.ANALYSES[key].status]


@pytest.fixture
def labelled(tmp_path):
    root = _root(tmp_path / "root")
    _class_file(root, "status", listed=True)
    _class_file(root, "phase", listed=False)  # a supplied file whose entry says nothing: its kind from its footer
    _value_file(root, "score")
    return root


def test_a_class_file_and_a_value_file_go_to_the_analyses_that_read_them(labelled):
    report = support.check_analyses(labelled)
    _assert_frame(report)
    _assert_off_the_page(report)

    classification = _rows(report, "classification")
    assert classification["labelling"].tolist() == ["phase", "status"]
    assert classification["supported"].all() and classification["validated"].all()

    regression = _rows(report, "regression")
    assert regression["labelling"].tolist() == ["score"]
    assert regression["supported"].all() and regression["validated"].all()

    # Clustering: the unlabelled row first (never validated), then each class file; no value file.
    clustering = _rows(report, "clustering")
    assert clustering["labelling"].isna().tolist() == [True, False, False]
    assert clustering["labelling"].dropna().tolist() == ["phase", "status"]
    assert clustering["supported"].all()
    assert clustering["validated"].tolist() == [False, True, True]


def test_every_labelled_row_is_check_roots_answer_for_the_analysiss_preset(labelled):
    by_task = support.check_root(labelled).set_index(["labelling", "task"])
    report = support.check_analyses(labelled)
    for _, row in report.dropna(subset=["labelling"]).iterrows():
        preset = analyses.preset_for(analyses.ANALYSES[row["analysis"]])
        answer = by_task.loc[(row["labelling"], preset.name)]
        assert row["supported"] == answer["supported"]
        assert (pd.isna(row["reason"]) and pd.isna(answer["reason"])) or row["reason"] == answer["reason"]


def test_a_root_with_no_label_file_says_so_and_still_offers_clustering_unlabelled(tmp_path):
    report = support.check_analyses(_root(tmp_path / "root"))
    _assert_frame(report)
    _assert_off_the_page(report)
    for key in ("classification", "regression"):
        row = _rows(report, key)
        assert len(row) == 1 and row["labelling"].isna().all() and not row["supported"].any()
        assert row.loc[0, "reason"] == "the root has no label file under labels/"  # check_root's own words
    clustering = _rows(report, "clustering")
    assert len(clustering) == 1 and clustering["labelling"].isna().all()
    assert clustering.loc[0, "supported"] and not clustering.loc[0, "validated"]


def test_an_analysis_with_no_file_of_its_kind_is_told_how_to_make_one(tmp_path):
    root = _root(tmp_path / "root")
    _value_file(root, "score")
    report = support.check_analyses(root)
    classification = _rows(report, "classification")
    assert len(classification) == 1 and classification["labelling"].isna().all()
    assert not classification.loc[0, "supported"] and "riseup.run.labels" in classification.loc[0, "reason"]
    assert "--kind value" not in classification.loc[0, "reason"]
    assert _rows(report, "regression")["labelling"].tolist() == ["score"]

    root = _root(tmp_path / "other")
    _class_file(root, "status", listed=True)
    regression = _rows(support.check_analyses(root), "regression")
    assert len(regression) == 1 and "--kind value" in regression.loc[0, "reason"]


def test_without_coverage_or_a_split_nothing_is_supported_and_check_roots_reasons_are_given(tmp_path):
    for root, words in ((_root(tmp_path / "no_coverage", coverage=False), "riseup.run.coverage"),
                        (_root(tmp_path / "no_split", split=False), "no frozen split")):
        _class_file(root, "status", listed=True)
        report = support.check_analyses(root)
        _assert_frame(report)
        assert not report["supported"].any()
        for key in ("classification", "clustering"):
            assert _rows(report, key)["reason"].str.contains(words, regex=False).all(), key


def test_what_an_analysis_waits_for_is_named_where_a_page_can_make_it(tmp_path):
    """``needs``: a label file of the kind the analysis reads, or a usable split; nothing for a coverage table, which
    is made elsewhere, so a page tells the cases apart without reading a reason's words."""
    bare = support.check_analyses(_root(tmp_path / "bare", split=False))
    assert _rows(bare, "classification")["needs"].tolist() == [support.NEEDS_LABELS["state"]]
    assert _rows(bare, "regression")["needs"].tolist() == [support.NEEDS_LABELS["value"]]
    assert _rows(bare, "clustering")["needs"].tolist() == [support.NEEDS_SPLIT]
    assert _rows(bare, "novelty")["needs"].isna().all()

    root = _root(tmp_path / "no_split", split=False)
    _class_file(root, "status", listed=True)
    report = support.check_analyses(root)
    assert _rows(report, "classification")["needs"].tolist() == [support.NEEDS_SPLIT]
    assert _rows(report, "regression")["needs"].tolist() == [support.NEEDS_LABELS["value"]]
    assert set(_rows(report, "clustering")["needs"]) == {support.NEEDS_SPLIT}

    root = _root(tmp_path / "no_coverage", coverage=False)
    _class_file(root, "status", listed=True)
    assert _rows(support.check_analyses(root), "classification")["needs"].isna().all()
    assert support.ANALYSIS_NEEDS == (*support.NEEDS_LABELS.values(), support.NEEDS_SPLIT)


def test_no_label_row_and_no_coverage_row_is_read(labelled, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("check_analyses read rows")

    monkeypatch.setattr(labels, "read_labelling", refuse)
    monkeypatch.setattr(labels, "_read_file", refuse)
    monkeypatch.setattr(support, "read_coverage", refuse)
    assert support.check_analyses(labelled)["supported"].any()


def test_an_analysis_off_the_page_reads_nothing(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an analysis off the page read the root")

    monkeypatch.setattr(analyses, "ANALYSES", {k: analyses.ANALYSES[k] for k in OFF_THE_PAGE})
    monkeypatch.setattr(support, "_read_root", refuse)
    report = support.check_analyses(tmp_path / "no_such_root")
    assert report["analysis"].tolist() == OFF_THE_PAGE
    _assert_off_the_page(report)


def test_a_label_file_whose_kind_cannot_be_read_is_reported_under_each_analysis_reading_one(tmp_path):
    root = _root(tmp_path / "root")
    (root / "labels").mkdir()
    pd.DataFrame({"participant_id": PEOPLE}).to_parquet(root / "labels" / "odd.parquet")  # neither kind's column
    report = support.check_analyses(root)
    _assert_frame(report)
    odd = report.loc[report["labelling"] == "odd"]
    assert odd["analysis"].tolist() == ["classification", "regression", "clustering"]
    assert not odd["supported"].any() and not odd["validated"].any()
    assert odd["reason"].str.startswith("labels/odd.parquet: ").all()

