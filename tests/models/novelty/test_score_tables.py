"""A stream round's score tables, written in parts and read back narrowed."""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import runs


def _part(run_id: str, people: list[str], output: str) -> pd.DataFrame:
    return pd.DataFrame({
        "run_id": pd.array([run_id] * len(people), dtype="string"),
        "participant_id": pd.array(people, dtype="string"),
        "date": pd.to_datetime(["2022-03-01"] * len(people)),
        "output": pd.array([output] * len(people), dtype="string"),
        "value": [0.5] * len(people),
    })


def test_score_parts_are_gated_written_and_read_back_narrowed(tmp_path):
    spec = runs.RunSpec(verb="fit", model={"key": "median_forecaster", "window": "expanding", "gate": "none"},
                        role="stream", folds={"fit": runs.people_fingerprint(["a"])}, task={"spec": {"labelling": "d"}})
    run_id = runs.round_id(spec)
    directory = runs.run_dir(tmp_path, run_id)
    runs.write_score_part(tmp_path, run_id, "scores", 0, _part(run_id, ["a", "b"], "daily.m1"))
    runs.write_score_part(tmp_path, run_id, "scores", 1, _part(run_id, ["c"], "z.m1"))
    assert runs.list_score_parts(tmp_path, run_id, "scores") == [0, 1]
    with pytest.raises(FileNotFoundError):
        runs.read_round_scores(tmp_path, run_id, "scores")
    runs.write_manifest(directory, {"status": "running", "n_parts": {"scores": 2}})
    with pytest.raises(ValueError, match="not a complete"):
        runs.read_round_scores(tmp_path, run_id, "scores")
    runs.write_manifest(directory, {"status": "complete", "n_parts": {"scores": 3}})
    with pytest.raises(ValueError, match="missing"):
        runs.read_round_scores(tmp_path, run_id, "scores")
    runs.write_manifest(directory, {"status": "complete", "n_parts": {"scores": 2}})
    got = runs.read_round_scores(tmp_path, run_id, "scores", outputs=["daily.m1"], participants=["a", "c"])
    assert list(got["participant_id"].astype(str)) == ["a"] and list(got.columns) == ["participant_id", "date",
                                                                                     "output", "value"]
    bad = _part(run_id, ["a"], "daily.m1").assign(date=pd.to_datetime(["2022-03-01 12:00"]))
    with pytest.raises(schema.SchemaError, match="midnight"):
        runs.write_score_part(tmp_path, run_id, "scores", 2, bad)
    with pytest.raises(ValueError, match="score table"):
        runs.write_score_part(tmp_path, run_id, "other", 0, _part(run_id, ["a"], "x"))


def test_a_part_longer_than_a_row_group_reads_back_as_to_parquet_writes_it(monkeypatch):
    """``runs.encode_score_part`` encodes a row group at a time (bounded memory), and the file reads back exactly as
    ``DataFrame.to_parquet``'s does: the same rows, values and dtypes."""
    import io

    import pyarrow.parquet as pq

    spec = runs.RunSpec(verb="fit", model={"key": "median_forecaster", "window": "expanding", "gate": "none"},
                        role="stream", folds={"fit": runs.people_fingerprint(["a"])}, task={"spec": {"labelling": "d"}})
    run_id = runs.round_id(spec)
    frame = pd.concat([_part(run_id, [f"p{i}" for i in range(7)], output) for output in ("daily.m1", "z.m1")],
                      ignore_index=True)
    frame["date"] = pd.date_range("2022-03-01", periods=len(frame), freq="D")
    frame["value"] = [0.1 * i for i in range(len(frame))]
    monkeypatch.setattr(runs, "SCORE_PART_ROW_GROUP", 4)
    encoded = runs.encode_score_part(frame)
    assert pq.ParquetFile(io.BytesIO(encoded)).num_row_groups == 4
    whole = io.BytesIO()
    frame.to_parquet(whole, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(encoded)), pd.read_parquet(io.BytesIO(whole.getvalue())),
                                  check_exact=True)
    with pytest.raises(schema.SchemaError):
        runs.encode_score_part(frame.drop(columns="value"))


def test_a_round_read_a_few_parts_at_a_time_is_the_round_read_whole(tmp_path):
    """``runs.iter_round_scores`` yields ``parts_per_frame`` parts to a frame, narrowed as each is read; together the
    frames are ``read_round_scores``'s table."""
    spec = runs.RunSpec(verb="fit", model={"key": "median_forecaster", "window": "expanding", "gate": "none"},
                        role="stream", folds={"fit": runs.people_fingerprint(["a"])}, task={"spec": {"labelling": "d"}})
    run_id = runs.round_id(spec)
    for part, people in enumerate((["a", "b"], ["c"], ["d", "e"])):
        frame = pd.concat([_part(run_id, people, "daily.m1"), _part(run_id, people, "z.m1")], ignore_index=True)
        runs.write_score_part(tmp_path, run_id, "scores", part, frame)
    runs.write_manifest(runs.run_dir(tmp_path, run_id), {"status": "complete", "n_parts": {"scores": 3}})
    whole = runs.read_round_scores(tmp_path, run_id, "scores", outputs=["daily.m1"], participants=["a", "c", "e"])
    frames = list(runs.iter_round_scores(tmp_path, run_id, "scores", outputs=["daily.m1"],
                                         participants=["a", "c", "e"], parts_per_frame=2))
    assert len(frames) == 2 and [sorted(f["participant_id"].astype(str)) for f in frames] == [["a", "c"], ["e"]]
    together = pd.concat(frames, ignore_index=True).astype({"participant_id": "category", "output": "category"})
    pd.testing.assert_frame_equal(together, whole, check_exact=True)
    assert list(whole["participant_id"].astype(str)) == ["a", "c", "e"] and set(whole["output"].astype(str)) == {
        "daily.m1"}
