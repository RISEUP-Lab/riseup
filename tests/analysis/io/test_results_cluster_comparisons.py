"""``analysis.io.results``' cluster comparison record: its id, its gate, its writer, reader and listing.

What it pins:

- the id is ``cc-`` and 16 hex characters, a hash of the clustering, the label file's name and version,
  the parsed sampling answer (its values in any order) and the case-control reference;
- the gate refuses a record missing a key, of another kind, whose id is not its hash, whose sampling name
  disagrees with its answer, or whose funnel, readings, scores or bootstrap are off their form, on write
  and on read;
- one file, ``record.json``; an overwrite removes it first; a second write without one is refused;
- the listing finds complete records only, by clustering when asked, and ``list_experiments`` never lists one.
"""

from __future__ import annotations

import json

import pytest

from riseup.analysis import clustering
from riseup.analysis.io import results
from riseup.models import schema

ANALYSIS_ID = "ex-0123456789abcdef"


def _record(**changes) -> dict:
    """A well-formed comparison record, its id its hash; ``changes`` applied before the id is computed."""
    record = {
        "kind": results.CLUSTER_COMPARISON_KIND, "created": "2026-11-20T10:00:00.000000+00:00",
        "analysis_id": ANALYSIS_ID, "task": "trait_unsupervised", "experiment": None, "protocol": "single_split",
        "units_hash": "0123456789abcdef", "labelling": "sex", "label_source_version": "sha256:0123456789abcdef",
        "labelling_mode": "span", "sampling": "population", "representative": "all", "reference_category": None,
        "side": "evaluate", "funnel": {"in_file": 3, "clustered": 2, "on_side": 2},
        "readings": [{"rung": "kmeans", "model": "kmeans", "fold": 0, "overlap": {"contingency": []}}],
        "scores": [{"rung": "kmeans", "fold": schema.FOLD_ALL, "metric": "ami", "value": 0.5, "ci_low": None,
                    "ci_high": None, "n_participants": 2}],
        "notes": [], "bootstrap": {"n": 20, "seed": 0, "alpha": 0.05}, "software": {"code_version": None},
        **changes}
    record["comparison_id"] = results.compute_cluster_comparison_id(
        analysis_id=record["analysis_id"], labelling=record["labelling"],
        label_source_version=record["label_source_version"], representative=record["representative"],
        reference_category=record["reference_category"])
    return record


def test_the_id_hashes_the_question_and_the_data_never_the_order_of_the_values():
    base = _record()
    assert results.CLUSTER_COMPARISON_ID_PATTERN.fullmatch(base["comparison_id"])
    assert set(results.CLUSTER_COMPARISON_FIELDS) == set(base)
    column = {"column": "c", "values": [2, 1]}
    assert _record(sampling="column", representative=column)["comparison_id"] == _record(
        sampling="column", representative={"column": "c", "values": [1, 2]})["comparison_id"]
    others = [_record(label_source_version="sha256:fedcba9876543210"), _record(labelling="age_bands"),
              _record(analysis_id="ex-fedcba9876543210"), _record(sampling="column", representative=column),
              _record(sampling="case-control", representative=None, reference_category="M"),
              _record(sampling="case-control", representative=None, reference_category="F")]
    assert len({r["comparison_id"] for r in [base, *others]}) == 1 + len(others)


@pytest.mark.parametrize("change, words", [
    ({"kind": "experiment"}, "kind"),
    ({"comparison_id": "cc-0000000000000000"}, "is not the hash"),
    ({"sampling": "case-control"}, "is not its representative's"),
    ({"reference_category": "M"}, "reference_category"),
    ({"funnel": {"in_file": 3, "clustered": 2}}, "funnel"),
    ({"side": "in_sample"}, "side"),
    ({"readings": [{"rung": "kmeans", "fold": "0", "overlap": {}}]}, "readings"),
    ({"scores": [{"rung": "kmeans"}]}, "scores"),
    ({"bootstrap": {"n": 20, "seed": 0}}, "bootstrap"),
])
def test_the_gate_refuses_a_record_off_its_contract(change, words):
    record = {**_record(), **change}
    with pytest.raises(schema.SchemaError, match=words):
        results.assert_cluster_comparison(record)
    missing = _record()
    missing.pop("notes")
    with pytest.raises(schema.SchemaError, match="missing"):
        results.assert_cluster_comparison(missing)


def test_one_file_is_written_read_back_gated_and_overwritten_by_removal_first(tmp_path, monkeypatch):
    from riseup.preprocessing.io import paths

    record = _record()
    directory = results.write_cluster_comparison(tmp_path, record)
    assert sorted(p.name for p in directory.iterdir()) == [results.RECORD]
    assert results.read_cluster_comparison(tmp_path, record["comparison_id"]) == record
    with pytest.raises(ValueError, match="already recorded"):
        results.write_cluster_comparison(tmp_path, record)
    removed = []
    remove = paths.remove_file
    monkeypatch.setattr(paths, "remove_file", lambda where, fs: (removed.append(str(where)), remove(where, fs)))
    results.write_cluster_comparison(tmp_path, {**record, "created": "2026-11-21T10:00:00.000000+00:00"},
                                     overwrite=True)
    assert removed == [str(directory / results.RECORD)]
    assert results.read_cluster_comparison(tmp_path, record["comparison_id"])["created"].startswith("2026-11-21")
    # A record edited on disk off its contract is refused when read.
    (directory / results.RECORD).write_text(json.dumps({**record, "kind": "other"}), encoding="utf-8", newline="\n")
    with pytest.raises(schema.SchemaError):
        results.read_cluster_comparison(tmp_path, record["comparison_id"])
    with pytest.raises(ValueError, match="no cluster comparison id"):
        results.read_cluster_comparison(tmp_path, ANALYSIS_ID)


def test_listing_finds_complete_comparisons_by_clustering_and_never_as_experiments(tmp_path):
    first = _record()
    second = _record(analysis_id="ex-fedcba9876543210")
    for record in (first, second):
        results.write_cluster_comparison(tmp_path, record)
    (tmp_path / "analysis" / "cc-ffffffffffffffff").mkdir()  # an interrupted write: no record.json
    assert results.list_cluster_comparisons(tmp_path) == sorted([first["comparison_id"], second["comparison_id"]])
    assert results.list_cluster_comparisons(tmp_path, analysis_id=ANALYSIS_ID) == [first["comparison_id"]]
    assert results.list_experiments(tmp_path) == []  # nothing that chooses lists a comparison
    assert results.list_cluster_comparisons(tmp_path / "elsewhere") == []


def test_the_sampling_names_and_their_answers_map_one_to_one():
    assert [clustering.sampling_of(r) for r in (None, "all", {"column": "c", "values": ["v"]})] == list(
        clustering.SAMPLINGS)
