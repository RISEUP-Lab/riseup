"""The experiment record store, and compare's refusals."""

from __future__ import annotations

import copy
import json

import pytest

from riseup.analysis import compare as compare_mod
from riseup.analysis import experiment
from riseup.analysis.io import results as results_io
from riseup.models import schema
from tests.analysis._rows import SCORING, people, value_people


def _record(**overrides) -> dict:
    record = {
        "cohort": "aou",
        "spec": {"protocol": "cv", "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
                 "metrics": {"report": ["auroc"]}, "rungs": {"model": {"model": "dummy"}}},
        "units": {"task_spec_hash": "t" * 16, "labelling_id": "sha256:abc", "assignment_hash": "a",
                  "fold_assignment_hash": "f", "matching_hash": None, "units_hash": "u",
                  "counts": [{"outer_fold": 0, "target": "case", "n_units": 30, "n_participants": 10}]},
        "matched_units": None,
        "runs": {"model": {"0": "fit-0123456789abcdef"}},
    }
    for path, value in overrides.items():
        node = record
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return record


def _tables(marks=None):
    """An experiment's tables; an experiment record's (b) is marked by its overall choice, here its one rung."""
    rows = people(5, 2, score=lambda case, rng: 0.9 if case else 0.1)
    return experiment.evaluate(rows, task_kind=schema.BINARY, positive_class="case", metrics=["auroc"], **SCORING,
                               threshold_policy=None, matched=False, report_groups=None,
                               bootstrap_n=20, seed=0, progress=False,
                               marks={"model": ("learner", "chosen")} if marks is None else marks)


def test_an_experiment_round_trips_with_its_id_stamped(tmp_path):
    record = _record()
    analysis_id = results_io.compute_experiment_id(record)
    assert results_io.EXPERIMENT_ID_PATTERN.fullmatch(analysis_id)
    results, paired = _tables()
    assert set(results["analysis_id"]) == {experiment.PENDING_ANALYSIS_ID}
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired)
    assert results_io.experiment_exists(tmp_path, analysis_id)
    back = results_io.read_experiment(tmp_path, analysis_id)
    assert set(back.results["analysis_id"]) == {analysis_id}
    assert back.record["spec"] == record["spec"] and back.analysis_id == analysis_id
    assert len(back.results) == len(results)


def _balance():
    import pandas as pd

    return pd.DataFrame({
        "analysis_id": ["pending"] * 2, "analysis": ["unmatched", "matched"], "fold": ["all"] * 2,
        "task_set": [None] * 2, "stratum": ["all"] * 2, "input": ["year"] * 2, "mean_difference": [float("nan"), 0.5],
        "sd_difference": [float("nan"), 1.0], "mean_abs_difference": [float("nan"), 0.7], "smd": [0.3, 0.1],
        "n_sets": [None, 40], "n_participants": [100, 110], "n_positive": [40, 40], "n_negative": [60, 70],
    }).astype(schema.BALANCE_DTYPES)


def test_the_balance_report_round_trips_and_an_overwrite_without_one_removes_it(tmp_path):
    record = _record()
    analysis_id = results_io.compute_experiment_id(record)
    results, paired = _tables()
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired, balance=_balance())
    back = results_io.read_experiment(tmp_path, analysis_id)
    assert set(back.balance["analysis_id"]) == {analysis_id} and len(back.balance) == 2
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired, overwrite=True)
    assert results_io.read_experiment(tmp_path, analysis_id).balance is None
    with pytest.raises(schema.SchemaError, match="another experiment"):
        results_io.write_experiment(tmp_path, analysis_id, record, results, paired, overwrite=True,
                                    balance=_balance().assign(analysis_id="ex-0000000000000000"))


def test_the_id_is_of_what_was_asked_not_of_how_it_was_answered():
    a, b = _record(), _record()
    b["runs"] = {"model": {"0": "fit-fedcba9876543210"}}
    b["duration_s"] = 12.0
    assert results_io.compute_experiment_id(a) == results_io.compute_experiment_id(b)
    c = _record(**{"spec.protocol": "cv_tuned"})
    assert results_io.compute_experiment_id(a) != results_io.compute_experiment_id(c)


def test_the_ids_are_hashed_by_the_run_stores_one_rule_and_stay_what_they_were():
    from riseup.models.io import runs

    record = _record(matched_units=_matched())
    fields = {k: record[k] for k in (*results_io.IDENTITY_FIELDS, *results_io.OPTIONAL_IDENTITY_FIELDS)
              if record.get(k) is not None}
    assert results_io.compute_experiment_id(record) == "ex-" + runs.h16(fields)
    kw = {"run_ids": ["predict-0123456789abcdef", "fit-aaaaaaaaaaaaaaaa"], "labelling_id": "sha256:abc",
          "metrics": ["auroc", "brier"]}
    assert results_io.compute_analysis_id(**kw) == "an-" + runs.h16(
        {"run_ids": sorted(kw["run_ids"]), "labelling_id": "sha256:abc", "metrics": ["auroc", "brier"]})
    # Recorded experiments and analyses keep their ids.
    assert results_io.compute_experiment_id(_record()) == "ex-5cca028a828dc384"
    assert results_io.compute_experiment_id(record) == "ex-056f0bfd87e8e9ab"
    assert results_io.compute_analysis_id(**kw) == "an-b73bdffa8c8e4dd0"


#: A fitting rung's inputs as the learner level hashes them (``experiment._store_provenance``), abridged.
_INPUTS = {"model": [{"source": "features:E3600_L7_S7_steps[descriptive]",
                      "config": {"max_signal_value": 15000.0, "canonical_build_id": "a" * 32}}]}


def test_the_id_moves_with_the_build_and_with_what_each_rung_read():
    """The same spec over a rebuilt root, or over a feature set swept again with other
    settings, is another experiment; a record holding neither (an unknown build, an older record) keeps its id."""
    from riseup.models.io import runs

    old = results_io.compute_experiment_id(_record())
    built = results_io.compute_experiment_id(_record(canonical_build_id="a" * 32))
    rebuilt = results_io.compute_experiment_id(_record(canonical_build_id="b" * 32))
    assert len({old, built, rebuilt}) == 3
    assert results_io.compute_experiment_id(_record(canonical_build_id=None, inputs=None)) == old
    read = results_io.compute_experiment_id(_record(canonical_build_id="a" * 32, inputs=_INPUTS))
    swept_again = json.loads(json.dumps(_INPUTS))
    swept_again["model"][0]["config"]["max_signal_value"] = 20000.0
    other = results_io.compute_experiment_id(_record(canonical_build_id="a" * 32, inputs=swept_again))
    assert len({built, read, other}) == 3
    # Pinned, so an accidental change to what the id hashes is caught.
    assert built == "ex-" + runs.h16({**{k: _record()[k] for k in results_io.IDENTITY_FIELDS},
                                      "canonical_build_id": "a" * 32})


def _matched(matching_hash: str = "m1") -> dict:
    # The record of the matched units, as tasks.support.TaskUnits.record() writes it.
    return {"task_spec_hash": "s" * 16, "labelling_id": "sha256:abc", "assignment_hash": "a",
            "fold_assignment_hash": "f", "matching_hash": matching_hash, "units_hash": "w",
            "counts": [{"outer_fold": 0, "target": "case", "n_units": 12, "n_participants": 4}]}


def test_a_task_reading_matched_sets_and_other_matched_sets_are_other_experiments():
    unmatched = results_io.compute_experiment_id(_record())
    matched = results_io.compute_experiment_id(_record(matched_units=_matched()))
    resampled = results_io.compute_experiment_id(_record(matched_units=_matched("m2")))
    assert len({unmatched, matched, resampled}) == 3
    # An unmatched record keeps the id it had before the matched units were hashed.
    absent = _record()
    del absent["matched_units"]
    assert results_io.compute_experiment_id(absent) == unmatched


def test_the_store_refuses_a_wrong_id_an_existing_record_and_a_short_record(tmp_path):
    record = _record()
    analysis_id = results_io.compute_experiment_id(record)
    results, paired = _tables()
    with pytest.raises(ValueError, match="is not this record's"):
        results_io.write_experiment(tmp_path, "ex-0000000000000000", record, results, paired)
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired)
    with pytest.raises(ValueError, match="already recorded"):
        results_io.write_experiment(tmp_path, analysis_id, record, results, paired)
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired, overwrite=True)
    short = {k: v for k, v in record.items() if k != "cohort"}
    with pytest.raises(ValueError, match="missing"):
        results_io.compute_experiment_id(short)


def _experiment(record):
    results, paired = _tables()
    record = {**copy.deepcopy(record), "analysis_id": results_io.compute_experiment_id(record)}
    return results_io.Experiment(record, results, paired)


def test_compare_puts_two_comparable_experiments_side_by_side():
    a = _experiment(_record())
    b = _experiment(_record(**{"spec.rungs": {"model": {"model": "hgb"}}}))
    frame = compare_mod.compare(a, b)
    row = frame[(frame["metric"] == "auroc") & (frame["fold"] == "all") & (frame["stratum"] == "all")].iloc[0]
    assert row["value_a"] == row["value_b"] == 1.0 and row["difference"] == 0.0
    assert frame.attrs["shared_units"][0]["n_units"] == 30


def test_compare_and_the_paired_table_both_report_second_minus_first():
    """``difference`` is ``value_b - value_a``, the sign of the paired table's ``value``."""
    a = _experiment(_record())
    b = _experiment(_record(**{"spec.rungs": {"model": {"model": "hgb"}}}))
    b.results.loc[b.results["metric"] == "auroc", "value"] = 0.75
    frame = compare_mod.compare(a, b)
    row = frame[(frame["metric"] == "auroc") & (frame["fold"] == "all") & (frame["stratum"] == "all")].iloc[0]
    assert (row["value_a"], row["value_b"]) == (1.0, 0.75) and row["difference"] == pytest.approx(-0.25)


@pytest.mark.parametrize("path, value", [
    ("cohort", "nhanes"),
    ("units.fold_assignment_hash", "g"),
    ("units.task_spec_hash", "s" * 16),
    ("units.units_hash", "v"),
    ("spec.protocol", "cv_tuned"),
])
def test_compare_refuses_experiments_that_do_not_share_the_axis(path, value):
    with pytest.raises(compare_mod.IncomparableError, match=path):
        compare_mod.compare(_experiment(_record()), _experiment(_record(**{path: value})))


def test_compare_refuses_matched_against_unmatched_and_other_matched_sets():
    with pytest.raises(compare_mod.IncomparableError, match="matched_units.task_spec_hash"):
        compare_mod.compare(_experiment(_record()), _experiment(_record(matched_units=_matched())))
    with pytest.raises(compare_mod.IncomparableError, match="matched_units.matching_hash"):
        compare_mod.compare(_experiment(_record(matched_units=_matched("m1"))),
                            _experiment(_record(matched_units=_matched("m2"))))
    frame = compare_mod.compare(_experiment(_record(matched_units=_matched())),
                                _experiment(_record(matched_units=_matched())))
    assert len(frame)


def test_compare_refuses_a_record_that_cannot_say_what_it_shares():
    bare = _record()
    del bare["matched_units"]
    with pytest.raises(compare_mod.IncomparableError, match="has no 'matched_units.task_spec_hash'"):
        compare_mod.compare(_experiment(_record()), _experiment(bare))



def test_an_unmarked_leaderboard_b_is_refused_as_an_experiment_record(tmp_path):
    """Rows scored outside an experiment's choice are no experiment's (b): writing them as one is refused."""
    record = _record()
    analysis_id = results_io.compute_experiment_id(record)
    results, paired = experiment.evaluate(
        people(5, 2, score=lambda case, rng: 0.9 if case else 0.1), task_kind=schema.BINARY, positive_class="case",
        metrics=["auroc"], **SCORING, threshold_policy=None, matched=False, report_groups=None, bootstrap_n=0,
        seed=0, progress=False)
    assert set(results["role"]) == {experiment.UNMARKED}
    with pytest.raises(schema.SchemaError, match="marked by its overall choice"):
        results_io.write_experiment(tmp_path, analysis_id, record, results, paired)
    assert not results_io.experiment_exists(tmp_path, analysis_id)


# --- the target kind is the record's --------------------------------------------------------


def _value_record() -> dict:
    """A value task's record: its units record names the kind (written only off the classes default)."""
    return _record(**{"spec.metrics": {"report": ["mae"]}, "units.target_kind": "value"})


def _value_tables():
    rows = value_people({"floor": lambda i: 2.5, "model": lambda i: i + 0.5})
    return experiment.evaluate(
        rows, task_kind=schema.REGRESSION, target_kind="value", level="participant", representative="all",
        positive_class=None, metrics=["mae"], threshold_policy=None, matched=False, report_groups=None,
        bootstrap_n=20, seed=0, aggregation="mean_value", progress=False,
        marks={"floor": ("reference", "not_chosen"), "model": ("learner", "chosen")})


def _replace(tmp_path, analysis_id: str, name: str, frame) -> None:
    """Put another table in a written record's place (what a hand-edited or corrupted directory holds)."""
    frame.assign(analysis_id=analysis_id).to_parquet(results_io.analysis_dir(tmp_path, analysis_id) / name,
                                                     index=False)


def test_the_target_kind_is_read_from_the_units_record():
    assert results_io.record_target_kind(_record()) == "classes"  # absent: the classes default
    assert results_io.record_target_kind(_value_record()) == "value"
    with pytest.raises(ValueError, match="reserved, not built"):
        results_io.record_target_kind(_record(**{"units.target_kind": "order"}))
    with pytest.raises(ValueError, match="units record"):
        results_io.record_target_kind({"spec": {}})


def test_a_value_experiment_round_trips_with_the_peoples_counts_only(tmp_path):
    record = _value_record()
    analysis_id = results_io.compute_experiment_id(record)
    assert analysis_id != results_io.compute_experiment_id(_record(**{"spec.metrics": {"report": ["mae"]}}))
    results, paired = _value_tables()
    results_io.write_experiment(tmp_path, analysis_id, record, results, paired)
    back = results_io.read_experiment(tmp_path, analysis_id)
    for table, dtypes in ((back.results, schema.experiment_result_dtypes("value")),
                          (back.paired, schema.paired_dtypes("value"))):
        assert list(table.columns) == list(dtypes) and table.dtypes.astype(str).to_dict() == dtypes
        assert "n_positive" not in table.columns and "n_negative" not in table.columns
    assert set(back.results["analysis_id"]) == {analysis_id} and len(back.results) == len(results)
    assert back.balance is None


def test_the_store_refuses_a_table_of_the_other_kind_on_write(tmp_path):
    results, paired = _tables()
    value_results, value_paired = _value_tables()
    value = _value_record()
    with pytest.raises(schema.SchemaError, match=r"'value' task's table carries \['n_positive', 'n_negative'\]"):
        results_io.write_experiment(tmp_path, results_io.compute_experiment_id(value), value, results, paired)
    classes = _record()
    with pytest.raises(schema.SchemaError, match=r"'classes' task's table lacks \['n_positive', 'n_negative'\]"):
        results_io.write_experiment(tmp_path, results_io.compute_experiment_id(classes), classes, value_results,
                                    value_paired)
    with pytest.raises(schema.SchemaError, match="has no balance report"):
        results_io.write_experiment(tmp_path, results_io.compute_experiment_id(value), value, value_results,
                                    value_paired, balance=_balance())
    assert not list(tmp_path.glob("analysis/*/record.json"))


@pytest.mark.parametrize("validate", [True, False])
def test_the_reader_refuses_a_table_whose_counts_are_not_its_records_kind(tmp_path, validate):
    """Read from the record, never guessed from the columns: a classes table that lost its class counts is refused,
    not read as a value table, and a value record's table carrying them is refused too."""
    results, paired = _tables()
    value_results, value_paired = _value_tables()
    classes, value = _record(), _value_record()
    classes_id, value_id = results_io.compute_experiment_id(classes), results_io.compute_experiment_id(value)
    results_io.write_experiment(tmp_path, classes_id, classes, results, paired)
    results_io.write_experiment(tmp_path, value_id, value, value_results, value_paired)

    _replace(tmp_path, value_id, results_io.RESULTS, results)
    with pytest.raises(schema.SchemaError, match=r"its record's target kind: 'value'.*carries \['n_positive'"):
        results_io.read_experiment(tmp_path, value_id, validate=validate)
    _replace(tmp_path, value_id, results_io.RESULTS, value_results)
    _replace(tmp_path, value_id, results_io.PAIRED, paired)
    with pytest.raises(schema.SchemaError, match=r"paired.parquet .*carries \['n_positive'"):
        results_io.read_experiment(tmp_path, value_id, validate=validate)
    _replace(tmp_path, value_id, results_io.PAIRED, value_paired)
    _replace(tmp_path, value_id, results_io.BALANCE, _balance())
    with pytest.raises(schema.SchemaError, match="has no balance report"):
        results_io.read_experiment(tmp_path, value_id, validate=validate)

    _replace(tmp_path, classes_id, results_io.RESULTS, value_results)
    with pytest.raises(schema.SchemaError, match=r"its record's target kind: 'classes'.*lacks \['n_positive'"):
        results_io.read_experiment(tmp_path, classes_id, validate=validate)
    _replace(tmp_path, classes_id, results_io.RESULTS, results.drop(columns=["n_negative"]))
    with pytest.raises(schema.SchemaError, match=r"lacks \['n_negative'\]"):
        results_io.read_experiment(tmp_path, classes_id, validate=validate)


def test_a_cluster_comparisons_id_is_named_as_one_with_its_reader(tmp_path):
    """Given a cluster comparison's id, the reader says what the id is and which function reads it, before it
    reads anything (the comparison's record says nothing of a task's units)."""
    with pytest.raises(ValueError, match=r"'cc-0123456789abcdef' is a cluster comparison's id, not an experiment's: "
                                         r"read it with riseup\.experiments\.read_cluster_comparison"):
        results_io.read_experiment(tmp_path, "cc-0123456789abcdef")


@pytest.mark.parametrize("not_an_id", ["first", "ex-0123", "ex-0123456789ABCDEF"])
def test_an_id_not_an_experiments_is_refused_naming_the_form(tmp_path, not_an_id):
    with pytest.raises(ValueError, match="is not an experiment's id, which is 'ex-' followed by 16 hexadecimal"):
        results_io.read_experiment(tmp_path, not_an_id)
