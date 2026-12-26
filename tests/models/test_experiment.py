"""``models/experiment.py``: the experiment spec and the scored rows -- in memory (the rounds: ``test_protocols.py``)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models import schema
from tests.models import _units
from tests.models.tasks._frames import PRIMARY

pytest.importorskip("sklearn")


def _raw(**changes):
    raw = {
        "task": dict(PRIMARY),
        "protocol": "nested_cv",
        "inner": "holdout",
        "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {
            "dummy": {"model": "dummy_random", "seeds": [0, 1], "sources": []},
            "classical": {"model": "hgb", "params": {"max_iter": 20}, "sources": ["features:E3600_L7_S7_steps"]},
        },
        "selection": {"metric": "auroc", "level": "person"},
        "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0},
        "seed": 0,
    }
    raw.update(changes)
    return raw


# --- the spec -------------------------------------------------------------------------


def test_a_rung_with_seeds_is_one_rung_per_seed():
    spec = ex.load_experiment(_raw())
    assert [r.name for r in spec.rungs] == ["dummy@seed0", "dummy@seed1", "classical"]
    assert [r.seed for r in spec.rungs] == [0, 1, 0]
    assert {r.input_kind for r in spec.rungs} == {"table"}


def test_set_overrides_a_field_and_is_recorded_with_the_spec():
    spec = ex.load_experiment(_raw(), overrides=["rungs.classical.model=logreg", "rungs.classical.params={}",
                                                 "bootstrap.n=50"])
    assert spec.rungs[-1].model == "logreg"
    assert spec.raw["rungs"]["classical"]["model"] == "logreg" and spec.raw["bootstrap"]["n"] == 50
    assert spec.raw["task_spec"]["labelling"] == "depressive_trait"


def test_rungs_runs_a_subset_and_records_only_it():
    spec = ex.load_experiment(_raw(), only_rungs=["classical"])
    assert [r.name for r in spec.rungs] == ["classical"] and list(spec.raw["rungs"]) == ["classical"]
    with pytest.raises(ex.ExperimentError, match="does not hold"):
        ex.load_experiment(_raw(), only_rungs=["nope"])


@pytest.mark.parametrize("change, message", [
    ({"protocol": "loo"}, "protocol"),
    ({"weighting": "per_unit"}, "weighting"),
    ({"search": {"kind": "grid"}}, "a rung.s field"),
    ({"metrics": {"report": ["auroc"], "threshold_policy": {"policy": "tuned"}}}, "tuned threshold under nested_cv"),
    ({"metrics": {"report": ["auroc"], "threshold_policy": {"policy": "fixed"}}}, "states its value"),
    ({"level_aggregation": {"units": "mean_probability", "blocks": "weighted"}}, "blocks must be one of"),
    ({"wandb": True}, "unknown field"),
    ({"rungs": {"d": {"model": "dummy_random", "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]"]}}}, "reads no column"),
    ({"rungs": {"h": {"model": "hgb", "sources": []}}}, "needs at least one source"),
    ({"rungs": {"h": {"model": "hgb", "params": {"seeds": [1]}, "sources": ["calendar"]}}}, "belong to the rung"),
    ({"rungs": {"h": {"model": "hgb", "params": {"depth": 3}, "sources": ["calendar"]}}}, "takes no parameter"),
    ({"rungs": {"h": {"model": "causal_transformer", "sources": ["calendar"]}}}, "not a supervised model"),
    ({"rungs": {"h": {"model": "hgb", "sources": ["weather"]}}}, "unknown source"),
    ({"rungs": {"bad name": {"model": "dummy_random"}}}, "rung name"),
    # metrics holds its two keys and no other, its report a list of names.
    ({"metrics": {"report": ["auroc"], "threshold_policy": None, "bootstrap": 5}},
     r"unknown key\(s\) \['bootstrap'\] in metrics; metrics holds \['report', 'threshold_policy'\]"),
    ({"metrics": {"report": ["auroc"], "treshold_policy": {"policy": "fixed", "value": 0.3}}},
     r"unknown key\(s\) \['treshold_policy'\]"),
    ({"metrics": {"report": "auroc", "threshold_policy": None}}, "metrics.report is a list of metric names"),
    ({"metrics": {"report": ["auroc", 3], "threshold_policy": None}}, "metrics.report is a list of metric names"),
    # bootstrap's resamples and seed are whole numbers, never negative, checked when the spec is read.
    ({"bootstrap": {"n": "200", "seed": 0}}, r"bootstrap.n must be a whole number >= 0"),
    ({"bootstrap": {"n": 200.5, "seed": 0}}, r"bootstrap.n must be a whole number >= 0"),
    ({"bootstrap": {"n": -1, "seed": 0}}, r"bootstrap.n must be a whole number >= 0"),
    ({"bootstrap": {"n": True, "seed": 0}}, r"bootstrap.n must be a whole number >= 0"),
    ({"bootstrap": {"n": None, "seed": 0}}, r"bootstrap.n must be a whole number >= 0"),
    ({"bootstrap": {"n": 200, "seed": False}}, r"bootstrap.seed must be a whole number >= 0"),
    ({"bootstrap": {"n": 200, "seed": 1.5}}, r"bootstrap.seed must be a whole number >= 0"),
    ({"bootstrap": {"n": 200, "seed": "0"}}, r"bootstrap.seed must be a whole number >= 0"),
    ({"bootstrap": {"n": 200, "seed": -3}}, r"bootstrap.seed must be a whole number >= 0"),
])
def test_a_spec_that_cannot_run_as_written_is_refused_naming_the_field(change, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(_raw(**change))


_SVC, _LOGREG = "sklearn.svm.SVC", "sklearn.linear_model.LogisticRegression"


@pytest.mark.parametrize("model", ex.GENERIC_MODELS)
@pytest.mark.parametrize("rung", [
    {},
    {"params": {"estimator_params": {"C": 1.0}}},
    {"search": {"method": "grid", "seed": 0, "parameters": {"scale": {"values": [True, False]}}}},
    {"search": {"method": "grid", "seed": 0, "parameters": {"estimator": {"values": [_SVC, _LOGREG]}}}},
    {"search": {"method": "grid", "seed": 0, "one_of": [{"estimator": {"value": _SVC}},
                                                        {"estimator": {"value": _LOGREG}}]}},
], ids=["plain", "arguments-only", "search-without-it", "searched", "one-of"])
def test_a_scikit_learn_rung_that_names_no_estimator_is_refused_when_the_spec_is_loaded(model, rung):
    """What the rung outputs is asked of the estimator its params name, so each names one, whatever its search draws.
    Read by ``ex._rungs`` for both generic models: the regressor's task kind is not this spec's."""
    from riseup import experiments

    kind = "regression" if model == "sklearn_regressor" else "binary"
    body = {"r": {"model": model, "sources": ["calendar"], **rung}}
    with pytest.raises(ex.ExperimentError, match=f"rung 'r': model '{model}' names its scikit-learn estimator in params"):
        ex._rungs(body, 0, task_kind=kind)
    if model == "sklearn":
        with pytest.raises(experiments.SpecRefused, match="give each a rung of its own"):
            experiments.load(_raw(rungs=body))


def test_a_scikit_learn_rung_that_names_its_estimator_loads_and_never_searches_it():
    from riseup import experiments

    rung = {"model": "sklearn", "sources": ["calendar"], "params": {"estimator": _SVC}}
    searched = {**rung, "search": {"method": "grid", "seed": 0,
                                   "parameters": {"estimator_params.C": {"values": [1.0, 2.0]}}}}
    assert [r.name for r in experiments.load(_raw(rungs={"a": rung, "b": searched})).rungs] == ["a", "b"]
    both = {**rung, "search": {"method": "grid", "seed": 0, "parameters": {"estimator": {"values": [_SVC, _LOGREG]}}}}
    with pytest.raises(ex.ExperimentError, match="search names estimator, which the rung's params also fix"):
        ex.load_experiment(_raw(rungs={"r": both}))


def test_no_resample_is_a_bootstrap_with_no_interval_and_a_spec_within_the_rules_records_what_it_did():
    """``bootstrap.n`` 0 is admitted (the scores, with no interval); ``metrics`` written with its two keys, or with
    its report alone, records the two keys as before, so a spec the new checks admit keeps its id (the one it had
    before the checks)."""
    assert ex.load_experiment(_raw(bootstrap={"n": 0, "seed": 0})).raw["bootstrap"] == {"n": 0, "seed": 0}
    both = ex.load_experiment(_raw())
    alone = ex.load_experiment(_raw(metrics={"report": ["auroc"]}))
    assert both.raw["metrics"] == alone.raw["metrics"] == {"report": ["auroc"], "threshold_policy": None}
    assert _analysis_id(both) == _analysis_id(alone) == "ex-b478253ddc91622f"
    assert ex.METRICS_FIELDS == ("report", "threshold_policy")


@pytest.mark.parametrize("change, message", [
    # Every experiment reports at least one metric, and none twice: refused when the spec is loaded.
    ({"metrics": {"report": [], "threshold_policy": None}}, "no metric asked for"),
    ({"metrics": {"report": ["auroc", "auroc"], "threshold_policy": None}}, "a metric is named twice"),
    # The level a round's selection score reads at, one of analysis.selection.LEVELS.
    ({"selection": {"metric": "auroc", "level": "persons"}},
     r"selection.level must be one of \['unit', 'person', 'participant'\], got 'persons'"),
    ({"selection": {"metric": "auroc", "level": "episode"}}, r"selection.level must be one of"),
])
def test_a_spec_the_scoring_would_refuse_is_refused_when_it_is_loaded(change, message):
    """Refused by ``riseup.experiments.load``, which every runner and ``--dry-run`` call, never after the rounds."""
    from riseup import experiments

    with pytest.raises(experiments.SpecRefused, match=message):
        experiments.load(_raw(**change))


def test_a_required_field_has_no_default():
    raw = _raw()
    del raw["weighting"]
    with pytest.raises(ex.ExperimentError, match="missing required"):
        ex.load_experiment(raw)


def test_a_task_path_is_read_from_the_working_directory_or_beside_the_spec(tmp_path):
    (tmp_path / "task.json").write_text(json.dumps(PRIMARY), encoding="utf-8", newline="\n")
    (tmp_path / "exp.json").write_text(json.dumps(_raw(task="task.json")), encoding="utf-8", newline="\n")
    spec = ex.load_experiment(tmp_path / "exp.json")
    assert spec.task.labelling == "depressive_trait" and spec.source["task"] == "task.json"


def _analysis_id(spec):
    from riseup.analysis.io import results

    return results.compute_experiment_id({"spec": spec.raw, "units": {"units_hash": "x"}, "cohort": "c", "runs": {}})


def test_the_experiment_id_hashes_the_question_not_the_path_or_the_description(tmp_path):
    """Moving or renaming the task file, or editing the description, leaves the analysis_id."""
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "task.json").write_text(json.dumps(PRIMARY), encoding="utf-8", newline="\n")
    (tmp_path / "renamed.json").write_text(json.dumps(PRIMARY), encoding="utf-8", newline="\n")
    one = ex.load_experiment(_raw(task=str(tmp_path / "a" / "task.json"), description="first"))
    two = ex.load_experiment(_raw(task=str(tmp_path / "renamed.json"), description="edited"))
    inline = ex.load_experiment(_raw())
    assert "task" not in one.raw and "description" not in one.raw and one.raw["task_spec"] == two.raw["task_spec"]
    assert _analysis_id(one) == _analysis_id(two) == _analysis_id(inline)
    assert one.source == {"task": str(tmp_path / "a" / "task.json"), "description": "first",
                          "task_preset": "trait_supervised"}
    assert inline.source["task"] == PRIMARY and inline.source["description"] is None
    # The question still moves it.
    other = ex.load_experiment(_raw(task={**PRIMARY, "unit": {**PRIMARY["unit"], "length": 14, "step_size": 14}}))
    assert _analysis_id(other) != _analysis_id(one)


def test_a_selection_level_is_recorded_as_written():
    spec = ex.load_experiment(_raw(selection={"metric": "auroc", "level": "person"}))
    assert spec.raw["selection"] == {"metric": "auroc", "level": "person"}




def test_a_bare_demographics_source_is_refused_naming_both_forms():
    with pytest.raises(ex.ExperimentError, match=r"demographics\[birth_year=<column>,sex=<column>\]"):
        ex.load_experiment(_raw(rungs={"d": {"model": "hgb", "params": {"max_iter": 5}, "sources": ["demographics"]}}))


# --- the rounds: tests/models/test_protocols.py (the protocols) ---------------------------------


# --- the scored rows -----------------------------------------------------------------------


def _predictions(units, run_id="fit-0123456789abcdef"):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"run_id": run_id, "participant_id": units["participant_id"].astype(str).to_numpy(),
                         "window_start": units["window_start"].to_numpy(), "window_end": units["window_end"].to_numpy(),
                         "output": "case", "value": rng.random(len(units))}).astype(
        {"run_id": "string", "participant_id": "string", "output": "string"})


def _matched(units):
    """Each unit of fold 0 in set 1; the first person's units also in set 2 (a reused control)."""
    first = units.loc[units["outer_fold"] == 0].copy()
    first["set_id"] = pd.array([1] * len(first), dtype="Int64")
    first["role"] = pd.array(np.where(first["target"] == "case", "case", "control"), dtype="string")
    again = first.loc[first["participant_id"] == first["participant_id"].iloc[0]].copy()
    again["set_id"] = pd.array([2] * len(again), dtype="Int64")
    return pd.concat([first, again], ignore_index=True)


def test_each_round_gives_one_row_per_unit_and_one_per_set_membership():
    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0]
    matched = _matched(units)
    rows, counts = ex.scored_rows_for_round(_predictions(fold0), rung="r", output_kind="probability",
                                            unmatched_units=fold0, matched_units=matched)
    schema.assert_scored_rows(rows, level="participant")
    assert (rows["analysis"] == "unmatched").sum() == len(fold0)
    assert (rows["analysis"] == "matched").sum() == len(matched)
    assert rows.loc[rows["analysis"] == "unmatched", "set_id"].isna().all()
    assert counts == {"units_unpredicted": 0, "matched_units_unpredicted": 0}
    assert list(rows.columns) == schema.SCORED_ROW_COLUMNS


def test_a_unit_with_no_prediction_is_kept_unscored_and_counted():
    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0]
    rows, counts = ex.scored_rows_for_round(_predictions(fold0.iloc[2:]), rung="r", output_kind="score",
                                            unmatched_units=fold0, matched_units=None)
    # Kept, with a missing value: analysis counts what a rung could not score.
    assert counts["units_unpredicted"] == 2 and len(rows) == len(fold0) and int(rows["value"].isna().sum()) == 2
    assert set(rows["output_kind"]) == {"score"}


def test_a_sequence_prediction_gives_one_row_per_sequence_and_per_set():
    """Under ``blocks: "mean"`` a person's blocks count equally whatever their length."""
    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0].reset_index(drop=True)
    # Two sequences per person: their first unit alone, then the rest.
    first = fold0.groupby("participant_id", observed=True).cumcount() == 0
    seq = pd.Series(pd.factorize(fold0["participant_id"].astype(str) + first.astype(str))[0])
    keys = fold0.assign(_s=seq).groupby("_s").agg(
        participant_id=("participant_id", "first"), window_start=("window_start", "min"),
        window_end=("window_end", "max"))
    matched = _matched(units)
    rows, counts = ex.scored_rows_for_round(_predictions(keys.reset_index(drop=True)), rung="s",
                                            output_kind="probability", unmatched_units=fold0,
                                            matched_units=matched, level="sequence")
    schema.assert_scored_rows(rows, level="participant")
    assert (rows["analysis"] == "unmatched").sum() == seq.nunique()
    # Set 1 holds every unit: every sequence once; set 2 one person's units: their two sequences.
    assert (rows["analysis"] == "matched").sum() == seq.nunique() + 2
    assert counts == {"units_unpredicted": 0, "matched_units_unpredicted": 0}
    lone, _ = ex.scored_rows_for_round(_predictions(keys.reset_index(drop=True).iloc[1:]), rung="s",
                                       output_kind="probability", unmatched_units=fold0, matched_units=None,
                                       level="sequence")
    assert int(lone["value"].notna().sum()) == seq.nunique() - 1 and lone["value"].isna().any()


def _two_blocks_per_person(fold0):
    """Each person's first unit alone as one sequence, the rest as a second: blocks of unequal length."""
    first = fold0.groupby("participant_id", observed=True).cumcount() == 0
    seq = pd.Series(pd.factorize(fold0["participant_id"].astype(str) + first.astype(str))[0])
    keys = fold0.assign(_s=seq).groupby("_s").agg(
        participant_id=("participant_id", "first"), window_start=("window_start", "min"),
        window_end=("window_end", "max"))
    return seq, keys.reset_index(drop=True)


def test_length_weighted_blocks_weight_each_block_by_its_units():
    """A person's score is the mean over blocks weighted by each block's number of units."""
    from riseup.analysis import aggregate

    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0].reset_index(drop=True)
    seq, keys = _two_blocks_per_person(fold0)
    predictions = _predictions(keys)
    matched = _matched(units)
    rows, counts = ex.scored_rows_for_round(predictions, rung="s", output_kind="probability", unmatched_units=fold0,
                                            matched_units=matched, level="sequence",
                                            block_aggregation="length_weighted")
    schema.assert_scored_rows(rows, level="participant")
    # One row per unit (per set membership), each carrying its sequence's value.
    assert (rows["analysis"] == "unmatched").sum() == len(fold0)
    assert (rows["analysis"] == "matched").sum() == len(matched)
    assert counts == {"units_unpredicted": 0, "matched_units_unpredicted": 0}
    people = aggregate.aggregate(rows.loc[rows["analysis"] == "unmatched"], level="participant")
    sizes = fold0.assign(_s=seq).groupby("_s").size()
    value = predictions["value"].to_numpy()
    owner = keys["participant_id"].astype(str).to_numpy()
    for pid, got in zip(people["participant_id"].astype(str), people["value"]):
        mine = np.flatnonzero(owner == pid)
        expected = np.average(value[mine], weights=sizes.to_numpy()[mine])
        assert got == pytest.approx(expected)
    # The unweighted reading differs wherever a person's two blocks differ in length and value.
    plain, _ = ex.scored_rows_for_round(predictions, rung="s", output_kind="probability", unmatched_units=fold0,
                                        matched_units=None, level="sequence", block_aggregation="mean")
    unweighted = aggregate.aggregate(plain, level="participant")
    assert not np.allclose(unweighted["value"].to_numpy(), people["value"].to_numpy())
    # Unit level ignores the setting; an unknown one is refused at the sequence level.
    with pytest.raises(ValueError, match="block_aggregation"):
        ex.scored_rows_for_round(predictions, rung="s", output_kind="probability", unmatched_units=fold0,
                                 matched_units=None, level="sequence", block_aggregation="median")


def test_length_weighted_blocks_keep_an_unpredicted_unit_unscored_and_counted():
    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0].reset_index(drop=True)
    seq, keys = _two_blocks_per_person(fold0)
    rows, counts = ex.scored_rows_for_round(_predictions(keys.iloc[1:]), rung="s", output_kind="probability",
                                            unmatched_units=fold0, matched_units=None, level="sequence",
                                            block_aggregation="length_weighted")
    missing = int((seq == 0).sum())
    assert counts["units_unpredicted"] == missing and int(rows["value"].isna().sum()) == missing
    assert len(rows) == len(fold0)


def test_the_rows_built_are_on_the_contract_layer_2_gates():
    units = _units.units_table()
    fold0 = units.loc[units["outer_fold"] == 0]
    rows, _ = ex.scored_rows_for_round(_predictions(fold0), rung="r", output_kind="probability",
                                       unmatched_units=fold0, matched_units=None)
    with pytest.raises(ValueError, match="carry a set_id"):
        schema.assert_scored_rows(level="participant", df=rows.assign(set_id=pd.array([1] * len(rows), dtype="Int64")))


# --- model inputs gated at planning ---------------------------------------------------


def test_two_sources_of_one_store_picking_a_family_in_common_are_refused():
    store = "features:E3600_L7_S7_steps"
    overlapping = {"a": {"model": "hgb", "sources": [f"{store}[descriptive]"]},
                   "b": {"model": "hgb", "sources": [store]}}
    with pytest.raises(ex.ExperimentError, match=r"both read the famil\(ies\) \['descriptive'\]") as error:
        ex.load_experiment(_raw(rungs=overlapping))
    # The remedy is disjoint families, the broader rung naming both sources;
    # never "the same source in both rungs", which would widen the narrower rung.
    assert "disjoint families" in str(error.value) and "broader rung name both" in str(error.value)
    assert "same source in both" not in str(error.value)
    broader = {"a": {"model": "hgb", "sources": [f"{store}[descriptive]"]},
               "b": {"model": "hgb", "sources": [f"{store}[descriptive]", f"{store}[cosinor]"]}}
    ex.load_experiment(_raw(rungs=broader))  # the remedy the message gives is accepted
    disjoint = {"a": {"model": "hgb", "sources": [f"{store}[descriptive]"]},
                "b": {"model": "hgb", "sources": [f"{store}[cosinor]"]},
                "c": {"model": "hgb", "sources": [f"{store}[descriptive]"]}}
    ex.load_experiment(_raw(rungs=disjoint))  # disjoint, or the same source twice: one table


def test_a_root_with_no_acronym_is_refused_at_planning_naming_the_file(tmp_path):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    with pytest.raises(ex.ExperimentError, match="no Acronym in dataset_description.json"):
        ex.plan_experiment(tmp_path, ex.load_experiment(_raw()))


def test_an_all_missing_column_is_refused_naming_it_and_its_source():
    from riseup.models.data import tabular

    frame = pd.DataFrame({"mean": [np.nan, np.nan], "cosinor_profile_mesor": [np.nan, np.nan], "sd": [1.0, np.nan]})
    descriptive = tabular.parse_source("features:S[descriptive]")
    with pytest.raises(ValueError, match=r"\['mean'\] with no value for any unit"):
        tabular._refuse_empty_columns(frame, [descriptive], {descriptive.text: ["mean", "sd"]})
    cosinor = tabular.parse_source("features:S[cosinor]")
    with pytest.raises(ValueError, match="min_valid_days_per_window"):
        tabular._refuse_empty_columns(frame, [cosinor], {cosinor.text: ["cosinor_profile_mesor"]})


def test_an_embedder_too_short_for_the_unit_is_refused_by_the_one_wording():
    from riseup.models.foundation import base

    assert base.series_length_problem("moment_small", 512, window_len=21, epochs_per_day=24) is None
    problem = base.series_length_problem("moment_small", 512, window_len=1, epochs_per_day=1440)
    assert "at most 512 slots" in problem and "1440" in problem
    assert base.max_series_length("moment_small") == 512


def test_an_embeddings_source_is_checked_against_its_run_at_planning(tmp_path):
    from riseup.models.data import tabular
    from riseup.models.tasks import spec as task_spec

    run_id = "predict-0123456789abcdef"
    source = tabular.parse_source(f"embeddings:{run_id}")
    minute_day = task_spec.UnitSpec(epoch_length_s=60, length=1, step_size=1, max_gap_days=0, anchor="calendar")
    with pytest.raises(ex.ExperimentError, match="no embedding run"):
        ex._check_embeddings(tmp_path, source, minute_day, run_id=run_id, filesystem=None)
    directory = tmp_path / "runs" / run_id
    directory.mkdir(parents=True)
    # A complete run with no part (the checks read the manifest and a listing, never a table).
    manifest = {"status": "complete", "output_kind": "embedding", "n_parts": 0,
                "spec": {"model": {"key": "moment_small"}, "data": {"epoch_length_s": 60, "window_len": 1}}}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    with pytest.raises(ex.ExperimentError, match="at most 512 slots"):
        ex._check_embeddings(tmp_path, source, minute_day, run_id=run_id, filesystem=None)
    hourly_week = task_spec.UnitSpec(epoch_length_s=3600, length=7, step_size=7, max_gap_days=1, anchor="calendar")
    with pytest.raises(ex.ExperimentError, match="computed on 1-day windows at 60 s"):
        ex._check_embeddings(tmp_path, source, hourly_week, run_id=run_id, filesystem=None)


#: A build that never recorded itself as finished, by its id: on the root an open build record, in a run's spec its
#: ``unfinished_build_id``.
UNFINISHED = "unfinished:"


@pytest.mark.parametrize("made_from, root_build, refused", [
    ("a" * 32, "b" * 32, True), ("a" * 32, "a" * 32, False), (None, "b" * 32, False), ("a" * 32, None, False),
    # A build that never recorded itself as finished is a build, on either side.
    ("a" * 32, UNFINISHED + "b" * 32, True), (UNFINISHED + "a" * 32, "b" * 32, True),
    (UNFINISHED + "a" * 32, UNFINISHED + "a" * 32, False), (UNFINISHED + "a" * 32, "a" * 32, False)])
def test_an_embeddings_run_from_another_build_is_refused_at_planning(tmp_path, made_from, root_build, refused):
    """As a feature set is (``tabular.check_store``): either build unknown is accepted (``canonical.is_other_build``),
    and either build may be one that never recorded itself as finished."""
    from riseup.models.data import tabular
    from riseup.models.tasks import spec as task_spec
    from riseup.preprocessing.io import canonical

    run_id = "predict-0123456789abcdef"
    source = tabular.parse_source(f"embeddings:{run_id}")
    hourly_week = task_spec.UnitSpec(epoch_length_s=3600, length=7, step_size=7, max_gap_days=1, anchor="calendar")
    directory = tmp_path / "runs" / run_id
    directory.mkdir(parents=True)
    read = {}
    if made_from is not None:
        read = ({"unfinished_build_id": made_from.removeprefix(UNFINISHED)} if made_from.startswith(UNFINISHED)
                else {"canonical_build_id": made_from})
        made_from = made_from.removeprefix(UNFINISHED)
    manifest = {"status": "complete", "output_kind": "embedding", "n_parts": 0,
                "spec": {"model": {"key": "moment_small"}, "data": {"epoch_length_s": 3600, "window_len": 7}, **read}}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    complete = True
    if root_build is not None:
        complete = not root_build.startswith(UNFINISHED)
        root_build = root_build.removeprefix(UNFINISHED)
        canonical.build_record_path(tmp_path).parent.mkdir(parents=True)
        canonical.build_record_path(tmp_path).write_text(json.dumps({"build_id": root_build, "complete": complete}),
                                                         encoding="utf-8", newline="\n")
    if refused:
        since = ("the tables have since been rebuilt" if complete
                 else "another build of the tables has been started since")
        with pytest.raises(ex.ExperimentError, match=f"build {made_from}.*{since} \\(build {root_build}\\)"):
            ex._check_embeddings(tmp_path, source, hourly_week, run_id=run_id, filesystem=None)
    else:
        ex._check_embeddings(tmp_path, source, hourly_week, run_id=run_id, filesystem=None)


# --- columns named in a features source ---------------------------------------------------------------------


def test_two_sources_of_one_store_naming_a_column_in_common_are_refused():
    """The overlap is of columns: a column named on its own meets its family in another rung."""
    store = "features:E3600_L7_S7_steps"
    overlapping = {"a": {"model": "hgb", "sources": [f"{store}[IS]"]},
                   "b": {"model": "hgb", "sources": [f"{store}[nonparametric]"]}}
    with pytest.raises(ex.ExperimentError, match=r"both read the column\(s\) \['IS'\]"):
        ex.load_experiment(_raw(rungs=overlapping))
    apart = {"a": {"model": "hgb", "sources": [f"{store}[IS,IV]"]},
             "b": {"model": "hgb", "sources": [f"{store}[descriptive,L5]"]}}
    spec = ex.load_experiment(_raw(rungs=apart))
    # The kept-weights estimate counts a source's columns, named ones included.
    assert [ex._n_columns(r, spec) for r in spec.rungs] == [2, 4]


def test_a_named_circadian_column_meets_the_circadian_refusals(tmp_path):
    from riseup.models.data import tabular
    from tests.models import _kept_root as kr

    frame = pd.DataFrame({"steps__IS": [np.nan, np.nan], "steps__mean": [1.0, 2.0]})
    named = tabular.parse_source("features:S[IS,mean]")
    with pytest.raises(ValueError, match=r"circadian famil\(ies\) \['nonparametric'\]"):
        tabular._refuse_empty_columns(frame, [named], {named.text: ["steps__IS", "steps__mean"]})
    # At planning: a store of one-week windows, below its min_valid_days_per_window, refuses IS named alone.
    from riseup.run import windowing

    root = kr.write_root(tmp_path / "root", seed=0)
    store = kr.STORE
    assert windowing.main([
        "--data-root", str(root), "--epoch-length-s", "3600", "--signal-column", "steps", "--window-length", "7",
        "--window-step-size", "7", "--max-gap-days", "1", "--descriptive-gate", "observed",
        "--hourly-wear-rule", "flag_or_signal", "--max-signal-value", "15000", "--cosinor-transform", "log1p",
        "--min-valid-days-per-window", "8"]) in (0, None)
    spec = ex.load_experiment(kr.spec(tmp_path / "specs", rungs={"is": {
        "model": "hgb", "params": kr.HGB, "sources": [f"features:{store}[IS,mean]"]}}))
    with pytest.raises(ex.ExperimentError, match=r"circadian famil\(ies\) \['nonparametric'\].*below "
                                                 r"min_valid_days_per_window"):
        ex.plan_experiment(root, spec)
