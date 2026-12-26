"""A novelty experiment spec: its fields required, its refusals, its stream rungs.

``models.experiment.load_experiment`` checks the forms ``models`` can (the alarm grids' names, which rungs name
which grid); ``riseup.experiments``'s gate checks the metrics and what is inside each alarm grid
(``analysis.novelty.calibrate.parse_grid``).
"""

from __future__ import annotations

import copy

import pytest

from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models import search

#: A state task with invented settings.
TASK = {
    "task": "state", "labelling": "my_state",
    "classes": {"hot": ["hot_onset", "hot_return"], "cold": ["cold"]}, "positive_class": "hot",
    "cold_in": ["my_state", "other_state", "third_state"],
    "anchors": "my_state__anchors", "resumes": "my_state__resumes", "min_history_days": 30,
    "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0, "anchor": "calendar",
             "day_start_hour": 6, "min_worn_hours": 10, "reset_after_days": 14},
    "split": "my_split", "representative": {"column": "subsample", "values": ["random"]},
}
DOMAINS = {"activity": ["steps_total", "worn_hours"], "heart_rate": ["hr_waking_mean", "hr_sleep_min"],
           "sleep": ["TST", "WASO"], "timing": ["sleep_onset", "wake_time", "l5_start", "peak_activity_hour"]}
SPEC = {
    "task": TASK, "protocol": "single_split", "seed": 0, "weighting": "none", "level_aggregation": None,
    "metrics": {"report": ["improvement_over_chance", "hit_rate", "chance_reference", "false_alarms_per_person_year"],
                "threshold_policy": None},
    "bootstrap": {"n": 10, "seed": 0}, "selection": {"metric": "improvement_over_chance", "level": "episode"},
    "budget": {"strict": 1.0, "lenient": 2.0},
    "alarm_grids": {"grid": [{"top_m": [1, 2],
                              "alarm_policies": [{"policy": "threshold"}, {"policy": "cusum", "reference": 0.5}]}]},
    "quiet_period_days": 30,
    "direction": {"steps_total": "low"}, "day": {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"},
    "rungs": {"median": {"model": "median_forecaster", "alarm_grid": "grid", "domains": DOMAINS,
                         "params": {"window_days": 60, "lag_days": 30, "q_update": 0.8},
                         "search": {"method": "grid", "seed": 0,
                                    "parameters": {"window": {"values": ["expanding", "lagged"]},
                                                   "gate": {"values": ["vote", "none"]}}}}},
}


def _with(**changes):
    raw = copy.deepcopy(SPEC)
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def _rung(**changes):
    body = copy.deepcopy(SPEC["rungs"]["median"])
    for key, value in changes.items():
        if value is None:
            body.pop(key, None)
        else:
            body[key] = value
    return {"median": body}


def test_a_novelty_spec_loads_with_its_fields_recorded_and_nothing_to_refit():
    spec = pipeline.load(SPEC)
    assert spec.novelty["alarm_grids"] == SPEC["alarm_grids"] and spec.novelty["readings"] == []
    assert spec.raw["alarm_grids"] == SPEC["alarm_grids"] and spec.raw["rungs"]["median"]["alarm_grid"] == "grid"
    assert "top_m" not in spec.raw and "alarm_policies" not in spec.raw
    assert spec.refit is None and "refit" not in spec.raw and "sequence_max_gap_days" not in spec.raw
    assert spec.unit_aggregation is None and spec.raw["budget"] == SPEC["budget"]
    assert spec.novelty["quiet_period_days"] == spec.raw["quiet_period_days"] == 30
    rung = spec.rungs[0]
    assert rung.input_kind == "stream" and rung.domains[0] == ("activity", ("steps_total", "worn_hours"))
    assert search.n_candidates(rung.search) == 4


@pytest.mark.parametrize("changes, message", [
    ({"budget": None}, "needs"),
    ({"day": None}, "needs"),
    ({"direction": None}, "needs"),
    ({"weighting": "per_person"}, "weighting"),
    ({"level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"}}, "level_aggregation"),
    ({"refit": True}, "nothing to refit"),
    ({"sequence_max_gap_days": 7}, "whole record"),
    ({"metrics": {"report": ["improvement_over_chance"], "threshold_policy": {"policy": "fixed", "value": 0.5}}},
     "calibrated"),
    ({"metrics": {"report": [], "threshold_policy": None}}, "no metric asked for"),
    ({"metrics": {"report": ["hit_rate", "hit_rate"], "threshold_policy": None}}, "a metric is named twice"),
    ({"selection": {"metric": "improvement_over_chance", "level": "participant"}}, "level"),
    ({"direction": {"steps_total": "down"}}, "direction maps"),
    ({"direction": {"cadence": "low"}}, "the day features do not hold"),
    ({"day": {"max_signal_value": 15000}}, "exactly"),
    ({"day": {"max_signal_value": 15000, "hourly_wear_rule": "worn"}}, "hourly_wear_rule"),
    ({"top_m": [1, 2]}, r"\['top_m'\] are retired"),
    ({"alarm_policies": [{"policy": "threshold"}]}, r"\['alarm_policies'\] are retired.*alarm_grids"),
    ({"alarm_grids": None}, "needs \\['alarm_grids'\\]"),
    ({"quiet_period_days": None}, "needs \\['quiet_period_days'\\].*the days after an alarm in which no other may"),
    ({"quiet_period_days": 0}, "quiet_period_days is a whole number"),
    ({"quiet_period_days": 7.5}, "quiet_period_days is a whole number"),
    ({"quiet_period_days": True}, "quiet_period_days is a whole number"),
    ({"quiet_period_days": "90"}, "quiet_period_days is a whole number"),
    ({"readings": [{"labelling": "other_state", "classes": {"hot": ["hot"]}}]}, "classes names"),
    ({"protocol": "nested_cv", "inner": "holdout"}, "inner"),
])
def test_a_novelty_spec_off_its_form_is_refused(changes, message):
    with pytest.raises((ex.ExperimentError, pipeline.SpecRefused), match=message):
        pipeline.load(_with(**changes))


@pytest.mark.parametrize("changes, message", [
    ({"domains": None}, "needs its domains"),
    ({"domains": {"activity": ["steps_total", "cadence"]}}, "outside the day features"),
    ({"domains": {"a": ["steps_total"], "b": ["steps_total"]}}, "in one domain"),
    ({"sources": ["features:x"]}, "refused for a stream model"),
    ({"seeds": [0, 1]}, "replicates"),
    ({"permute_targets": "persons"}, "time-shift surrogate"),
    ({"keep_weights": "all"}, "keeps no weight"),
    ({"params": {"window_days": 60, "direction": {"steps_total": "low"}}}, "experiment's field"),
])
def test_a_stream_rung_off_its_form_is_refused(changes, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(_with(rungs=_rung(**changes)))


def test_a_downstream_grid_off_its_form_is_refused_by_the_gate():
    with pytest.raises(pipeline.SpecRefused, match="alarm policy"):
        pipeline.load(_with(alarm_grids={"grid": [{"top_m": [1], "alarm_policies": [{"policy": "median"}]}]}))
    with pytest.raises(pipeline.SpecRefused, match="positive"):
        pipeline.load(_with(budget={"false_alarms_per_person_year": 0}))
    with pytest.raises(pipeline.SpecRefused, match="sensitivity_at_budget|does not apply"):
        pipeline.load(_with(metrics={"report": ["auroc"], "threshold_policy": None}))


def test_applying_a_kept_novelty_detector_is_refused_until_a_second_cohort():
    raw = _with(protocol="apply", selection=None)
    raw["rungs"] = {"median": {"kept": "ex-0123456789abcdef/median"}}
    with pytest.raises(ex.ExperimentError, match="until a second cohort is integrated"):
        ex.load_experiment(raw)


def test_the_novelty_fields_are_refused_on_any_other_task():
    trait = {"task": "trait_supervised", "labelling": "d", "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
             "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}, "split": "s"}
    raw = {"task": trait, "protocol": "single_split", "seed": 0, "weighting": "none",
           "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
           "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0},
           "selection": {"metric": "auroc", "level": "participant"}, "budget": {"false_alarms_per_person_year": 1},
           "rungs": {"dummy": {"model": "dummy_random", "sources": []}}}
    with pytest.raises(ex.ExperimentError, match="novelty experiment"):
        ex.load_experiment(raw)
    raw.pop("budget")
    raw["rungs"] = {"m": {"model": "median_forecaster", "domains": DOMAINS, "params": {"window": "expanding",
                                                                                       "gate": "none"}}}
    with pytest.raises(ex.ExperimentError, match="label-free rung|declared for"):
        ex.load_experiment(raw)


def _record(**changes):
    record = {"task_kind": "novelty", "task_spec": {"split": "my_split", "task": "state"}, "task_spec_hash": "a" * 16,
              "assignment_hash": "b" * 16, "fold_assignment_hash": "c" * 16, "subset_assignment_hash": "d" * 16,
              "units_hash": "e" * 16, "label_source_version": "sha256:f",
              "events_versions": {"anchors": "sha256:1", "resumes": "sha256:2"},
              "cold_in_versions": {"my_state": "sha256:3", "other_state": "sha256:4"}}
    record.update(changes)
    return record


def test_a_stream_rounds_identity_holds_the_events_versions_and_no_units_hash():
    from riseup.models import fit
    from riseup.models.io import runs

    def round_id(record):
        base = fit.plan_fit(model="median_forecaster", params={"window": "expanding", "gate": "none"},
                            task_record=record, weighting="none", level="stream", inputs=[{"source": "stream"}],
                            selection=None, seed=0, split_id="s", cohort="aou", labelling_id="l",
                            canonical_build_id=None, reads_labels=False)
        return runs.round_id(fit.round_spec(base, role="stream", fit_ids=["p1", "p2"], selection=None), outer=0)

    content = fit.task_content(_record())
    assert set(content) == {"spec", "task_spec_hash", "events_versions", "split"}
    same = round_id(_record())
    # A moved cold day changes the units and cold_in versions: the record, never a round.
    assert round_id(_record(units_hash="9" * 16, cold_in_versions={"my_state": "sha256:x"},
                            label_source_version="sha256:y")) == same
    # A moved event re-runs every round.
    assert round_id(_record(events_versions={"anchors": "sha256:other", "resumes": "sha256:2"})) != same


def test_a_rung_scores_the_first_list_and_the_extra_features_its_domains_name():
    """The extra features enter only the rungs whose domains name them, and the
    experiment's direction reaches each rung narrowed to the rung's features, so a rung naming none keeps its inputs
    and its setting, and every id under them."""
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.preprocessing.windowing.features import day

    nightly = _rung(domains={"heart_rate": ["hr_sleep_rest", "hr_activity_adj"], "activity": ["steps_total"]})["median"]
    raw = _with(direction={"steps_total": "low", "hr_sleep_rest": "high", "hr_activity_adj": "high"},
                rungs={"median": copy.deepcopy(SPEC["rungs"]["median"]), "nightly": nightly})
    spec = ex.load_experiment(raw)
    plain, night = (next(r for r in spec.rungs if r.name == name) for name in ("median", "nightly"))
    assert novelty_experiment.rung_features(plain) == day.FEATURES
    assert novelty_experiment.rung_features(night) == day.ALL_FEATURES
    assert novelty_experiment.stream_inputs(plain, spec)[0]["features"] == list(day.FEATURES)
    assert novelty_experiment.stream_inputs(night, spec)[0]["features"] == list(day.ALL_FEATURES)
    assert novelty_experiment.rung_direction(plain, spec) == {"steps_total": "low"}
    assert novelty_experiment.rung_direction(night, spec) == {"steps_total": "low", "hr_sleep_rest": "high",
                                                              "hr_activity_adj": "high"}
    # The same rung under the plain direction: its inputs and its direction are the plain experiment's.
    alone = ex.load_experiment(_with())
    assert novelty_experiment.stream_inputs(alone.rungs[0], alone) == novelty_experiment.stream_inputs(plain, spec)
    assert novelty_experiment.rung_direction(alone.rungs[0], alone) == novelty_experiment.rung_direction(plain, spec)


# --- the common-mode term's switch on each rung (models.experiment._check_common_mode) ---------------------------

#: A trailing common-mode term with invented settings (``models.novelty.common_mode.FIELDS``).
TERM = {"people": "pretrain_fit", "sample_shards": 2, "seed": 0, "trailing_windows": 30, "min_people": 10}
COMPARATOR = {"people": ["pretrain_fit", "pretrain_select"],
              "cells": [{"column": "region", "kind": "quantiles", "groups": 3}], "log_features": ["steps_total"],
              "min_people": 10}


def _switched(*switches, comparator: bool = False, term: bool = True):
    """:data:`SPEC` with one median rung a switch (``None``: no switch written), the term when ``term``, and a
    population comparator when ``comparator``."""
    raw = copy.deepcopy(SPEC)
    body = raw["rungs"].pop("median")
    for k, switch in enumerate(switches):
        raw["rungs"][f"median{k}"] = {**copy.deepcopy(body), **({} if switch is None else {"common_mode": switch})}
    if comparator:
        raw["rungs"]["population"] = {"model": "population_reference", "alarm_grid": "grid", "domains": DOMAINS,
                                      "params": {}}
        raw["population_reference"] = copy.deepcopy(COMPARATOR)
    if term:
        raw["common_mode"] = dict(TERM)
    return raw


def test_each_rung_says_whether_it_reads_the_term_and_both_sit_in_one_experiment():
    spec = ex.load_experiment(_switched(True, False, comparator=True))
    assert {r.name: r.common_mode for r in spec.rungs} == {"median0": True, "median1": False, "population": None}
    assert spec.raw["rungs"]["median0"]["common_mode"] is True and spec.raw["rungs"]["median1"]["common_mode"] is False
    plain = ex.load_experiment(SPEC)                         # no field, no switch: nothing moves
    assert plain.rungs[0].common_mode is None and "common_mode" not in plain.raw["rungs"]["median"]


@pytest.mark.parametrize("raw, message", [
    (_switched(None, None), r"rung\(s\) \['median0', 'median1'\] do not say whether they read it: give each "
                            r"\"common_mode\": true"),
    (_switched(True, None), r"rung\(s\) \['median1'\] do not say whether they read"),
    (_switched(False, False), "no rung reads the experiment's common-mode term .*: remove the common_mode field"),
    (_switched(True, term=False), r"rung\(s\) \['median0'\] set common_mode, and the experiment has no common_mode "
                                  "field"),
    (_switched(True, "yes"), "true or false; got 'yes'"),
    (_switched(True, 1), "true or false; got 1"),
])
def test_a_switch_off_its_rule_is_refused_naming_the_rungs_and_the_fix(raw, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(raw)


def test_a_comparator_takes_no_switch():
    raw = _switched(True, comparator=True)
    raw["rungs"]["population"]["common_mode"] = False
    with pytest.raises(ex.ExperimentError, match=r"\['population'\] are population comparators, .*remove their "
                                                 "common_mode"):
        ex.load_experiment(raw)
    only = _switched(comparator=True)                         # a term with no per-person rung: nothing reads it
    with pytest.raises(ex.ExperimentError, match="no rung reads"):
        ex.load_experiment(only)


def test_the_switch_belongs_to_a_novelty_rung_only():
    trait = {"task": "trait_supervised", "labelling": "d", "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
             "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}, "split": "s"}
    raw = {"task": trait, "protocol": "single_split", "seed": 0, "weighting": "none",
           "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
           "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0},
           "selection": {"metric": "auroc", "level": "participant"},
           "rungs": {"dummy": {"model": "dummy_random", "sources": [], "common_mode": True}}}
    with pytest.raises(ex.ExperimentError, match="novelty rung's switch .* on a table model's rung"):
        ex.load_experiment(raw)


def test_a_rung_with_the_switch_off_has_the_inputs_of_the_experiment_without_the_term():
    """A rung reading no term carries what it carries with no ``common_mode`` field (its round and kept detector
    are that experiment's); a rung reading it, the term's identity beside exactly those inputs."""
    from riseup.models.novelty import experiment as novelty_experiment

    spec = ex.load_experiment(_switched(True, False))
    plain = ex.load_experiment(SPEC)
    term = novelty_experiment.common_mode_identity(spec, split_id="s", canonical_build_id="b")
    on, off = spec.rungs
    assert not novelty_experiment.reads_term(off) and novelty_experiment.reads_term(on)
    without = novelty_experiment.stream_inputs(plain.rungs[0], plain)
    assert novelty_experiment._rung_inputs(off, spec, common_mode=term, population_reference=None) == without
    got = novelty_experiment._rung_inputs(on, spec, common_mode=term, population_reference=None)
    assert got[0].pop("common_mode") == term and got == without


def test_a_rungs_detector_is_derived_from_its_kind_its_switch_and_its_features():
    """``models.novelty.experiment.detectors``: rungs differing only in their forecaster share a detector; a switch
    or a feature set that differs is another, named by its kind, or ``<kind>:<first rung>`` where a kind holds
    several."""
    from riseup.models.novelty import experiment as novelty_experiment

    raw = _switched(True, False, True, False, comparator=True)
    raw["rungs"]["median2"]["model"] = "median_weekend_forecaster"
    raw["rungs"]["median3"]["domains"] = {"activity": ["steps_total", "worn_hours"]}       # another feature set
    spec = ex.load_experiment(raw)
    found = novelty_experiment.detectors(spec)
    assert {name: d.rungs for name, d in found.items()} == {
        "season": ("median0", "median2"), "idiographic:median1": ("median1",), "idiographic:median3": ("median3",),
        "comparator": ("population",)}
    assert {name: d.kind for name, d in found.items()} == {
        "season": "season", "idiographic:median1": "idiographic", "idiographic:median3": "idiographic",
        "comparator": "comparator"}
    assert found["season"].record() == {"kind": "season", "common_mode": True, "contrast": False,
                                        "domains": [[d, fs] for d, fs in DOMAINS.items()],
                                        "rungs": ["median0", "median2"], "alarm_grid": "grid"}
    # The domains' order and their features' order are no other feature set.
    shuffled = copy.deepcopy(SPEC)
    shuffled["rungs"]["other"] = {**copy.deepcopy(SPEC["rungs"]["median"]),
                                  "domains": {d: list(reversed(fs)) for d, fs in reversed(DOMAINS.items())}}
    assert list(novelty_experiment.detectors(ex.load_experiment(shuffled))) == ["idiographic"]


# --- the alarm grids (models.experiment._check_alarm_grids; analysis.novelty.calibrate.parse_grid) -----------------

#: Two grids of invented settings: one with a per-domain policy at M = 1 beside the base ones at M 1 and 2, one without.
PER_PERSON = [{"top_m": [1, 2], "alarm_policies": [{"policy": "threshold"}, {"policy": "cusum", "reference": 0.5}]},
              {"top_m": [1], "alarm_policies": [{"policy": "domain_cusum", "reference": 0.25, "r": 2}]}]
POPULATION = [{"top_m": [1, 2], "alarm_policies": [{"policy": "threshold"}]}]


def _two_grids(**rung_grids) -> dict:
    """Two forecasters reading the term (median0, median2), one not (median1) and a comparator, on two grids:
    ``per_person`` for the forecasters and ``population`` for the comparator, unless ``rung_grids`` says otherwise."""
    raw = _switched(True, False, True, comparator=True)
    raw["alarm_grids"] = {"per_person": copy.deepcopy(PER_PERSON), "population": copy.deepcopy(POPULATION)}
    for name, body in raw["rungs"].items():
        body["alarm_grid"] = rung_grids.get(name, "population" if name == "population" else "per_person")
    return raw


def test_each_rung_names_its_grid_and_the_detectors_hold_one_each():
    from riseup.models.novelty import experiment as novelty_experiment

    spec = pipeline.load(_two_grids())
    assert {r.name: r.alarm_grid for r in spec.rungs} == {"median0": "per_person", "median1": "per_person",
                                                          "median2": "per_person", "population": "population"}
    assert spec.novelty["alarm_grids"] == {"per_person": PER_PERSON, "population": POPULATION}
    assert {n: d.alarm_grid for n, d in novelty_experiment.detectors(spec).items()} == {
        "season": "per_person", "idiographic": "per_person", "comparator": "population"}


@pytest.mark.parametrize("raw, message", [
    (_with(alarm_grids=[]), "alarm_grids maps"),
    (_with(alarm_grids={}), "alarm_grids maps"),
    (_with(alarm_grids={"a grid": SPEC["alarm_grids"]["grid"]}), "an alarm grid's name"),
    (_with(rungs=_rung(alarm_grid=None)), "alarm_grid is required"),
    (_with(rungs=_rung(alarm_grid=["grid"])), "alarm_grid names one grid"),
    (_with(rungs=_rung(alarm_grid="other")), r"\['median'\] name alarm grid 'other', which alarm_grids does not "
                                             r"declare \(it declares \['grid'\]\)"),
    (_with(alarm_grids={**SPEC["alarm_grids"], "unused": POPULATION}), r"\['unused'\] are named by no rung"),
    (_two_grids(median2="population"), "detector 'season' reads more than one alarm grid"),
])
def test_an_alarm_grid_off_its_rule_is_refused_by_the_loader(raw, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(raw)


def test_the_alarm_grid_belongs_to_a_novelty_rung_only():
    trait = {"task": "trait_supervised", "labelling": "d", "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
             "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}, "split": "s"}
    raw = {"task": trait, "protocol": "single_split", "seed": 0, "weighting": "none",
           "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
           "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0},
           "selection": {"metric": "auroc", "level": "participant"},
           "rungs": {"dummy": {"model": "dummy_random", "sources": [], "alarm_grid": "grid"}}}
    with pytest.raises(ex.ExperimentError, match="alarm_grid belongs to a novelty rung"):
        ex.load_experiment(raw)
    with pytest.raises(ex.ExperimentError, match=r"\['top_m'\] are retired"):
        ex.load_experiment({**raw, "top_m": [1]})                 # retired on any spec, before the unknown fields


@pytest.mark.parametrize("grid, message", [
    ([], r"alarm_grids\.grid: an alarm grid is a non-empty list of blocks"),
    ([{"top_m": [1]}], r"alarm_grids\.grid\[0\]: a block is exactly"),
    ([{"top_m": [1], "alarm_policies": [{"policy": "threshold"}], "r": 1}], "a block is exactly"),
    ([{"top_m": [], "alarm_policies": [{"policy": "threshold"}]}], r"\[0\]: top_m is a non-empty list"),
    ([{"top_m": [1, 1], "alarm_policies": [{"policy": "threshold"}]}], "top_m is a non-empty list"),
    ([{"top_m": [3], "alarm_policies": [{"policy": "threshold"}]}], r"distinct values among \[1, 2\]"),
    ([{"top_m": [True], "alarm_policies": [{"policy": "threshold"}]}], "top_m is a non-empty list"),
    ([{"top_m": [1], "alarm_policies": []}], "alarm_policies is a non-empty list"),
    ([{"top_m": [1], "alarm_policies": [{"policy": "median"}]}],
     r"alarm_grids\.grid\[0\]\.alarm_policies\[0\]: an alarm policy is"),
    ([{"top_m": [1], "alarm_policies": [{"policy": "ewma", "lambda": 0}]}], "lambda"),
    ([{"top_m": [1, 2], "alarm_policies": [{"policy": "domain_cusum", "reference": 0.25, "r": 1}]}], "M = 1 only"),
    ([{"top_m": [2], "alarm_policies": [{"policy": "domain_ewma", "lambda": 0.1, "r": 1}]}], "M = 1 only"),
    ([{"top_m": [1], "alarm_policies": [{"policy": "threshold"}, {"policy": "threshold"}]}], "repeats a policy"),
    ([{"top_m": [1, 2], "alarm_policies": [{"policy": "threshold"}]},
      {"top_m": [2], "alarm_policies": [{"policy": "threshold"}]}], r"\[1\]: the grid repeats M2:threshold"),
])
def test_an_alarm_grid_off_its_form_is_refused_by_the_gate(grid, message):
    with pytest.raises(pipeline.SpecRefused, match=message):
        pipeline.load(_with(alarm_grids={"grid": grid}))


def test_a_per_domain_r_is_checked_against_each_rungs_own_grid():
    """A per-domain policy summing two domains is admitted for the four-domain rungs whose grid holds it, and refused
    for a one-domain rung naming that grid, never for one naming another."""
    one_domain = {"activity": ["steps_total", "worn_hours"]}
    raw = _two_grids()
    raw["rungs"]["population"]["domains"] = one_domain       # its grid holds no per-domain policy: admitted
    pipeline.load(raw)
    raw = _two_grids()
    raw["rungs"]["median1"]["domains"] = one_domain          # a detector of its own, on the per-domain grid
    with pytest.raises(pipeline.SpecRefused, match=r"rung 'median1' \(alarm grid 'per_person'\): .*sums the top 2"):
        pipeline.load(raw)


def test_the_main_detector_is_one_of_the_experiments_and_enters_no_id_when_none_is_named():
    """The optional ``main_detector`` names a detector by the name the experiment gives it. It is recorded, and in the
    experiment's id, only when given; a name no detector has, or something that is no name, is refused."""
    raw = _two_grids()                                          # the detectors season, idiographic and comparator
    plain, named = pipeline.load(raw), pipeline.load({**raw, "main_detector": "season"})
    assert "main_detector" not in plain.raw and "main_detector" not in plain.novelty
    assert named.raw["main_detector"] == named.novelty["main_detector"] == "season"
    assert {k: v for k, v in named.raw.items() if k != "main_detector"} == plain.raw
    assert pipeline.experiment_id(_record_of(named)) != pipeline.experiment_id(_record_of(plain))
    with pytest.raises(ex.ExperimentError, match=r"main_detector names 'median0', which is no detector of this "
                                                 r"experiment: \['season', 'idiographic', 'comparator'\]"):
        ex.load_experiment({**raw, "main_detector": "median0"})
    for wrong in ("", None, ["season"]):
        with pytest.raises(ex.ExperimentError, match="main_detector is the name of one of the experiment's detectors"):
            ex.load_experiment({**raw, "main_detector": wrong})
    with pytest.raises(ex.ExperimentError, match=r"\['main_detector'\] are a novelty experiment's"):
        ex.load_experiment({**{k: v for k, v in raw.items() if k not in ex.NOVELTY_FIELDS}, "main_detector": "season",
                            "task": {"task": "trait_supervised", "labelling": "d",
                                     "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
                                     "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
                                     "split": "s"}})


START_GROUPS = {"sex": {"column": "sex_at_birth", "groups": {"female": ["Female"], "male": ["Male"]}},
                "age": {"column": "year_of_birth", "ages": [45, 65]},
                "device": {"column": "is_wear_study", "groups": {"provided": [True]}, "others": "own"}}


def test_the_start_groups_describe_the_main_detector_and_enter_no_id_when_none_are_named():
    """The optional ``start_groups`` names participants columns and the groups they make. It is recorded, and in the
    experiment's id, only when given: groups named after the evaluation set was opened are another experiment's. An
    experiment naming no main detector has nothing to describe by group, so it is refused; a subset of the rungs that
    names no main detector drops the groups with it."""
    raw = {**_two_grids(), "main_detector": "season"}
    plain, named = pipeline.load(raw), pipeline.load({**raw, "start_groups": START_GROUPS})
    assert "start_groups" not in plain.raw and "start_groups" not in plain.novelty
    assert named.raw["start_groups"] == named.novelty["start_groups"] == START_GROUPS
    assert {k: v for k, v in named.raw.items() if k != "start_groups"} == plain.raw
    assert pipeline.experiment_id(_record_of(named)) != pipeline.experiment_id(_record_of(plain))
    with pytest.raises(ex.ExperimentError, match="start_groups describes the main detector's results by group, and this "
                                                 "experiment names no main_detector"):
        ex.load_experiment({**_two_grids(), "start_groups": START_GROUPS})
    subset = pipeline.load({**raw, "start_groups": START_GROUPS}, only_rungs=["median0", "median1", "population"])
    assert "main_detector" not in subset.raw and "start_groups" not in subset.raw


def test_the_control_groups_are_recorded_and_enter_the_id_only_when_named():
    """The optional ``control_groups`` names characteristics of the controls' care, each with its rule. As
    ``start_groups``: recorded and in the experiment's id only when given, refused without a main detector, and dropped
    with it by a subset of the rungs. No round's id holds it."""
    rules = {"antidepressant": "yes_no", "visit_days": "thirds"}
    raw = {**_two_grids(), "main_detector": "season"}
    plain, named = pipeline.load(raw), pipeline.load({**raw, "control_groups": rules})
    assert "control_groups" not in plain.raw and "control_groups" not in plain.novelty
    assert named.raw["control_groups"] == named.novelty["control_groups"] == rules
    assert {k: v for k, v in named.raw.items() if k != "control_groups"} == plain.raw
    ids = {pipeline.experiment_id(_record_of(spec)) for spec in (
        plain, named, pipeline.load({**raw, "control_groups": {**rules, "visit_days": "yes_no"}}))}
    assert len(ids) == 3
    with pytest.raises(ex.ExperimentError, match="control_groups reads the main detector's controls apart by their care, "
                                                 "and this experiment names no main_detector"):
        ex.load_experiment({**_two_grids(), "control_groups": rules})
    subset = pipeline.load({**raw, "control_groups": rules}, only_rungs=["median0", "median1", "population"])
    assert "main_detector" not in subset.raw and "control_groups" not in subset.raw


@pytest.mark.parametrize("field, message", [
    ({}, "at least one characteristic"), (None, "at least one characteristic"),
    (["visit_days"], "at least one characteristic"), ({"visit days": "thirds"}, "at least one characteristic"),
    ({"visit_days": "halves"}, "read by one of"), ({"visit_days": None}, "read by one of"),
    ({"visit_days": ["thirds"]}, "read by one of"),
])
def test_control_groups_of_another_form_are_refused(field, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment({**_two_grids(), "main_detector": "season", "control_groups": field})


def test_the_control_windows_are_recorded_and_enter_the_id_only_when_named():
    """The optional ``control_windows`` names windows of the controls' lives. As ``control_groups``: recorded and in the
    experiment's id only when given, refused without a main detector, and dropped with it by a subset of the rungs. The
    detectors, their rungs and their rounds are the same with it and without."""
    names = ["new_job", "before_exam"]
    raw = {**_two_grids(), "main_detector": "season"}
    plain, named = pipeline.load(raw), pipeline.load({**raw, "control_windows": names})
    assert "control_windows" not in plain.raw and "control_windows" not in plain.novelty
    assert named.raw["control_windows"] == named.novelty["control_windows"] == names
    assert {k: v for k, v in named.raw.items() if k != "control_windows"} == plain.raw and named.rungs == plain.rungs
    ids = {pipeline.experiment_id(_record_of(spec)) for spec in (
        plain, named, pipeline.load({**raw, "control_windows": names[:1]}))}
    assert len(ids) == 3
    with pytest.raises(ex.ExperimentError, match="control_windows reads the main detector's alarms in windows of its "
                                                 "controls, and this experiment names no main_detector"):
        ex.load_experiment({**_two_grids(), "control_windows": names})
    subset = pipeline.load({**raw, "control_windows": names}, only_rungs=["median0", "median1", "population"])
    assert "main_detector" not in subset.raw and "control_windows" not in subset.raw


@pytest.mark.parametrize("field", [[], None, "new_job", {"new_job": "false_alarms"}, ["new job"], [1], [None],
                                   ["new_job", "before_exam", "new_job"]])
def test_control_windows_of_another_form_are_refused(field):
    with pytest.raises(ex.ExperimentError, match="control_windows is a list of names .* at least one and each once"):
        ex.load_experiment({**_two_grids(), "main_detector": "season", "control_windows": field})


@pytest.mark.parametrize("field, message", [
    ({}, "at least one grouping"), (None, "at least one grouping"), (["sex"], "at least one grouping"),
    ({"sex": "sex_at_birth"}, "start_groups is"), ({"sex": {"column": "s"}}, "start_groups is"),
    ({"sex": {"column": "s", "groups": {"a": [1]}, "ages": [45]}}, "start_groups is"),
    ({"sex at birth": {"column": "s", "groups": {"a": [1]}}}, "a name of letters"),
    ({"sex": {"column": "", "groups": {"a": [1]}}}, "column names a participants column"),
    ({"age": {"column": "y", "ages": []}}, "ages are whole and increasing"),
    ({"age": {"column": "y", "ages": [65, 45]}}, "ages are whole and increasing"),
    ({"age": {"column": "y", "ages": [45, 45]}}, "ages are whole and increasing"),
    ({"age": {"column": "y", "ages": [45.5]}}, "ages are whole and increasing"),
    ({"sex": {"column": "s", "groups": {}}}, "groups maps each group's name"),
    ({"sex": {"column": "s", "groups": {"a": []}}}, "groups maps each group's name"),
    ({"sex": {"column": "s", "groups": {"a": [None]}}}, "groups maps each group's name"),
    ({"sex": {"column": "s", "groups": {"a": [1]}, "others": "a"}}, "a name of its own"),
    ({"sex": {"column": "s", "groups": {"a:b": [1]}}}, "a name of its own"),
    ({"sex": {"column": "s", "groups": {"a": [1], "b": [2, 1]}}}, "a value is named twice"),
])
def test_start_groups_of_another_form_are_refused(field, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment({**_two_grids(), "main_detector": "season", "start_groups": field})


def test_a_subset_of_the_rungs_keeps_the_main_detector_only_where_it_runs_it_under_the_name_it_gives_it():
    """Two idiographic detectors on different features are ``idiographic:<first rung>`` each. A subset holding a rung of
    one alone calls it ``idiographic``, and keeps it as the main detector under that name; a subset of the other names
    none; a name is checked against the whole spec, whatever the subset."""
    raw = copy.deepcopy(SPEC)
    raw["rungs"]["steps"] = {**copy.deepcopy(raw["rungs"]["median"]), "domains": {"activity": ["steps_total"]}}
    raw["main_detector"] = "idiographic:median"
    assert pipeline.load(raw).novelty["main_detector"] == "idiographic:median"
    assert pipeline.load(raw, only_rungs=["median"]).raw["main_detector"] == "idiographic"
    assert "main_detector" not in pipeline.load(raw, only_rungs=["steps"]).raw
    with pytest.raises(ex.ExperimentError, match="main_detector names 'idiographic'"):
        ex.load_experiment({**raw, "main_detector": "idiographic"}, only_rungs=["median"])


def test_a_subset_with_some_of_the_main_detectors_rungs_names_no_main_detector():
    """``season`` is the rungs ``median0`` and ``median2``, and the one that stands for it is chosen between them. A
    subset with one of the two would draw the conclusion on the rung the subset picked, so it names no main detector."""
    raw = {**_two_grids(), "main_detector": "season"}
    assert "main_detector" not in pipeline.load(raw, only_rungs=["median0", "median1", "population"]).raw
    assert pipeline.load(raw, only_rungs=["median0", "median2", "population"]).raw["main_detector"] == "season"


def _record_of(spec) -> dict:
    """A record holding what the analysis id hashes of ``spec`` (``analysis.io.results.IDENTITY_FIELDS``)."""
    return {"spec": spec.raw, "units": {}, "cohort": "c", "runs": {}, "analyses": ["primary"]}


def test_rungs_narrows_the_grids_and_the_rules_hold_on_the_whole_spec():
    """``--rungs`` keeps the grids its rungs name, as recorded; a detector on two grids is refused whatever the subset
    keeps, so a spec is valid or not whatever ``--rungs`` says."""
    raw = _switched(True, False)                                # two detectors, the term's and the plain one
    raw["alarm_grids"] = {"with_term": copy.deepcopy(PER_PERSON), "plain": copy.deepcopy(POPULATION)}
    raw["rungs"]["median0"]["alarm_grid"], raw["rungs"]["median1"]["alarm_grid"] = "with_term", "plain"
    spec = pipeline.load(raw, only_rungs=["median0"])
    assert set(spec.novelty["alarm_grids"]) == set(spec.raw["alarm_grids"]) == {"with_term"}
    assert pipeline.experiment_id(_record_of(spec)) != pipeline.experiment_id(_record_of(pipeline.load(raw)))
    with pytest.raises(ex.ExperimentError, match="detector 'season' reads more than one alarm grid"):
        ex.load_experiment(_two_grids(median2="population"), only_rungs=["median0", "population"])
    # A grid no kept rung names is still parsed whole by the gate: its malformed block is
    # refused under --rungs as without it, though the subset's recorded spec holds the kept grid alone.
    raw["alarm_grids"]["plain"] = [{"top_m": [1, 2], "alarm_policies": [{"policy": "domain_cusum", "reference": 0.1,
                                                                         "r": 1}]}]
    with pytest.raises(pipeline.SpecRefused, match=r"alarm_grids\.plain\[0\]: a per-domain policy runs at M = 1 only"):
        pipeline.load(raw, only_rungs=["median0"])
    with pytest.raises(pipeline.SpecRefused, match=r"alarm_grids\.plain\[0\]"):
        pipeline.load(raw)
    assert set(ex.load_experiment(raw, only_rungs=["median0"]).declared_alarm_grids) == {"with_term", "plain"}

