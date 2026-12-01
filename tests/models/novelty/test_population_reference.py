"""``models.novelty.population_reference``: the population comparator.

Invented peers on invented dates: each feature's values in a cell drawn at the exact quantiles of a normal, so a
cell's median and MAD are known; the table fitted by the pure fit (:func:`population_reference.fit_table`) and a
scored person's windows scored by :func:`population_reference.score_person` against it, as a round scores them
(``rounds.score_people``). The scoring (the person at the 10th percentile, the missing covariates, the widening in
order, the counts) and the field, the rung and the selection data.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from riseup.models import experiment as ex
from riseup.models import registry
from riseup.models.novelty import common_mode, peers, rounds
from riseup.models.novelty import experiment as novelty_experiment
from riseup.models.novelty import population_reference as pr
from riseup.models.novelty import scorer
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features

DATE = pd.Timestamp("2022-06-01")
DAY = int(np.datetime64("2022-06-01", "D").astype("int64"))
FEATURES = ("steps_total", "TST", "peak_activity_hour")
DOMAINS = {"activity": ["steps_total", "TST"], "timing": ["peak_activity_hour"]}
CELLS = [{"column": "lat", "kind": "quantiles", "groups": 2},
         {"column": "sex", "kind": "levels", "missing": ["skip"]},
         {"column": "yob", "kind": "age", "edges": [45]}]
FIELD = {"people": ["pretrain_fit", "pretrain_select"], "cells": CELLS, "log_features": ["steps_total"], "min_people": 20}
#: TST's mean in each (lat band, sex, age band): each a different value, so the cell a score was taken in shows.
SHIFT = {(0, "F", 0): 0.0, (0, "F", 1): 10.0, (0, "M", 0): 20.0, (0, "M", 1): 30.0,
         (1, "F", 0): 60.0, (1, "F", 1): 70.0, (1, "M", 0): 80.0, (1, "M", 1): 90.0}
PER_CELL = 50


def _normal(n: int, mean: float, sd: float) -> np.ndarray:
    return mean + sd * ndtri((np.arange(n) + 0.5) / n)


def _peers(*, n_days: int = 1, extra: list[tuple[dict, list[float]]] = ()):
    """Fifty peers in each of the eight full cells (latitude 30 or 50, F or M, born 1990 or 1960), TST normal around
    420 + SHIFT, steps lognormal-ish, peak hour around 14; ``extra`` peers ``(covariates, TST)`` added."""
    people, covariates, rows = [], [], []
    for (lat, sex, age), shift in SHIFT.items():
        tst = _normal(PER_CELL, 420.0 + shift, 30.0)
        for i in range(PER_CELL):
            pid = f"q{len(people):04d}"
            people.append(pid)
            covariates.append({"lat": 30.0 if lat == 0 else 50.0, "sex": sex, "yob": 1990.0 if age == 0 else 1960.0})
            rows.append([float(np.exp(8.5 + 0.3 * ndtri((i + 0.5) / PER_CELL))) - 1, tst[i], float(10 + i % 9)])
    for cov, values in extra:
        people.append(f"q{len(people):04d}")
        covariates.append(cov)
        rows.append(values)
    rows = np.array(rows, dtype="float64")
    n = len(people)
    order = np.argsort(people)
    people = [people[i] for i in order]
    covariates = [covariates[i] for i in order]
    rows = rows[order]
    days = peers.PeerDays(people=tuple(people), person=np.tile(np.arange(n, dtype="int32"), n_days),
                          day=np.repeat(DAY + np.arange(n_days, dtype="int32"), n),
                          values=np.asfortranarray(np.tile(rows, (n_days, 1)).astype("float32")), features=FEATURES)
    frame = pd.DataFrame(covariates)
    frame.insert(0, "participant_id", pd.array(people, dtype="string"))
    frame["sex"] = frame["sex"].astype("string")
    return days, frame


def _config(field=FIELD, *, direction=None, domains=DOMAINS, features=FEATURES):
    return pr.configure(pr.check_field(copy.deepcopy(field)), reference_id="pr-test", domains=domains,
                        features=features, direction=direction or {})


def _fit(field=FIELD, **kw):
    days, covariates = _peers(**{k: v for k, v in kw.items() if k in ("n_days", "extra")})
    config = _config(field, **{k: v for k, v in kw.items() if k in ("direction", "domains")})
    table, part = pr.fit_table(days, covariates, settings=pr.check_field(copy.deepcopy(field)), config=config,
                               progress=False)
    return table, {**part, "id": "pr-test"}, config, days, covariates


def _days(pid: str, dates, scored=None) -> stream.StreamDays:
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    return stream.StreamDays(participant_id=pid, day_start_hour=12, dates=dates, steps=np.zeros((n, 24)),
                             hr=np.full((n, 24), np.nan), wear=np.ones((n, 24)),
                             sleep=pd.DataFrame(np.nan, index=range(n), columns=list(stream.SLEEP_COLUMNS)),
                             worn_hours=np.full(n, 24), scored=np.ones(n, bool) if scored is None else np.asarray(scored))


def _person(table, record, config, cov: dict, values, *, dates=(DATE,), events=None, levels=None, pid="s1"):
    covariates = pd.DataFrame([{"participant_id": pid, **cov}]).astype({"participant_id": "string"})
    covariates["sex"] = covariates["sex"].astype("string")
    reference = pr.Reference.build(table, record, covariates)
    frame = pd.DataFrame(np.atleast_2d(np.asarray(values, dtype="float64")), columns=list(config.features))
    events = events or scorer.PersonEvents(known=pd.DatetimeIndex([]), over=pd.DatetimeIndex([]))
    return pr.score_person(_days(pid, dates), frame, events, config, reference, levels=levels)


def _value(frame: pd.DataFrame, output: str, date=DATE) -> float:
    held = frame.loc[(frame["output"] == output) & (frame["date"] == date), "value"]
    return float(held.iloc[0]) if len(held) else float("nan")


def _robust_q(v: float, sample: np.ndarray) -> float:
    centre = float(np.median(sample))
    return float(ndtr((v - centre) / (pr.MAD_SCALE * float(np.median(np.abs(sample - centre))))))


def _tst(days, covariates, **where) -> np.ndarray:
    keep = np.ones(len(covariates), dtype=bool)
    for column, test in where.items():
        keep &= test(covariates[column]).to_numpy(dtype=bool)
    values = days.values[:len(covariates), FEATURES.index("TST")]
    return values[keep].astype("float64")


# --- the field, the rung and the selection data ----------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    ({"people": ["pretrain_fit", "pretrain_held_out"]}, "never scores"),
    ({"cells": [{"column": "lat", "kind": "quantiles"}]}, "every key required"),
    ({"cells": [{"column": "lat", "kind": "bins", "groups": 3}]}, "kind"),
    ({"cells": [{"column": "yob", "kind": "age", "edges": [65, 45]}]}, "ascending"),
    ({"cells": [{"column": "sex", "kind": "levels", "missing": "skip"}]}, "missing lists"),
    ({"cells": [CELLS[0], CELLS[0]]}, "each column once"),
    ({"cells": [{"column": "participant_id", "kind": "levels", "missing": []}]}, "not 'participant_id'"),
    ({"log_features": ["peak_activity_hour"]}, "circular"),
    ({"log_features": ["sleep_onset"]}, "can be negative"),
    ({"log_features": ["cadence"]}, "not features of"),
    ({"min_people": 0}, "positive whole number"),
])
def test_the_field_is_checked_for_its_form(change, message):
    with pytest.raises(ValueError, match=message):
        pr.check_field({**copy.deepcopy(FIELD), **change})
    with pytest.raises(ValueError, match="every key required"):
        pr.check_field({k: v for k, v in FIELD.items() if k != "min_people"})
    assert pr.check_field(copy.deepcopy(FIELD)) == FIELD


def test_a_log_feature_is_the_common_mode_terms_one_rule_on_names_and_on_values():
    """The comparator and the annual term take a feature on log(1 + value) under one rule
    (``common_mode.check_log_features``, ``check_log_values``): the same names refused with the same words (a feature
    that can be negative, here a sleep onset before the window's start, as well as the circular hour), and a negative
    value refused, -0.5 included, which log(1 + value) could take but no log feature can hold."""
    for name in ("sleep_onset", "hr_activity_adj", "peak_activity_hour"):
        with pytest.raises(ValueError) as by_comparator:
            pr.check_field({**copy.deepcopy(FIELD), "log_features": [name]})
        with pytest.raises(ValueError) as by_term:
            common_mode.check_field({"people": ["pretrain_fit", "pretrain_select"], "frame_days": 365, "strata": None,
                                     "log_features": [name], "min_people": 20, "sample_shards": None, "seed": None})
        assert str(by_comparator.value).split(": ", 1)[1] == str(by_term.value).split(": ", 1)[1]
    assert pr.check_field({**copy.deepcopy(FIELD), "log_features": list(common_mode.LOG_ADMISSIBLE)})["log_features"] \
        == [f for f in day_features.ALL_FEATURES if f in common_mode.LOG_ADMISSIBLE]
    with pytest.raises(ValueError, match="negative"):
        pr._transform(np.array([[3000.0], [-0.5]]), ["steps_total"], ["steps_total"])
    np.testing.assert_array_equal(pr._transform(np.array([[0.0], [np.nan]]), ["steps_total"], ["steps_total"]),
                                  np.array([[0.0], [np.nan]]))
    with pytest.raises(ValueError, match="can be negative"):
        pr.Config(reference_id="pr-0", features=("sleep_onset",), domains=(("timing", ("sleep_onset",)),),
                  direction=(), log_features=("sleep_onset",), min_people=20)


def test_the_comparator_is_a_label_free_stream_model_that_fits_nothing_on_a_test_person():
    """Registered with fits_across_people false (its table is fitted on peers a state task never scores), so the
    selection data of a spec holding it stay task_fit and task_select."""
    entry = registry.MODELS.get("population_reference")
    assert entry.spec.input_kind == "stream" and not entry.spec.fits_across_people and not entry.spec.needs_labels
    assert entry.spec.output_kind == "novelty" and entry.params == ("direction",)
    model = registry.MODELS.build("population_reference", direction={"steps_total": "low"})
    assert model.setting() == {"direction": {"steps_total": "low"}}
    config = model.config(domains=DOMAINS, features=FEATURES, min_history_days=30, reset_after_days=14,
                          field=pr.check_field(copy.deepcopy(FIELD)), reference_id="pr-x")
    assert isinstance(config, pr.Config) and config.log_features == ("steps_total",) and config.min_people == 20
    with pytest.raises(ValueError, match="population_reference field"):
        model.config(domains=DOMAINS, features=FEATURES, min_history_days=30, reset_after_days=14)
    spec = ex.load_experiment(_comparator_spec())
    assert novelty_experiment.selection_subsets(spec) == ("task_fit", "task_select")


def _comparator_spec(**changes):
    from tests.models.novelty.test_experiment_spec import DOMAINS as SPEC_DOMAINS
    from tests.models.novelty.test_experiment_spec import SPEC

    raw = copy.deepcopy(SPEC)
    raw["rungs"]["population"] = {"model": "population_reference", "alarm_grid": "grid", "domains": SPEC_DOMAINS,
                                  "params": {}}
    raw["population_reference"] = {"people": ["pretrain_fit", "pretrain_select"],
                                   "cells": [{"column": "latitude", "kind": "quantiles", "groups": 3}],
                                   "log_features": ["steps_total"], "min_people": 50}
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def test_the_field_is_required_with_a_comparator_rung_and_refused_without_one():
    with pytest.raises(ex.ExperimentError, match="no population_reference field"):
        ex.load_experiment(_comparator_spec(population_reference=None))
    plain = _comparator_spec()
    del plain["rungs"]["population"]
    with pytest.raises(ex.ExperimentError, match="no rung's model"):
        ex.load_experiment(plain)
    for parameters in ({"direction": {"values": ["low"]}}, {"window": {"values": ["expanding"]}}):
        with_search = _comparator_spec()
        with_search["rungs"]["population"]["search"] = {"method": "grid", "seed": 0, "parameters": parameters}
        with pytest.raises(ex.ExperimentError, match="search"):           # nothing to search: one round
            ex.load_experiment(with_search)
    loaded = ex.load_experiment(_comparator_spec())
    assert loaded.novelty["population_reference"]["min_people"] == 50
    assert "population_reference" not in ex.load_experiment(_comparator_spec(
        rungs={"median": copy.deepcopy(_comparator_spec()["rungs"]["median"])}, population_reference=None)).novelty


def test_the_comparator_rung_carries_its_table_and_no_common_mode_term():
    spec = ex.load_experiment(_comparator_spec())
    rung = next(r for r in spec.rungs if r.model == "population_reference")
    other = next(r for r in spec.rungs if r.model != "population_reference")
    identity = {"id": "pr-0", **spec.novelty["population_reference"], "people_fingerprint": "f"}
    term = {"id": "cm-0"}
    got = novelty_experiment._rung_inputs(rung, spec, common_mode=term, population_reference={rung.name: identity})
    assert got[0]["population_reference"] == identity and "common_mode" not in got[0]
    # A per-person rung carries the term where its switch reads it (models.experiment.Rung.common_mode), and not else.
    reading = dataclasses.replace(other, common_mode=True)
    theirs = novelty_experiment._rung_inputs(reading, spec, common_mode=term, population_reference={rung.name: identity})
    assert theirs[0]["common_mode"] == term and "population_reference" not in theirs[0]
    for switch in (False, None):
        without = novelty_experiment._rung_inputs(dataclasses.replace(other, common_mode=switch), spec,
                                                  common_mode=term, population_reference={rung.name: identity})
        assert without == novelty_experiment.stream_inputs(other, spec)
    with pytest.raises(ValueError, match="no common-mode term"):
        novelty_experiment.stream_inputs(rung, spec, common_mode=term, population_reference=identity)


def test_the_id_hashes_what_decides_the_table():
    settings = pr.check_field(copy.deepcopy(FIELD))
    base = {"domains": DOMAINS, "features": FEATURES, "direction": {}, "split_id": "s", "canonical_build_id": "b",
            "unit": {"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16},
            "day": {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"},
            "participants_fingerprint": "sha256:a", "people_fingerprint": "p"}
    first = pr.identity(settings, **base)
    assert first["id"].startswith("pr-") and pr.settings_of(first) == settings and first["people_fingerprint"] == "p"
    moved = [pr.identity({**settings, "min_people": 21}, **base), pr.identity(settings, **{**base, "direction": {
        "steps_total": "low"}}), pr.identity(settings, **{**base, "domains": {"activity": ["steps_total"]}}),
        pr.identity(settings, **{**base, "split_id": "t"}), pr.identity(settings, **{**base, "canonical_build_id": "c"}),
        pr.identity(settings, **{**base, "participants_fingerprint": "sha256:b"}),
        pr.identity(settings, **{**base, "people_fingerprint": "q"})]
    assert len({first["id"], *(m["id"] for m in moved)}) == 8


# --- the cells and the widening ----------------------------------------------------------------------------------


def test_the_widening_drops_matched_covariates_in_cells_order_and_never_a_missing_one():
    _, covariates = _peers()
    cells = pr.Cells.fit(CELLS, covariates)
    assert cells.labels == (("0", "1"), ("F", "M"), ("<45", "45+")) and cells.n_cells == 27
    people = pd.DataFrame({"participant_id": ["a", "b", "c", "d"], "lat": [30.0, np.nan, np.nan, 30.0],
                           "sex": pd.array(["F", "M", None, "skip"], dtype="string"),
                           "yob": [1960.0, 1960.0, np.nan, 1990.0]})
    codes, years = cells.person_codes(people)
    rows = cells.row_codes(codes, years, np.full(4, DAY))
    assert rows.tolist() == [[0, 0, 1], [-1, 1, 1], [-1, -1, -1], [0, -1, 0]]
    steps, levels = cells.steps(rows)
    names = cells.names()
    assert [names[c] for c in steps[0]] == ["lat=0|sex=F|yob=45+", "lat=*|sex=F|yob=45+", "lat=*|sex=*|yob=45+",
                                            "lat=*|sex=*|yob=*"]
    assert [cells.level_label(int(b)) for b in levels[0]] == ["full", "without:lat", "without:lat+sex",
                                                              "without:lat+sex+yob"]
    assert [names[c] for c in steps[1]][:3] == ["lat=*|sex=M|yob=45+", "lat=*|sex=*|yob=45+", "lat=*|sex=*|yob=*"]
    # Their own cell pools over the latitude they lack, and says so: never "full", which is a complete cell.
    assert [cells.level_label(int(b)) for b in levels[1]][:2] == ["missing:lat", "without:sex"]
    assert cells.level_label(int(levels[3][0])) == "missing:sex"
    assert {names[c] for c in steps[2]} == {"lat=*|sex=*|yob=*"}          # missing all three: every peer, at once
    assert [names[c] for c in steps[3]][:2] == ["lat=0|sex=*|yob=<45", "lat=*|sex=*|yob=<45"]   # "skip" is missing


def test_the_age_band_is_the_window_dates_year_less_the_year_of_birth():
    cells = pr.Cells.fit([{"column": "yob", "kind": "age", "edges": [45, 65]}],
                         pd.DataFrame({"participant_id": ["a"], "yob": [1960.0]}))
    assert cells.labels == (("<45", "45-64", "65+"),)
    codes, years = cells.person_codes(pd.DataFrame({"participant_id": ["a"], "yob": [1960.0]}))
    dates = np.array(["2004-12-31", "2005-01-01", "2024-12-31", "2025-01-01"], dtype="datetime64[D]").astype("int64")
    got = cells.row_codes(np.repeat(codes, 4, axis=0), np.repeat(years, 4, axis=0), dates)[:, 0]
    assert got.tolist() == [0, 1, 1, 2]                                   # 44, 45, 64, 65
    with pytest.raises(ValueError, match="whole year"):
        cells.person_codes(pd.DataFrame({"participant_id": ["a"], "yob": [1960.5]}))


# --- the table ---------------------------------------------------------------------------------------------------


def test_the_table_holds_every_cell_with_a_peer_and_values_only_from_min_people():
    table, record, config, days, covariates = _fit(extra=[({"lat": np.nan, "sex": "F", "yob": 1960.0},
                                                          [3000.0, 999.0, 12.0])])
    assert list(table.columns) == list(pr.TABLE_COLUMNS)
    assert set(table["statistic"]) == set(pr.statistics(config)) and record["statistics"] == list(pr.statistics(config))
    tst = table.loc[table["statistic"] == "feature.TST"].set_index("cell")
    assert tst.loc["lat=0|sex=F|yob=45+", "n_people"] == PER_CELL           # the peer without a latitude is not in it
    assert tst.loc["lat=*|sex=F|yob=45+", "n_people"] == 2 * PER_CELL + 1   # and is in the cells pooling over it
    assert tst.loc["lat=*|sex=*|yob=*", "n_people"] == 8 * PER_CELL + 1
    expected = _tst(days, covariates, lat=lambda s: s == 30, sex=lambda s: s == "F", yob=lambda s: s == 1960)
    assert tst.loc["lat=0|sex=F|yob=45+", "median"] == pytest.approx(np.median(expected), rel=1e-6)
    assert tst.loc["lat=0|sex=F|yob=45+", "mad"] == pytest.approx(np.median(np.abs(expected - np.median(expected))),
                                                                  rel=1e-5)
    assert record["people_without_value"] == {"lat": 1, "sex": 0, "yob": 0}
    assert record["people_per_level"]["sex"] == {"F": 4 * PER_CELL + 1, "M": 4 * PER_CELL}
    small, _, _, _, _ = _fit({**FIELD, "min_people": 2 * PER_CELL + 1})
    rows = small.loc[small["statistic"] == "feature.TST"].set_index("cell")
    assert np.isnan(rows.loc["lat=0|sex=F|yob=45+", "median"]) and rows.loc["lat=0|sex=F|yob=45+", "n_people"] == 50
    assert not np.isnan(rows.loc["lat=*|sex=*|yob=45+", "median"])


def test_steps_are_taken_on_a_log_scale_and_a_circular_feature_by_its_circular_median():
    table, _, _, days, _ = _fit()
    pooled = table.loc[table["cell"] == "lat=*|sex=*|yob=*"].set_index("statistic")
    steps = days.values[:, 0].astype("float64")
    assert pooled.loc["feature.steps_total", "median"] == pytest.approx(np.median(np.log1p(steps)), rel=1e-6)
    hours = np.array([23.0] * 30 + [1.0] * 25 + [2.0] * 25)
    circular = pr._block_stats(hours[:, None], np.array([24.0]))
    linear = pr._block_stats(hours[:, None], np.array([np.nan]))
    # 01:00 is the least summed circular distance (85 h, against 125 for 23:00); the wrapped deviations are 2, 0 and
    # 1 h, so the MAD is 1 h; read linearly the median would be 02:00.
    assert circular[0][0] == 1.0 and circular[1][0] == 1.0 and linear[0][0] == 2.0


def test_the_later_passes_standardise_the_peers_own_scores_as_a_scored_persons():
    """The domain table's median is the median of the peers' domain raw scores, each peer scored as a person is."""
    table, record, config, days, covariates = _fit()
    reference = pr.Reference.build(table, record, covariates)
    raws, dailies = [], []
    for i, pid in enumerate(days.people):
        frame = pd.DataFrame(days.values[i:i + 1].astype("float64"), columns=list(FEATURES))
        scores, feats = pr.score_person(_days(pid, [DATE]), frame, scorer.PersonEvents(pd.DatetimeIndex([]),
                                                                                       pd.DatetimeIndex([])),
                                        config, reference)
        q = np.array([_value(feats, f"feature.{f}") for f in FEATURES])
        raws.append(np.nanmean(np.abs(2 * q[:2] - 1)))                     # activity: steps and TST, two-sided
        dailies.append(_value(scores, "daily.m1"))
    pooled = table.loc[table["cell"] == "lat=*|sex=*|yob=*"].set_index("statistic")
    assert pooled.loc["domain.activity", "median"] == pytest.approx(np.median(raws), rel=1e-9)
    assert pooled.loc["daily.m1", "median"] == pytest.approx(np.median(dailies), rel=1e-9)


def test_a_change_after_a_date_moves_nothing_dated_on_or_before_it():
    table, _, config, days, covariates = _fit(n_days=3)
    later = days.day > DAY + 1
    values = np.array(days.values, copy=True)
    values[later] += 50.0
    changed = peers.PeerDays(people=days.people, person=days.person, day=days.day, values=values, features=FEATURES)
    other, _ = pr.fit_table(changed, covariates, settings=pr.check_field(copy.deepcopy(FIELD)), config=config,
                            progress=False)
    upto = lambda t: t.loc[t["date"] <= DATE + pd.Timedelta(1, "D")].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(upto(table), upto(other))
    assert not table.equals(other)


# --- scoring -----------------------------------------------------------------------------------------------------


def test_a_person_at_their_cells_tenth_percentile_scores_about_point_one_on_their_first_day():
    table, record, config, days, covariates = _fit()
    cell = _tst(days, covariates, lat=lambda s: s == 30, sex=lambda s: s == "F", yob=lambda s: s == 1960)
    v = float(np.percentile(cell, 10))
    scores, feats = _person(table, record, config, {"lat": 30.0, "sex": "F", "yob": 1960.0}, [3000.0, v, 12.0])
    assert _value(feats, "feature.TST") == pytest.approx(0.1, abs=0.02)
    assert _value(feats, "feature.TST") == pytest.approx(_robust_q(v, cell), rel=1e-9)
    flags = {o: _value(scores, o) for o in ("burn_in", "joined", "frozen")}
    assert flags == {"burn_in": 0.0, "joined": 1.0, "frozen": 0.0}            # scored on the first day, no burn-in
    assert set(scores["output"]) == set(scorer.SCORE_OUTPUTS)


def test_a_person_missing_covariates_is_compared_with_the_peers_who_share_the_rest():
    table, record, config, days, covariates = _fit()
    v = 455.0
    cases = [({"lat": np.nan, "sex": "F", "yob": 1960.0}, dict(sex=lambda s: s == "F", yob=lambda s: s == 1960)),
             ({"lat": np.nan, "sex": None, "yob": np.nan}, {}),
             ({"lat": 50.0, "sex": "skip", "yob": 1990.0}, dict(lat=lambda s: s == 50, yob=lambda s: s == 1990))]
    for cov, where in cases:
        _, feats = _person(table, record, config, cov, [3000.0, v, 12.0])
        assert _value(feats, "feature.TST") == pytest.approx(_robust_q(v, _tst(days, covariates, **where)), rel=1e-9)


@pytest.mark.parametrize("min_people, level, where", [
    (PER_CELL, "full", dict(lat=lambda s: s == 30, sex=lambda s: s == "M", yob=lambda s: s == 1990)),
    (PER_CELL + 1, "without:lat", dict(sex=lambda s: s == "M", yob=lambda s: s == 1990)),
    (2 * PER_CELL + 1, "without:lat+sex", dict(yob=lambda s: s == 1990)),
    (4 * PER_CELL + 1, "pooled", {}),
    (8 * PER_CELL + 1, "none", None),
])
def test_a_cell_below_min_people_widens_latitude_first_then_sex_then_age(min_people, level, where):
    table, record, config, days, covariates = _fit({**FIELD, "min_people": min_people})
    levels: dict = {}
    v = 470.0
    _, feats = _person(table, record, config, {"lat": 30.0, "sex": "M", "yob": 1990.0}, [3000.0, v, 12.0],
                       levels=levels)
    got = _value(feats, "feature.TST")
    if where is None:
        assert np.isnan(got)
    else:
        assert got == pytest.approx(_robust_q(v, _tst(days, covariates, **where)), rel=1e-9)
    assert levels["feature.TST"] == {level: 1}


def test_every_count_of_the_levels_used_equals_a_hand_count():
    table, record, config, _, _ = _fit({**FIELD, "min_people": PER_CELL + 1})
    people = [({"lat": 30.0, "sex": "F", "yob": 1960.0}, [3000.0, 400.0, 12.0]),       # without:lat
              ({"lat": np.nan, "sex": "M", "yob": 1990.0}, [3000.0, np.nan, 12.0]),    # missing:lat (its own)
              ({"lat": np.nan, "sex": None, "yob": np.nan}, [np.nan, 420.0, 12.0]),    # pooled
              ({"lat": 30.0, "sex": "X", "yob": 1960.0}, [3000.0, 430.0, 12.0])]       # X: no peer holds it
    levels: dict = {}
    for k, (cov, values) in enumerate(people):
        _person(table, record, config, cov, values, levels=levels, pid=f"s{k}")
    assert levels["feature.TST"] == {"without:lat": 1, "pooled": 1, "without:lat+sex": 1}
    assert levels["feature.steps_total"] == {"without:lat": 1, "missing:lat": 1, "without:lat+sex": 1}
    assert sum(levels["feature.peak_activity_hour"].values()) == 4


def test_a_frozen_window_is_scored_and_marked_and_a_zero_mad_gives_no_score():
    table, record, config, _, _ = _fit(n_days=4)
    events = scorer.PersonEvents(known=pd.DatetimeIndex([DATE + pd.Timedelta(1, "D")]),
                                 over=pd.DatetimeIndex([DATE + pd.Timedelta(2, "D")]))
    dates = pd.date_range(DATE, periods=4, freq="D")
    scores, feats = _person(table, record, config, {"lat": 30.0, "sex": "F", "yob": 1960.0},
                            [[3000.0, 420.0, 12.0]] * 4, dates=dates, events=events)
    by = lambda o: [_value(scores, o, d) for d in dates]  # noqa: E731
    # Frozen from the episode's knowledge date to the day before its resumes event (scorer.frozen_intervals): the
    # window dated with the resumes event lies after the dormancy and is not frozen. No restart, and no burn-in anywhere.
    assert by("frozen") == [0.0, 1.0, 0.0, 0.0] and by("joined") == [1.0, 0.0, 1.0, 1.0] and by("burn_in") == [0.0] * 4
    assert all(np.isfinite([_value(feats, "feature.TST", d) for d in dates]))
    flat = table.copy()
    flat.loc[flat["statistic"] == "feature.TST", "mad"] = 0.0
    levels: dict = {}
    _, feats = _person(flat, record, config, {"lat": 30.0, "sex": "F", "yob": 1960.0}, [3000.0, 420.0, 12.0],
                       levels=levels)
    assert np.isnan(_value(feats, "feature.TST")) and levels["feature.TST"] == {pr.LEVEL_MAD_ZERO: 1}


def test_the_chain_is_the_per_person_ones_with_the_peers_in_place_of_the_history():
    table, record, config, _, _ = _fit(direction={"steps_total": "low"})
    scores, feats = _person(table, record, config, {"lat": 30.0, "sex": "F", "yob": 1960.0}, [800.0, 470.0, 3.0])
    q = np.array([_value(feats, f"feature.{f}") for f in FEATURES])
    raw = np.mean([max(0.0, 1 - 2 * q[0]), abs(2 * q[1] - 1)])
    rows = table.loc[(table["date"] == DATE) & (table["cell"] == "lat=0|sex=F|yob=45+")].set_index("statistic")
    domain = ndtr((raw - rows.loc["domain.activity", "median"]) / (pr.MAD_SCALE * rows.loc["domain.activity", "mad"]))
    assert _value(feats, "domain.activity") == pytest.approx(domain, rel=1e-9)
    timing = _value(feats, "domain.timing")
    daily = max(domain, timing)
    assert _value(scores, "daily.m1") == pytest.approx(daily, rel=1e-9)
    assert _value(scores, "daily.m2") == pytest.approx((domain + timing) / 2, rel=1e-9)
    z = (daily - rows.loc["daily.m1", "median"]) / (pr.MAD_SCALE * rows.loc["daily.m1", "mad"])
    assert _value(scores, "z.m1") == pytest.approx(z, rel=1e-9)        # the robust z itself, no rank


def test_the_top_m_rows_are_the_scorers_top_m():
    rng = np.random.default_rng(3)
    scores = rng.random((200, 4))
    scores[rng.random(scores.shape) < 0.4] = np.nan
    for m in scorer.TOP_M:
        got = pr._top_m_rows(scores, m)
        want = np.array([scorer._top_m(row, m) for row in scores])
        np.testing.assert_allclose(got, want, equal_nan=True)


# --- the round's dispatch and the scoring process --------------------------------------------------------------


def test_a_reference_read_from_a_root_travels_without_its_table(tmp_path):
    table, record, config, _, covariates = _fit(n_days=40)
    held = pr.Reference.build(table, record, covariates)
    light = pr.Reference.build(table, record, covariates, source=(tmp_path, None))
    assert len(pickle.dumps(light)) < len(pickle.dumps(held)) / 3
    pr._LOADED.clear()
    copied = pickle.loads(pickle.dumps(light))
    assert copied._dense is None and pickle.loads(pickle.dumps(held))._dense is not None
    with pytest.raises(FileNotFoundError, match="not on"):
        copied.dense()                                                     # read from its root once, in its process


def test_score_people_branches_on_the_comparators_config_and_refuses_it_without_a_reference():
    table, record, config, _, _ = _fit()
    task = rounds.StreamTask(people=("s1",), known=pd.DataFrame(columns=["participant_id", "label_start"]),
                             over=pd.DataFrame(columns=["participant_id", "label_start"]), epoch_length_s=3600,
                             day_start_hour=12, min_worn_hours=16, reset_after_days=14, min_history_days=30,
                             max_signal_value=15000, hourly_wear_rule="flag_or_signal", domains=DOMAINS,
                             features=FEATURES, common_mode=None)
    empty = {name: pd.DataFrame() for name in ("epochs", "intervals", "daily")}
    with pytest.raises(ValueError, match="has none"):
        rounds.score_people(empty, ["s1"], task, config)
