"""``analysis.novelty.layout``: the outputs a downstream grid lays out, and a round's rows read from both its score tables.

A grid without a domain policy lays out the daily scores alone and never opens ``feature_scores``; a grid with one also
lays out the round's ``domain.<d>`` outputs, its domains as its learner records them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import alarms, calibrate, layout
from riseup.models.io import runs

DOMAINS = (("activity", ["steps_total", "worn_hours"]), ("sleep", ["TST", "WASO"]))
PRIMARY = [{"policy": "threshold"}, {"policy": "cusum", "reference": 0.5}]
WITH_DOMAINS = [*PRIMARY, {"policy": "domain_cusum", "reference": 0.25, "r": 2}]


def _grid(policies):
    """The base policies of ``policies`` at *M* 1 and 2, its per-domain ones in a block of their own at *M* 1: a
    per-domain policy beside *M* 2 is refused (``calibrate.parse_grid``), never paired with *M* 1 alone."""
    base = [p for p in policies if not p["policy"].startswith("domain_")]
    domain = [p for p in policies if p["policy"].startswith("domain_")]
    blocks = [{"top_m": [1, 2], "alarm_policies": base}] + ([{"top_m": [1], "alarm_policies": domain}] if domain else [])
    return calibrate.parse_grid("grid", {"strict": 1.0, "lenient": 1.0}, blocks, quiet_period=7)


def test_a_per_domain_policy_beside_m_2_is_refused_in_one_block():
    with pytest.raises(ValueError, match="M = 1 only"):
        calibrate.parse_downstream({"strict": 1.0, "lenient": 1.0}, [1, 2], WITH_DOMAINS, quiet_period=7)


def _long(run_id: str, rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame({"run_id": pd.array([run_id] * len(rows), dtype="string"),
                         "participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "date": pd.to_datetime([r[1] for r in rows]),
                         "output": pd.array([r[2] for r in rows], dtype="string"),
                         "value": [r[3] for r in rows]})


@pytest.fixture
def round_on_disk(tmp_path):
    """A complete stream round of two parts: ``a`` and ``b`` in part 0, ``c`` in part 1, over three days."""
    spec = runs.RunSpec(verb="fit", model={"key": "median_forecaster", "window": "expanding", "gate": "none"},
                        role="stream", folds={"fit": runs.people_fingerprint(["a", "b", "c"])},
                        task={"spec": {"labelling": "d"}},
                        inputs=[{"source": "stream", "domains": [[d, fs] for d, fs in DOMAINS],
                                 "features": ["steps_total", "worn_hours", "TST", "WASO"], "day": {}}])
    run_id = runs.round_id(spec)
    days = ["2022-03-01", "2022-03-02", "2022-03-03"]
    for part, people in enumerate((["a", "b"], ["c"])):
        scores, features = [], []
        for p in people:
            scores += [(p, days[0], "burn_in", 1.0), (p, days[0], "frozen", 0.0)]
            for k, day in enumerate(days[1:]):
                scores += [(p, day, "burn_in", 0.0), (p, day, "frozen", 0.0), (p, day, "daily.m1", 0.4 + 0.1 * k),
                           (p, day, "z.m1", 0.2 * k)]
                features += [(p, day, "domain.activity", 0.3 + 0.2 * k), (p, day, "feature.steps_total", 0.6)]
                if p != "b" or k == 1:
                    features.append((p, day, "domain.sleep", 0.7))
        runs.write_score_part(tmp_path, run_id, "scores", part, _long(run_id, scores))
        runs.write_score_part(tmp_path, run_id, "feature_scores", part, _long(run_id, features))
    runs.write_manifest(runs.run_dir(tmp_path, run_id), {"status": "complete", "spec": spec.payload(),
                                                         "n_parts": {"scores": 2, "feature_scores": 2}})
    return tmp_path, run_id


def _units(people):
    return pd.DataFrame({"participant_id": pd.array(people, dtype="string"), "kind": pd.array(["cold"] * len(people),
                                                                                              dtype="string"),
                         "start": pd.Timestamp("2022-03-01"), "end": pd.Timestamp("2022-03-03"),
                         "label_state": "cold", "start_key": pd.array([None] * len(people), dtype="string"),
                         "anchor": pd.NaT, "hot_pre": pd.array([None] * len(people), dtype="Int64"),
                         "hot_post": pd.array([None] * len(people), dtype="Int64"),
                         "task_set": pd.array(["task_fit"] * len(people), dtype="string"),
                         "outer_fold": pd.array([0] * len(people), dtype="Int64"),
                         "representative": pd.array([True] * len(people), dtype="boolean")})


def test_a_grid_without_a_domain_policy_lays_out_the_daily_scores_alone():
    assert layout.outputs_for(_grid(PRIMARY), ["activity", "sleep"]) == layout.DAILY_OUTPUTS
    assert layout.outputs_for(_grid(PRIMARY), []) == layout.DAILY_OUTPUTS


def test_a_grid_with_one_lays_out_the_rounds_domains_after_them():
    assert layout.outputs_for(_grid(WITH_DOMAINS), ["activity", "sleep"]) == (
        *layout.DAILY_OUTPUTS, "domain.activity", "domain.sleep")
    with pytest.raises(ValueError, match="top 2"):
        layout.outputs_for(_grid(WITH_DOMAINS), ["activity"])


def test_a_rounds_domains_are_its_learners(round_on_disk):
    base, run_id = round_on_disk
    assert layout.round_domains(base, run_id) == ("activity", "sleep")


def test_the_daily_scores_alone_never_open_feature_scores(round_on_disk, monkeypatch):
    base, run_id = round_on_disk
    tables = []
    real = runs.read_round_scores
    monkeypatch.setattr(runs, "read_round_scores", lambda *a, **k: tables.append(a[2]) or real(*a, **k))
    rows = layout.read_rows(base, run_id, outputs=[*layout.DAILY_OUTPUTS, "burn_in"], people=["a", "c"])
    assert tables == ["scores"]
    # The dormant flag is read whether asked for or not: a layout withholds the dormant days' scores by it.
    expected = real(base, run_id, "scores", outputs=[*layout.DAILY_OUTPUTS, "burn_in", "frozen"],
                    participants=["a", "c"])
    pd.testing.assert_frame_equal(rows, expected)
    assert "frozen" in set(layout.read_rows(base, run_id, outputs=["daily.m1"])["output"].astype(str))


def test_the_domain_outputs_are_read_from_feature_scores_narrowed(round_on_disk):
    base, run_id = round_on_disk
    outputs = layout.outputs_for(_grid(WITH_DOMAINS), layout.round_domains(base, run_id))
    rows = layout.read_rows(base, run_id, outputs=[*outputs, "burn_in"], people=["a", "b"])
    assert set(rows["participant_id"].astype(str)) == {"a", "b"}
    assert set(rows["output"].astype(str)) == {"burn_in", "frozen", "daily.m1", "z.m1", "domain.activity",
                                               "domain.sleep"}
    assert str(rows["participant_id"].dtype) == "category" and str(rows["output"].dtype) == "category"
    lay = layout.from_rows(rows, _units(["a", "b"]), None, outputs=outputs)
    activity, sleep = lay.series.values["domain.activity"], lay.series.values["domain.sleep"]
    np.testing.assert_allclose(activity, [[np.nan, 0.3, 0.5], [np.nan, 0.3, 0.5]])
    np.testing.assert_allclose(sleep, [[np.nan, 0.7, 0.7], [np.nan, np.nan, 0.7]])
    np.testing.assert_allclose(lay.series.values["daily.m1"][0], [np.nan, 0.4, 0.5])
    assert lay.series.restart.tolist() == [[True, False, False], [True, False, False]]
    # The layout runs a domain policy: b's sleep on day 1 is carried (no value), its activity steps.
    free = alarms.free_statistic(lay.series, alarms.parse_policy(WITH_DOMAINS[2]), 1)
    assert np.isfinite(free[:, 1:]).all() and np.isnan(free[:, 0]).all()


def test_rows_read_without_feature_scores_are_refused_for_a_domain_layout(round_on_disk):
    base, run_id = round_on_disk
    outputs = layout.outputs_for(_grid(WITH_DOMAINS), layout.round_domains(base, run_id))
    scores_only = layout.read_rows(base, run_id, outputs=[*layout.DAILY_OUTPUTS, "burn_in"])
    with pytest.raises(ValueError, match="without the round's feature_scores"):
        layout.from_rows(scores_only, _units(["a", "b", "c"]), None, outputs=outputs)


def test_read_layout_reads_both_tables(round_on_disk):
    base, run_id = round_on_disk
    outputs = layout.outputs_for(_grid(WITH_DOMAINS), layout.round_domains(base, run_id))
    lay = layout.read_layout(base, run_id, _units(["a", "b", "c"]), None, outputs=outputs)
    assert list(lay.people) == ["a", "b", "c"]
    assert set(lay.series.values) == set(outputs)
    assert np.isfinite(lay.series.values["domain.activity"][2, 1:]).all()
