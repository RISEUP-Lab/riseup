"""The clustering models, their pooling and their outputs.

- Pooling (``data.tabular.pool``): ``mean`` and ``mean_sd`` against a hand computation; a key
  with fewer than three units has no pooled SD; the missing mask is before imputation; no indicator column.
- The models (``tabular.models``): the outputs named from ``n_clusters``; the imputer and
  scaler fitted on the keys the model is fitted on, never on those it scores; the floor's draws differ
  between rounds and do not follow sorted id order; Ward assigns its own keys and refuses new ones.
- The label-free criteria: equal to scikit-learn's, in the fitted standardised space.
- The registry: the four models are label-free, key-level, clustering-only, and listed apart
  from the supervised ones; ``UNSCORED_MODELS`` and ``ClusterModel.has_scores`` agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.metrics import clustering as clustering_metrics
from riseup.models import registry, schema
from riseup.models.data import tabular
from riseup.models.tabular import models as tabular_models


def _units(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Units as ``(participant, session, first day)``: one-day windows."""
    start = pd.to_datetime([r[2] for r in rows])
    return pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype="string"),
        "session_id": pd.array([r[1] for r in rows], dtype="string"),
        "window_start": start, "window_end": start + pd.Timedelta(1, "D"),
    })


UNITS = _units([("b", "s1", "2031-01-01"), ("a", "s1", "2031-01-01"), ("a", "s1", "2031-01-02"),
                ("a", "s2", "2031-02-01"), ("b", "s1", "2031-01-02"), ("a", "s2", "2031-02-02")])
X = pd.DataFrame({"x": [1.0, 2.0, 4.0, 9.0, 3.0, np.nan], "y": [np.nan, 1.0, 1.0, 5.0, np.nan, 7.0]})


def test_mean_pooling_matches_a_hand_computation_and_keeps_names_and_spans():
    pooled = tabular.pool(X, UNITS, level="participant", pool="mean")
    # Keys in the order of their first unit: b, then a.
    assert pooled.keys["participant_id"].tolist() == ["b", "a"]
    assert pooled.keys["n_units"].tolist() == [2, 4]
    assert list(pooled.X.columns) == ["x", "y"]  # the column's own name: no suffix, no indicator column
    np.testing.assert_allclose(pooled.X["x"], [(1 + 3) / 2, (2 + 4 + 9) / 3])
    # b's y is missing on both its units: missing only when none of its units has one.
    assert np.isnan(pooled.X.loc[0, "y"]) and pooled.X.loc[1, "y"] == pytest.approx((1 + 1 + 5 + 7) / 4)
    assert pooled.missing.to_dict("list") == {"x": [False, False], "y": [True, False]}
    # The key's span: its first unit's start, its last unit's end.
    assert pooled.keys["window_start"].tolist() == [pd.Timestamp("2031-01-01")] * 2
    assert pooled.keys["window_end"].tolist() == [pd.Timestamp("2031-01-03"), pd.Timestamp("2031-02-03")]
    assert pooled.key_of_unit.tolist() == [0, 1, 1, 1, 0, 1]
    assert pooled.positions(np.array([4, 0])).tolist() == [0]


def test_mean_sd_pooling_needs_three_units_with_a_value():
    pooled = tabular.pool(X, UNITS, level="participant", pool="mean_sd")
    assert list(pooled.X.columns) == ["x", "y", "x__pooled_sd", "y__pooled_sd"]
    # a's x over three units with a value: the SD with ddof 1.
    assert pooled.X.loc[1, "x__pooled_sd"] == pytest.approx(np.std([2.0, 4.0, 9.0], ddof=1))
    assert pooled.X.loc[1, "y__pooled_sd"] == pytest.approx(np.std([1.0, 1.0, 5.0, 7.0], ddof=1))
    # b holds two units: no pooled SD of anything, and the mask says so.
    assert pooled.X.loc[0, ["x__pooled_sd", "y__pooled_sd"]].isna().all()
    assert pooled.missing.loc[0, ["x__pooled_sd", "y__pooled_sd"]].all()
    assert tabular.POOLED_SD_MIN_UNITS == 3


def test_session_level_pools_each_session_and_the_report_counts_them():
    pooled = tabular.pool(X, UNITS, level="session", pool="mean")
    assert list(zip(pooled.keys["participant_id"], pooled.keys["session_id"])) == [
        ("b", "s1"), ("a", "s1"), ("a", "s2")]
    np.testing.assert_allclose(pooled.X["x"], [2.0, 3.0, 9.0])
    report = tabular.pooling_report(pooled)
    assert report["n_keys"] == 3 and report["units_per_key"] == {"median": 2.0, "min": 2, "max": 2}
    assert report["imputed_share"] == {"x": 0.0, "y": pytest.approx(1 / 3)}
    assert report["any_imputed_share"] == pytest.approx(1 / 3)
    assert tabular.pooling_report(pooled, np.array([1, 2]))["imputed_share"]["y"] == 0.0
    with pytest.raises(ValueError, match="pool must be one of"):
        tabular.pool(X, UNITS, level="session", pool="median")
    with pytest.raises(ValueError, match="one row per unit"):
        tabular.pool(X.iloc[:3], UNITS, level="session", pool="mean")


def _keys(n: int, prefix: str = "p") -> pd.DataFrame:
    return pd.DataFrame({"participant_id": pd.array([f"{prefix}{i:03d}" for i in range(n)], dtype="string"),
                         "window_start": pd.Timestamp("2031-01-01"), "window_end": pd.Timestamp("2031-02-01")})


def _blobs(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centre = np.where(np.arange(n) % 2 == 0, 0.0, 6.0)
    return pd.DataFrame({"u": centre + rng.normal(size=n), "v": -centre + rng.normal(size=n)})


@pytest.mark.parametrize("key,params", [("kmeans", {}), ("gaussian_mixture", {"covariance_type": "diag"}),
                                        ("dummy_cluster", {})])
def test_the_outputs_are_named_from_n_clusters_and_hold_one_assignment_per_key(key, params):
    model = registry.MODELS.build(key, n_clusters=3, **params)
    assert model.outputs() == ["assignment", "cluster_0", "cluster_1", "cluster_2"] == schema.clustering_outputs(3)
    data, keys = _blobs(), _keys(40)
    model.fit(data, seed=0, keys=keys, round_key="round-a")
    out = model.predict(data, keys=keys)
    assert out.shape == (40, 4)
    assignment = out[:, 0]
    assert set(np.unique(assignment)) <= {0.0, 1.0, 2.0}
    # The assignment is the highest-scoring cluster (k-means: nearest centre; mixture: largest posterior).
    np.testing.assert_array_equal(assignment, np.argmax(out[:, 1:], axis=1))


def test_a_clustering_fit_refuses_a_target_and_weights():
    model = tabular_models.kmeans(n_clusters=2)
    with pytest.raises(ValueError, match="reads no labels"):
        model.fit(_blobs(), np.zeros(40), seed=0)
    with pytest.raises(ValueError, match="no sample weights"):
        model.fit(_blobs(), sample_weight=np.ones(40), seed=0)


def test_the_imputer_and_scaler_are_fitted_on_the_fit_keys_alone():
    fit = _blobs(30, seed=1)
    fit.loc[[0, 3], "u"] = np.nan
    scored = _blobs(30, seed=2) * 10 + 100  # far away: had it been seen, the statistics would move
    model = tabular_models.kmeans(n_clusters=2)
    model.fit(fit, seed=0)
    imputer, scaler = model._estimator[0], model._estimator[1]
    np.testing.assert_allclose(imputer.statistics_, np.nanmedian(fit.to_numpy(), axis=0))
    filled = fit.fillna(fit.median())
    np.testing.assert_allclose(scaler.mean_, filled.mean().to_numpy())
    np.testing.assert_allclose(scaler.scale_, filled.std(ddof=0).to_numpy())
    model.predict(scored)
    np.testing.assert_allclose(imputer.statistics_, np.nanmedian(fit.to_numpy(), axis=0))
    # No missing-value indicator column: the pipeline's input is the pooled columns alone.
    assert model.standardised(fit).shape == (30, 2)


def test_kmeans_scores_are_minus_the_squared_distance_to_each_centre():
    data = _blobs()
    model = tabular_models.kmeans(n_clusters=2)
    model.fit(data, seed=0)
    Z = model.standardised(data)
    centres = model._estimator[-1].cluster_centers_
    expected = -((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_allclose(model.predict(data)[:, 1:], expected, rtol=1e-9, atol=1e-9)


def test_the_label_free_criteria_equal_scikit_learns_in_the_standardised_space():
    from sklearn import metrics as skmetrics

    data = _blobs()
    model = tabular_models.gaussian_mixture(n_clusters=2)
    model.fit(data.iloc[:30], seed=0)
    held = data.iloc[30:]
    reported = model.report_selection(held)
    Z = model.standardised(held)
    labels = model.predict(held)[:, 0].astype(int)
    assert reported["silhouette"] == pytest.approx(skmetrics.silhouette_score(Z, labels))
    assert reported["davies_bouldin"] == pytest.approx(skmetrics.davies_bouldin_score(Z, labels))
    assert reported["calinski_harabasz"] == pytest.approx(skmetrics.calinski_harabasz_score(Z, labels))
    assert reported["log_likelihood"] == pytest.approx(model._estimator[-1].score(Z))
    assert set(reported) == set(tabular_models.LABEL_FREE_CRITERIA)
    assert "log_likelihood" not in tabular_models.kmeans(n_clusters=2).fit(data, seed=0).report_selection(data)
    # The floor reads no column, so it reports no criterion.
    floor = tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=0, round_key="r")
    assert floor.report_selection(data, keys=_keys(40)) == {}
    # One cluster among the keys: undefined, recorded as None, never a number.
    assert model.report_selection(held.iloc[:1].copy())["silhouette"] is None
    assert tabular_models.LABEL_FREE_CRITERIA == clustering_metrics.LABEL_FREE


def test_the_floor_draws_per_key_and_round_and_not_in_id_order():
    keys = _keys(200)
    data = pd.DataFrame(index=range(200))
    one = tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=0, round_key="single_split-round")
    other = tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=0, round_key="nested_cv-round-0")
    a, b = one.predict(data, keys=keys)[:, 0], other.predict(data, keys=keys)[:, 0]
    assert (a != b).mean() > 0.3  # two rounds of one seed draw differently
    again = tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=0, round_key="single_split-round")
    np.testing.assert_array_equal(again.predict(data, keys=keys)[:, 0], a)  # and reproducibly
    reseeded = tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=1, round_key="single_split-round")
    assert (reseeded.predict(data, keys=keys)[:, 0] != a).mean() > 0.3
    # Not sorted id order: the draw is no run of one cluster then the other, and roughly uniform.
    assert 0.35 < a.mean() < 0.65
    assert np.sum(np.diff(a) != 0) > 50
    # The same key keeps its draw whatever else is drawn beside it.
    np.testing.assert_array_equal(one.predict(data.iloc[50:60], keys=keys.iloc[50:60])[:, 0], a[50:60])
    with pytest.raises(ValueError, match="round_key"):
        tabular_models.dummy_cluster(n_clusters=2).fit(data, seed=0)


def test_ward_assigns_the_keys_it_was_fitted_on_and_no_other():
    data, keys = _blobs(), _keys(40)
    model = tabular_models.ward(n_clusters=2)
    assert model.outputs() == ["assignment"] and not model.has_scores and not model.assigns_new
    model.fit(data, seed=0, keys=keys)
    out = model.predict(data, keys=keys)
    assert out.shape == (40, 1)
    from sklearn.cluster import AgglomerativeClustering

    expected = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(model.standardised(data))
    np.testing.assert_array_equal(out[:, 0], expected)
    with pytest.raises(ValueError, match="no other"):
        model.predict(data, keys=_keys(40, prefix="q"))


def test_the_registry_declares_the_four_models_label_free_key_level_and_clustering_only():
    for key in ("dummy_cluster", "kmeans", "gaussian_mixture", "ward"):
        spec = registry.MODELS.get(key).spec
        assert not spec.needs_labels and spec.level == "key" and spec.task_kinds == ("clustering",)
        assert not spec.accepts_weights and spec.output_kind == "assignment" and spec.input_kind == "table"
        assert key in registry.rung_keys(schema.CLUSTERING)
        assert key not in registry.supervised_keys()
    assert "key" in registry.MODEL_LEVELS
    assert registry.CLUSTERING_TASK_KINDS == (schema.CLUSTERING,)
    for key in ("dummy_cluster", "kmeans", "gaussian_mixture", "ward"):
        model = registry.MODELS.build(key, n_clusters=2)
        assert (key in registry.UNSCORED_MODELS) == (not model.has_scores)
        assert (key in registry.FIT_ONLY_MODELS) == (not model.assigns_new)
    listed = registry.describe_models()
    for key in ("dummy_cluster", "kmeans", "gaussian_mixture", "ward"):
        assert listed[key]["level"] == "key" and not listed[key]["needs_labels"]
        assert listed[key]["task_kinds"] == ["clustering"] or tuple(listed[key]["task_kinds"]) == ("clustering",)


@pytest.mark.parametrize("params,match", [({"n_clusters": 1}, "n_clusters"), ({}, "n_clusters"),
                                          ({"n_clusters": 2, "covariance_type": "spherical"}, "covariance_type")])
def test_the_domains_refuse_a_setting_outside_them(params, match):
    import pydantic

    from riseup.models import domains

    assert registry.MODELS.get("gaussian_mixture").spec.params_model is domains.GaussianMixture
    with pytest.raises(pydantic.ValidationError, match=match):
        domains.GaussianMixture.model_validate(params)
