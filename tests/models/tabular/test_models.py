"""The table models (``models/tabular/models.py``): one interface, built from the registry.

Every model is fitted on a small in-memory table with a planted signal, so a
working model must find it; the floor must not.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import typing as t

import numpy as np
import pandas as pd
import pytest

from riseup.models import registry

pytest.importorskip("sklearn")


def _table(n=400, seed=0, n_classes=2):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    X = pd.DataFrame({"signal": y + rng.normal(0, 0.5, size=n), "noise": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "noise"] = np.nan  # missing values, as a feature store gives them
    return X, y


def _keys(n, *, people=40):
    """The unit keys of ``n`` invented weekly units, spread over ``people`` people (``models.schema.UNIT_KEY``)."""
    starts = pd.Timestamp("2031-01-06") + pd.to_timedelta(7 * (np.arange(n) // people), "D")
    return pd.DataFrame({"participant_id": pd.array([f"tm{i % people:03d}" for i in range(n)], dtype="string"),
                         "window_start": starts, "window_end": starts + pd.Timedelta(7, "D")})


def _auc(y, score):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(y, score)


def _in_a_fresh_process(code: str) -> None:
    """Run ``code`` where torch was never loaded: on macOS XGBoost crashes beside a
    torch that has run threaded work (``models/openmp.guard_second_runtime``), and
    this test session loads torch first (``tests/conftest.py``)."""
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                            timeout=300, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("key", ["logreg", "random_forest", "hgb"])
def test_every_fitted_model_finds_a_planted_signal(key):
    X, y = _table()
    model = registry.MODELS.build(key)
    model.fit(X, y, np.ones(len(y)), n_classes=2, seed=0)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert _auc(y, proba[:, 1]) > 0.9
    assert model.output_kind == "probability" and model.accepts_weights


def test_the_floor_is_random_seeded_and_reads_nothing():
    """One fixed score per unit and seed, whatever the columns."""
    X, y = _table()
    keys = _keys(len(X))
    a = registry.MODELS.build("dummy_random").fit(X, y, n_classes=2, seed=3).predict_proba(X, keys=keys)
    b = registry.MODELS.build("dummy_random").fit(X.iloc[:, :0], y, n_classes=2, seed=3).predict_proba(X, keys=keys)
    c = registry.MODELS.build("dummy_random").fit(X, y, n_classes=2, seed=4).predict_proba(X, keys=keys)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert 0.35 < _auc(y, a[:, 1]) < 0.65
    assert np.array_equal(a[:, 1], 1.0 - a[:, 0]) and ((a > 0) & (a < 1)).all()


def test_the_floor_scores_a_unit_the_same_in_any_order_round_or_part():
    """A unit's score is a function of the seed and the unit alone: the rows' order, which other units are scored
    beside it (another round's or part's) and the rows it was fitted on change nothing."""
    X, y = _table()
    keys = _keys(len(X))
    whole = registry.MODELS.build("dummy_random").fit(X, y, n_classes=2, seed=0).predict_proba(X, keys=keys)
    order = np.random.default_rng(5).permutation(len(X))
    shuffled = registry.MODELS.build("dummy_random").fit(X.iloc[:50], y[:50], n_classes=2, seed=0).predict_proba(
        X.iloc[order], keys=keys.iloc[order])
    assert np.array_equal(shuffled, whole[order])
    part = registry.MODELS.build("dummy_random").fit(X, y, n_classes=2, seed=0).predict_proba(
        X.iloc[300:], keys=keys.iloc[300:].reset_index(drop=True))
    assert np.array_equal(part, whole[300:])


def test_the_floor_refuses_rows_without_their_units_key():
    X, y = _table()
    model = registry.MODELS.build("dummy_random").fit(X, y, n_classes=2, seed=0)
    with pytest.raises(ValueError, match="without their units' key"):
        model.predict_proba(X)
    with pytest.raises(ValueError, match="without their units' key"):
        model.predict(X)
    with pytest.raises(ValueError, match="unit key"):
        model.predict_proba(X, keys=_keys(len(X)).iloc[:10])
    with pytest.raises(ValueError, match="lack"):
        model.predict_proba(X, keys=_keys(len(X)).drop(columns="window_end"))
    with pytest.raises(ValueError, match="draw"):
        registry.MODELS.build("dummy_random", draw="row")


def test_the_floors_draw_rule_is_recorded_so_its_rounds_are_its_own():
    """The rule is a resolved parameter (hashed at the setting level), with one value, so nothing to search."""
    from riseup.models import domains, fit
    from riseup.models.tabular import models as table_models

    assert fit.resolve_params("dummy_random", {}) == {"draw": "unit"}
    assert registry.MODELS.build("dummy_random").params == {"draw": "unit"}
    declared = registry.MODELS.get("dummy_random").spec.params_model
    assert t.get_args(declared.model_fields["draw"].annotation) == table_models.DRAWS
    assert domains.fixed(declared, "draw") and not domains.fixed(domains.HGB, "max_iter")
    assert registry.search_refusal("dummy_random") == "model 'dummy_random' has nothing to search"


def test_no_chance_floor_is_searched_even_with_a_setting_to_vary():
    """A floor reads no input, so its settings differ only in the random draw they make: a search would keep the draw
    that scored best on the selection data by chance. The clustering floor's number of clusters has a domain of many
    values, and is still written in ``params``, never searched; the learners list says ``no``."""
    from riseup.models import domains

    assert not domains.fixed(registry.MODELS.get("dummy_cluster").spec.params_model, "n_clusters")
    for key in registry.NO_INPUT_MODELS:
        refusal = registry.search_refusal(key)
        assert refusal is not None and refusal.startswith(f"model {key!r}"), key
        assert not registry.describe_models()[key]["searches"], key
    assert "chance floor" in registry.search_refusal("dummy_cluster")
    assert "write its settings in params" in registry.search_refusal("dummy_cluster").lower()


def test_the_multiclass_floor_is_a_flat_dirichlet_draw_per_unit():
    """Class k scores -log(u_k), normalised: each class's share averages 1/K, and the scores sum to 1."""
    from riseup.models.tabular import models as table_models

    n = 6000
    X, y = pd.DataFrame(index=range(n)), np.arange(n) % 3
    keys = _keys(n, people=300)
    proba = registry.MODELS.build("dummy_random").fit(X, y, n_classes=3, seed=1).predict_proba(X, keys=keys)
    assert np.allclose(proba.sum(axis=1), 1.0) and np.allclose(proba.mean(axis=0), 1 / 3, atol=0.02)
    spread = -np.log(table_models.unit_uniforms(keys, seed=1, class_index=2))
    total = sum(-np.log(table_models.unit_uniforms(keys, seed=1, class_index=k)) for k in range(3))
    assert np.allclose(proba[:, 2], spread / total, rtol=0, atol=1e-15)


def test_the_base_rate_scores_everyone_the_weighted_share_it_was_fitted_on():
    """With per-person weights, the share of cases among the people; it ranks no one."""
    X, y = _table()
    empty = X.iloc[:, :0]
    model = registry.MODELS.build("dummy_prior").fit(empty, y, n_classes=2, seed=0)
    proba = model.predict_proba(empty.iloc[:7])
    assert proba.shape == (7, 2) and np.allclose(proba[:, 1], y.mean()) and np.allclose(proba.sum(axis=1), 1.0)
    weights = np.where(y == 1, 3.0, 1.0)
    weighted = registry.MODELS.build("dummy_prior").fit(empty, y, weights, n_classes=2, seed=0)
    share = 3 * y.sum() / (3 * y.sum() + (len(y) - y.sum()))
    assert np.allclose(weighted.predict_proba(empty)[:, 1], share)
    assert _auc(y, model.predict_proba(empty)[:, 1]) == 0.5
    # The regression floors are on the list too: a closed list, extended when a floor is added.
    # The clustering floor reads no column either.
    assert registry.NO_INPUT_MODELS == ("dummy_random", "dummy_prior", "dummy_mean", "dummy_median", "dummy_cluster")
    assert registry.MODELS.get("dummy_prior").params == ()


def test_a_multiclass_task_gets_one_column_per_class():
    X, y = _table(n_classes=3)
    for key in ("dummy_random", "dummy_prior", "hgb"):
        proba = registry.MODELS.build(key).fit(X, y, n_classes=3, seed=0).predict_proba(X, keys=_keys(len(X)))
        assert proba.shape == (len(X), 3) and np.allclose(proba.sum(axis=1), 1.0)


def test_a_class_absent_from_the_fit_is_refused():
    X, y = _table()
    with pytest.raises(ValueError, match="every class must be present"):
        registry.MODELS.build("hgb").fit(X, np.zeros_like(y), n_classes=2, seed=0)


def test_early_stopping_needs_a_tuning_fold_and_chooses_on_it():
    """Early stopping only on a tuning fold, never on rows held out at random."""
    X, y = _table()
    model = registry.MODELS.build("hgb", early_stopping=True, max_iter=200)
    assert model.uses_tuning_fold
    with pytest.raises(ValueError, match="tuning fold"):
        model.fit(X, y, n_classes=2, seed=0)
    X_t, y_t = _table(seed=1)
    model.fit(X, y, np.ones(len(y)), X_tune=X_t, y_tune=y_t, w_tune=np.ones(len(y_t)), n_classes=2, seed=0)
    assert 0 < model.chosen()["n_iter"] < 200
    assert not registry.MODELS.build("hgb").uses_tuning_fold  # off by default, max_iter fixed


def test_xgboost_finds_a_planted_signal_and_stops_early_on_the_tuning_fold():
    pytest.importorskip("xgboost")
    _in_a_fresh_process("""
        import numpy as np, pandas as pd
        from sklearn.metrics import roc_auc_score
        from riseup.models import registry

        def table(seed):
            rng = np.random.default_rng(seed)
            y = rng.integers(0, 2, size=400)
            X = pd.DataFrame({"signal": y + rng.normal(0, 0.5, size=400), "noise": rng.normal(size=400)})
            X.loc[rng.random(400) < 0.1, "noise"] = np.nan
            return X, y

        X, y = table(0)
        Xt, yt = table(1)
        model = registry.MODELS.build("xgboost")
        assert not model.uses_tuning_fold
        proba = model.fit(X, y, np.ones(len(y)), n_classes=2, seed=0).predict_proba(X)
        assert proba.shape == (400, 2) and roc_auc_score(y, proba[:, 1]) > 0.9
        stopped = registry.MODELS.build("xgboost", early_stopping_rounds=5, n_estimators=300)
        try:
            stopped.fit(X, y, n_classes=2, seed=0)
            raise SystemExit("no tuning fold was refused")
        except ValueError:
            pass
        stopped.fit(X, y, X_tune=Xt, y_tune=yt, w_tune=np.ones(400), n_classes=2, seed=0)
        assert stopped.chosen()["best_iteration"] < 299
    """)


def test_hgb_ignores_a_tuning_fold_it_does_not_use():
    X, y = _table()
    a = registry.MODELS.build("hgb").fit(X, y, n_classes=2, seed=0).predict_proba(X)
    b = registry.MODELS.build("hgb").fit(X, y, X_tune=X, y_tune=y, n_classes=2, seed=0).predict_proba(X)
    assert np.array_equal(a, b)


def test_weights_change_the_fit():
    X, y = _table()
    w = np.where(np.arange(len(y)) % 2 == 0, 5.0, 0.2)
    a = registry.MODELS.build("logreg").fit(X, y, n_classes=2, seed=0).predict_proba(X)
    b = registry.MODELS.build("logreg").fit(X, y, w, n_classes=2, seed=0).predict_proba(X)
    assert not np.allclose(a, b)


def test_any_sklearn_classifier_by_path_with_its_output_kind_and_weights_read_from_it():
    X, y = _table()
    svc = registry.MODELS.build("sklearn", estimator="sklearn.svm.LinearSVC", scale=True)
    assert svc.output_kind == "score" and svc.accepts_weights
    scores = svc.fit(X, y, np.ones(len(y)), n_classes=2, seed=0).predict_proba(X)
    assert _auc(y, scores[:, 1]) > 0.9
    knn = registry.MODELS.build("sklearn", estimator="sklearn.neighbors.KNeighborsClassifier")
    assert knn.output_kind == "probability" and not knn.accepts_weights
    with pytest.raises(ValueError, match="takes no sample weights"):
        knn.fit(X, y, np.ones(len(y)), n_classes=2, seed=0)


# --- CalibratedClassifierCV: its folds grouped by person ---------------------------------------------

_CALIBRATED = "sklearn.calibration.CalibratedClassifierCV"


def _people_table(n_people=30, per_person=6, seed=0):
    """``per_person`` rows for each of ``n_people`` invented people, each person holding one class, as a
    participant-level task gives them."""
    rng = np.random.default_rng(seed)
    person_class = np.arange(n_people) % 2
    groups = np.repeat([f"p{i:02d}" for i in range(n_people)], per_person)
    y = np.repeat(person_class, per_person)
    X = pd.DataFrame({"signal": y + rng.normal(0, 0.8, size=len(y)), "noise": rng.normal(size=len(y))})
    return X, y, groups


@pytest.mark.parametrize("cv", [None, 3])
def test_calibrated_classifier_folds_never_split_a_person(monkeypatch, cv):
    """Every fold the calibration map is fitted on holds each person's rows in one part, stratified by class: the
    map never sees a window of a person its base estimator was fitted on. The folds reach scikit-learn as the
    precomputed splits its ``cv`` documents; the estimator then keeps the ``cv`` it was built with."""
    from sklearn.calibration import CalibratedClassifierCV

    from riseup.models.tabular import models as table_models

    X, y, groups = _people_table()
    seen: list = []
    fit = CalibratedClassifierCV.fit

    def recording(self, *args, **kwargs):
        seen.append(self.cv)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(CalibratedClassifierCV, "fit", recording)
    params = {} if cv is None else {"cv": cv}
    model = registry.MODELS.build("sklearn", estimator=_CALIBRATED, estimator_params=params)
    model.fit(X, y, n_classes=2, seed=0, groups=groups)
    (folds,) = seen
    assert len(folds) == (cv or table_models.CALIBRATION_FOLDS)
    for train, held_out in folds:
        assert not set(groups[train]) & set(groups[held_out])
        assert sorted(np.concatenate([train, held_out]).tolist()) == list(range(len(y)))
        assert set(y[train]) == set(y[held_out]) == {0, 1}
    assert sorted(np.concatenate([h for _, h in folds]).tolist()) == list(range(len(y)))
    calibrated = model._estimator.named_steps["classifier"]
    assert calibrated.cv == cv and len(calibrated.calibrated_classifiers_) == len(folds)
    assert _auc(y, model.predict_proba(X)[:, 1]) > 0.7


def test_calibrated_classifier_is_refused_without_a_person_per_row():
    X, y, _ = _people_table()
    model = registry.MODELS.build("sklearn", estimator=_CALIBRATED)
    with pytest.raises(ValueError, match="groups by person, and this fit was given no person for each row"):
        model.fit(X, y, n_classes=2, seed=0)
    # Every other model ignores groups, and needs none.
    registry.MODELS.build("logreg").fit(X, y, n_classes=2, seed=0)


@pytest.mark.parametrize("n_people, cv, words", [
    (4, None, "the fit holds 4 people for 5 folds"),
    (7, 5, "holds no person of class index"),
])
def test_calibrated_classifier_folds_that_cannot_divide_the_people_are_refused(n_people, cv, words):
    """Fewer people than folds, or a fold left without a class (scikit-learn refuses its own folds for fewer rows of
    a class than folds): refused, naming a smaller cv."""
    X, y, groups = _people_table(n_people=n_people)
    params = {} if cv is None else {"cv": cv}
    model = registry.MODELS.build("sklearn", estimator=_CALIBRATED, estimator_params=params)
    with pytest.raises(ValueError, match=words):
        model.fit(X, y, n_classes=2, seed=0, groups=groups)


@pytest.mark.parametrize("params, folds", [({}, 5), ({"cv": 3}, 3)])
def test_a_calibrated_classifier_says_how_many_folds_it_fits_on_and_every_other_model_none(monkeypatch, params, folds):
    """The count an experiment's plan checks the fits' people against is the count the fit gives its folds."""
    model = registry.MODELS.build("sklearn", estimator=_CALIBRATED, estimator_params=params)
    assert model.calibration_folds() == folds
    from riseup.models.tabular import models as table_models

    given: list[int] = []
    real = table_models.grouped_calibration_folds
    monkeypatch.setattr(table_models, "grouped_calibration_folds",
                        lambda y, groups, n_splits: given.append(n_splits) or real(y, groups, n_splits))
    X, y, groups = _people_table()
    model.fit(X, y, n_classes=2, seed=0, groups=groups)
    assert given == [folds]
    for key, kwargs in (("logreg", {}), ("dummy_prior", {}), ("kmeans", {"n_clusters": 2}),
                        ("sklearn", {"estimator": "sklearn.svm.SVC"})):
        assert registry.MODELS.build(key, **kwargs).calibration_folds() is None


@pytest.mark.parametrize("cv", [1, 0, "prefit", True, 2.5])
def test_calibrated_classifiers_cv_is_a_count_of_folds_only(cv):
    with pytest.raises(ValueError, match="folds grouped by person.*a whole number of 2 or more"):
        registry.MODELS.build("sklearn", estimator=_CALIBRATED, estimator_params={"cv": cv})


@pytest.mark.parametrize("path, message", [
    ("os.system", "scikit-learn class path"),
    ("sklearn.linear_model.LinearRegression", "not a classifier"),
    ("sklearn.svm.NoSuchThing", "no scikit-learn class"),
])
def test_a_path_that_is_not_a_scikit_learn_classifier_is_refused(path, message):
    with pytest.raises(ValueError, match=message):
        registry.MODELS.build("sklearn", estimator=path)


def test_logregs_max_iter_gives_the_reason_that_was_checked():
    """1000 so that the solver is not cut short at scikit-learn's 100, where it warns of no convergence; nothing
    measured that 100 often stops too soon on standardised features, so the docstring no longer says so."""
    from riseup.models.tabular import models as table_models

    said = " ".join(table_models.logreg.__doc__.split())
    assert "often stops before convergence" not in said
    assert "so that the solver is not cut short at 100, where scikit-learn warns it has not converged" in said
    assert table_models.logreg().params["max_iter"] == 1000
