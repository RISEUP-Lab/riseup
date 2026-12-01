"""The domain part of the gate, ``search.check_domains``.

Each registered model declares its parameters as a Pydantic model (types,
bounds, choices, nullability; ``test_param_models.py``), and the gate reads
their domains from it. It refuses, with the reason: a name the model does not
take, dotted names included; a value or a range end outside the domain; a
distribution of the wrong kind (``int_uniform`` on a float, a float range on an
int); a log scale not above 0; a fixed ``params`` value outside its domain; an
early-stopping switch in the space. Unrefused, ``max_depth: -3`` would fail hours
into a run; the gate refuses it before anything is fitted.

Not here (``test_gate.py``): the gate's task-kind and metric checks, and
scikit-learn's own validation of the generic ``sklearn`` rung's
``estimator_params``. The ``sklearn`` cases below use
values scikit-learn's ``SVC`` accepts.

**The domains tested are the parameters' own constraints**, as the builder's
library states them (scikit-learn's ``_parameter_constraints``, XGBoost's
documented ranges, torch's checks on dropout, sizes and AdamW): a value tested
as outside a domain is one the library refuses or that has no meaning (a
forest of no trees, a batch of none); values tested as inside are the
libraries' defaults and common search ranges.
"""

from __future__ import annotations

import re

import pytest

from riseup.models import search

SVC = {"estimator": "sklearn.svm.SVC"}
#: An array model's fit budget, required in its params today (``fit.ARRAY_FIT_SETTINGS``).
ARRAY = {"max_epochs": 3}


def _search(parameters: dict, *, one_of: list | None = None, method: str = "random"):
    """A search that loads: the domain refusals below are the gate's, not the loader's."""
    block: dict = {"method": method, "seed": 0, "parameters": parameters}
    if method != "grid":
        block["n_trials"] = 5
    if one_of is not None:
        block["one_of"] = one_of
    return search.load_search(block)


def _uniform(low, high):
    return {"distribution": "uniform", "min": low, "max": high}


def _log(low, high):
    return {"distribution": "log_uniform_values", "min": low, "max": high}


def _int(low, high):
    return {"distribution": "int_uniform", "min": low, "max": high}


def _qlog(low, high):
    return {"distribution": "q_log_uniform_values", "min": low, "max": high, "q": 1}


def _values(*values):
    return {"values": list(values)}


def _refused_by_domains(model: str, parameters: dict, name: str, *, params: dict | None = None,
                        one_of: list | None = None) -> None:
    loaded = _search(parameters, one_of=one_of)
    with pytest.raises(ValueError, match=re.escape(name)):
        search.check_domains(loaded, model=model, params=params or {})


# --- what passes ----------------------------------------------------------------------------


@pytest.mark.parametrize("model, parameters, params, one_of", [
    ("sklearn",
     {"estimator_params.C": _log(0.001, 100)},
     SVC,
     [{"estimator_params.kernel": {"value": "linear"}},
      {"estimator_params.kernel": {"value": "rbf"}, "estimator_params.gamma": _log(0.0001, 1)}]),
    ("hgb",
     {"learning_rate": _log(0.01, 0.3), "max_iter": _int(50, 300), "max_leaf_nodes": _qlog(8, 64),
      "max_depth": _values(None, 3, 6), "l2_regularization": _uniform(0, 1), "min_samples_leaf": _values(5, 20)},
     {}, None),
    ("hgb", {"learning_rate": _values(0.1, 1)}, {"max_iter": 50, "early_stopping": True}, None),
    ("hgb", {"max_iter": {"value": 100}, "max_depth": {"value": None}}, {}, None),
    ("logreg", {"C": _log(0.001, 100)}, {"max_iter": 500}, None),
    ("random_forest",
     {"max_features": _values("sqrt", "log2", 0.5), "max_depth": _values(None, 4, 12),
      "n_estimators": _int(50, 300), "min_samples_leaf": _int(1, 50)},
     {}, None),
    ("xgboost",
     {"subsample": _uniform(0.5, 1), "colsample_bytree": _uniform(0.5, 1.0), "max_depth": _int(2, 8),
      "learning_rate": _log(0.01, 0.3), "reg_lambda": _log(0.1, 10), "min_child_weight": _uniform(0.5, 5)},
     {}, None),
    ("mlp",
     {"dropout": _uniform(0, 0.5), "hidden_dim": _values(32, 64), "lr": _log(1e-4, 1e-2),
      "batch_size": _values(16, 32), "weight_decay": _log(1e-4, 1e-1)},
     ARRAY, None),
    ("transformer", {"patch_len": _values(None, 4), "n_heads": _values(2, 4)}, ARRAY, None),
    ("hgb", {"max_iter": _values(50, 100)}, {}, [{"max_depth": {"value": 3}}, {"max_depth": {"value": None}}]),
], ids=["sklearn-spec-example", "hgb-every-form", "hgb-switch-fixed", "hgb-constants", "logreg", "random_forest",
        "xgboost", "mlp", "transformer-nullable", "hgb-one_of"])
def test_a_search_inside_every_domain_passes(model, parameters, params, one_of):
    loaded = _search(parameters, one_of=one_of)
    assert search.check_domains(loaded, model=model, params=params) is None


def test_params_may_be_left_out():
    assert search.check_domains(_search({"C": _log(0.01, 10)}), model="logreg") is None


def test_a_grid_is_checked_like_any_search():
    loaded = _search({"max_depth": _values(None, 3, 6), "learning_rate": _values(0.05, 0.1)}, method="grid")
    assert search.check_domains(loaded, model="hgb", params={}) is None


# --- names: a name the model does not take, dotted names included -------------------------------


@pytest.mark.parametrize("model, parameters, name, params", [
    ("hgb", {"depth": _values(1, 2)}, "depth", {}),
    ("hgb", {"optimiser.lr": _log(1e-4, 1e-2)}, "optimiser.lr", {}),
    ("logreg", {"estimator_params.C": _log(0.01, 10)}, "estimator_params.C", {}),
    ("logreg", {"C.inner": _values(1.0)}, "C.inner", {}),
    ("hgb", {"max_depth.x": _values(1)}, "max_depth.x", {}),
    ("sklearn", {"scale.x": _values(1)}, "scale.x", SVC),
    ("dummy_prior", {"max_iter": _values(10, 20)}, "max_iter", {}),
    ("dummy_random", {"max_iter": _values(10, 20)}, "max_iter", {}),
], ids=["unknown", "optimiser-on-a-table-model", "estimator_params-on-logreg", "dotted-into-a-number",
        "dotted-into-hgb", "dotted-into-a-bool", "no-parameters-prior", "no-parameters-random"])
def test_a_name_the_model_does_not_take_is_refused_naming_it(model, parameters, name, params):
    _refused_by_domains(model, parameters, name, params=params)


def test_a_name_inside_an_alternative_is_checked_too():
    _refused_by_domains("hgb", {"learning_rate": _log(0.01, 0.3)}, "depth",
                        one_of=[{"max_iter": {"value": 50}}, {"depth": {"value": 3}}])


# --- early-stopping switches: set in params, never searched -----------------------------------------


@pytest.mark.parametrize("model, name, spec", [
    ("hgb", "early_stopping", _values(True, False)),
    ("xgboost", "early_stopping_rounds", _values(10, 20)),
])
def test_an_early_stopping_switch_in_the_space_is_refused(model, name, spec):
    """Whether a round chooses an iteration count must not vary from trial to trial."""
    _refused_by_domains(model, {name: spec}, name)


def test_a_switch_inside_an_alternative_is_refused():
    _refused_by_domains("hgb", {"learning_rate": _log(0.01, 0.3)}, "early_stopping",
                        one_of=[{"max_iter": {"value": 50}}, {"early_stopping": {"value": True}}])


# --- values and range ends outside the domain ----------------------------------------------------


@pytest.mark.parametrize("model, name, spec", [
    ("hgb", "max_depth", _values(-3, 3)),
    ("hgb", "max_depth", {"value": -3}),
    ("hgb", "max_depth", _int(-3, 5)),
    ("hgb", "learning_rate", _uniform(-0.1, 0.3)),
    ("hgb", "learning_rate", _values(None)),
    ("hgb", "learning_rate", _values("fast")),
    ("hgb", "max_iter", _values(0, 100)),
    ("hgb", "max_iter", _values(2.5)),
    ("hgb", "max_leaf_nodes", _values(0)),
    ("hgb", "min_samples_leaf", _values(0)),
    ("hgb", "l2_regularization", _values(-1.0)),
    ("logreg", "C", _values(-1.0)),
    ("logreg", "C", _values(0.0)),
    ("random_forest", "n_estimators", _values(0)),
    ("random_forest", "min_samples_leaf", _int(0, 10)),
    ("random_forest", "max_features", _values("cube")),
    ("xgboost", "subsample", _values(1.5)),
    ("xgboost", "subsample", _uniform(0.5, 1.5)),
    ("xgboost", "max_depth", _values(-1)),
    ("xgboost", "max_depth", _values(None)),
    ("xgboost", "learning_rate", _values(-0.1)),
], ids=["hgb-max_depth-values", "hgb-max_depth-value", "hgb-max_depth-range", "hgb-lr-range", "hgb-lr-null",
        "hgb-lr-str", "hgb-max_iter-0", "hgb-max_iter-fraction", "hgb-max_leaf_nodes-0", "hgb-min_samples_leaf-0",
        "hgb-l2-negative", "logreg-C-negative", "logreg-C-0", "rf-n_estimators-0", "rf-min_samples_leaf-range",
        "rf-max_features-choice", "xgb-subsample-value", "xgb-subsample-range", "xgb-max_depth-negative",
        "xgb-max_depth-null", "xgb-lr-negative"])
def test_a_table_models_value_or_range_end_outside_its_domain_is_refused(model, name, spec):
    pattern = r"\bC\b" if name == "C" else re.escape(name)
    loaded = _search({name: spec})
    with pytest.raises(ValueError, match=pattern):
        search.check_domains(loaded, model=model, params={})


@pytest.mark.parametrize("model, name, spec", [
    ("mlp", "dropout", _values(1.5)),
    ("mlp", "dropout", _values(-0.1)),
    ("mlp", "dropout", _uniform(0.2, 1.2)),
    ("mlp", "batch_size", _values(0)),
    ("mlp", "hidden_dim", _values(0)),
    ("mlp", "lr", _values(-0.001)),
    ("mlp", "weight_decay", _values(-0.01)),
    ("transformer", "n_heads", _values(0)),
    ("cnn", "kernel_size", _values(0)),
], ids=["dropout-above-1", "dropout-negative", "dropout-range", "batch_size-0", "hidden_dim-0", "lr-negative",
        "weight_decay-negative", "n_heads-0", "kernel_size-0"])
def test_an_array_models_value_or_range_end_outside_its_domain_is_refused(model, name, spec):
    _refused_by_domains(model, {name: spec}, name, params=ARRAY)


def test_a_value_outside_the_domain_inside_an_alternative_is_refused():
    _refused_by_domains("hgb", {"learning_rate": _log(0.01, 0.3)}, "max_depth",
                        one_of=[{"max_depth": {"value": 3}}, {"max_depth": {"value": -3}}])


# --- a distribution of the wrong kind ------------------------------------------------------------


@pytest.mark.parametrize("model, name, spec, params", [
    ("hgb", "learning_rate", _int(1, 2), {}),
    ("hgb", "l2_regularization", _int(0, 10), {}),
    ("logreg", "C", _int(1, 10), {}),
    ("logreg", "C", _qlog(1, 100), {}),
    ("hgb", "max_iter", _uniform(10, 200), {}),
    ("hgb", "max_iter", _log(10, 200), {}),
    ("random_forest", "n_estimators", _uniform(50, 300), {}),
    ("mlp", "hidden_dim", _uniform(16, 128), ARRAY),
    ("sklearn", "scale", _int(0, 1), SVC),
], ids=["int_uniform-on-float", "int_uniform-on-float-2", "int_uniform-on-C", "q_log-on-float",
        "uniform-on-int", "log_uniform_values-on-int", "uniform-on-n_estimators", "uniform-on-array-int",
        "int_uniform-on-bool"])
def test_a_distribution_of_the_wrong_kind_is_refused(model, name, spec, params):
    """Every value here lies inside the domain: only the kind of draw is wrong."""
    pattern = r"\bC\b" if name == "C" else re.escape(name)
    loaded = _search({name: spec})
    with pytest.raises(ValueError, match=pattern):
        search.check_domains(loaded, model=model, params=params)


# --- a log scale not above 0 ------------------------------------------------------------------------


@pytest.mark.parametrize("model, name, spec", [
    ("hgb", "learning_rate", _log(0, 0.3)),
    ("hgb", "learning_rate", _log(-0.1, 0.3)),
    ("hgb", "max_iter", _qlog(0, 100)),
    ("hgb", "l2_regularization", _log(0.0, 1.0)),
], ids=["log-from-0", "log-from-negative", "q_log-from-0", "log-from-0-in-domain"])
def test_a_log_scale_not_above_0_is_refused(model, name, spec):
    """Refused at loading or by the gate -- either way before anything is fitted, naming the parameter.

    ``l2_regularization`` may be 0, so the last case is refused for its log scale alone.
    """
    with pytest.raises(ValueError, match=re.escape(name)):
        search.check_domains(_search({name: spec}), model=model, params={})


# --- fixed params ----------------------------------------------------------------------------------


@pytest.mark.parametrize("model, params, name, searched", [
    ("hgb", {"max_depth": -3}, "max_depth", {"learning_rate": _log(0.01, 0.3)}),
    ("hgb", {"learning_rate": 0.0}, "learning_rate", {"max_iter": _values(50, 100)}),
    ("hgb", {"depth": 3}, "depth", {"learning_rate": _log(0.01, 0.3)}),
    ("logreg", {"C": -1.0}, "C", {"max_iter": _values(100, 500)}),
    ("random_forest", {"max_features": "cube"}, "max_features", {"n_estimators": _values(50, 100)}),
    ("mlp", {**ARRAY, "dropout": 1.5}, "dropout", {"lr": _log(1e-4, 1e-2)}),
], ids=["hgb-max_depth", "hgb-lr-0", "unknown-name", "logreg-C", "rf-max_features", "mlp-dropout"])
def test_a_fixed_value_outside_its_domain_is_refused(model, params, name, searched):
    """The search itself is inside every domain: the fixed value alone is refused."""
    pattern = r"\bC\b" if name == "C" else re.escape(name)
    loaded = _search(searched)
    with pytest.raises(ValueError, match=pattern):
        search.check_domains(loaded, model=model, params=params)


@pytest.mark.parametrize("model, params, searched", [
    ("hgb", {"max_iter": 50, "early_stopping": True, "n_iter_no_change": 5}, {"learning_rate": _log(0.01, 0.3)}),
    ("xgboost", {"early_stopping_rounds": 20}, {"max_depth": _int(2, 8)}),
    ("mlp", {**ARRAY, "dropout": 0.2, "patience": 3}, {"lr": _log(1e-4, 1e-2)}),
    ("sklearn", {**SVC, "estimator_params": {"probability": True}, "scale": True},
     {"estimator_params.C": _log(0.1, 10)}),
], ids=["hgb", "xgboost-switch", "mlp", "sklearn"])
def test_fixed_values_inside_their_domains_pass(model, params, searched):
    assert search.check_domains(_search(searched), model=model, params=params) is None
