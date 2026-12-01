"""Each registered model's parameters as a Pydantic model.

``ModelSpec`` stays a dataclass and gains ``params_model`` (a Pydantic
``BaseModel`` subclass declaring the model's parameters: types, bounds,
choices, nullability) and ``task_kinds`` (the task kinds the model is
declared for). Every registered model that takes parameters has a
``params_model``; ``params_model.model_json_schema()`` is its JSON Schema, left
for the dashboard, so it must be obtainable where torch is not.

One definition per rule: the parameter names are the
entry's ``params`` (the list a run hashes), and a default the Pydantic model
states is the builder's own, which ``fit.resolve_params`` records. Every
builder default lies inside its declared domain, or every default fit would be
refused by the gate.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import pathlib
import re
import subprocess
import sys
import tomllib

import pydantic
import pytest

from riseup.models import fit, registry, schema, search

#: Every registered model that takes parameters, and the supervised ones among them.
WITH_PARAMS = [key for key in registry.MODELS.keys() if registry.MODELS.get(key).params]
SUPERVISED_WITH_PARAMS = [key for key in WITH_PARAMS if registry.MODELS.get(key).spec.needs_labels]


def _spec(key: str) -> registry.ModelSpec:
    return registry.MODELS.get(key).spec


def _builder_defaults(key: str) -> dict:
    """The builder's own defaults for the entry's params (what ``fit.resolve_params`` records)."""
    entry = registry.MODELS.get(key)
    module, _, attribute = entry.builder.partition(":")
    signature = inspect.signature(getattr(importlib.import_module(module), attribute))
    return {name: signature.parameters[name].default for name in entry.params
            if name in signature.parameters and signature.parameters[name].default is not inspect.Parameter.empty}


def test_there_are_models_with_parameters_to_check():
    assert {"hgb", "logreg", "random_forest", "xgboost", "sklearn", "mlp", "cnn", "lstm", "transformer",
            "seq_lstm", "seq_transformer", "causal_transformer", "masked_encoder", "seasonal_naive"} <= set(WITH_PARAMS)
    # The regressors.
    assert {"mlp_regressor", "cnn_regressor", "lstm_regressor", "transformer_regressor", "random_forest_regressor",
            "xgboost_regressor", "sklearn_regressor"} <= set(WITH_PARAMS)


def test_model_spec_stays_a_dataclass_and_its_new_fields_are_optional():
    """``ModelSpec`` stays a dataclass; a spec written without the new fields still constructs."""
    assert dataclasses.is_dataclass(registry.ModelSpec)
    names = {f.name for f in dataclasses.fields(registry.ModelSpec)}
    assert {"params_model", "task_kinds"} <= names
    registry.ModelSpec(objectives=("next_token",))


@pytest.mark.parametrize("key", WITH_PARAMS)
def test_every_model_with_parameters_declares_them_as_a_pydantic_model(key):
    params_model = _spec(key).params_model
    assert isinstance(params_model, type) and issubclass(params_model, pydantic.BaseModel), key


@pytest.mark.parametrize("key", WITH_PARAMS)
def test_the_pydantic_model_declares_the_entrys_params(key):
    """One list of names: the entry's ``params`` is what a run hashes; an array model may add its fit budget."""
    fields = set(_spec(key).params_model.model_fields)
    extra = set(fit.ARRAY_FIT_SETTINGS) if _spec(key).input_kind == "array" else set()
    assert set(registry.MODELS.get(key).params) <= fields <= set(registry.MODELS.get(key).params) | extra


@pytest.mark.parametrize("key", WITH_PARAMS)
def test_every_model_with_parameters_has_a_json_schema(key):
    schema_ = _spec(key).params_model.model_json_schema()
    assert isinstance(schema_, dict)
    json.dumps(schema_)
    assert set(registry.MODELS.get(key).params) <= set(schema_["properties"]), key


@pytest.mark.parametrize("key, name, words", [
    ("hgb", "max_depth", ("null", "inimum")),
    ("hgb", "learning_rate", ("inimum",)),
    ("logreg", "C", ("inimum",)),
    ("mlp", "dropout", ("inimum", "aximum")),
    ("random_forest", "max_features", ("sqrt", "log2")),
])
def test_the_json_schema_carries_the_domain(key, name, words):
    """What the dashboard will read: bounds (``minimum``/``exclusiveMinimum``, ``maximum``/...),
    nullability and choices, not merely a type."""
    text = json.dumps(_spec(key).params_model.model_json_schema()["properties"][name])
    for word in words:
        assert word in text, (key, name, word, text)


def test_the_json_schemas_are_listed_without_torch():
    """The registry is pure data (its module docstring): the dashboard lists models and their schemas
    where no model can run."""
    code = (
        "import sys, json; from riseup.models import registry; "
        "keys = [k for k in registry.MODELS.keys() if registry.MODELS.get(k).params]; "
        "assert keys; "
        "[json.dumps(registry.MODELS.get(k).spec.params_model.model_json_schema()) for k in keys]; "
        "bad = [m for m in ('torch', 'skdh') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("key", WITH_PARAMS)
def test_a_default_the_pydantic_model_states_is_the_builders(key):
    """One definition: ``fit.resolve_params`` records the builder's defaults, so a second, different
    default in the Pydantic model would be a second rule."""
    if _spec(key).input_kind == "array" or not _spec(key).needs_labels:
        pytest.importorskip("torch")
    builder = _builder_defaults(key)
    for name, field in _spec(key).params_model.model_fields.items():
        if name not in builder or field.is_required():
            continue
        assert field.get_default(call_default_factory=True) == builder[name], (key, name)


@pytest.mark.parametrize("key", SUPERVISED_WITH_PARAMS)
def test_every_builder_default_lies_inside_its_declared_domain(key):
    """A rung that fixes every parameter at its default, searching one of them at its default, passes the gate.

    Every parameter its default choices read: a network's setting read under another optimiser, scheduler or loss
    only (``domains.reads``) is refused when set, so it is left out."""
    from riseup.models import domains

    if _spec(key).input_kind == "array":
        pytest.importorskip("torch")
    defaults = _builder_defaults(key)
    rules = domains.reads(_spec(key).params_model)
    defaults = {name: value for name, value in defaults.items()
                if name not in rules or defaults[rules[name][0]] in rules[name][1]}
    candidates = [name for name, value in defaults.items()
                  if value is not None and not isinstance(value, (dict, list)) and name not in search.SWITCHES]
    assert candidates, key
    searched = candidates[0]
    fixed = {name: value for name, value in defaults.items() if name != searched}
    if _spec(key).input_kind == "array":
        fixed.update({name: 3 for name in fit.ARRAY_FIT_SETTINGS})
    if key == "sklearn":
        fixed["estimator"] = "sklearn.svm.SVC"
    if key == "sklearn_regressor":
        fixed["estimator"] = "sklearn.linear_model.Ridge"
    loaded = search.load_search({"method": "grid", "seed": 0,
                                 "parameters": {searched: {"value": defaults[searched]}}})
    assert search.check_domains(loaded, model=key, params=fixed) is None


@pytest.mark.parametrize("key", registry.supervised_keys())
def test_every_supervised_model_declares_the_task_kinds_it_serves(key):
    kinds = _spec(key).task_kinds
    assert isinstance(kinds, tuple) and kinds, key
    assert set(kinds) <= set(schema.TASK_KINDS), (key, kinds)
    # A classifier serves binary tasks (and multiclass); a regressor serves regression only.
    assert schema.BINARY in kinds or kinds == (schema.REGRESSION,), key


def test_pydantic_is_declared_in_the_models_extra():
    """Declared in ``riseup[models]``, not reached only through wandb."""
    root = pathlib.Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    models = project["optional-dependencies"]["models"]
    assert any(re.fullmatch(r"pydantic(\[[^\]]*\])?\s*([<>=!~].*)?", r.split(";")[0].strip().lower())
               for r in models), models


def test_a_bound_stated_as_scikit_learns_is_scikit_learns_own():
    # A description's "scikit-learn: [a, inf)" is the library's limit; a narrowing is said beside it.
    pytest.importorskip("sklearn")
    from sklearn import cluster, ensemble, linear_model, mixture
    from sklearn.utils._param_validation import Interval

    from riseup.models import domains

    estimators = {domains.LogReg: linear_model.LogisticRegression, domains.Ridge: linear_model.Ridge,
                  domains.RandomForest: ensemble.RandomForestClassifier,
                  domains.HGB: ensemble.HistGradientBoostingClassifier, domains.KMeans: cluster.KMeans,
                  domains.GaussianMixture: mixture.GaussianMixture}
    stated = 0
    for model, estimator in estimators.items():
        for name, field in model.model_fields.items():
            found = re.search(r"scikit-learn: \[(\d+), inf\)", field.description or "")
            if found is None:
                continue
            (interval,) = [c for c in estimator._parameter_constraints[name] if isinstance(c, Interval)]
            assert (interval.left, interval.right, interval.closed) == (int(found.group(1)), None, "left"), (
                f"{model.__name__}.{name}: stated [{found.group(1)}, inf), scikit-learn's is {interval}")
            stated += 1
    assert stated >= 14
