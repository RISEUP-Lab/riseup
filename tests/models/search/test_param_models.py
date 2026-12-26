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
    from riseup.models import domains

    builder = _builder_defaults(key)
    model = _spec(key).params_model
    by_count = domains.count_defaults(model, {})
    for name, field in model.model_fields.items():
        if name not in builder or field.is_required():
            continue
        if name in by_count:
            # A default that depends on a count: the builder leaves it to the domain's declaration (``None``), and
            # ``fit.resolve_params`` records the value the builder then takes.
            assert builder[name] is None, (key, name)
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
    # A default that depends on a count takes the value the builder takes at the other defaults.
    by_count = domains.count_defaults(_spec(key).params_model, {})
    given = {name: value for name, value in defaults.items() if name not in by_count}
    defaults = {**defaults, **domains.count_defaults(_spec(key).params_model, given)}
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


# --- a setting read only above a count: an LSTM's dropout ----------------------------------------

#: The networks whose dropout torch's nn.LSTM applies between stacked layers only.
LSTM_KEYS = ("lstm", "lstm_regressor")


def _lstm_search(parameters: dict) -> object:
    ranged = any("distribution" in entry for entry in parameters.values())
    method = {"method": "random", "n_trials": 4} if ranged else {"method": "grid"}
    return search.load_search({**method, "seed": 0, "parameters": parameters})


@pytest.mark.parametrize("key", LSTM_KEYS)
def test_an_lstms_dropout_is_read_above_one_layer_and_defaults_to_zero_there_and_to_its_old_value_above(key):
    """``nn.LSTM`` applies dropout to every stacked layer's output but the last: the domain declares the rule
    (``read_above``) and a default that depends on the layers, 0 with one, so a default spec carries no setting it
    ignores, and 0.1 above, so a stacked LSTM fits as it did. ``fit.resolve_params`` records it and the builder takes
    it, for every count."""
    pytest.importorskip("torch")
    from riseup.models import domains, fit

    model = _spec(key).params_model
    assert domains.reads_above(model) == {"dropout": ("n_layers", 1)}
    assert model.model_fields["dropout"].default == 0.0 and model.model_fields["n_layers"].default == 1
    assert "read_above" in model.model_json_schema()["properties"]["dropout"]
    budget = {name: 1 for name in fit.ARRAY_FIT_SETTINGS}
    for layers, expected in ((None, 0.0), (1, 0.0), (2, 0.1), (3, 0.1)):
        given = {} if layers is None else {"n_layers": layers}
        assert domains.count_defaults(model, given) == {"dropout": expected}, layers
        assert fit.resolve_params(key, {**budget, **given})["dropout"] == expected, layers
        built = registry.MODELS.build(key, n_channels=1, epochs_per_day=24, window_len=24, **given)
        assert built.dropout == expected, layers
    # A count outside its domain takes the field's own default here; the domain check refuses it, naming the count.
    assert domains.count_defaults(model, {"n_layers": None}) == {"dropout": 0.0}
    assert domains.count_defaults(model, {"n_layers": [2]}) == {"dropout": 0.0}
    # A dropout given is kept, and returned by no default.
    assert domains.count_defaults(model, {"n_layers": 2, "dropout": 0.0}) == {}
    assert fit.resolve_params(key, {**budget, "n_layers": 2, "dropout": 0.0})["dropout"] == 0.0


@pytest.mark.parametrize("key", LSTM_KEYS)
@pytest.mark.parametrize("params", [{"dropout": 0.1}, {"dropout": 0.3, "n_layers": 1}])
def test_a_fixed_dropout_one_layer_would_ignore_is_refused(key, params):
    """In a rung's params and by the domain's own validator, with the reason and what would be read."""
    from riseup.models import domains

    words = "dropout is read only when n_layers is above 1, and n_layers is 1 here"
    with pytest.raises(ValueError, match=words):
        search.check_domains(None, model=key, params={"max_epochs": 2, **params})
    with pytest.raises(ValueError, match=words):
        getattr(domains, _spec(key).params_model.__name__)(max_epochs=2, **params)


@pytest.mark.parametrize("key", LSTM_KEYS)
@pytest.mark.parametrize("params", [{"dropout": 0.0}, {"dropout": 0.3, "n_layers": 2}, {"n_layers": 3}])
def test_a_dropout_its_layers_read_or_at_zero_passes(key, params):
    from riseup.models import domains

    assert search.check_domains(None, model=key, params={"max_epochs": 2, **params}) is None
    getattr(domains, _spec(key).params_model.__name__)(max_epochs=2, **params)


@pytest.mark.parametrize("key", LSTM_KEYS)
@pytest.mark.parametrize("parameters, params", [
    ({"dropout": {"values": [0.0, 0.3]}}, {}),
    ({"dropout": {"distribution": "uniform", "min": 0.0, "max": 0.5}}, {"n_layers": 1}),
    ({"dropout": {"value": 0.2}}, {}),
    ({"dropout": {"values": [0.1, 0.3]}, "n_layers": {"value": 1}}, {}),
], ids=["list-default-layers", "range-one-layer-fixed", "constant", "layers-held-in-the-search"])
def test_a_search_varying_dropout_with_one_layer_is_refused(key, parameters, params):
    with pytest.raises(ValueError, match="dropout is read only when n_layers is above 1"):
        search.check_domains(_lstm_search(parameters), model=key, params={"max_epochs": 2, **params})


@pytest.mark.parametrize("key", LSTM_KEYS)
@pytest.mark.parametrize("parameters, params", [
    ({"dropout": {"values": [0.0, 0.3]}, "n_layers": {"values": [1, 2]}}, {}),
    ({"dropout": {"distribution": "uniform", "min": 0.0, "max": 0.5},
      "n_layers": {"distribution": "int_uniform", "min": 1, "max": 3}}, {}),
    ({"dropout": {"values": [0.1, 0.3]}}, {"n_layers": 2}),
    ({"lr": {"values": [1e-3, 1e-2]}}, {}),
], ids=["both-drawn", "both-ranges", "layers-fixed-above-one", "dropout-not-searched"])
def test_a_search_whose_trials_can_read_dropout_passes(key, parameters, params):
    """A search drawing ``n_layers`` and ``dropout`` together passes, though some of its trials hold one layer:
    its trials above one layer read the dropout."""
    assert search.check_domains(_lstm_search(parameters), model=key, params={"max_epochs": 2, **params}) is None


def test_the_sequence_lstms_dropout_is_read_by_its_trunk_at_any_depth():
    """``seq_lstm`` keeps its dropout at one LSTM layer across units: the per-unit trunk reads it."""
    from riseup.models import domains

    assert domains.reads_above(_spec("seq_lstm").params_model) == {}
    assert _spec("seq_lstm").params_model.model_fields["dropout"].default == 0.1
    assert search.check_domains(None, model="seq_lstm", params={"max_epochs": 2, "dropout": 0.3,
                                                                "seq_layers": 1}) is None
