"""The search file, ``search.SearchFile`` read by ``search.load_search``.

A rung's search is written in a subset of W&B's ``parameters`` syntax, as an
inline mapping or a YAML/JSON file, and is a Pydantic model. These tests pin
what it accepts and every refusal, each with its reason in the message: W&B's
``log_uniform`` (say ``log_uniform_values``), the normal family,
``early_terminate``, ``metric``, ``run_cap`` (say ``n_trials``); ``n_trials``
missing under random and bayes or given under grid; ``seed`` missing;
``stop.target`` without ``n_trials``; a parameter that is none of ``{values}``,
``{value}``, ``{distribution, min, max}``;
``q_log_uniform_values`` without ``q: 1``; ``min`` not below ``max``; unknown
keys.

What a parameter may hold for one model (its domain) is ``test_domains.py``'s;
the normalised form, ``test_normalise.py``'s.
"""

from __future__ import annotations

import json
import re

import pytest

from riseup.models import search
from tests.models.search import _examples

LR = {"distribution": "uniform", "min": 0.01, "max": 0.3}


def _random(**overrides) -> dict:
    block = {"method": "random", "seed": 0, "n_trials": 10, "parameters": {"learning_rate": dict(LR)}}
    block.update(overrides)
    return block


def _grid(**overrides) -> dict:
    block = {"method": "grid", "seed": 0, "parameters": {"max_iter": {"values": [50, 100]}}}
    block.update(overrides)
    return block


def _without(block: dict, key: str) -> dict:
    return {k: v for k, v in block.items() if k != key}


def _with_parameter(spec) -> dict:
    """A valid random search whose one parameter, ``learning_rate``, is ``spec``."""
    return _random(parameters={"learning_rate": spec})


def _refused(value, fragment: str) -> str:
    """``load_search(value)`` raises ``ValueError`` naming ``fragment``; the message, for further checks."""
    with pytest.raises(ValueError, match=re.escape(fragment)) as caught:
        search.load_search(value)
    return str(caught.value)


# --- what loads ----------------------------------------------------------------------


def test_the_spec_example_loads_as_written_comments_included(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text(_examples.SPEC_EXAMPLE_YAML, encoding="utf-8", newline="\n")
    loaded = search.load_search(path)
    assert isinstance(loaded, search.SearchFile)
    assert (loaded.method, loaded.seed, loaded.n_trials) == ("random", 0, 40)
    assert (loaded.stop.target, loaded.stop.patience, loaded.stop.min_delta) == (0.80, 10, 0.001)
    assert set(loaded.parameters) == {"estimator_params.C"}
    assert len(loaded.one_of) == 2


def test_an_inline_mapping_loads_and_is_not_changed_by_loading():
    block = _examples.example()
    before = json.dumps(block, sort_keys=True)
    loaded = search.load_search(block)
    assert isinstance(loaded, search.SearchFile)
    assert json.dumps(block, sort_keys=True) == before


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".json"])
@pytest.mark.parametrize("as_str", [False, True], ids=["Path", "str"])
def test_a_file_loads_from_yaml_yml_or_json_given_as_a_path_or_a_string(tmp_path, suffix, as_str):
    path = tmp_path / f"search{suffix}"
    path.write_text(json.dumps(_examples.SPEC_EXAMPLE) if suffix == ".json" else _examples.SPEC_EXAMPLE_YAML, encoding="utf-8", newline="\n")
    loaded = search.load_search(str(path) if as_str else path)
    assert isinstance(loaded, search.SearchFile)
    assert loaded.method == "random" and loaded.n_trials == 40


@pytest.mark.parametrize("spec", [
    {"distribution": "uniform", "min": 0.01, "max": 0.3},
    {"distribution": "log_uniform_values", "min": 0.001, "max": 100},
    {"distribution": "int_uniform", "min": 1, "max": 10},
    {"distribution": "q_log_uniform_values", "min": 1, "max": 100, "q": 1},
    {"values": [0.01, 0.1, 0.3]},
    {"values": [None, 3, 6]},
    {"values": ["sqrt", "log2"]},
    {"values": [True, False]},
    {"value": 0.1},
    {"value": "linear"},
], ids=["uniform", "log_uniform_values", "int_uniform", "q_log_uniform_values-q1", "values", "values-null",
        "values-str", "values-bool", "value", "value-str"])
def test_every_parameter_form_of_the_subset_loads(spec):
    assert isinstance(search.load_search(_with_parameter(spec)), search.SearchFile)


@pytest.mark.parametrize("block", [
    _grid(),
    _random(),
    _random(method="bayes"),
    _grid(stop={"patience": 3, "min_delta": 0.0}),
    _random(stop={"target": 0.8}),
    _random(stop={"target": 0.8, "patience": 5, "min_delta": 0.01}),
], ids=["grid", "random", "bayes", "grid-patience", "random-target", "random-full-stop"])
def test_each_method_loads_with_its_trial_rule_and_an_optional_stop(block):
    """n_trials for random and bayes; a grid is whole unless stopped."""
    assert isinstance(search.load_search(block), search.SearchFile)


def test_one_of_alternatives_share_the_parameters():
    """A conditional space as alternatives, every one with the shared parameters."""
    block = _random(
        parameters={"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.01, "max": 10}},
        one_of=[{"estimator_params.kernel": {"value": "linear"}},
                {"estimator_params.kernel": {"value": "rbf"},
                 "estimator_params.gamma": {"values": [0.01, 0.1]}}],
    )
    loaded = search.load_search(block)
    assert len(loaded.one_of) == 2 and set(loaded.parameters) == {"estimator_params.C"}


# --- W&B's syntax outside the subset: refused, with the reason ---------------------------


def test_wandbs_log_uniform_is_refused_pointing_to_log_uniform_values():
    _refused(_with_parameter({"distribution": "log_uniform", "min": -4, "max": 0}), "log_uniform_values")


@pytest.mark.parametrize("distribution", ["normal", "q_normal", "log_normal", "q_log_normal"])
def test_the_normal_family_is_refused_naming_the_distribution(distribution):
    _refused(_with_parameter({"distribution": distribution, "mu": 0.1, "sigma": 0.05}), distribution)


@pytest.mark.parametrize("distribution", ["q_uniform", "inv_log_uniform_values", "beta", "categorical",
                                          "constant"])
def test_a_distribution_outside_the_subset_is_refused_naming_it(distribution):
    _refused(_with_parameter({"distribution": distribution, "min": 0.01, "max": 0.3}), distribution)


def test_early_terminate_is_refused():
    _refused(_random(early_terminate={"type": "hyperband", "min_iter": 3}), "early_terminate")


def test_metric_is_refused():
    """The target is the experiment's ``selection.metric``, never the search file's."""
    _refused(_random(metric={"name": "auroc", "goal": "maximize"}), "metric")


def test_run_cap_is_refused_saying_n_trials():
    """*run* names a run directory here; the count of trials is ``n_trials``."""
    message = _refused(_random(run_cap=40), "run_cap")
    assert "n_trials" in message


# --- the trial rule, the seed and the stop ------------------------------------------------


@pytest.mark.parametrize("method", ["random", "bayes"])
def test_n_trials_is_required_under_random_and_bayes(method):
    _refused(_without(_random(method=method), "n_trials"), "n_trials")


def test_n_trials_is_refused_under_grid():
    _refused(_grid(n_trials=4), "n_trials")


def test_n_trials_below_one_is_refused():
    _refused(_random(n_trials=0), "n_trials")


@pytest.mark.parametrize("block", [_grid(), _random(), _random(method="bayes")], ids=["grid", "random", "bayes"])
def test_seed_is_required_under_every_method(block):
    """The seed decides which candidates are tried, so it has no default."""
    _refused(_without(block, "seed"), "seed")


def test_a_stop_target_without_n_trials_is_refused():
    """An unbounded search cannot be priced. Under grid there is no ``n_trials``."""
    _refused(_grid(stop={"target": 0.8}), "target")


def test_an_unknown_stop_field_is_refused():
    _refused(_random(stop={"target": 0.8, "max_trials": 3}), "max_trials")


@pytest.mark.parametrize("method", ["anneal", "hyperband", "Random"])
def test_a_method_outside_grid_random_bayes_is_refused(method):
    _refused(_random(method=method), "method")


def test_a_missing_method_is_refused():
    _refused(_without(_random(), "method"), "method")


# --- a parameter: one of three forms -------------------------------------------------------


@pytest.mark.parametrize("spec", [
    {"min": 0.01, "max": 0.3},
    {"distribution": "uniform", "min": 0.01},
    {"distribution": "uniform", "max": 0.3},
    {"values": [0.1], "value": 0.1},
    {"value": 0.1, "distribution": "uniform", "min": 0.01, "max": 0.3},
    {"distribution": "uniform", "min": 0.01, "max": 0.3, "mu": 0.1},
    {"distribution": "uniform", "min": 0.01, "max": 0.3, "q": 1},
    {"values": []},
    {},
    [0.01, 0.1],
    {"float": [0.01, 0.3], "log": True},
    0.1,
], ids=["no-distribution", "no-max", "no-min", "values-and-value", "value-and-range", "extra-key",
        "q-outside-q_log", "empty-values", "empty", "bare-list", "old-range-format", "bare-scalar"])
def test_a_parameter_that_is_none_of_the_three_forms_is_refused_naming_it(spec):
    _refused(_with_parameter(spec), "learning_rate")


@pytest.mark.parametrize("q", [None, 2, 0.5], ids=["no-q", "q2", "q0.5"])
def test_q_log_uniform_values_needs_q_1(q):
    spec = {"distribution": "q_log_uniform_values", "min": 1, "max": 100}
    if q is not None:
        spec["q"] = q
    _refused(_random(parameters={"max_leaf_nodes": spec}), "max_leaf_nodes")


@pytest.mark.parametrize("spec", [
    {"distribution": "uniform", "min": 0.3, "max": 0.01},
    {"distribution": "uniform", "min": 0.1, "max": 0.1},
    {"distribution": "log_uniform_values", "min": 1.0, "max": 0.1},
    {"distribution": "int_uniform", "min": 5, "max": 5},
    {"distribution": "int_uniform", "min": 9, "max": 2},
    {"distribution": "q_log_uniform_values", "min": 100, "max": 10, "q": 1},
], ids=["uniform-reversed", "uniform-equal", "log-reversed", "int-equal", "int-reversed", "q_log-reversed"])
def test_min_not_below_max_is_refused_naming_the_parameter(spec):
    _refused(_with_parameter(spec), "learning_rate")


def test_an_int_uniform_range_with_a_fractional_end_is_refused():
    """``int_uniform`` draws whole numbers: an end of 1.5 is a mistake, never rounded in silence."""
    _refused(_random(parameters={"max_iter": {"distribution": "int_uniform", "min": 1.5, "max": 10}}), "max_iter")


@pytest.mark.parametrize("key", ["space", "name", "program", "command", "description", "foo"])
def test_an_unknown_top_level_key_is_refused_naming_it(key):
    """``space`` is the normalised form's key, never a search file's; the rest are W&B sweep keys or typos."""
    _refused(_random(**{key: {"x": 1} if key == "space" else "x"}), key)


# --- what a file must be ----------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".txt", ".toml", ".pkl"])
def test_a_file_that_is_not_yaml_or_json_is_refused(tmp_path, suffix):
    """No pickle anywhere, and no format the docs do not describe."""
    path = tmp_path / f"search{suffix}"
    path.write_text(json.dumps(_examples.SPEC_EXAMPLE), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=r"(?i)yaml|json|search\.|suffix|extension"):
        search.load_search(path)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        search.load_search(tmp_path / "absent.yaml")


@pytest.mark.parametrize("name, text", [
    ("list.yaml", "- method: grid\n- seed: 0\n"),
    ("empty.yaml", ""),
    ("scalar.json", "3"),
    ("broken.json", "{\"method\": \"grid\", "),
], ids=["yaml-list", "yaml-empty", "json-scalar", "json-broken"])
def test_a_file_that_is_not_one_mapping_is_refused(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError):
        search.load_search(path)


@pytest.mark.parametrize("value", [[_random()], "method: grid", 3, None], ids=["list", "yaml-text", "int", "none"])
def test_an_inline_value_that_is_not_a_mapping_or_a_file_is_refused(value):
    with pytest.raises((ValueError, FileNotFoundError, TypeError)):
        search.load_search(value)


# --- the JSON Schema, left for the dashboard ---------------------------------------------------


def test_the_search_file_has_a_json_schema_naming_its_fields_and_the_subset():
    schema = search.SearchFile.model_json_schema()
    text = json.dumps(schema)
    assert {"method", "seed", "n_trials", "stop", "parameters", "one_of"} <= set(schema["properties"])
    assert {"method", "seed"} <= set(schema.get("required", []))
    for word in ("grid", "random", "bayes", "uniform", "log_uniform_values", "int_uniform", "q_log_uniform_values",
                 "target", "patience", "min_delta"):
        assert word in text, word
