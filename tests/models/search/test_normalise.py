"""The normalised search, ``search.normalise``.

The normalised form is what ids hash and what a search record holds, never
Pydantic's own dump::

    {"method", "seed", "n_trials"?, "stop"?,
     "space": [{name: {"kind": "choice", "values"}
                    | {"kind": "constant", "value"}
                    | {"kind": "float" | "int", "low", "high", "log"}}, ...]}

one ``space`` entry per ``one_of`` alternative (one without ``one_of``), each
holding the shared ``parameters`` and the alternative's own; ``n_trials`` and
``stop`` appear only when set. It must be the same for the same search
written as YAML, as JSON or inline, with mapping keys in any order (identity
on the normalised content). The order of a list -- of alternatives,
of a parameter's values -- is part of the search (grid tries them in turn,
random draws an alternative by its index), so it is kept.
"""

from __future__ import annotations

import copy
import json

import pytest

from riseup.models import search
from tests.models.search import _examples


def _canonical(value) -> str:
    """How ``runs._canonical_json`` serialises an id's content, minus its ``default=str`` fallback:
    a value that is not plain JSON must fail here rather than hash as its ``str``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _normalised(value) -> dict:
    return search.normalise(search.load_search(value))


def _one(parameters: dict, **top) -> dict:
    """The normalised single entry of a random search over ``parameters``."""
    block = {"method": "random", "seed": 0, "n_trials": 5, "parameters": parameters, **top}
    space = _normalised(block)["space"]
    assert len(space) == 1
    return space[0]


def test_the_spec_example_normalises_to_one_entry_per_alternative():
    normalised = _normalised(_examples.example())
    assert json.loads(_canonical(normalised)) == _examples.SPEC_EXAMPLE_NORMALISED


def test_the_normalised_form_is_plain_json_and_round_trips_unchanged():
    """A search record holds it and is read back: what comes back must equal what was written."""
    normalised = _normalised(_examples.example())
    assert isinstance(normalised, dict)
    assert json.loads(_canonical(normalised)) == normalised


def test_yaml_json_and_inline_with_keys_in_any_order_normalise_identically(tmp_path):
    yaml_path = tmp_path / "a.yaml"
    yaml_path.write_text(_examples.SPEC_EXAMPLE_YAML, encoding="utf-8", newline="\n")
    yml_path = tmp_path / "b.yml"
    yml_path.write_text(_examples.SPEC_EXAMPLE_YAML_REORDERED, encoding="utf-8", newline="\n")
    json_path = tmp_path / "c.json"
    json_path.write_text(json.dumps(_examples.SPEC_EXAMPLE_SHUFFLED, indent=2), encoding="utf-8", newline="\n")
    forms = {
        "inline": _normalised(_examples.example()),
        "inline-shuffled": _normalised(dict(_examples.SPEC_EXAMPLE_SHUFFLED)),
        "yaml": _normalised(yaml_path),
        "yml-reordered": _normalised(yml_path),
        "json-shuffled": _normalised(json_path),
    }
    texts = {name: _canonical(form) for name, form in forms.items()}
    assert len(set(texts.values())) == 1, texts


def test_a_yaml_exponent_is_the_number_it_writes(tmp_path):
    """YAML 1.2 reads ``1e-3`` as a number (YAML 1.1 loaders read a string): the same search as JSON's 0.001."""
    path = tmp_path / "search.yaml"
    path.write_text("method: random\nseed: 0\nn_trials: 5\nparameters:\n"
                    "  learning_rate: {distribution: log_uniform_values, min: 1e-3, max: 3e-1}\n", encoding="utf-8", newline="\n")
    as_json = {"method": "random", "seed": 0, "n_trials": 5,
               "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.001, "max": 0.3}}}
    assert _canonical(_normalised(path)) == _canonical(_normalised(as_json))


def test_a_float_range_written_with_whole_numbers_hashes_as_the_same_floats():
    """``min: 0`` and ``min: 0.0`` are one search; the canonical JSON must not tell them apart."""
    whole = _one({"l2_regularization": {"distribution": "uniform", "min": 0, "max": 1}})
    decimal = _one({"l2_regularization": {"distribution": "uniform", "min": 0.0, "max": 1.0}})
    assert _canonical(whole) == _canonical(decimal)
    entry = whole["l2_regularization"]
    assert isinstance(entry["low"], float) and isinstance(entry["high"], float)


@pytest.mark.parametrize("spec, expected", [
    ({"distribution": "uniform", "min": 0.01, "max": 0.3},
     {"kind": "float", "low": 0.01, "high": 0.3, "log": False}),
    ({"distribution": "log_uniform_values", "min": 0.001, "max": 100},
     {"kind": "float", "low": 0.001, "high": 100.0, "log": True}),
    ({"distribution": "int_uniform", "min": 15, "max": 63},
     {"kind": "int", "low": 15, "high": 63, "log": False}),
    ({"distribution": "q_log_uniform_values", "min": 5, "max": 200, "q": 1},
     {"kind": "int", "low": 5, "high": 200, "log": True}),
    ({"values": [0.0, 0.1, 1.0]}, {"kind": "choice", "values": [0.0, 0.1, 1.0]}),
    ({"values": [None, 3, 6]}, {"kind": "choice", "values": [None, 3, 6]}),
    ({"values": [True, False]}, {"kind": "choice", "values": [True, False]}),
    ({"value": "linear"}, {"kind": "constant", "value": "linear"}),
    ({"value": None}, {"kind": "constant", "value": None}),
], ids=["uniform", "log_uniform_values", "int_uniform", "q_log_uniform_values", "values", "values-null",
        "values-bool", "value", "value-null"])
def test_each_parameter_form_normalises_to_its_kind(spec, expected):
    entry = _one({"p": spec})["p"]
    assert json.loads(_canonical(entry)) == expected
    if expected["kind"] == "int":
        assert all(type(entry[end]) is int for end in ("low", "high"))
    if expected["kind"] == "choice" and expected["values"] == [True, False]:
        assert all(type(v) is bool for v in entry["values"])


def test_the_order_of_values_is_kept():
    """Grid tries the values in the order written; reordering them is another search."""
    assert _one({"max_iter": {"values": [300, 50, 100]}})["max_iter"]["values"] == [300, 50, 100]


def test_without_one_of_n_trials_or_stop_none_of_them_appears():
    """``stop`` and ``one_of`` enter an id only when set; grid has no ``n_trials``."""
    normalised = _normalised({"method": "grid", "seed": 3, "parameters": {"max_iter": {"values": [50, 100]}}})
    assert set(normalised) == {"method", "seed", "space"}
    assert normalised["method"] == "grid" and normalised["seed"] == 3
    assert json.loads(_canonical(normalised["space"])) == [{"max_iter": {"kind": "choice", "values": [50, 100]}}]


def test_n_trials_appears_when_set_and_stop_only_with_it():
    block = {"method": "bayes", "seed": 0, "n_trials": 7, "parameters": {"max_iter": {"values": [50, 100]}}}
    plain = _normalised(block)
    assert set(plain) == {"method", "seed", "n_trials", "space"} and plain["n_trials"] == 7
    stopped = _normalised({**block, "stop": {"target": 0.9, "patience": 3, "min_delta": 0.01}})
    assert set(stopped) == {"method", "seed", "n_trials", "stop", "space"}
    assert json.loads(_canonical(stopped["stop"])) == {"target": 0.9, "patience": 3, "min_delta": 0.01}


def test_one_of_gives_one_entry_per_alternative_in_order_each_with_the_shared_parameters():
    shared = {"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.01, "max": 10}}
    block = {"method": "random", "seed": 0, "n_trials": 5, "parameters": shared,
             "one_of": [{"estimator_params.kernel": {"value": "poly"},
                         "estimator_params.degree": {"values": [2, 3]}},
                        {"estimator_params.kernel": {"value": "linear"}},
                        {"estimator_params.kernel": {"value": "rbf"}}]}
    space = _normalised(block)["space"]
    assert [entry["estimator_params.kernel"]["value"] for entry in space] == ["poly", "linear", "rbf"]
    assert [sorted(entry) for entry in space] == [
        ["estimator_params.C", "estimator_params.degree", "estimator_params.kernel"],
        ["estimator_params.C", "estimator_params.kernel"],
        ["estimator_params.C", "estimator_params.kernel"],
    ]
    assert all(entry["estimator_params.C"] == space[0]["estimator_params.C"] for entry in space)


@pytest.mark.parametrize("change", [
    {"seed": 1},
    {"n_trials": 41},
    {"method": "bayes"},
    {"stop": {"target": 0.85, "patience": 10, "min_delta": 0.001}},
    {"parameters": {"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.001, "max": 10}}},
    {"one_of": copy.deepcopy(_examples.SPEC_EXAMPLE["one_of"][::-1])},
], ids=["seed", "n_trials", "method", "stop", "range", "alternative-order"])
def test_a_different_search_normalises_differently(change):
    base = _canonical(_normalised(_examples.example()))
    assert _canonical(_normalised({**_examples.example(), **change})) != base


def test_normalise_is_not_pydantics_dump():
    """Ids hash RISE UP's form: the W&B field names do not survive normalisation."""
    normalised = _normalised(_examples.example())
    text = _canonical(normalised)
    for wandb_word in ("distribution", "parameters", "one_of", "log_uniform_values"):
        assert wandb_word not in text, wandb_word
