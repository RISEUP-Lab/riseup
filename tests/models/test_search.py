"""``models/search.py``: the check an experiment calls, the three methods over alternatives, the tie rule.

The search file's grammar, its normalised form and the domain gate have their
own tests (``tests/models/search/``); these pin what a search does: which
candidates each method tries (and that a seed tries the settings the earlier
format tried, where the spaces correspond), how ``one_of`` is drawn, how a
dotted name reaches a model, and how the winner is chosen.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from riseup.models import search

pytest.importorskip("sklearn")

#: The space the pinned candidates below were drawn from, in the earlier format, as
#: ``{"learning_rate": {"float": [0.01, 0.3], "log": true}, "max_leaf_nodes": {"int": [15, 63]},
#: "min_samples_leaf": {"int": [5, 200], "log": true}, "l2_regularization": [0.0, 0.1, 1.0],
#: "max_iter": {"int": [50, 300]}, "max_depth": [null, 3]}``; here in W&B's syntax.
SPACE = {
    "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
    "max_leaf_nodes": {"distribution": "int_uniform", "min": 15, "max": 63},
    "min_samples_leaf": {"distribution": "q_log_uniform_values", "min": 5, "max": 200, "q": 1},
    "l2_regularization": {"values": [0.0, 0.1, 1.0]},
    "max_iter": {"distribution": "int_uniform", "min": 50, "max": 300},
    "max_depth": {"values": [None, 3]},
}

#: The candidates the earlier format drew from :data:`SPACE` with seed 0 and 8
#: trials (``bayes`` scored by :func:`_pinned_score`), recorded from its code
#: earlier. A float is compared to 1e-12 relative, so another platform's last bit
#: does not fail it.
BEFORE = {
    "random": [
        {"l2_regularization": 0.0, "learning_rate": 0.07511097272102439, "max_depth": None, "max_iter": 117,
         "max_leaf_nodes": 18, "min_samples_leaf": 114},
        {"l2_regularization": 0.1, "learning_rate": 0.036963951332158115, "max_depth": 3, "max_iter": 120,
         "max_leaf_nodes": 39, "min_samples_leaf": 175},
        {"l2_regularization": 1.0, "learning_rate": 0.05076557357593733, "max_depth": 3, "max_iter": 137,
         "max_leaf_nodes": 61, "min_samples_leaf": 40},
        {"l2_regularization": 0.1, "learning_rate": 0.17178676930681322, "max_depth": None, "max_iter": 59,
         "max_leaf_nodes": 35, "min_samples_leaf": 5},
        {"l2_regularization": 0.1, "learning_rate": 0.1410690937355148, "max_depth": 3, "max_iter": 242,
         "max_leaf_nodes": 33, "min_samples_leaf": 28},
        {"l2_regularization": 0.1, "learning_rate": 0.048046413497514796, "max_depth": 3, "max_iter": 197,
         "max_leaf_nodes": 29, "min_samples_leaf": 71},
        {"l2_regularization": 0.1, "learning_rate": 0.01628359108363256, "max_depth": 3, "max_iter": 82,
         "max_leaf_nodes": 46, "min_samples_leaf": 7},
        {"l2_regularization": 1.0, "learning_rate": 0.13919929598274874, "max_depth": 3, "max_iter": 78,
         "max_leaf_nodes": 49, "min_samples_leaf": 8},
    ],
    "bayes": [
        {"l2_regularization": 0.1, "learning_rate": 0.06380556092044458, "max_depth": 3, "max_iter": 159,
         "max_leaf_nodes": 58, "min_samples_leaf": 175},
        {"l2_regularization": 0.1, "learning_rate": 0.06903521707993515, "max_depth": None, "max_iter": 71,
         "max_leaf_nodes": 15, "min_samples_leaf": 106},
        {"l2_regularization": 1.0, "learning_rate": 0.15151446654565384, "max_depth": 3, "max_iter": 79,
         "max_leaf_nodes": 46, "min_samples_leaf": 8},
        {"l2_regularization": 0.0, "learning_rate": 0.024591256383397347, "max_depth": None, "max_iter": 192,
         "max_leaf_nodes": 15, "min_samples_leaf": 47},
        {"l2_regularization": 1.0, "learning_rate": 0.10165558775187275, "max_depth": 3, "max_iter": 225,
         "max_leaf_nodes": 17, "min_samples_leaf": 57},
        {"l2_regularization": 0.0, "learning_rate": 0.02923653641656045, "max_depth": 3, "max_iter": 160,
         "max_leaf_nodes": 63, "min_samples_leaf": 7},
        {"l2_regularization": 1.0, "learning_rate": 0.023666956347875256, "max_depth": None, "max_iter": 89,
         "max_leaf_nodes": 20, "min_samples_leaf": 54},
        {"l2_regularization": 1.0, "learning_rate": 0.16319488770709717, "max_depth": 3, "max_iter": 74,
         "max_leaf_nodes": 62, "min_samples_leaf": 27},
    ],
    # every parameter a list: combinations drawn without replacement (5 of 6)
    "random_lists": [{"learning_rate": 0.2, "max_iter": 30}, {"learning_rate": 0.1, "max_iter": 30},
                     {"learning_rate": 0.1, "max_iter": 20}, {"learning_rate": 0.2, "max_iter": 10},
                     {"learning_rate": 0.1, "max_iter": 10}],
}


def _pinned_score(p):
    return float(p.get("learning_rate", 0)) + (p.get("max_iter") or 0) / 1000


def _block(method="random", parameters=None, **kw):
    out = {"method": method, "parameters": SPACE if parameters is None else parameters, "seed": 0}
    if method != "grid":
        out["n_trials"] = 12
    out.update(kw)
    return out


def _values(*values):
    return {"values": list(values)}


# --- check_search --------------------------------------------------------------------


def test_a_checked_search_is_the_normalised_form():
    checked = search.check_search(_block(), model="hgb", params={})
    assert checked == search.normalise(_block())
    assert checked["method"] == "random" and checked["seed"] == 0 and checked["n_trials"] == 12
    assert checked["space"][0]["max_leaf_nodes"] == {"kind": "int", "low": 15, "high": 63, "log": False}
    assert checked["space"][0]["learning_rate"] == {"kind": "float", "low": 0.01, "high": 0.3, "log": True}
    assert search.n_candidates(checked) == 12
    grid = search.check_search(_block("grid", parameters={"max_iter": _values(10, 20),
                                                          "learning_rate": _values(0.1, 0.2, 0.3)}),
                               model="hgb", params={})
    assert "n_trials" not in grid and search.n_candidates(grid) == 6


def test_a_search_file_is_read_from_a_path(tmp_path):
    path = tmp_path / "hgb.yaml"
    path.write_text("method: grid\nseed: 0\nparameters:\n  max_iter: {values: [10, 20]}\n", encoding="utf-8", newline="\n")
    assert search.check_search(path, model="hgb", params={}) == search.check_search(
        {"method": "grid", "seed": 0, "parameters": {"max_iter": _values(10, 20)}}, model="hgb", params={})


def test_the_grid_size_counts_every_alternative():
    block = _block("grid", parameters={"max_iter": _values(10, 20)},
                   one_of=[{"max_depth": {"value": 3}}, {"max_depth": _values(None, 6, 9)}])
    assert search.n_candidates(search.check_search(block, model="hgb", params={})) == 2 * 1 + 2 * 3


@pytest.mark.parametrize("block", [
    _block(),
    _block("grid", parameters={"max_iter": _values(10, 20)},
           one_of=[{"max_depth": {"value": 3}}, {"max_depth": _values(None, 6, 9)}]),
    _block(stop={"target": 0.9, "patience": 3, "min_delta": 0.01}),
    {"method": "random", "seed": 4, "n_trials": 5,
     "parameters": {"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.001, "max": 100}},
     "one_of": [{"estimator_params.kernel": {"value": "linear"}},
                {"estimator_params.kernel": {"value": "rbf"},
                 "estimator_params.gamma": {"distribution": "log_uniform_values", "min": 0.0001, "max": 1}}]},
])
def test_a_normalised_search_written_back_normalises_to_itself(block):
    normalised = search.normalise(block)
    written = search.as_written(normalised)
    assert "space" not in written
    assert search.normalise(written) == normalised


@pytest.mark.parametrize("block, params, model, message", [
    (_block(method="anneal"), {}, "hgb", "method"),
    ({**_block(), "seed": None}, {}, "hgb", "seed is required"),
    ({k: v for k, v in _block().items() if k != "seed"}, {}, "hgb", "seed is required"),
    ({**_block(), "n_trials": None}, {}, "hgb", "n_trials is required"),
    (_block("grid", parameters={"max_iter": _values(1, 2)}, n_trials=3), {}, "hgb", "refused for grid"),
    (_block("grid", parameters={"learning_rate": {"distribution": "uniform", "min": 0.1, "max": 0.2}}), {}, "hgb",
     "grid takes values and value only"),
    (_block(parameters={"depth": _values(1, 2)}), {}, "hgb", "takes no parameter"),
    (_block(parameters={"max_iter": _values(1, 2)}), {"max_iter": 5}, "hgb", "also fix"),
    (_block(parameters={"early_stopping": _values(True, False)}), {}, "hgb", "switches early stopping"),
    (_block(parameters={"learning_rate": {"distribution": "uniform", "min": 0.3, "max": 0.1}}), {}, "hgb",
     "below max"),
    (_block(parameters={"learning_rate": {"distribution": "log_uniform_values", "min": 0.0, "max": 0.1}}), {},
     "hgb", "above 0"),
    (_block(parameters={"max_iter": {"distribution": "int_uniform", "min": 1.5, "max": 3}}), {}, "hgb",
     "whole numbers"),
    (_block(parameters={"max_iter": {"distribution": "int_uniform", "min": 1, "max": 3, "step": 1}}), {}, "hgb",
     r"not \['step'\]"),
    (_block(parameters={"max_iter": {"values": []}}), {}, "hgb", "at least one"),
    (_block(parameters={"max_iter": _values(1, 1)}), {}, "hgb", "listed twice"),
    (_block(parameters={"max_iter": {"values": [[1]]}}), {}, "hgb", "a value is a finite number"),
    (_block(parameters={}), {}, "hgb", "at least one parameter"),
    (_block(parameters={"max_iter": _values(1, 2)}, n_trials=3), {}, "hgb", "more than the 2 combinations"),
    (_block(parameters={"C": _values(1.0)}), {}, "dummy_random", "nothing to search"),
    (_block(parameters={"hidden": _values(8)}), {"max_epochs": 2}, "mlp", "takes no parameter"),
    ({**_block(), "kind": "x"}, {}, "hgb", "unknown key"),
    ({**_block(), "space": {"max_iter": [1, 2]}}, {}, "hgb", "older search format"),
    (_block(parameters={"max_depth": _values(-3, 3)}), {}, "hgb", "outside the domain of max_depth"),
])
def test_a_search_that_cannot_run_is_refused_naming_what_is_wrong(block, params, model, message):
    with pytest.raises(ValueError, match=message):
        search.check_search(block, model=model, params=params)


def test_an_array_model_is_searchable_and_a_stop_rule_is_kept():
    """A search on an array model is checked like a table model's, and ``stop`` is
    normalised and recorded rather than refused."""
    pytest.importorskip("torch")
    checked = search.check_search(_block("grid", parameters={"hidden_dim": _values(8, 16)}), model="mlp",
                                  params={"max_epochs": 2})
    assert checked["space"][0]["hidden_dim"] == {"kind": "choice", "values": [8, 16]}
    stopping = search.check_search(_block(stop={"target": 0.9, "patience": 2, "min_delta": 0.0}), model="hgb",
                                   params={})
    assert stopping["stop"] == {"target": 0.9, "patience": 2, "min_delta": 0.0}


def test_a_dotted_name_fixed_in_a_mapping_is_fixed_not_searched():
    svc = {"estimator": "sklearn.svm.SVC", "estimator_params": {"C": 1.0}}
    block = _block("grid", parameters={"estimator_params.C": _values(0.1, 1.0)})
    with pytest.raises(ValueError, match="estimator_params.C, which the rung's params also fix"):
        search.check_search(block, model="sklearn", params=svc)
    other = {**svc, "estimator_params": {"probability": True}}
    assert search.check_search(block, model="sklearn", params=other)["space"][0]["estimator_params.C"]


def test_bayes_without_optuna_names_the_extra(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_optuna(name, *args, **kw):
        if name == "optuna" or name.startswith("optuna."):
            raise ImportError("no optuna")
        return real(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_optuna)
    with pytest.raises(ValueError, match=r"riseup\[search\]"):
        search.check_search(_block("bayes"), model="hgb", params={})


# --- dotted names reach the model --------------------------------------------------------


def test_merge_setting_nests_a_dotted_name_and_changes_neither_argument():
    params = {"estimator": "sklearn.svm.SVC", "estimator_params": {"probability": True}, "scale": True}
    setting = {"estimator_params.C": 2.0, "estimator_params.kernel": "rbf", "scale": False}
    merged = search.merge_setting(params, setting)
    assert merged == {"estimator": "sklearn.svm.SVC", "scale": False,
                      "estimator_params": {"probability": True, "C": 2.0, "kernel": "rbf"}}
    assert params["estimator_params"] == {"probability": True} and params["scale"] is True
    assert search.merge_setting({"estimator": "x"}, {"estimator_params.C": 1.0})["estimator_params"] == {"C": 1.0}
    assert search.merge_setting({"estimator_params": None}, {"estimator_params.C": 1.0}) == {
        "estimator_params": {"C": 1.0}}
    with pytest.raises(ValueError, match="not a mapping"):
        search.merge_setting({"scale": True}, {"scale.x": 1})


# --- the generators --------------------------------------------------------------------


def _record(space_block, greater=True, score=None, seed=0):
    """Run a search over a toy objective through the service, its record in a fresh temporary directory."""
    import tempfile

    seen = []

    def objective(params, context):
        seen.append(params)
        return {"score": 0.0 if score is None else score(params)}

    path = pathlib.Path(tempfile.mkdtemp()) / "searches" / "search-0123456789abcdef.json"
    result = search.run_search(space_block, objective, target=search.Target("score", greater, "metric"), seed=seed,
                               record=search.SearchRecord(path))
    return seen, result


def test_grid_tries_every_combination_once_in_a_fixed_order():
    block = search.check_search(_block("grid", parameters={"max_iter": _values(10, 20),
                                                           "learning_rate": _values(0.1, 0.2)}),
                                model="hgb", params={})
    seen, result = _record(block)
    assert seen == [{"learning_rate": 0.1, "max_iter": 10}, {"learning_rate": 0.1, "max_iter": 20},
                    {"learning_rate": 0.2, "max_iter": 10}, {"learning_rate": 0.2, "max_iter": 20}]
    assert len(result.trials) == 4 and [v["trial"] for v in result.trials] == [0, 1, 2, 3]
    assert result.candidates[0] == seen[0] and result.stopped_by == "grid"
    assert json.loads(json.dumps(result.candidates[0], sort_keys=True)) == seen[0]


def _approx(candidates):
    return [{k: pytest.approx(v, rel=1e-12) if isinstance(v, float) else v for k, v in c.items()}
            for c in candidates]


@pytest.mark.parametrize("method", ["random", "bayes"])
def test_a_space_written_as_before_draws_the_candidates_it_drew_before(method):
    """The format changed, the draws did not: the same space and seed try the same settings."""
    if method == "bayes":
        pytest.importorskip("optuna")
    block = search.check_search(_block(method, n_trials=8), model="hgb", params={})
    seen, _ = _record(block, score=_pinned_score)
    assert seen == _approx(BEFORE[method])
    lists = search.check_search({"method": "random", "seed": 0, "n_trials": 5,
                                 "parameters": {"max_iter": _values(10, 20, 30), "learning_rate": _values(0.1, 0.2)}},
                                model="hgb", params={})
    assert _record(lists)[0] == BEFORE["random_lists"]


def test_a_constant_is_a_list_of_one_and_draws_nothing_of_its_own():
    """``{value: x}`` and ``{values: [x]}`` try the same settings under every method."""
    pytest.importorskip("optuna")
    for method in ("random", "bayes"):
        as_values = _block(method, n_trials=6, parameters={**SPACE, "n_iter_no_change": _values(7)})
        as_value = _block(method, n_trials=6, parameters={**SPACE, "n_iter_no_change": {"value": 7}})
        first = _record(search.check_search(as_values, model="hgb", params={}), score=_pinned_score)[0]
        second = _record(search.check_search(as_value, model="hgb", params={}), score=_pinned_score)[0]
        assert first == second and all(c["n_iter_no_change"] == 7 for c in first)


@pytest.mark.parametrize("method", ["random", "bayes"])
def test_a_seed_reproduces_the_trials_and_another_seed_changes_them(method):
    if method == "bayes":
        pytest.importorskip("optuna")
    block = search.check_search(_block(method), model="hgb", params={})
    first, _ = _record(block, score=lambda p: p["learning_rate"])
    again, _ = _record(block, score=lambda p: p["learning_rate"])
    other, _ = _record({**block, "seed": 1}, score=lambda p: p["learning_rate"])
    assert first == again and first != other and len(first) == 12
    for p in first:  # every draw inside its range, of its type, Python-native
        assert 0.01 <= p["learning_rate"] <= 0.3 and type(p["learning_rate"]) is float
        assert 15 <= p["max_leaf_nodes"] <= 63 and type(p["max_leaf_nodes"]) is int
        assert 5 <= p["min_samples_leaf"] <= 200 and type(p["min_samples_leaf"]) is int
        assert p["l2_regularization"] in (0.0, 0.1, 1.0)


@pytest.mark.parametrize("method", ["grid", "random", "bayes"])
@pytest.mark.parametrize("greater", [True, False])
def test_every_method_finds_the_setting_known_to_be_best(method, greater):
    """A toy problem: the score peaks (or dips) at l2_regularization 0.1 and max_leaf_nodes 31."""
    if method == "bayes":
        pytest.importorskip("optuna")
    parameters = {"l2_regularization": _values(0.0, 0.1, 1.0), "max_leaf_nodes": _values(15, 31, 63)}
    block = {"method": method, "parameters": parameters, "seed": 3}
    if method != "grid":
        block["n_trials"] = 9 if method == "random" else 40
    block = search.check_search(block, model="hgb", params={})

    def score(p):
        distance = abs(p["l2_regularization"] - 0.1) + abs(p["max_leaf_nodes"] - 31) / 100
        return -distance if greater else distance

    _, result = _record(block, greater=greater, score=score)
    assert result.chosen == {"l2_regularization": 0.1, "max_leaf_nodes": 31}
    assert result.trials[result.chosen_trial]["score"] == result.score


# --- one_of under each method -------------------------------------------------------------

SVC = {"estimator": "sklearn.svm.SVC"}
ONE_OF = {
    "parameters": {"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.001, "max": 100}},
    "one_of": [{"estimator_params.kernel": {"value": "linear"}},
               {"estimator_params.kernel": {"value": "rbf"},
                "estimator_params.gamma": {"distribution": "log_uniform_values", "min": 0.0001, "max": 1}}],
}


def test_grid_tries_each_alternatives_grid_in_turn():
    block = {"method": "grid", "seed": 0, "parameters": {"estimator_params.C": _values(0.1, 1.0)},
             "one_of": [{"estimator_params.kernel": {"value": "linear"}},
                        {"estimator_params.kernel": {"value": "rbf"}, "estimator_params.gamma": _values(0.01, 0.1)}]}
    seen, _ = _record(search.check_search(block, model="sklearn", params=SVC))
    assert seen == [
        {"estimator_params.C": 0.1, "estimator_params.kernel": "linear"},
        {"estimator_params.C": 1.0, "estimator_params.kernel": "linear"},
        {"estimator_params.C": 0.1, "estimator_params.gamma": 0.01, "estimator_params.kernel": "rbf"},
        {"estimator_params.C": 0.1, "estimator_params.gamma": 0.1, "estimator_params.kernel": "rbf"},
        {"estimator_params.C": 1.0, "estimator_params.gamma": 0.01, "estimator_params.kernel": "rbf"},
        {"estimator_params.C": 1.0, "estimator_params.gamma": 0.1, "estimator_params.kernel": "rbf"},
    ]


@pytest.mark.parametrize("method", ["random", "bayes"])
def test_random_and_bayes_draw_an_alternative_then_its_values(method):
    """Each trial holds exactly one alternative's names, inside its ranges; both alternatives are drawn."""
    if method == "bayes":
        pytest.importorskip("optuna")
    block = search.check_search({"method": method, "seed": 0, "n_trials": 40, **ONE_OF}, model="sklearn", params=SVC)
    seen, _ = _record(block, score=lambda p: p["estimator_params.C"])
    linear = {"estimator_params.C", "estimator_params.kernel"}
    for p in seen:
        if p["estimator_params.kernel"] == "linear":
            assert set(p) == linear
        else:
            assert set(p) == linear | {"estimator_params.gamma"} and 0.0001 <= p["estimator_params.gamma"] <= 1
        assert 0.001 <= p["estimator_params.C"] <= 100
    kernels = [p["estimator_params.kernel"] for p in seen]
    assert 5 <= kernels.count("linear") <= 35, kernels
    assert seen == _record(block, score=lambda p: p["estimator_params.C"])[0]  # a seed reproduces them


def test_random_draws_the_alternative_uniformly_by_scikit_learns_rule():
    """``ParameterSampler`` over a list of mappings: an alternative drawn uniformly, then its values."""
    from scipy import stats
    from sklearn.model_selection import ParameterSampler

    block = search.check_search({"method": "random", "seed": 7, "n_trials": 10, **ONE_OF}, model="sklearn",
                                params=SVC)
    seen, _ = _record(block)
    C = stats.loguniform(0.001, 100)
    expected = list(ParameterSampler(
        [{"estimator_params.C": C, "estimator_params.kernel": ["linear"]},
         {"estimator_params.C": C, "estimator_params.kernel": ["rbf"],
          "estimator_params.gamma": stats.loguniform(0.0001, 1)}], n_iter=10, random_state=7))
    assert seen == [{k: (v.item() if hasattr(v, "item") else v) for k, v in sorted(c.items())} for c in expected]


def test_a_bayes_alternative_is_a_categorical_and_a_shared_parameter_keeps_its_name():
    optuna = pytest.importorskip("optuna")
    space = search.check_search({"method": "bayes", "seed": 0, "n_trials": 6, **ONE_OF}, model="sklearn",
                                params=SVC)["space"]
    names = search._optuna_names(space)
    assert names[0]["estimator_params.C"] == names[1]["estimator_params.C"] == "estimator_params.C"
    assert names[0]["estimator_params.kernel"] != names[1]["estimator_params.kernel"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)).ask()
    candidate = search._suggest(trial, space, names)
    assert search.ALTERNATIVE in trial.params and search.ALTERNATIVE not in candidate


# --- choosing ------------------------------------------------------------------------------


def test_a_tie_is_flagged_and_drawn_with_the_rungs_seed_the_same_on_a_rerun():
    """Exact equality is a tie; every tied trial is reported, and the seed draws one."""
    block = search.check_search(_block("grid", parameters={"max_iter": _values(10, 20, 30, 40, 50)}), model="hgb",
                                params={})
    tie = lambda p: 1.0 if p["max_iter"] >= 20 else 0.0  # noqa: E731 -- four trials tie at the best
    drawn = {seed: _record(block, score=tie, seed=seed)[1] for seed in range(12)}
    for seed, result in drawn.items():
        assert result.tied == (1, 2, 3, 4) and result.chosen_trial in result.tied
        assert result.chosen == {"max_iter": 10 * (result.chosen_trial + 1)} and result.score == 1.0
        assert _record(block, score=tie, seed=seed)[1].chosen_trial == result.chosen_trial  # a rerun draws the same
    assert len({r.chosen_trial for r in drawn.values()}) > 1, "the draw depends on the seed, not on the order"
    _, low = _record(block, greater=False, score=lambda p: 0.0 if p["max_iter"] == 30 else 1.0)
    assert low.chosen_trial == 2 and low.tied == (2,)  # no tie: nothing drawn
    assert search.better(1.0, 1.0, greater_is_better=True) is False
    assert search.better(0.5, None, greater_is_better=False) is True


def test_choosing_refuses_a_nan_and_draws_only_among_the_tied():
    assert search.choose([0.2, 0.9, 0.9], greater_is_better=True, seed=3)[1] == (1, 2)
    assert search.choose([0.2, 0.9, 0.9 - 1e-9], greater_is_better=True, seed=3) == (1, (1,))  # a real difference
    with pytest.raises(ValueError, match="NaN"):
        search.choose([0.2, float("nan")], greater_is_better=True, seed=0)


def test_one_score_stored_as_two_floats_is_a_tie_and_drawn_with_the_seed():
    """An AUROC of 21/36 comes out of scikit-learn as both 0.5833333333333333 and 0.5833333333333334, by the order
    its sums were taken in: that is one score, so the seed draws between the two trials and the higher float does not
    win by its last bit. A loss with no bound ties relative to its size."""
    low, high = 0.5833333333333333, 0.5833333333333334
    assert low != high and low == pytest.approx(21 / 36, abs=1e-15)
    drawn = {search.choose([0.5, high, low], greater_is_better=True, seed=seed) for seed in range(12)}
    assert {tied for _, tied in drawn} == {(1, 2)} and {chosen for chosen, _ in drawn} == {1, 2}
    assert search.choose([2.0, low, high], greater_is_better=False, seed=0)[1] == (1, 2)  # lower is better alike
    assert search.choose([1e6, 1e6 + 1e-10, 2e6], greater_is_better=False, seed=0)[1] == (0, 1)
    assert search.choose([1e6, 1e6 + 1e-3], greater_is_better=False, seed=0) == (0, (0,))
    assert search.choose([1.0, float("inf")], greater_is_better=False, seed=0) == (0, (0,))  # inf ties only inf
    assert search.better(high, low, greater_is_better=True) is False  # a tie is never better, as choose reads it
    assert search.better(low + 1e-9, low, greater_is_better=True) is True


def test_a_finished_record_keeps_its_choice_while_it_is_still_one_of_the_best(tmp_path):
    """A record chosen under the exact tie rule (the higher float won) is replayed and rescored as it is: the rounds
    after it were fitted under its setting. Only a fresh record (``--overwrite``) draws among the tie anew."""
    low, high = 0.5833333333333333, 0.5833333333333334
    block = search.check_search(_block("grid", parameters={"max_iter": _values(10, 20, 30)}), model="hgb",
                                params={})
    scores = {10: 0.5, 20: high, 30: low}
    calls = []

    def objective(params, context):
        calls.append(params)
        return {"score": scores[params["max_iter"]]}

    target = search.Target("score", True, "metric")
    seed = next(s for s in range(50) if search.choose([0.5, high, low], greater_is_better=True, seed=s)[0] == 2)
    path = tmp_path / "searches" / "search-0123456789abcdef.json"
    assert search.run_search(block, objective, target=target, seed=seed, record=search.SearchRecord(path)).chosen == {
        "max_iter": 30}
    written = json.loads(path.read_text(encoding="utf-8"))
    written["chosen"] = {**written["chosen"], "setting": written["visits"][1]["setting"], "trial": 1, "score": high,
                         "tied": []}  # as the exact rule chose and recorded it
    path.write_text(json.dumps(written), encoding="utf-8", newline="\n")
    before, calls[:] = path.read_text(encoding="utf-8"), []
    replayed = search.run_search(block, objective, target=target, seed=seed, record=search.SearchRecord(path))
    assert replayed.chosen == {"max_iter": 20} and replayed.chosen_trial == 1 and replayed.tied == (1,)
    assert path.read_text(encoding="utf-8") == before and calls == []  # nothing fitted, nothing rewritten
    afresh = search.run_search(block, objective, target=target, seed=seed,
                               record=search.SearchRecord(path, fresh=True))
    assert afresh.chosen == {"max_iter": 30} and afresh.tied == (1, 2)


def test_a_trial_that_scores_nan_is_a_failed_trial_and_a_search_of_nothing_else_fails():
    """A non-finite target fails the trial, not the search; with no successful trial
    the search fails, naming the reason."""
    block = search.check_search(_block("grid", parameters={"max_iter": _values(10, 20, 30)}), model="hgb",
                                params={})
    seen, result = _record(block, score=lambda p: float("nan") if p["max_iter"] == 20 else p["max_iter"])
    assert len(seen) == 3 and result.n_failed == 1 and result.chosen == {"max_iter": 30}
    assert result.trials[1]["status"] == "failed" and "not finite" in result.trials[1]["reason"]
    with pytest.raises(search.SearchFailed, match="no successful trial"):
        _record(block, score=lambda p: float("nan"))


@pytest.mark.parametrize("model, spec, message", [
    (search.Distribution, {"distribution": "uniform", "min": 0.3, "max": 0.1}, "below max"),
    (search.Distribution, {"distribution": "uniform", "min": 0.1, "max": 0.3, "q": 1}, "q goes with"),
    (search.Distribution, {"distribution": "log_uniform_values", "min": 0, "max": 1}, "above 0"),
    (search.Distribution, {"distribution": "q_log_uniform_values", "min": 1, "max": 9}, "q: 1 only"),
    (search.Distribution, {"distribution": "int_uniform", "min": 1.5, "max": 9}, "whole numbers"),
    (search.Values, {"values": [1, 1]}, "listed twice"),
])
def test_a_parameter_forms_rules_are_its_models_own(model, spec, message):
    """One declaration: the Pydantic model refuses what the loader refuses, not only the loader."""
    import pydantic

    with pytest.raises(pydantic.ValidationError, match=message):
        model.model_validate(spec)


def test_equivalent_spellings_of_a_choice_share_one_id():
    """A whole number on a float parameter is that float: ``C`` at ``[1, 2]`` and ``[1.0, 2.0]`` is one search."""
    from riseup.models.io import runs

    def checked(values, model="logreg"):
        return search.check_search({"method": "grid", "seed": 0, "parameters": {"C": {"values": values}}},
                                   model=model, params={})

    whole, decimal = checked([1, 2]), checked([1.0, 2.0])
    assert whole == decimal and whole["space"][0]["C"]["values"] == [1.0, 2.0]
    assert all(type(v) is float for v in whole["space"][0]["C"]["values"])
    assert runs._canonical_json(whole) == runs._canonical_json(decimal)
    constant = search.check_search({"method": "grid", "seed": 0, "parameters": {"C": {"value": 1}}},
                                   model="logreg", params={})
    assert constant["space"][0]["C"] == {"kind": "constant", "value": 1.0}
    # a union keeps each value's own member: max_features' 1 is a count, 1.0 a share
    forest = search.check_search({"method": "grid", "seed": 0, "parameters": {"max_features": {"values": [1, 1.0]}}},
                                 model="random_forest", params={})
    assert forest["space"][0]["max_features"]["values"] == [1, 1.0]
    with pytest.raises(ValueError, match="listed twice once read"):
        checked([1, 1.0])


def test_the_reason_scikit_learns_searches_are_not_used_holds_under_every_protocol():
    """By default scikit-learn's searches split rows, but given ``cv=GroupKFold`` and groups they split people, and
    under ``nested_cv`` with ``inner: "cv"`` RISE UP too chooses on folds of the data it refits on: the reasons that
    hold everywhere are the service's own (array rungs, a record that resumes, the bayes method)."""
    said = " ".join(search.__doc__.split())
    assert "their cross-validation splits rows, where" not in said
    assert "they would choose on cross-validation folds" not in said
    assert "By default they split rows and score rows" in said and "GroupKFold" in said
    assert "the split alone is no reason" in said
    assert "a network is no scikit-learn estimator" in said and "bayes" in search.METHODS
