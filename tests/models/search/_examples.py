"""Search files shared by the search tests.

``SPEC_EXAMPLE_YAML`` is the search file example of ``models/search.py``'s module
docstring; ``SPEC_EXAMPLE`` is the same search as an inline mapping, and
``SPEC_EXAMPLE_SHUFFLED`` the same again with every mapping's keys in another
order. ``SPEC_EXAMPLE_NORMALISED`` is its normalised form.
"""

from __future__ import annotations

import copy

SPEC_EXAMPLE_YAML = """\
method: random                 # grid | random | bayes            (required)
seed: 0                        # which candidates are tried         (required)
n_trials: 40                   # random and bayes: required; grid: refused
stop:                          # optional; the first met ends the search
  target: 0.80                 #   the target reaches this value
  patience: 10                 #   trials without improvement ...
  min_delta: 0.001             #   ... by more than this
parameters:                    # dotted names, shared by every alternative
  estimator_params.C: {distribution: log_uniform_values, min: 0.001, max: 100}
one_of:                        # optional alternatives
  - estimator_params.kernel: {value: linear}
  - estimator_params.kernel: {value: rbf}
    estimator_params.gamma: {distribution: log_uniform_values, min: 0.0001, max: 1}
"""

SPEC_EXAMPLE = {
    "method": "random",
    "seed": 0,
    "n_trials": 40,
    "stop": {"target": 0.80, "patience": 10, "min_delta": 0.001},
    "parameters": {
        "estimator_params.C": {"distribution": "log_uniform_values", "min": 0.001, "max": 100},
    },
    "one_of": [
        {"estimator_params.kernel": {"value": "linear"}},
        {
            "estimator_params.kernel": {"value": "rbf"},
            "estimator_params.gamma": {"distribution": "log_uniform_values", "min": 0.0001, "max": 1},
        },
    ],
}

#: The same search, every mapping's keys in reverse order (lists keep theirs:
#: the order of alternatives and of values is part of a search).
SPEC_EXAMPLE_SHUFFLED = {
    "one_of": [
        {"estimator_params.kernel": {"value": "linear"}},
        {
            "estimator_params.gamma": {"max": 1, "min": 0.0001, "distribution": "log_uniform_values"},
            "estimator_params.kernel": {"value": "rbf"},
        },
    ],
    "parameters": {
        "estimator_params.C": {"max": 100, "min": 0.001, "distribution": "log_uniform_values"},
    },
    "stop": {"min_delta": 0.001, "patience": 10, "target": 0.80},
    "n_trials": 40,
    "seed": 0,
    "method": "random",
}

#: The same search as YAML, keys in yet another order and in block style.
SPEC_EXAMPLE_YAML_REORDERED = """\
parameters:
  estimator_params.C:
    max: 100
    distribution: log_uniform_values
    min: 0.001
one_of:
  - estimator_params.kernel:
      value: linear
  - estimator_params.gamma:
      min: 0.0001
      max: 1
      distribution: log_uniform_values
    estimator_params.kernel:
      value: rbf
seed: 0
stop:
  patience: 10
  min_delta: 0.001
  target: 0.80
n_trials: 40
method: random
"""

_C = {"kind": "float", "low": 0.001, "high": 100.0, "log": True}

#: The normalised form of the example: one entry per alternative, each
#: holding the shared ``parameters`` and its own.
SPEC_EXAMPLE_NORMALISED = {
    "method": "random",
    "seed": 0,
    "n_trials": 40,
    "stop": {"target": 0.80, "patience": 10, "min_delta": 0.001},
    "space": [
        {
            "estimator_params.C": dict(_C),
            "estimator_params.kernel": {"kind": "constant", "value": "linear"},
        },
        {
            "estimator_params.C": dict(_C),
            "estimator_params.kernel": {"kind": "constant", "value": "rbf"},
            "estimator_params.gamma": {"kind": "float", "low": 0.0001, "high": 1.0, "log": True},
        },
    ],
}


def example() -> dict:
    """A fresh deep copy of :data:`SPEC_EXAMPLE`."""
    return copy.deepcopy(SPEC_EXAMPLE)
