"""Experiments with a model that could not be scored on its selection data, recorded on a fixture root.

The kept-models fixture root (``tests.models._kept_root``: 36 invented people in three parts) runs a clustering
``nested_cv`` experiment with ``inner: "holdout"`` (outer round *k* evaluates part *k* and chooses on part
(*k* + 1) mod 3), chosen by the silhouette, with three rungs: ``kmeans`` and ``gmm`` each searching two numbers of
clusters, and the trivial baseline ``floor`` (``dummy_cluster``), which reports no silhouette, so it is fitted and
scored and never competes. A model is made to fail by its silhouette coming out undefined on the keys of a part
(as a Gaussian mixture that puts every left-out person in one cluster does): :func:`failing` patches
``ClusterModel.report_selection`` for the time of the run.

The cases (:data:`CASES`), each a record the Results tab reads:

- ``some_rounds``: ``gmm`` cannot be scored in round 1 (its select part, part 2): it has no model there, is
  left out of leaderboard (b) and keeps no model; round 1 chooses among the others.
- ``every_round``: ``gmm`` cannot be scored in any round: no setting of it is ever chosen, and it keeps no
  model; ``kmeans`` is chosen.
- ``no_overall``: ``kmeans`` cannot be scored in round 0 and ``gmm`` in round 1, so every round chooses, yet
  no model was scored in every round: nothing is chosen overall, and (b) holds the floor and the procedure's row
  ``overall_choice@rounds``.

And :data:`NOTHING_CHOSEN_FAILURES`: ``kmeans`` and ``gmm`` both unscorable in round 1, the run that stops
(``experiments.NothingChosen``) and records nothing.

Use :func:`write_case`; it returns the root and the experiment's ``analysis_id``.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import shutil
import typing as t

from tests.models import _kept_root as kr

#: The cases :func:`write_case` writes, each rung's model -> the parts on whose keys its silhouette is undefined.
CASES: dict[str, dict[str, frozenset[int]]] = {
    "some_rounds": {"gaussian_mixture": frozenset({2})},
    "every_round": {"gaussian_mixture": frozenset({0, 1, 2})},
    "no_overall": {"kmeans": frozenset({1}), "gaussian_mixture": frozenset({2})},
}

#: The run that stops: in round 1 (select part 2) no competing model can be scored.
NOTHING_CHOSEN_FAILURES: dict[str, frozenset[int]] = {"kmeans": frozenset({2}), "gaussian_mixture": frozenset({2})}

#: The clustering task over the fixture's labelling ``mood``.
TASK: dict[str, t.Any] = {**{k: v for k, v in kr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}

_SEARCH = {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3]}}}

#: The three rungs.
RUNGS: dict[str, dict[str, t.Any]] = {
    "kmeans": {"model": "kmeans", "sources": [kr.FEATURES], "params": {}, "search": _SEARCH},
    "gmm": {"model": "gaussian_mixture", "sources": [kr.FEATURES], "params": {"covariance_type": "diag"},
            "search": _SEARCH},
    "floor": {"model": "dummy_cluster", "params": {"n_clusters": 2}},
}


def base_root(directory: pathlib.Path) -> pathlib.Path:
    """The fixture root with its feature store, written into ``directory`` (copy it per case: rounds are shared)."""
    root = kr.write_root(pathlib.Path(directory))
    kr.build_features(root)
    return root


def spec(directory: pathlib.Path, *, protocol: str = "nested_cv", inner: str | None = "holdout",
         rungs: t.Mapping[str, t.Any] | None = None, name: str = "experiment.json") -> pathlib.Path:
    """The cases' experiment spec (or ``rungs`` instead of :data:`RUNGS`), written into ``directory``."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    body = {
        "task": dict(TASK), "protocol": protocol, "weighting": "none",
        "level_aggregation": {"units": "key_value", "blocks": "mean"}, "rungs": dict(rungs or RUNGS),
        "selection": {"metric": "silhouette", "level": "participant"},
        "metrics": {"report": ["ami", "silhouette"], "threshold_policy": None},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0,
    }
    if protocol == "nested_cv":
        body["inner"] = inner
    path = directory / name
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def part_people(parts: t.Iterable[int]) -> set[str]:
    """The people of the fixture's ``parts``."""
    wanted = set(parts)
    return {pid for i, pid in enumerate(kr.people()) if kr.part_of(i) in wanted}


@contextlib.contextmanager
def failing(failures: t.Mapping[str, t.Iterable[int]]) -> t.Iterator[None]:
    """While open, each named model's silhouette is undefined (``None``) on keys all of one of its parts.

    ``failures`` is a model key -> the parts. The select rounds' criteria are what the choice reads; a refit
    scoring one of those parts as its evaluation part reports it undefined too.
    """
    from riseup.models.tabular import models

    people = {key: part_people(parts) for key, parts in failures.items()}
    original = models.ClusterModel.report_selection

    def report_selection(self, X, *, keys=None):
        out = original(self, X, keys=keys)
        bad = people.get(self.key)
        if bad and keys is not None and len(keys) and set(keys["participant_id"].astype(str)) <= bad:
            out = {**out, "silhouette": None}
        return out

    models.ClusterModel.report_selection = report_selection
    try:
        yield
    finally:
        models.ClusterModel.report_selection = original


def run(root: pathlib.Path, spec_path: pathlib.Path, failures: t.Mapping[str, t.Iterable[int]],
        *extra: t.Any) -> int:
    """The runner on ``spec_path`` with ``failures`` in place; its exit code."""
    with failing(failures):
        return kr.run_experiment(root, spec_path, *extra)


def write_case(directory: pathlib.Path, case: str, *, base: pathlib.Path | None = None) -> tuple[pathlib.Path, str]:
    """The root holding case ``case``'s record (:data:`CASES`), written into ``directory``.

    ``base`` is a root :func:`base_root` wrote, copied rather than built again; without it one is built.

    Returns
    -------
    (root, analysis_id) : tuple
    """
    if case not in CASES:
        raise ValueError(f"case {case!r} is not one of {sorted(CASES)}")
    directory = pathlib.Path(directory)
    if base is None:
        root = base_root(directory / "root")
    else:
        root = directory / "root"
        shutil.copytree(base, root)
    code = run(root, spec(root / "specs"), CASES[case])
    if code != 0:
        raise RuntimeError(f"case {case!r}: the runner exited {code}")
    (analysis_id,) = kr.analysis_ids(root)
    return root, analysis_id
