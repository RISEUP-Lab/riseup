"""Keeping more than the deployable model: ``keep_weights``, ``top_k``, and the weights budget.

What it pins:

- **the field**: a rung's ``keep_weights`` is ``"chosen"`` (the default, resolved, so
  writing it moves nothing), ``"top_k"`` with ``top_k: k`` (a whole number >= 1), or
  ``"all"``; anything else refused at load, naming the field (not as an unknown field);
  ``top_k`` without ``"top_k"`` refused; a set value enters the experiment's identity;
  **no round moves** with it: another experiment over the same rungs with another
  ``keep_weights`` fits no new round;
- **``top_k``**: the *k* best settings' select-round weights are kept,
  best by the target's direction (here the Brier score, lower is better), the deployable
  refit kept as well; maintained live: **at most k + 1 weight sets on disk during the
  search, k after it** (watched through ``models.search.run_search``, the search service,
  by wrapping each trial's objective); **a tie at the edge** is drawn with the
  seed -- the same draw again on a refit -- and recorded, naming both tied settings;
- **``all``**: every setting's select-round weights are kept;
- **weights survive**: weights one experiment kept survive another experiment that skips
  their rounds;
- **the weights budget**: ``--dry-run`` prints the weights estimate;
  ``--weights-budget-gib G`` refuses at planning, ``--dry-run`` included, when the
  estimate exceeds it, fitting nothing; the library refuses the same through
  ``ExperimentOptions(weights_budget_gib=G)``; the estimate grows with what is kept
  (``"all"`` above ``"chosen"``, found by bisecting the budget, so no printed format is
  assumed).

Conventions these tests assume: "the k best settings' weights" counts **select
rounds** holding ``model/``, the deployable refit kept beside them (it is always
kept); where the tie is recorded is open, so any JSON document under the learner, or the
experiment record, holding under a key naming a tie both tied settings (their 16-hex
hashes or their trial numbers) is read as the record.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import re

import pytest

from riseup import experiments
from riseup.models import experiment as ex
from riseup.models import search
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

BRIER = {"metric": "brier", "level": "participant"}
SEARCHED = {"early_stopping": False, "min_samples_leaf": 5}
#: Five settings whose Brier scores differ (more boosting iterations, sharper probabilities).
FIVE = {"method": "grid", "seed": 0, "parameters": {"max_iter": {"values": [2, 4, 8, 16, 32]}}}
#: Three settings: one clearly best (30 iterations), two that tie exactly below it (2 iterations; without early
#: stopping ``n_iter_no_change`` changes nothing), so with k = 2 the tie sits at the edge.
EDGE_TIE = {"method": "grid", "seed": 0, "parameters": {}, "one_of": [
    {"max_iter": {"value": 30}},
    {"max_iter": {"value": 2}, "n_iter_no_change": {"values": [5, 10]}},
]}
K = 2


def _rung(search_block: dict, **keep) -> dict:
    return {"model": "hgb", "params": SEARCHED, "sources": [kr.FEATURES], "search": search_block, **keep}


def _raw(**keep) -> dict:
    return {
        "task": dict(kr.TASK), "protocol": "single_split", "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"grid": _rung(FIVE, **keep)}, "selection": dict(BRIER),
        "metrics": {"report": ["auroc", "brier"], "threshold_policy": None},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0,
    }


def _root(directory: pathlib.Path) -> pathlib.Path:
    root = kr.write_root(directory / "root")
    kr.build_features(root)
    return root


def _select_weights(root: pathlib.Path) -> list[kr.Round]:
    return [r for r in kr.tree(root) if r.role == "select" and r.holds_model()]


# --- the field ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("keep", [{}, {"keep_weights": "chosen"}, {"keep_weights": "top_k", "top_k": 2},
                                  {"keep_weights": "all"}], ids=["absent", "chosen", "top_k", "all"])
def test_keep_weights_takes_its_three_values(keep):
    spec = ex.load_experiment(_raw(**keep))
    assert [r.base for r in spec.rungs] == ["grid"]


@pytest.mark.parametrize("keep, named", [
    ({"keep_weights": "best"}, ("chosen", "top_k", "all")),
    ({"keep_weights": None}, ("keep_weights",)),
    ({"top_k": 2}, ("keep_weights", "top_k")),
    ({"keep_weights": "top_k"}, ("top_k",)),
    ({"keep_weights": "top_k", "top_k": 0}, ("top_k",)),
    ({"keep_weights": "top_k", "top_k": -1}, ("top_k",)),
    ({"keep_weights": "top_k", "top_k": 1.5}, ("top_k",)),
    ({"keep_weights": "top_k", "top_k": True}, ("top_k",)),
    ({"keep_weights": "all", "top_k": 2}, ("top_k",)),
    ({"keep_weights": "chosen", "top_k": 2}, ("top_k",)),
], ids=["unknown-value", "null", "top_k-alone", "top_k-missing", "zero", "negative", "fraction", "bool",
        "all-with-k", "chosen-with-k"])
def test_a_malformed_keep_weights_is_refused_at_load_naming_it(keep, named):
    with pytest.raises(ex.ExperimentError) as refused:
        ex.load_experiment(_raw(**keep))
    message = str(refused.value)
    assert "unknown field" not in message, f"keep_weights/top_k are a rung's fields: {message}"
    assert all(word in message for word in named), message


def test_writing_the_default_moves_nothing_and_a_set_value_enters_the_identity():
    absent = ex.load_experiment(_raw()).raw
    assert ex.load_experiment(_raw(keep_weights="chosen")).raw == absent
    assert ex.load_experiment(_raw(keep_weights="top_k", top_k=K)).raw != absent
    assert ex.load_experiment(_raw(keep_weights="all")).raw != absent


def test_a_rung_under_apply_takes_no_keep_weights():
    raw = {k: v for k, v in _raw().items() if k != "selection"}
    raw.update(protocol="apply", rungs={"m": {"kept": "ex-0123456789abcdef/grid", "keep_weights": "all"}})
    with pytest.raises(ex.ExperimentError, match="keep_weights"):
        ex.load_experiment(raw)


# --- top_k, run: live, at most k + 1 during the search, k after ------------------------------------


@dataclasses.dataclass
class Watched:
    root: pathlib.Path
    run: experiments.ExperimentRun
    counts: list[tuple[str, int]]

    @property
    def analysis_id(self) -> str:
        return self.run.scored["analysis_id"]


@contextlib.contextmanager
def _watching(root: pathlib.Path, counts: list):
    """Count the select rounds holding weights before and after every trial of every search, and when it returns."""
    real = search.run_search

    def spy(search_block, objective, *args, **kwargs):
        def counted(*a, **kw):
            counts.append(("before", len(_select_weights(root))))
            try:
                return objective(*a, **kw)
            finally:
                counts.append(("after", len(_select_weights(root))))

        try:
            return real(search_block, counted, *args, **kwargs)
        finally:
            counts.append(("returned", len(_select_weights(root))))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search, "run_search", spy)
        yield


def _watched_run(directory: pathlib.Path, rungs: dict, *, root: pathlib.Path | None = None,
                 name: str = "experiment.json", **run_kwargs) -> Watched:
    root = root or _root(directory)
    counts: list[tuple[str, int]] = []
    path = kr.spec(directory / "specs", rungs=rungs, name=name, selection=BRIER)
    with _watching(root, counts):
        run = experiments.run(root, path, progress=False, **run_kwargs)
    return Watched(root, run, counts)


@pytest.fixture(scope="module")
def top_k(tmp_path_factory) -> Watched:
    return _watched_run(tmp_path_factory.mktemp("top-k"), {"grid": _rung(FIVE, keep_weights="top_k", top_k=K)})


def test_top_k_holds_at_most_k_plus_one_weight_sets_during_the_search_and_k_after(top_k):
    trials = [n for when, n in top_k.counts if when == "before"]
    assert len(trials) == 5, f"the search service saw {len(trials)} trials of the five settings: {top_k.counts}"
    assert max(n for _, n in top_k.counts) <= K + 1, top_k.counts
    assert len(_select_weights(top_k.root)) == K


def _targets(root: pathlib.Path) -> dict[str, tuple[float, kr.Round]]:
    """Setting hash -> (its select round's target value, the round)."""
    out = {}
    for r in kr.tree(root):
        if r.role == "select":
            out[r.setting_hash] = (kr.metric_target(r.path), r)
    return out


def test_top_k_keeps_the_k_best_settings_select_weights_and_the_deployable_refit(top_k):
    scores = _targets(top_k.root)
    assert len(scores) == 5
    best = sorted(scores, key=lambda s: scores[s][0])[:K]  # the Brier score: lower is better
    assert {r.setting_hash for r in _select_weights(top_k.root)} == set(best)
    kept = kr.kept_round(top_k.root, top_k.analysis_id, "grid")
    assert kept.role == "refit" and kept.holds_model()
    assert kept.setting_hash == best[0]


def test_another_experiment_over_the_rounds_fits_none_and_keeps_what_the_first_kept(top_k):
    """keep_weights moves no round; the weights top_k kept survive an experiment that skips their rounds (15)."""
    before = {r.rel for r in kr.tree(top_k.root)}
    weights = {r.rel for r in _select_weights(top_k.root)}
    again = _watched_run(top_k.root.parent, {"grid_chosen": _rung(FIVE)}, root=top_k.root, name="chosen.json")
    assert again.analysis_id != top_k.analysis_id
    assert {r.rel for r in kr.tree(top_k.root)} == before, "another keep_weights moved a round"
    assert {r.rel for r in _select_weights(top_k.root)} == weights


def test_keep_weights_all_keeps_every_settings_select_weights(tmp_path):
    ran = _watched_run(tmp_path, {"grid": _rung(FIVE, keep_weights="all")})
    held = _select_weights(ran.root)
    assert len(held) == 5 and len({r.setting_hash for r in held}) == 5
    assert kr.kept_round(ran.root, ran.analysis_id, "grid").holds_model()


# --- a tie at the edge ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def edge(tmp_path_factory) -> Watched:
    return _watched_run(tmp_path_factory.mktemp("edge"), {"edge": _rung(EDGE_TIE, keep_weights="top_k", top_k=K)})


def _settings(root: pathlib.Path) -> dict[str, dict]:
    """Setting hash -> its setting.json, for the select rounds' settings."""
    return {r.setting_hash: json.loads((r.setting / "setting.json").read_text(encoding="utf-8"))
            for r in kr.tree(root) if r.role == "select"}


def _max_iter(setting: dict) -> int:
    (value,) = set(kr.values_under(setting, r"^max_iter$"))
    return int(value)


def test_the_fixture_ties_two_settings_exactly_below_a_better_one(edge):
    scores = _targets(edge.root)
    settings = _settings(edge.root)
    best = [s for s in settings if _max_iter(settings[s]) == 30]
    tied = sorted(s for s in settings if _max_iter(settings[s]) == 2)
    assert len(best) == 1 and len(tied) == 2
    assert scores[tied[0]][0] == scores[tied[1]][0], "the two settings below the best must tie exactly"
    assert scores[best[0]][0] < scores[tied[0]][0]


def _tied(edge: Watched) -> tuple[str, list[str]]:
    settings = _settings(edge.root)
    best = next(s for s in settings if _max_iter(settings[s]) == 30)
    return best, sorted(s for s in settings if _max_iter(settings[s]) == 2)


def test_a_tie_at_the_edge_keeps_one_of_the_tied_settings(edge):
    best, tied = _tied(edge)
    kept = {r.setting_hash for r in _select_weights(edge.root)}
    assert best in kept and len(kept) == K and len(kept & set(tied)) == 1, (kept, best, tied)


def test_a_tie_at_the_edge_is_recorded_naming_both_tied_settings(edge):
    best, tied = _tied(edge)
    learner = kr.kept_round(edge.root, edge.analysis_id, "edge").learner
    trials = {}
    for record in kr.searches(learner):
        for visit in record.get("visits", []):
            trials[visit["setting"]] = visit["trial"]
    names = [(tied[0], tied[1])]
    if all(s in trials for s in tied):
        names.append((trials[tied[0]], trials[tied[1]]))
    documents = list(kr.json_documents(learner))
    documents.append(("record.json", kr.record(edge.root, edge.analysis_id)))

    def names_both(value) -> bool:
        flat = json.dumps(value)
        if all(a in flat for a in tied):
            return True
        items = value if isinstance(value, list) else [value]
        numbers = {v for item in items for v in (item if isinstance(item, list) else [item]) if isinstance(v, int)}
        return any(isinstance(a, int) and {a, b} <= numbers for a, b in names)

    found = [str(path) for path, doc in documents for value in kr.values_under(doc, r"tie") if names_both(value)]
    assert found, f"no record names the tie at the edge between settings {tied} (trials {trials})"


def test_a_tie_at_the_edge_is_drawn_with_the_seed_so_a_refit_draws_it_again(edge):
    first = {r.setting_hash for r in _select_weights(edge.root)}
    rerun = _watched_run(edge.root.parent, {"edge": _rung(EDGE_TIE, keep_weights="top_k", top_k=K)},
                         root=edge.root, name="again.json", overwrite=True)
    assert rerun.analysis_id == edge.analysis_id
    assert {r.setting_hash for r in _select_weights(edge.root)} == first


# --- the weights budget -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def budget_root(tmp_path_factory) -> pathlib.Path:
    return _root(tmp_path_factory.mktemp("weights-budget"))


def _spec_for(directory: pathlib.Path, keep: dict, name: str) -> pathlib.Path:
    return kr.spec(directory, rungs={"grid": _rung(FIVE, **keep)}, name=name, selection=BRIER)


SIZE = re.compile(r"\d[\d.,]*\s*(bytes|B|KiB|MiB|GiB|kB|MB|GB)\b")


@pytest.mark.parametrize("flag", [[], ["--weights-budget-gib", "100"]], ids=["no-budget", "within-budget"])
def test_the_dry_run_prints_the_weights_estimate(budget_root, tmp_path, capsys, flag):
    path = _spec_for(tmp_path, {}, "dry.json")
    assert kr.run_experiment(budget_root, path, "--dry-run", *flag) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if re.search(r"weight", line, re.IGNORECASE)]
    assert any(SIZE.search(line) for line in lines), f"no weights estimate printed: {lines}"
    assert not kr.tree(budget_root)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "run"])
def test_an_estimate_over_the_weights_budget_is_refused_at_planning_and_fits_nothing(budget_root, tmp_path, capsys,
                                                                                     dry_run):
    path = _spec_for(tmp_path, {"keep_weights": "all"}, "over.json")
    before = kr.analysis_ids(budget_root)
    code = kr.run_experiment(budget_root, path, "--weights-budget-gib", "1e-9", *(["--dry-run"] if dry_run else []))
    out = capsys.readouterr()
    message = out.out + out.err
    assert code not in (0, None), message[-2000:]
    assert re.search(r"weight", message, re.I) and re.search(r"budget", message, re.I), message[-2000:]
    assert not re.search(r"not (yet )?built|unrecognized arguments", message, re.IGNORECASE), message[-2000:]
    assert not kr.tree(budget_root) and kr.analysis_ids(budget_root) == before


def test_the_library_refuses_the_same_through_its_options(budget_root, tmp_path):
    path = _spec_for(tmp_path, {"keep_weights": "all"}, "library.json")
    options = ex.ExperimentOptions(weights_budget_gib=1e-9)
    with pytest.raises(Exception) as refused:
        experiments.run(budget_root, path, options=options, progress=False)
    message = str(refused.value)
    assert re.search(r"weight", message, re.IGNORECASE) and not re.search(r"not (yet )?built", message, re.I), message
    assert not kr.tree(budget_root)


def _smallest_passing_exponent(root: pathlib.Path, path: pathlib.Path, capsys) -> int:
    """The smallest whole e such that a budget of 2**e GiB passes the dry run (the estimate's binary order)."""

    def passes(e: int) -> bool:
        code = kr.run_experiment(root, path, "--dry-run", "--weights-budget-gib", repr(2.0 ** e))
        capsys.readouterr()
        return code == 0

    low, high = -45, 10
    assert not passes(low), "a budget of 2**-45 GiB (under a byte) passed: no estimate is checked"
    assert passes(high), "a budget of 1 TiB was refused"
    while high - low > 1:
        middle = (low + high) // 2
        if passes(middle):
            high = middle
        else:
            low = middle
    return high


def test_the_estimate_grows_with_what_is_kept(budget_root, tmp_path, capsys):
    chosen = _smallest_passing_exponent(budget_root, _spec_for(tmp_path, {}, "chosen.json"), capsys)
    every = _smallest_passing_exponent(budget_root, _spec_for(tmp_path, {"keep_weights": "all"}, "all.json"), capsys)
    assert every > chosen, f"keeping all five settings' weights is estimated at 2**{every} GiB, the deployable " \
                           f"model alone at 2**{chosen}"
    assert not kr.tree(budget_root)
