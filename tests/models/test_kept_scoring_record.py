"""The scoring record: the claim on the rounds an experiment keeps as scoring models.

What it pins, on a run tree written by hand (no model is fitted):

- ``kept.write_scoring_records`` writes one record per learner,
  ``learner-*/kept/scoring-<h16>.json``, *h16* the hash of the learner's round ids sorted, its body
  exactly ``{"rounds": [sorted ids], "analysis_id": str or null}``; written again with the same
  rounds it is the same file, holding the id last given;
- ``kept.read_scoring_record`` is its gate: a record off the contract is refused with the reason;
- **a pool cutting back spares a claimed round**: ``SelectKeeper._release`` deletes the weights of a
  setting leaving its pool unless a pointer, another weights record or a scoring record claims them,
  and a claim by a scoring record is honoured as a pointer's is.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest

from riseup.models import kept
from riseup.models.io import artifacts, runs

H = "0123456789abcdef"
TASK = f"task-mood-{H}"


def _round(learner: str, setting: str, name: str) -> str:
    return f"{TASK}/learner-{learner}-{H}/setting-{setting}/round-{name}"


def _fake_round(root: pathlib.Path, round_id: str) -> pathlib.Path:
    """A complete round holding a whole model (``artifacts.has_model`` reads the files' presence)."""
    directory = root / "runs" / round_id
    (directory / "model").mkdir(parents=True)
    (directory / "model" / artifacts.SKOPS_NAME).write_bytes(b"weights")
    (directory / "manifest.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8", newline="\n")
    return directory


A = _round("hgb", "a" * 16, f"select-{'1' * 16}")
B = _round("hgb", "b" * 16, f"select-{'2' * 16}")
REFIT_0 = _round("hgb", "c" * 16, f"o0-refit-{'3' * 16}")
REFIT_1 = _round("hgb", "c" * 16, f"o1-refit-{'4' * 16}")
OTHER = _round("logreg", "d" * 16, f"o0-refit-{'5' * 16}")


# --- the record ---------------------------------------------------------------------------------


def test_one_record_per_learner_named_by_the_hash_of_its_sorted_rounds(tmp_path):
    written = kept.write_scoring_records(tmp_path, [REFIT_1, OTHER, REFIT_0], analysis_id=None)
    assert len(written) == 2
    bodies = {pathlib.Path(p).parent.parent.name: json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
              for p in written}
    assert bodies[f"learner-hgb-{H}"] == {"rounds": [REFIT_0, REFIT_1], "analysis_id": None}
    assert bodies[f"learner-logreg-{H}"] == {"rounds": [OTHER], "analysis_id": None}
    for path in written:
        body = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        assert pathlib.Path(path).name == f"scoring-{runs.h16(sorted(body['rounds']))}.json"
        assert kept.SCORING_RECORD.fullmatch(pathlib.Path(path).name)
        assert pathlib.Path(path).parent.name == runs.KEPT_DIRNAME
        assert kept.read_scoring_record(path) == body


def test_written_again_it_is_the_same_file_holding_the_id_last_given(tmp_path):
    first = kept.write_scoring_records(tmp_path, [REFIT_0, REFIT_1], analysis_id=None)
    again = kept.write_scoring_records(tmp_path, [REFIT_1, REFIT_0], analysis_id="ex-" + H)
    assert first == again
    assert kept.read_scoring_record(again[0]) == {"rounds": [REFIT_0, REFIT_1], "analysis_id": "ex-" + H}
    assert len(list((tmp_path / "runs").rglob("scoring-*.json"))) == 1


def test_written_again_with_no_id_it_keeps_the_id_it_holds(tmp_path):
    """``None`` is "not known yet" (a run's rounds fitted before its record exists): it erases no id."""
    kept.write_scoring_records(tmp_path, [REFIT_0], analysis_id="ex-" + H)
    (path,) = kept.write_scoring_records(tmp_path, [REFIT_0], analysis_id=None)
    assert kept.read_scoring_record(path)["analysis_id"] == "ex-" + H


def test_no_round_writes_nothing(tmp_path):
    assert kept.write_scoring_records(tmp_path, []) == []
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("body, named", [
    ({"rounds": [REFIT_0]}, "exactly"),
    ({"rounds": [REFIT_0], "analysis_id": None, "extra": 1}, "exactly"),
    ({"rounds": [], "analysis_id": None}, "sorted and unique"),
    ({"rounds": [REFIT_1, REFIT_0], "analysis_id": None}, "sorted and unique"),
    ({"rounds": [REFIT_0, REFIT_0], "analysis_id": None}, "sorted and unique"),
    ({"rounds": [REFIT_0], "analysis_id": 7}, "string or null"),
    ({"rounds": [REFIT_0, OTHER], "analysis_id": None}, "one learner"),
], ids=["missing", "extra", "empty", "unsorted", "repeated", "id-not-a-string", "two-learners"])
def test_the_gate_refuses_a_record_off_its_contract(tmp_path, body, named):
    path = tmp_path / "scoring-0000000000000000.json"
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    with pytest.raises(kept.KeptRefused, match=named):
        kept.read_scoring_record(path)


def test_the_gate_refuses_a_record_not_named_by_its_rounds(tmp_path):
    path = kept.write_scoring_records(tmp_path, [REFIT_0])[0]
    moved = pathlib.Path(path).with_name("scoring-ffffffffffffffff.json")
    pathlib.Path(path).rename(moved)
    with pytest.raises(kept.KeptRefused, match="not written for these rounds"):
        kept.read_scoring_record(moved)


def test_a_scoring_round_gets_no_kept_json_of_its_record(tmp_path):
    """The record claims the rounds; it writes nothing into them."""
    directory = _fake_round(tmp_path, REFIT_0)
    before = sorted(p.relative_to(directory) for p in directory.rglob("*"))
    kept.write_scoring_records(tmp_path, [REFIT_0], analysis_id="ex-" + H)
    assert sorted(p.relative_to(directory) for p in directory.rglob("*")) == before
    assert not (directory / runs.KEPT_NAME).exists()


# --- a pool cutting back --------------------------------------------------------------------------


def _pool(root: pathlib.Path) -> kept.SelectKeeper:
    """A ``top_k`` pool of one setting over the learner holding A and B."""
    plan = kept.KeepPlan(select="top_k", k=1, seed=0)
    return kept.SelectKeeper(root, plan, greater_is_better=True, scope={"rounds": [A]}, first_round=A)


def _never():
    raise AssertionError("a round holding its weights is never fitted again for them")


@pytest.mark.parametrize("claimed", [False, True], ids=["unclaimed", "claimed-by-a-scoring-record"])
def test_a_pool_cutting_back_spares_a_round_a_scoring_record_claims(tmp_path, claimed):
    for round_id in (A, B):
        _fake_round(tmp_path, round_id)
    if claimed:
        kept.write_scoring_records(tmp_path, [B], analysis_id=None)
    keeper = _pool(tmp_path)
    keeper.offer("b" * 16, 0.6, [B], ensure=_never)
    assert kept.holds_model(tmp_path, B)
    # A better setting enters: the pool of one cuts B back.
    keeper.offer("a" * 16, 0.9, [A], ensure=_never)
    assert kept.holds_model(tmp_path, A)
    assert kept.holds_model(tmp_path, B) is claimed


def test_a_failed_trial_released_spares_a_claimed_round(tmp_path):
    _fake_round(tmp_path, B)
    kept.write_scoring_records(tmp_path, [B])
    _pool(tmp_path).offer("b" * 16, None, [B], ensure=_never)
    assert kept.holds_model(tmp_path, B)


def test_two_scores_a_rounding_error_apart_tie_at_the_pool_edge(tmp_path):
    """Under ``top_k: 1``, two settings whose scores are one score stored as two floats a unit in the last place
    apart (``models.schema.scores_tie``) are the band tied at the pool's edge: the seed draws which one the pool
    keeps, and the record names the tie, as the search's record does. A real difference is no tie."""
    kept_by_seed = set()
    for seed in range(12):
        root = tmp_path / str(seed)
        for round_id in (A, B):
            _fake_round(root, round_id)
        keeper = kept.SelectKeeper(root, kept.KeepPlan(select="top_k", k=1, seed=seed), greater_is_better=True,
                                   scope={"rounds": [A]}, first_round=A)
        keeper.offer("a" * 16, 0.5833333333333333, [A], ensure=_never)
        keeper.offer("b" * 16, 0.5833333333333334, [B], ensure=_never)
        tie = keeper.edge_tie()
        assert tie is not None and tie["settings"] == ["a" * 16, "b" * 16] and len(tie["kept"]) == 1
        assert keeper.held == tie["kept"] and tie["drawn_with_seed"] == seed
        kept_by_seed.add(tie["kept"][0])
    assert kept_by_seed == {"a" * 16, "b" * 16}

    root = tmp_path / "apart"
    for round_id in (A, B):
        _fake_round(root, round_id)
    keeper = _pool(root)
    keeper.offer("a" * 16, 0.58, [A], ensure=_never)
    keeper.offer("b" * 16, 0.59, [B], ensure=_never)
    assert keeper.edge_tie() is None and keeper.held == ["b" * 16]


def test_the_band_tied_at_the_edge_follows_the_settings_above_it_and_precedes_those_below(tmp_path):
    """Under ``top_k: 2`` with one clearly best setting, two settings tied at the second score and one clearly worse:
    the best is kept, the seed draws one of the tied pair for the second place, and the worse is never kept."""
    rounds = {name: _round("hgb", name * 16, f"select-{str(i) * 16}") for i, name in enumerate("abcd", start=1)}
    for round_id in rounds.values():
        _fake_round(tmp_path, round_id)
    keeper = kept.SelectKeeper(tmp_path, kept.KeepPlan(select="top_k", k=2, seed=3), greater_is_better=True,
                               scope={"rounds": [rounds["a"]]}, first_round=rounds["a"])
    for name, score in (("a", 0.9), ("b", 0.7000000000000001), ("c", 0.7), ("d", 0.5)):
        keeper.offer(name * 16, score, [rounds[name]], ensure=_never)
    tie = keeper.edge_tie()
    assert keeper.held[0] == "a" * 16 and keeper.held[1] in ("b" * 16, "c" * 16)
    assert tie["settings"] == ["b" * 16, "c" * 16] and tie["kept"] == [keeper.held[1]]


def _old_rule_record(root: pathlib.Path, seed: int, scored: list[dict], held: list[dict]) -> None:
    """A weights record as the exact rule wrote it: ``held`` kept, the others' weights released."""
    scope = {"rounds": [A]}
    path = pathlib.Path(str(kept.weights_record_path(root, A, scope={"scope": scope, "policy": "top_k", "k": 1})))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scope": scope, "policy": "top_k", "k": 1, "seed": seed, "greater_is_better": True,
                                "scored": scored, "kept": held, "tied_at_edge": None}),
                    encoding="utf-8", newline="\n")


def test_a_rescore_over_a_recorded_pool_keeps_it_and_its_weights(tmp_path):
    """A pool the exact rule recorded kept the higher of two floats of one score and released the other's weights.
    Read back and settled where nothing can write weights (a rescore fits nothing), it keeps what it recorded, which
    the band rule could still draw, and its weights stay: it never moves to the released setting."""
    scored = [{"setting": "a" * 16, "score": 0.5833333333333334, "rounds": [A]},
              {"setting": "b" * 16, "score": 0.5833333333333333, "rounds": [B]}]
    for seed in range(20):
        root = tmp_path / str(seed)
        for round_id in (A, B):
            _fake_round(root, round_id)
        shutil.rmtree(root / "runs" / B / "model")
        _old_rule_record(root, seed, scored, scored[:1])
        keeper = kept.SelectKeeper(root, kept.KeepPlan(select="top_k", k=1, seed=seed), greater_is_better=True,
                                   scope={"rounds": [A]}, first_round=A)
        keeper.settle([{**e, "status": "ok"} for e in scored], ensure_of=lambda setting: (lambda: None))
        assert keeper.held == ["a" * 16] and kept.holds_model(root, A)
        tie = keeper.edge_tie()
        assert tie["settings"] == ["a" * 16, "b" * 16] and tie["kept"] == ["a" * 16]


def test_a_setting_without_weights_never_enters_the_pool_of_a_live_search(tmp_path):
    """Three scores whose ties do not chain (each within 10⁻¹² of the middle one, the outer two not): the band moves
    as trials arrive, so the draw can call back a setting whose weights were released. With no fit in that step to
    write them, it is passed over for the next in the ranking, and every setting the pool names holds its weights."""
    rounds = {name: _round("hgb", name * 16, f"select-{str(i) * 16}") for i, name in enumerate("abc", start=1)}
    offers = (("a", 0.5 + 0.8e-12), ("b", 0.5), ("c", 0.5 + 1.6e-12))
    for seed in range(40):
        root = tmp_path / str(seed)
        for round_id in rounds.values():
            _fake_round(root, round_id)
        keeper = kept.SelectKeeper(root, kept.KeepPlan(select="top_k", k=1, seed=seed), greater_is_better=True,
                                   scope={"rounds": [rounds["a"]]}, first_round=rounds["a"])
        for name, score in offers:
            keeper.offer(name * 16, score, [rounds[name]], ensure=_never)
            assert len(keeper.held) == 1
            assert all(kept.holds_model(root, r) for s in keeper.held for r in keeper.scored[s]["rounds"])
