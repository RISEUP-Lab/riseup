"""``metrics.json`` and the search record, written and read by ``models/io/runs.py``.

On hand-written records. What it pins:

- ``runs.write_metrics(round_dir, payload)`` writes ``<round_dir>/metrics.json``,
  one entry per **scoring configuration**: ``{"entries": [{"key", "scoring", ...the
  payload...}]}``, the payload exactly this shape ``{"part", "level", "target":
  {"name", "value"}, "metrics": {name: value}, "n": {"scoring_keys", "per_class":
  {class: n}}, "threshold": {...} | null, "status": "ok" | "failed", "reason"}``
  beside its ``scoring`` (``runs.metrics_scoring``), ``key`` the hash of the scoring
  (``runs.scoring_key``). A second scoring adds an entry, the same scoring replaces
  its own; ``runs.read_metrics(round_dir, scoring=...)`` returns one. A failed round's
  payload is the same shape. A payload off the shape (a key missing, a key more, an
  unknown status) is refused with the reason and nothing is written: the one writer
  is the gate (read as "exactly this shape");
- the round written into is **complete** (a manifest says so): after it is complete a
  round is amended only under its marker (``runs.amend_round``), so two writers
  adding two scorings to one round both land, and a
  marker another process holds is waited for, then refused (exit 4's
  ``RunInProgress``);
- ``runs.write_search(path, record)`` / ``runs.read_search(path)`` round-trip
  ``searches/search-<h16>.json``, in the shape ``{"search", "target": {"name",
  "greater_is_better"}, "outer_round": <k> | "final", "visits": [{"trial", "setting",
  "status", "reason", "score", "inner_scores", "scalars", "seconds"}], "stopped_by",
  "chosen": {"setting", "trial", "score", "tied"}, "n_failed"}``. The record is the
  resume state: it is written after every trial, so one in progress (nothing
  chosen, nothing stopped yet) reads back too. ``read_search`` is the gate the
  readers meet: a file off the shape is refused with the reason.

Encodings these tests assume: ``inner_scores`` is ``null``, or a
list of the target's value on each inner round (``inner: "cv"``), whose mean is
``score``; ``chosen.tied`` lists the trials tied at the best score, the chosen one
among them, empty when there is no tie; a record in progress has ``stopped_by`` and
``chosen`` null.
"""

from __future__ import annotations

import copy
import json
import pathlib

import pytest

from riseup.models.io import runs

H16 = "0123456789abcdef"

#: The scoring configuration of METRICS: what the round's selection data are scored with.
SCORING = {"target": "auroc", "level": "participant", "tracked": ["auroc", "brier", "recall"],
           "threshold": {"policy": "fixed", "value": 0.5}}

METRICS = {
    "scoring": SCORING,
    "part": "task_select",
    "level": "participant",
    "target": {"name": "auroc", "value": 0.71},
    "metrics": {"auroc": 0.71, "brier": 0.22, "recall": 0.6},
    "n": {"scoring_keys": 12, "per_class": {"unwell": 6, "well": 6}},
    "threshold": {"policy": "fixed", "value": 0.5},
    "status": "ok",
    "reason": None,
}

FAILED = {
    "scoring": {**SCORING, "threshold": None},
    "part": "task_select",
    "level": "participant",
    "target": {"name": "auroc", "value": None},
    "metrics": {},
    "n": {"scoring_keys": 12, "per_class": {"unwell": 6, "well": 6}},
    "threshold": None,
    "status": "failed",
    "reason": "non-finite score",
}

SEARCH = {
    "search": {"method": "grid", "seed": 0,
               "space": [{"learning_rate": {"kind": "choice", "values": [0.05, 0.1, 0.3]}}]},
    "target": {"name": "auroc", "greater_is_better": True},
    "outer_round": 0,
    "visits": [
        {"trial": 0, "setting": "1111111111111111", "status": "ok", "reason": None, "score": 0.70,
         "inner_scores": None, "scalars": {"auroc": 0.70, "brier": 0.21}, "seconds": 0.5},
        {"trial": 1, "setting": "2222222222222222", "status": "failed", "reason": "non-finite score",
         "score": None, "inner_scores": None, "scalars": {}, "seconds": 0.1},
        {"trial": 2, "setting": "3333333333333333", "status": "ok", "reason": None, "score": 0.74,
         "inner_scores": None, "scalars": {"auroc": 0.74, "brier": 0.20}, "seconds": 0.4},
    ],
    "stopped_by": "grid",
    "chosen": {"setting": "3333333333333333", "trial": 2, "score": 0.74, "tied": []},
    "n_failed": 1,
}

INNER_CV_FINAL = {
    "search": {"method": "random", "seed": 3, "n_trials": 2,
               "space": [{"max_leaf_nodes": {"kind": "int", "low": 3, "high": 31, "log": False}}]},
    "target": {"name": "log_loss", "greater_is_better": False},
    "outer_round": "final",
    "visits": [
        {"trial": 0, "setting": "4444444444444444", "status": "ok", "reason": None, "score": 0.6,
         "inner_scores": [0.5, 0.7], "scalars": {"log_loss": 0.6, "auroc": 0.66}, "seconds": 1.0},
        {"trial": 1, "setting": "5555555555555555", "status": "ok", "reason": None, "score": 0.6,
         "inner_scores": [0.55, 0.65], "scalars": {"log_loss": 0.6, "auroc": 0.68}, "seconds": 1.2},
    ],
    "stopped_by": "n_trials",
    "chosen": {"setting": "5555555555555555", "trial": 1, "score": 0.6, "tied": [0, 1]},
    "n_failed": 0,
}

IN_PROGRESS = {**copy.deepcopy(SEARCH), "visits": copy.deepcopy(SEARCH["visits"][:1]), "stopped_by": None,
               "chosen": None, "n_failed": 0}


def _round_dir(tmp_path: pathlib.Path, role: str = "select", *, status: str = "complete") -> pathlib.Path:
    """A round directory with a manifest of ``status`` (``complete``: written into under ``amend_round``)."""
    directory = (tmp_path / "runs" / f"task-mood-{H16}" / f"learner-hgb-{H16}" / f"setting-{H16}"
                 / f"round-o0-{role}-{H16}")
    directory.mkdir(parents=True)
    runs.write_manifest(directory, {"run_id": "/".join(directory.parts[-4:]), "status": status})
    return directory


def _entries(round_dir: pathlib.Path) -> list[dict]:
    document = json.loads((round_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(document) == {"entries"}, document
    return document["entries"]


def _search_path(tmp_path: pathlib.Path, h16: str = H16) -> pathlib.Path:
    searches = tmp_path / "runs" / f"task-mood-{H16}" / f"learner-hgb-{H16}" / "searches"
    searches.mkdir(parents=True, exist_ok=True)
    return searches / f"search-{h16}.json"


# --- metrics.json ----------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [METRICS, FAILED], ids=["ok", "failed"])
def test_write_metrics_writes_the_rounds_metrics_json(tmp_path, payload):
    round_dir = _round_dir(tmp_path)
    runs.write_metrics(round_dir, copy.deepcopy(payload))
    assert sorted(p.name for p in round_dir.iterdir()) == ["manifest.json", "metrics.json"], "no marker left behind"
    (entry,) = _entries(round_dir)
    assert entry == {"key": runs.scoring_key(payload["scoring"]), **payload}
    assert runs.read_metrics(round_dir, scoring=payload["scoring"]) == entry


def test_a_second_scoring_adds_an_entry_and_the_same_scoring_replaces_its_own(tmp_path):
    """Rounds are shared by experiments scoring them differently; each configuration keeps its entry."""
    round_dir = _round_dir(tmp_path)
    runs.write_metrics(round_dir, copy.deepcopy(METRICS))
    other = {**copy.deepcopy(METRICS), "scoring": {**SCORING, "tracked": ["auroc"]}, "metrics": {"auroc": 0.71}}
    runs.write_metrics(round_dir, copy.deepcopy(other))
    assert len(_entries(round_dir)) == 2
    again = {**copy.deepcopy(METRICS), "metrics": {**METRICS["metrics"], "brier": 0.3}}
    runs.write_metrics(round_dir, again)
    entries = _entries(round_dir)
    assert len(entries) == 2
    assert runs.read_metrics(round_dir, scoring=SCORING)["metrics"]["brier"] == 0.3
    assert runs.read_metrics(round_dir, scoring=other["scoring"])["metrics"] == {"auroc": 0.71}
    assert runs.read_metrics(round_dir, scoring={**SCORING, "level": "unit"}) is None


def test_the_scoring_configuration_is_one_definition(tmp_path):
    """``runs.metrics_scoring``: the tracked metrics sorted and once each; a fixed threshold's value kept, a
    computed one (train_prevalence) or none per trial (tuned) left out of the configuration."""
    assert runs.metrics_scoring(target="auroc", level="participant", tracked=["recall", "auroc", "brier", "auroc"],
                                threshold={"policy": "fixed", "value": 0.5}) == SCORING
    for policy in ({"policy": "train_prevalence"}, {"policy": "tuned", "objective": "youden"}):
        scoring = runs.metrics_scoring(target="auroc", level="participant", tracked=[], threshold=policy)
        assert scoring["threshold"] == {"policy": policy["policy"], "value": None}
    assert runs.metrics_scoring(target="auroc", level="person", tracked=[], threshold=None)["threshold"] is None


def test_a_vote_holds_its_aggregation_in_the_scoring_configuration_and_every_other_keeps_its_key():
    """Under a vote every selection score is read on each key's share of units at the cut-off, so a vote's entry and
    search record are never a mean's under the same policy; any other aggregation adds nothing, so an existing key
    (``7203c47ac6ec48dc``, computed before the field existed) does not move."""
    common = dict(target="auroc", level="participant", tracked=["auroc", "recall", "specificity"],
                  threshold={"policy": "fixed", "value": 0.5})
    plain = runs.metrics_scoring(**common)
    for name in ("mean_probability", "mean_value", "key_value", None):
        assert runs.metrics_scoring(**common, aggregation=name) == plain
    assert runs.scoring_key(plain) == "7203c47ac6ec48dc"
    vote = runs.metrics_scoring(**common, aggregation="majority_vote")
    assert vote == {**plain, "aggregation": "majority_vote"}
    assert runs.scoring_key(vote) != runs.scoring_key(plain)
    with pytest.raises(ValueError, match="only for a vote"):
        runs.scoring_key({**plain, "aggregation": "mean_probability"})


def test_two_writers_adding_two_scorings_to_one_complete_round_both_land(tmp_path):
    """``amend_round``: the writers take turns at the round's marker, so a read-modify-write loses nothing."""
    import threading

    round_dir = _round_dir(tmp_path)
    payloads = [{**copy.deepcopy(METRICS), "scoring": {**SCORING, "tracked": [name]}, "metrics": {name: 0.5}}
                for name in ("auroc", "brier", "recall", "specificity")]
    errors = []

    def write(payload):
        try:
            runs.write_metrics(round_dir, payload)
        except Exception as error:  # noqa: BLE001 -- reported below
            errors.append(error)

    threads = [threading.Thread(target=write, args=(p,)) for p in payloads]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    assert sorted(e["scoring"]["tracked"][0] for e in _entries(round_dir)) == ["auroc", "brier", "recall",
                                                                               "specificity"]
    assert not (round_dir / "_RUNNING.json").exists()


def test_a_held_marker_is_waited_for_then_refused(tmp_path, monkeypatch):
    """Another live process holding the round's marker: ``amend_round`` waits a few short times, then refuses."""
    import subprocess
    import sys

    from riseup.preprocessing.io import run_marker

    round_dir = _round_dir(tmp_path)
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        marker = {"pid": holder.pid, "host": __import__("socket").gethostname(), "command": "fit",
                  "started_utc": "2031-01-01T00:00:00+00:00"}
        (round_dir / run_marker.MARKER).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
        waits = []
        monkeypatch.setattr(runs.time, "sleep", lambda seconds: waits.append(seconds))
        with pytest.raises(run_marker.RunInProgress):
            runs.write_metrics(round_dir, copy.deepcopy(METRICS))
        assert len(waits) == runs.AMEND_ATTEMPTS - 1 and all(w == runs.AMEND_WAIT_S for w in waits)
        assert not (round_dir / "metrics.json").exists()
        assert json.loads((round_dir / run_marker.MARKER).read_text(encoding="utf-8"))["pid"] == holder.pid, "its marker kept"
    finally:
        holder.kill()
        holder.wait()


def test_only_a_complete_round_is_amended(tmp_path):
    """A round that is not complete is written into only by the process fitting it (it holds the marker)."""
    from riseup.preprocessing.io import run_marker

    running = _round_dir(tmp_path / "a", status="running")
    with pytest.raises(runs.RoundNotComplete):
        runs.write_metrics(running, copy.deepcopy(METRICS))
    with run_marker.hold(running, command="fit"):  # this process fitting it
        runs.write_metrics(running, copy.deepcopy(METRICS))
    assert len(_entries(running)) == 1
    failed = _round_dir(tmp_path / "b", status="failed")
    with pytest.raises(runs.RoundNotComplete):
        with runs.amend_round(failed):
            pass


@pytest.mark.parametrize("change, reason", [
    (lambda p: p.pop("scoring"), "scoring"),
    (lambda p: p.pop("target"), "target"),
    (lambda p: p.pop("n"), r"\bn\b"),
    (lambda p: p.update(status="maybe"), "status|maybe"),
    (lambda p: p.update(extra=1), "extra"),
    (lambda p: p["target"].pop("value"), "value|target"),
], ids=["no-scoring", "no-target", "no-n", "unknown-status", "a-key-more", "target-without-value"])
def test_a_payload_off_the_shape_is_refused_and_nothing_written(tmp_path, change, reason):
    round_dir = _round_dir(tmp_path)
    payload = copy.deepcopy(METRICS)
    change(payload)
    with pytest.raises(ValueError, match=reason):
        runs.write_metrics(round_dir, payload)
    assert not (round_dir / "metrics.json").exists()


# --- the search record ------------------------------------------------------------------------


@pytest.mark.parametrize("record", [SEARCH, INNER_CV_FINAL, IN_PROGRESS],
                         ids=["outer-0", "final-inner-cv", "in-progress"])
def test_a_search_record_reads_back_as_written(tmp_path, record):
    path = _search_path(tmp_path)
    runs.write_search(path, copy.deepcopy(record))
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == record
    assert runs.read_search(path) == record


def test_a_rewritten_record_replaces_the_one_before(tmp_path):
    """Written after every trial: each write is the whole record so far."""
    path = _search_path(tmp_path)
    runs.write_search(path, copy.deepcopy(IN_PROGRESS))
    runs.write_search(path, copy.deepcopy(SEARCH))
    assert runs.read_search(path) == SEARCH


@pytest.mark.parametrize("change, reason", [
    (lambda r: r.pop("visits"), "visits"),
    (lambda r: r.update(stopped_by="bored"), "stopped_by|bored"),
    (lambda r: r["visits"][0].update(status="maybe"), "status|maybe"),
    (lambda r: r.update(outer_round="seventh"), "outer_round|seventh"),
    (lambda r: r["target"].pop("greater_is_better"), "greater_is_better"),
    (lambda r: r["visits"][0].pop("setting"), "setting"),
], ids=["no-visits", "unknown-stop", "unknown-status", "bad-outer-round", "no-direction", "visit-without-setting"])
def test_read_search_refuses_a_record_off_the_shape(tmp_path, change, reason):
    path = _search_path(tmp_path)
    record = copy.deepcopy(SEARCH)
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=reason):
        runs.read_search(path)


def test_a_remote_round_is_waited_for_longer(tmp_path, monkeypatch):
    """A bucket's read-modify-write takes round trips, so a remote round (a URI reached through a
    filesystem) gets the remote budget, AMEND_ATTEMPTS_REMOTE tries AMEND_WAIT_S_REMOTE apart -- seen through the
    constants and a patched sleep, never by waiting -- and a local one the local budget."""
    import socket
    import subprocess
    import sys

    from pyarrow import fs

    from riseup.preprocessing.io import run_marker

    assert runs.amend_budget(tmp_path) == (runs.AMEND_ATTEMPTS, runs.AMEND_WAIT_S)
    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    uri = f"gs://bucket/runs/task-mood-{H16}/learner-hgb-{H16}/setting-{H16}/round-o0-select-{H16}"
    assert runs.amend_budget(uri, bucket) == (runs.AMEND_ATTEMPTS_REMOTE, runs.AMEND_WAIT_S_REMOTE)
    assert runs.AMEND_ATTEMPTS_REMOTE * runs.AMEND_WAIT_S_REMOTE > runs.AMEND_ATTEMPTS * runs.AMEND_WAIT_S
    local = tmp_path / "bucket" / uri.removeprefix("gs://bucket/")
    local.mkdir(parents=True)
    runs.write_manifest(uri, {"run_id": "/".join(local.parts[-4:]), "status": "complete"}, filesystem=bucket)
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (local / run_marker.MARKER).write_text(json.dumps({
            "pid": holder.pid, "host": socket.gethostname(), "command": "fit",
            "started_utc": "2031-01-01T00:00:00+00:00"}), encoding="utf-8", newline="\n")
        waits = []
        monkeypatch.setattr(runs.time, "sleep", lambda seconds: waits.append(seconds))
        with pytest.raises(run_marker.RunInProgress):
            runs.write_metrics(uri, copy.deepcopy(METRICS), filesystem=bucket)
        assert waits == [runs.AMEND_WAIT_S_REMOTE] * (runs.AMEND_ATTEMPTS_REMOTE - 1)
        assert not (local / "metrics.json").exists()
    finally:
        holder.kill()
        holder.wait()
    (local / run_marker.MARKER).unlink()
    runs.write_metrics(uri, copy.deepcopy(METRICS), filesystem=bucket)  # the marker gone: written
    assert runs.read_metrics(uri, scoring=SCORING, filesystem=bucket)["target"]["value"] == 0.71
