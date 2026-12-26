"""``riseup.experiments.readers`` on explanations pooled over rounds, on runs written through the real writers.

What it pins (the runs of :mod:`tests.viz._explanation_runs`):

- ``ExplanationRun`` carries what is explained, the control, whether the models read reproduced their scored
  predictions, the contract, the people sample, the settings and the pieces;
- ``explanations(control=...)`` lists a rung's own explanations (``False``), its control's (``True``) or both
  (``None``), newest first;
- a run with no ``contract`` in its manifest, or a contract other than ``models.explain.explanations.CONTRACT`` (an earlier
  or a later one), is listed as made by another version, its contract-bound fields left empty, and ``explanation``
  refuses to read its tables (``EarlierExplanation``), which are off the present contract;
- a manifest on the present contract passes its gate (``models.explain.tables.assert_manifest``) where the readers
  enter: one off it is left out of the list with a warning naming it, and ``explanation`` refuses it with the reason;
- a manifest still ``running`` is listed so while its process is alive or cannot be checked (another machine's
  marker), and ``failed`` once its process is gone (its marker stale, or none), its manifest untouched;
- ``explanation`` reads the three tables gated, ``metrics.json`` with each round's score, the manifest's checks,
  pieces and effects record, and which round read each person, from the split's parts, checked against what the
  run recorded: a split redrawn under the same name (a person moved, two swapped, one dropped) gives nobody a
  round, with a warning.
"""

from __future__ import annotations

import json
import warnings

import pytest

from riseup.experiments import readers
from riseup.models.explain import explanations
from riseup.models import schema as models_schema
from riseup.models.explain import tables
from riseup.preprocessing.io import run_marker
from tests.viz import _explanation_runs as er


@pytest.fixture
def root(tmp_path):
    er.write_split(tmp_path)
    er.table_run(tmp_path)
    er.table_run(tmp_path, run_id="explain-00000000000000c1", control="hgb_permuted@seed0",
                 created="2031-02-03T10:00:00+00:00")
    er.earlier_run(tmp_path)
    return tmp_path


def test_a_run_carries_what_is_explained_its_control_sample_and_contract(root):
    own, earlier = readers.explanations(root, kept_id="kept-hgb", control=False)
    assert earlier.earlier  # listed with the rung's own, and said to be an earlier version's
    assert own.contract == explanations.CONTRACT and not own.earlier
    assert own.explanandum == "scoring_rounds" and own.control is None and own.reproduced is True
    assert own.sample == {"max_people": 3, "n_people": {"0": 3, "1": 3, "2": 3}}
    assert own.settings == er.SETTINGS and [p["part"] for p in own.pieces] == [0, 1, 2]
    [control] = readers.explanations(root, kept_id="kept-hgb", control=True)
    assert control.control == "hgb_permuted@seed0" and control.run_id == "explain-00000000000000c1"


def test_the_control_filter_and_the_order(root):
    both = readers.explanations(root, kept_id="kept-hgb")
    assert [r.run_id for r in both] == ["explain-00000000000000c1", "explain-00000000000000a1",
                                        "explain-00000000000000e1"]  # newest first
    assert all(r.control for r in readers.explanations(root, control=True))
    assert not any(r.control for r in readers.explanations(root, control=False))


def test_an_earlier_run_is_listed_as_such_and_its_tables_are_never_read(root):
    [earlier] = [r for r in readers.explanations(root) if r.run_id == "explain-00000000000000e1"]
    assert earlier.earlier and earlier.contract is None and earlier.explanandum is None
    with pytest.raises(readers.EarlierExplanation, match="another version"):
        readers.explanation(root, earlier.run_id)
    assert issubclass(readers.EarlierExplanation, FileNotFoundError)  # a page that reads what is complete skips it


def test_an_explanation_is_read_back_with_its_rounds_effects_checks_and_people(root):
    found = readers.explanation(root, "explain-00000000000000a1")
    assert set(found.importance["round"]) == {"all", "0", "1", "2"}
    assert list(found.effects.columns) == tables.EFFECT_COLUMNS and set(found.effects["method"]) == {"ale", "ice"}
    assert set(found.metrics["rounds"]) == {"0", "1", "2"} and found.metrics["value"] == pytest.approx(0.72)
    assert found.checks["rounds"]["2"]["additivity_max_error"] == pytest.approx(3e-7)
    assert [p["round"] for p in found.pieces] == ["round-o0-refit-0000", "round-o1-refit-0000",
                                                  "round-o2-refit-0000"]
    assert found.effects_record["inputs_rule"] == {"by": "permutation", "n": 10, "per_group": 2}
    assert found.people_rounds == {pid: pid[1] for pid in er.people()}  # each person's part, as a string
    assert found.scoring["greater_is_better"] is True


def _edit_manifest(root, run_id: str, edit) -> None:
    """Rewrite a written run's manifest through ``edit(body)``."""
    path = root / "runs" / run_id / "manifest.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    edit(body)
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")


def test_a_single_piece_names_no_round_for_anyone(tmp_path):
    er.write_split(tmp_path)
    er.table_run(tmp_path, explanandum="held_out")

    def one_piece(body: dict) -> None:
        body["pieces"] = body["pieces"][:1]
        body["pieces"][0]["part"] = None
        body["sample"]["n_people"] = {tables.ROUND_ALL: 3}
        body["checks"].pop("rounds")
        body["checks"]["shap_expected"] = {tables.ROUND_ALL: {er.OUTPUT: -0.1}}

    _edit_manifest(tmp_path, "explain-00000000000000a1", one_piece)
    assert readers.explanation(tmp_path, "explain-00000000000000a1").people_rounds == {}


def _redraw_split(root, change) -> None:
    """The split rewritten under the same name: ``change`` maps a person to their new part (``None``: dropped)."""
    import pandas as pd

    path = root / "splits" / f"{er.SPLIT}.parquet"
    frame = pd.read_parquet(path)
    folds = [change.get(pid, int(fold)) for pid, fold in zip(frame["participant_id"], frame["task_fold"])]
    keep = [f is not None for f in folds]
    frame = frame.loc[keep].assign(task_fold=pd.array([f for f in folds if f is not None], dtype="Int64"))
    frame.to_parquet(path, index=False)


def test_the_rounds_hold_for_a_network_whose_cells_are_pooled_by_round(tmp_path):
    er.write_split(tmp_path)
    run_id = er.network_run(tmp_path)
    assert readers.explanation(tmp_path, run_id).people_rounds == {pid: pid[1] for pid in er.people()}


@pytest.mark.parametrize(("change", "says"), [
    ({"p202": 0}, "round 0 explained"),  # one person moved: the round's counts no longer match
    ({"p000": 1, "p101": 0}, "c-ICE line"),  # two people swapped, as many units each: their c-ICE lines show it
    ({"p202": None}, "in no round it explained"),  # an attributed person dropped from the split
])
def test_a_split_redrawn_under_the_same_name_colours_and_pools_nobody_by_round(tmp_path, change, says):
    er.write_split(tmp_path)
    run_id = er.table_run(tmp_path)
    _redraw_split(tmp_path, change)
    with pytest.warns(UserWarning, match=f"does not give the rounds the run recorded.*{says}"):
        found = readers.explanation(tmp_path, run_id)
    assert found.people_rounds == {}


@pytest.mark.parametrize("contract", [1, explanations.CONTRACT + 1])
def test_a_run_under_another_contract_is_another_versions_and_never_read(tmp_path, contract):
    er.write_split(tmp_path)
    run_id = er.table_run(tmp_path)

    def other(body: dict) -> None:
        body["contract"] = body["spec"]["data"]["contract"] = contract

    _edit_manifest(tmp_path, run_id, other)
    [run] = readers.explanations(tmp_path)
    assert run.earlier and run.contract == contract
    assert (run.explanandum, run.control, run.reproduced, run.sample, run.pieces) == (None, None, None, None, ())
    assert run.kept_id == "kept-hgb" and run.status == "complete"  # still listed, by what every version writes
    with pytest.raises(readers.EarlierExplanation, match=f"contract {contract}; this version reads contract "
                                                         f"{explanations.CONTRACT}"):
        readers.explanation(tmp_path, run_id)


@pytest.mark.parametrize(("edit", "says"), [
    (lambda body: body.pop("sample"), "lacks \\['sample'\\]"),
    (lambda body: body.update(explanandum="everyone"), "explanandum is one of"),
    (lambda body: body.update(reproduced="yes"), "reproduced is true, false or null"),
    (lambda body: body["pieces"][1].update(part=0), "name each outer part once"),
    (lambda body: body["pieces"][0].pop("model_fitted_again"), "lacks \\['model_fitted_again'\\]"),
    (lambda body: body["sample"]["n_people"].pop("2"), "sample.n_people is keyed by the pieces' rounds"),
    (lambda body: body["checks"].pop("rounds"), "checks.rounds is a mapping"),
    (lambda body: body["effects"]["inputs_rule"].update(n="ten"), "effects.inputs_rule is"),
])
def test_a_manifest_off_its_gate_is_refused_with_the_reason_and_left_out_of_the_list(tmp_path, edit, says):
    er.write_split(tmp_path)
    run_id = er.table_run(tmp_path)
    kept = er.table_run(tmp_path, run_id="explain-00000000000000a2", created="2031-02-05T10:00:00+00:00")
    _edit_manifest(tmp_path, run_id, edit)
    with pytest.raises(models_schema.SchemaError, match=says):
        readers.explanation(tmp_path, run_id)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        listed = readers.explanations(tmp_path)
    assert [r.run_id for r in listed] == [kept]  # the other still lists
    assert any(run_id in str(w.message) and "left out" in str(w.message) for w in caught)


def test_a_running_manifest_has_no_checks_yet_and_still_lists(tmp_path):
    er.write_split(tmp_path)
    run_id = er.table_run(tmp_path)

    def running(body: dict) -> None:
        body["status"] = "running"
        body.pop("checks")

    _edit_manifest(tmp_path, run_id, running)
    with run_marker.hold(tmp_path / "runs" / run_id, command="explain"):  # this process: a live run
        [run] = readers.explanations(tmp_path)
    assert run.status == "running" and not run.earlier and run.explanandum == "scoring_rounds"


def _marker(directory, *, host: str, pid: int) -> None:
    """A run marker as a process on ``host`` with ``pid`` left it (``run_marker``'s own fields)."""
    (directory / run_marker.MARKER).write_text(json.dumps({
        "host": host, "pid": pid, "command": "explain", "started_utc": "2031-01-01T00:00:00Z", "build_id": None}),
        encoding="utf-8", newline="\n")


@pytest.mark.parametrize("left", ["a-stale-marker", "no-marker", "another-machines-marker"])
def test_a_running_manifest_whose_process_is_gone_is_listed_failed_and_left_as_it_is(tmp_path, left):
    """A process killed outright (or out of memory, or its machine stopped) leaves its manifest ``running``: where
    its marker names a process gone, or there is none, nothing is writing it, and it is listed ``failed`` (not
    finished; explaining it again continues it), its manifest untouched, and reading it back is refused in that
    state. A marker of another machine cannot be checked from here, and its run stays ``running``."""
    import socket
    import subprocess
    import sys

    er.write_split(tmp_path)
    run_id = er.table_run(tmp_path)
    _edit_manifest(tmp_path, run_id, lambda body: (body.update(status="running"), body.pop("checks")))
    directory = tmp_path / "runs" / run_id
    if left == "a-stale-marker":
        gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True,
                              text=True, encoding="utf-8", check=True)
        _marker(directory, host=socket.gethostname(), pid=int(gone.stdout))
        assert run_marker.marker_state(run_marker.read_marker(directory)) == run_marker.STALE
    elif left == "another-machines-marker":
        _marker(directory, host="another-machine.invalid", pid=1)
    before = (directory / "manifest.json").read_bytes()
    [run] = readers.explanations(tmp_path)
    assert run.status == ("running" if left == "another-machines-marker" else "failed")
    assert (directory / "manifest.json").read_bytes() == before
    with pytest.raises(FileNotFoundError, match=f"is '{run.status}', not complete"):  # refused in the state listed
        readers.explanation(tmp_path, run_id)
