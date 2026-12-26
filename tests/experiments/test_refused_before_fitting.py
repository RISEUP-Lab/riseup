"""What depends on the computer is refused when an experiment is planned, never after models are trained and saved.

A network's device and the memory its arrays will hold are checked once the experiment is planned
(``experiments.pipeline.check_before_fitting``), by ``experiments.run`` and by ``python -m riseup.run.experiment``,
``--dry-run`` included. Each experiment here lists a table model before the network, so a refusal met only at the
network's turn would come after the table model's rounds were written. The reads a fit makes are priced in the plan,
so a run under a byte budget its plan passed is never refused for a read later.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from riseup import experiments
from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models.data import arrays
from riseup.preprocessing.io import run_marker
from tests.models import _kept_root as kr

pytest.importorskip("torch")

#: A table model, then a network: the network's turn comes after the table model's rounds.
RUNGS = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]},
}
SELECTION = {"metric": "brier", "level": "person"}


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> pathlib.Path:
    root = kr.write_root(tmp_path_factory.mktemp("before-fitting") / "root")
    kr.build_features(root)
    return root


def _spec(directory: pathlib.Path, protocol: str = "single_split", inner: str | None = None, *,
          rungs: dict | None = None, name: str = "experiment.json") -> pathlib.Path:
    return kr.spec(directory, protocol, inner, rungs=dict(rungs or RUNGS), name=name, selection=SELECTION)


def _nothing_written(root: pathlib.Path) -> bool:
    return not kr.tree(root) and not kr.analysis_ids(root)


def _limit(n_bytes: int) -> experiments.ExperimentOptions:
    """The run's memory limit at exactly ``n_bytes`` (a GiB count times 1024³ is exact in floating point)."""
    options = experiments.ExperimentOptions(memory_limit_gib=n_bytes / 1024 ** 3)
    assert options.memory_limit_bytes == n_bytes
    return options


def _no_cuda(monkeypatch) -> None:
    """This computer, as one without an NVIDIA GPU, whatever it has (the device rule reads torch's answer)."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_a_device_this_computer_lacks_is_refused_at_planning_where_a_network_would_run(root, tmp_path, monkeypatch,
                                                                                       capsys):
    _no_cuda(monkeypatch)
    path = _spec(tmp_path)
    with pytest.raises(RuntimeError, match=r"no CUDA device is available: rung\(s\) \['mlp'\] would train"):
        experiments.run(root, path, device="cuda", progress=False)
    assert _nothing_written(root), "the table model was trained before the device was refused"
    for dry_run in (("--dry-run",), ()):
        assert kr.run_experiment(root, path, "--device", "cuda", *dry_run) == 1
        assert "REFUSED: device 'cuda' was asked for and no CUDA device is available" in capsys.readouterr().err
    assert _nothing_written(root)


def test_an_experiment_of_table_models_takes_any_device_since_it_reads_none(root, tmp_path, monkeypatch):
    _no_cuda(monkeypatch)
    path = _spec(tmp_path, rungs={"hgb": RUNGS["hgb"]})
    plan = experiments.prepare(root, experiments.load(path))
    assert ex.network_rungs(plan) == []
    ex.check_device(plan, "cuda")
    assert kr.run_experiment(root, path, "--device", "cuda", "--dry-run") == 0


def test_a_networks_arrays_above_the_memory_limit_are_refused_at_planning(root, tmp_path, capsys):
    path = _spec(tmp_path)
    plan = experiments.prepare(root, experiments.load(path))
    (needed,) = pipeline.network_memory(plan).values()
    with pytest.raises(arrays.MemoryLimitExceeded, match="rung 'mlp', priced at planning for its largest round"):
        experiments.run(root, path, options=_limit(needed - 1), progress=False)
    assert _nothing_written(root), "the table model was trained before the network's arrays were refused"
    tiny = f"{(needed - 1) / 1024 ** 3:.12f}"
    for dry_run in (("--dry-run",), ()):
        assert kr.run_experiment(root, path, "--memory-limit-gib", tiny, *dry_run) == 1
        err = capsys.readouterr().err
        assert "REFUSED: rung 'mlp', priced at planning" in err and "above the limit" in err
    assert _nothing_written(root)


def test_a_network_whose_rounds_are_complete_is_priced_too_since_its_turn_assembles_its_arrays(tmp_path_factory):
    """A network's turn assembles its arrays before it reads a round's state, so a complete network, a rescore's
    included, meets the limit as a new one does: priced at planning, never after a table model listed before it is
    trained and saved."""
    root = kr.write_root(tmp_path_factory.mktemp("complete-network") / "root")
    kr.build_features(root)
    alone = _spec(root.parent / "specs", rungs={"mlp": RUNGS["mlp"]}, name="network.json")
    plan = experiments.prepare(root, experiments.load(alone))
    (needed,) = pipeline.network_memory(plan).values()
    experiments.run(root, alone, progress=False)
    plan = experiments.prepare(root, experiments.load(alone))
    assert set(plan.jobs["state"]) == {"complete"} and ex.network_rungs(plan) == []
    assert pipeline.network_memory(plan) == {"mlp": needed}
    with pytest.raises(arrays.MemoryLimitExceeded, match="rung 'mlp', priced at planning"):
        experiments.run(root, alone, rescore=True, options=_limit(needed - 1), progress=False)
    # A table model listed before the complete network: refused before the table model is trained.
    before = {r.path for r in kr.tree(root)}
    both = _spec(root.parent / "specs", name="both.json")
    with pytest.raises(arrays.MemoryLimitExceeded, match="rung 'mlp', priced at planning"):
        experiments.run(root, both, options=_limit(needed - 1), progress=False)
    assert {r.path for r in kr.tree(root)} == before, "the table model was trained before the network was refused"


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout")])
def test_the_planned_price_is_what_each_round_holds_and_the_plans_budget_covers_every_read(
        tmp_path_factory, monkeypatch, protocol, inner):
    """Run under exactly the memory and the byte budget its plan needs: every round's arrays are priced as the plan
    priced the largest of them, and no read a fit makes meets the budget the plan passed under."""
    root = kr.write_root(tmp_path_factory.mktemp(f"exact-{protocol}") / "root")
    kr.build_features(root)
    path = _spec(root.parent / "specs", protocol, inner)
    plan = experiments.prepare(root, experiments.load(path))
    (needed,) = pipeline.network_memory(plan).values()
    total = sum(plan.priced.values())
    priced: list[int] = []
    price_memory = arrays.price_memory

    def recorded(**kwargs):
        out = price_memory(**kwargs)
        priced.append(out[0])
        return out

    monkeypatch.setattr(arrays, "price_memory", recorded)
    run = experiments.run(root, path, options=_limit(needed), byte_budget=total, progress=False)
    assert run.scored["analysis_id"]
    n_rounds = len(plan.rounds)
    # The plan's own price, then each round's (single_split's one; nested_cv's outer rounds and final round).
    assert len(priced) == 1 + n_rounds and set(priced) == {needed}, (priced, needed)


# --- a folder the results go to that this account cannot write ------------------------------------------------------

#: A folder's write permission is enforced on POSIX for a user other than root.
_READ_ONLY_ENFORCED = pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                                         reason="a folder's write permission is not enforced here")


def _own_root(directory: pathlib.Path) -> pathlib.Path:
    """A root of its own: these tests change its folders' permissions, and must not leave the module's changed."""
    root = kr.write_root(directory / "root")
    kr.build_features(root)
    return root


@_READ_ONLY_ENFORCED
def test_an_analysis_folder_this_account_cannot_write_is_refused_before_the_first_round(tmp_path, capsys):
    """The dataset folder and ``runs/`` can be written, ``analysis/`` cannot (another account made it): the record
    could not be written, so the experiment is refused in one line before it trains, not with a Python error after
    its last round."""
    root = _own_root(tmp_path)
    path = _spec(tmp_path / "specs", rungs={"hgb": RUNGS["hgb"]})
    (root / "analysis").mkdir()
    (root / "analysis").chmod(0o555)
    capsys.readouterr()
    try:
        assert kr.run_experiment(root, path) == 1
    finally:
        (root / "analysis").chmod(0o755)
    err = capsys.readouterr().err
    assert f"REFUSED: this run cannot write its results: {root / 'analysis'} cannot be written by this account" in err
    assert "Traceback" not in err
    assert _nothing_written(root) and not (root / "_READING").exists()


@_READ_ONLY_ENFORCED
def test_a_folder_shared_read_only_with_a_runs_folder_it_can_write_is_refused_where_the_record_could_not_go(
        tmp_path, capsys):
    """A folder this account cannot write, with a ``runs/`` it can: ``analysis/`` cannot be made there, so the
    experiment is refused in one line before it trains, where it ran unregistered and failed writing its record."""
    root = _own_root(tmp_path)
    path = _spec(tmp_path / "specs", rungs={"hgb": RUNGS["hgb"]})
    (root / "runs").mkdir()
    capsys.readouterr()
    root.chmod(0o555)
    try:
        assert kr.run_experiment(root, path) == 1
    finally:
        root.chmod(0o755)
    err = capsys.readouterr().err
    assert "REFUSED: this run cannot register as reading the dataset: " in err
    assert f"and nor can {root}, where it writes its results" in err  # the folder analysis/ cannot be made in
    assert "Traceback" not in err and "Warning:" not in err
    assert _nothing_written(root)


@_READ_ONLY_ENFORCED
def test_a_folder_shared_read_only_with_runs_and_analysis_folders_it_can_write_runs_unregistered_with_one_warning(
        tmp_path, capsys):
    """A folder this account cannot write, with a ``runs/`` and an ``analysis/`` it can: every folder the experiment
    writes can be written, so it runs, unregistered, with one warning (printed as one ``Warning:`` line), and
    records its result."""
    root = _own_root(tmp_path)
    path = _spec(tmp_path / "specs", rungs={"hgb": RUNGS["hgb"]})
    (root / "runs").mkdir()
    (root / "analysis").mkdir()
    capsys.readouterr()
    root.chmod(0o555)
    try:
        with pytest.warns(run_marker.NotRegistered) as warned:  # the runner prints each as one "Warning: ..." line
            assert kr.run_experiment(root, path) == 0
    finally:
        root.chmod(0o755)
    assert [str(w.message).split(":")[0] for w in warned if w.category is run_marker.NotRegistered] == [
        "this run is not registered as reading the dataset"]
    assert "Traceback" not in capsys.readouterr().err
    assert kr.tree(root) and len(kr.analysis_ids(root)) == 1
    assert not (root / run_marker.READING).exists()
