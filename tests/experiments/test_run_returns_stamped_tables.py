"""``riseup.experiments.run``: the tables it returns hold the experiment's id, as the files it writes do.

The scoring leaves every row's ``analysis_id`` ``"pending"`` until the record, which the id hashes, is complete;
``analysis.io.results.stamp_experiment_id`` is the one stamp, for the files and for what ``run`` returns. On the
root of :mod:`tests.analysis._choice_root`. Also what ``run`` refuses before reading anything: ``rescore`` with
``overwrite``; that ``progress=False`` silences the scoring bar too; and that the run's one memory limit is its
options' ``memory_limit_gib``, which a network's arrays are held to as Ward's estimate is.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis.experiment import PENDING_ANALYSIS_ID
from riseup.analysis.io import results as results_io
from riseup.models import schema
from tests.analysis import _choice_root as cr

RUNGS = {"by_sex": cr.BY_SEX, "prior": cr.PRIOR}


def test_the_tables_run_returns_hold_the_experiments_id_and_equal_the_files(tmp_path, capsys):
    root = cr.write_choice_root(tmp_path / "root")
    done = experiments.run(root, cr.spec(tmp_path, "single_split", rungs=RUNGS), progress=False)
    # progress=False silences every bar: the rounds' and the scoring step's.
    assert "evaluate ·" not in capsys.readouterr().err
    analysis_id = done.scored["analysis_id"]
    written = results_io.read_experiment(root, analysis_id)
    for name in ("results", "paired", "balance"):
        returned = done.scored[name]
        assert returned is not None, f"{name}: a classes task under single_split returns it"
        assert set(returned["analysis_id"]) == {analysis_id}, f"{name} still reads {PENDING_ANALYSIS_ID!r}"
        pd.testing.assert_frame_equal(returned.reset_index(drop=True),
                                      getattr(written, name).reset_index(drop=True), check_like=True)


def test_the_stamp_refuses_a_table_carrying_another_experiments_id():
    frame = pd.DataFrame({"analysis_id": [PENDING_ANALYSIS_ID, "ex-0000000000000000"]})
    with pytest.raises(schema.SchemaError, match="carries another experiment's id"):
        results_io.stamp_experiment_id({"results": frame}, "ex-1111111111111111")


def test_the_stamp_keeps_an_absent_table_absent_and_its_own_id():
    frame = pd.DataFrame({"analysis_id": [PENDING_ANALYSIS_ID, "ex-1111111111111111"]})
    stamped = results_io.stamp_experiment_id({"results": frame, "trials": None}, "ex-1111111111111111")
    assert stamped["trials"] is None
    assert stamped["results"]["analysis_id"].tolist() == ["ex-1111111111111111"] * 2
    assert str(stamped["results"]["analysis_id"].dtype) == "string"


def test_rescore_with_overwrite_is_refused_before_anything_is_read_naming_both(tmp_path):
    """The command refuses the pair when it reads its options; the function refuses it first, naming both."""
    with pytest.raises(experiments.RescoreRefused, match=r"rescore=True and overwrite=True ask for opposite things"):
        experiments.run(tmp_path / "no-such-folder", tmp_path / "no-such-spec.json", rescore=True, overwrite=True)


def test_the_one_memory_limit_is_the_options_and_a_networks_arrays_are_held_to_it(tmp_path):
    """``ExperimentOptions.memory_limit_gib``, in GiB as the command's flag, is the network's ceiling too: no second
    parameter in bytes on ``run``."""
    import inspect

    pytest.importorskip("torch")
    from riseup.models.data import arrays
    from tests.models import _kept_root as kr

    assert "memory_limit_bytes" not in inspect.signature(experiments.run).parameters
    assert "memory_limit_bytes" not in inspect.signature(experiments.run_rounds).parameters
    assert experiments.ExperimentOptions(memory_limit_gib=0.5).memory_limit_bytes == 512 * 1024**2
    assert experiments.ExperimentOptions().memory_limit_bytes is None
    root = kr.write_root(tmp_path / "root", seed=0)
    spec = kr.spec(tmp_path / "specs", rungs={"mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]}})
    with pytest.raises(arrays.MemoryLimitExceeded):
        experiments.run(root, spec, device="cpu", progress=False,
                        options=experiments.ExperimentOptions(memory_limit_gib=1e-6))
