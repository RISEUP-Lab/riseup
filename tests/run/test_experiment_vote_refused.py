"""``riseup.run.experiment`` refuses ``majority_vote`` at planning, naming why.

Which threshold a vote compares each unit's score with is not decided, so the
runner refuses the aggregation before anything is planned, priced or fitted --
in ``--dry-run`` too -- rather than failing mid-run. ``analysis.aggregate``'s own
``majority_vote``, which takes an explicit threshold, is untouched
(``tests/analysis/test_aggregate.py``).

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
"""

from __future__ import annotations

import pytest

from riseup.models import experiment as ex
from riseup.models.io import runs
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("policy", [None, {"policy": "train_prevalence"}, {"policy": "fixed", "value": 0.5}])
def test_majority_vote_is_refused_before_planning_naming_the_undecided_threshold(dry_run, policy, tmp_path,
                                                                                capsys, monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root")
    path = _episodic.experiment_spec(tmp_path, metrics=("auroc",), threshold_policy=policy,
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}},
                                     level_aggregation={"units": "majority_vote", "blocks": "mean"})
    planned = []
    monkeypatch.setattr(ex, "plan_experiment", lambda *a, **k: planned.append(1))
    argv = ["--data-root", str(root), "--experiment", str(path)] + (["--dry-run"] if dry_run else [])
    assert runner.main(argv) == 2
    err = capsys.readouterr().err
    assert "majority_vote" in err and "needs a decided threshold" in err and "mean_probability" in err
    assert not planned and not list(runs.list_runs(root))

