"""People the rung left unscored are counted through ``riseup.run.experiment`` at every level.

The runner reduces each round's scored rows to one per scoring key as soon as
they are built (``experiments.pipeline._row_reducer``). A scoring-key group with no
scorable row -- a unit the rung did not predict -- must reach
``analysis.experiment.evaluate`` as a row with a missing score, so the
``n_unscored`` rows count its people, as they do when ``evaluate`` is handed
unreduced rows (``tests/analysis/test_experiment.py``).

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
One person's predictions are withheld as the runner reads them back, so their
units are unpredicted in every round.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.analysis import experiment as analysis_experiment
from riseup.analysis import leaderboard
from riseup.experiments import pipeline
from riseup.models.io import runs
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")

#: The person whose predictions are withheld (an invented fixture id).
WITHHELD = "ep000"

#: The episodic question at each level. At ``participant`` the two sessions' classes
#: must agree per person, so the task holds ``unwell`` against ``remitted`` only
#: (a ``well`` unit is in no class and is left out of the task).
TASKS = {
    "participant": {**_episodic.TASK, "level": "participant",
                    "classes": {"unwell": ["unwell"], "remitted": ["remitted"]}},
    "session": _episodic.TASK,
    "occasion": _episodic.OCCASION_TASK,
}


def _results(root, tmp_path, level: str, monkeypatch) -> pd.DataFrame:
    path = _episodic.experiment_spec(tmp_path, task=TASKS[level], metrics=("auroc",),
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}})
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    monkeypatch.setattr(pipeline, "score_and_record", keep)
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    return pd.read_parquet(root / "analysis" / seen["scored"]["analysis_id"] / "results.parquet")


def _unscored(results: pd.DataFrame) -> pd.DataFrame:
    return results[(results["metric"] == analysis_experiment.N_UNSCORED) & (results["fold"] == "all")]


@pytest.mark.parametrize("level", ["participant", "session", "occasion"])
def test_a_person_left_unpredicted_is_counted_through_the_runner(level, tmp_path, monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root", occasions=level == "occasion")
    real_read = runs.read_predictions

    def withhold(*args, **kwargs):
        predictions = real_read(*args, **kwargs)
        return predictions[predictions["participant_id"] != WITHHELD].reset_index(drop=True)

    monkeypatch.setattr(runs, "read_predictions", withhold)
    every = _unscored(_results(root, tmp_path, level, monkeypatch))
    # Under nested_cv (b) also holds the overall choice's procedure row: each part scored by the rung its
    # own round chose, here the one rung, so it leaves the same person unscored.
    procedure = every.loc[(every["rung"] == leaderboard.OVERALL_RUNG).to_numpy(dtype=bool)]
    lost = every.loc[(every["rung"] != leaderboard.OVERALL_RUNG).to_numpy(dtype=bool)]
    assert len(lost) == 1
    # Counted in people: one person, however many sessions or occasions they hold.
    assert lost["value"].iloc[0] == 1 and lost["n_participants"].iloc[0] == 1
    assert len(procedure) == 1 and procedure["value"].iloc[0] == 1 and procedure["n_participants"].iloc[0] == 1


@pytest.mark.parametrize("level", ["participant", "session"])
def test_nothing_is_counted_unscored_when_every_unit_is_predicted(level, tmp_path, monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root")
    lost = _unscored(_results(root, tmp_path, level, monkeypatch))
    assert (lost["value"] == 0).all()


def test_the_reducer_carries_an_unscored_group_and_leaves_scored_groups_as_aggregate_gives_them():
    """Unit rows with every row of one group missing: that group is one missing-score row; the rest
    are exactly ``analysis.aggregate.aggregate``'s output."""
    from riseup.analysis import aggregate as aggregation
    from riseup.models import schema

    def unit(pid, start, value, target):
        return {"rung": "r", "analysis": "unmatched", "fold": 0, "participant_id": pid, "session_id": "ses-1",
                "occasion_id": None, "window_start": pd.Timestamp(start),
                "window_end": pd.Timestamp(start) + pd.Timedelta(7, "D"), "set_id": None, "role": None,
                "representative": True, "label_state": target, "target": target, "output": "pos",
                "output_kind": "probability", "value": value}

    rows = pd.DataFrame([unit("p1", "2031-01-01", 0.2, "pos"), unit("p1", "2031-01-08", 0.4, "pos"),
                         unit("p2", "2031-01-01", None, "neg"), unit("p2", "2031-01-08", None, "neg"),
                         unit("p3", "2031-01-01", 0.9, "neg")])
    rows = rows[schema.SCORED_ROW_COLUMNS].astype(schema.SCORED_ROW_DTYPES)
    reduced = pipeline._row_reducer("mean_probability", "participant")(rows)
    schema.assert_scored_rows(reduced, level="participant")
    by_person = reduced.set_index("participant_id")["value"]
    assert pd.isna(by_person["p2"])
    assert by_person["p1"] == pytest.approx(0.3) and by_person["p3"] == pytest.approx(0.9)
    # Without the unscored person the reduction is what it was before.
    reduced_scored = pipeline._row_reducer("mean_probability", "participant")(rows[rows["participant_id"] != "p2"])
    assert list(reduced_scored["participant_id"]) == ["p1", "p3"]
    assert aggregation.unscored(reduced, level="participant")["participant_id"].tolist() == ["p2"]
