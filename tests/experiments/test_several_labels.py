"""``compose.several_labels``: the people holding several labels, counted before any model is chosen.

The Study design page shows the count once the outcome,
the level and the split are chosen, and it must be the count the experiment record keeps after the run
(``several_states``), since both come from one definition (``models.experiment.several_states_record`` over the
task's units). On the synthetic episodic root (``tests/models/_episodic.py``) half the people change state between
their two sessions: kept per visit, refused per person with the ways out.
"""

from __future__ import annotations

import pytest

from riseup import experiments
from riseup.analysis.io import results
from riseup.experiments import compose
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import support
from tests.models import _episodic

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("several") / "root", n_people=48)


def test_the_count_shown_before_a_run_is_the_records_after_it(root, tmp_path):
    before, refusal = compose.several_labels(root, _episodic.TASK)
    assert refusal is None and before is not None
    assert before["n_in_several_states"] == 24 and before["n_people"] == 48 and before["level"] == "session"
    path = _episodic.experiment_spec(tmp_path, rungs={"prior": {"model": "dummy_prior", "sources": []}})
    done = experiments.run(root, path, progress=False)
    after = results.read_record(root, done.scored["analysis_id"])["several_states"]
    assert after == before


def test_per_person_it_is_the_builds_refusal_in_its_own_words(root):
    record, refusal = compose.several_labels(root, {**_episodic.TASK, "level": "participant"})
    assert record is None
    with pytest.raises(support.NotSupported) as error:
        support.build_task(root, task_spec.load({**_episodic.TASK, "level": "participant"}))
    assert refusal == str(error.value) and "24 participant(s) hold units of two classes or more" in refusal


def test_nobody_in_several_states_counts_none_and_a_refused_task_says_why(root, tmp_path):
    from tests.models import _kept_root

    steady = _kept_root.write_root(tmp_path / "steady")  # everyone one class in both sessions
    assert compose.several_labels(steady, _kept_root.TASK) == (None, None)
    record, refusal = compose.several_labels(root, {**_episodic.TASK, "level": "nowhere"})
    assert record is None and refusal.startswith("task: ")
