"""One kept round, two experiments, two rules.

A round is one kept model with one ``kept.json`` (``kept_id`` is the round's identity). When a
second experiment keeps the same round under another decision rule -- here a fixed threshold after
none -- the record keeps the first experiment's rule and adds the second's under
``decision_rule["experiments"][<analysis_id>]``; a reference naming the second experiment decides by
its own rule (an applied model decides as the experiment that names it evaluated it), a
reference by the round's directory by the record's own.
"""

from __future__ import annotations

import pytest

from riseup import experiments
from riseup.models import kept
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

RUNGS = {"hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]}}
BRIER = {"metric": "brier", "level": "participant"}


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    directory = tmp_path_factory.mktemp("kept-rules")
    root = kr.write_root(directory / "root")
    kr.build_features(root)
    first = experiments.run(root, kr.spec(directory / "specs", rungs=RUNGS, name="none.json", selection=BRIER),
                            progress=False)
    second = experiments.run(root, kr.spec(directory / "specs", rungs=RUNGS, name="fixed.json", selection=BRIER,
                                           threshold_policy={"policy": "fixed", "value": 0.4},
                                           metrics=("auroc", "brier", "recall")), progress=False)
    return root, first.scored["analysis_id"], second.scored["analysis_id"]


def test_both_experiments_keep_the_same_round(two):
    root, first, second = two
    assert kr.kept_round(root, first, "hgb").path == kr.kept_round(root, second, "hgb").path


def test_the_record_keeps_the_first_rule_and_adds_the_seconds(two):
    root, first, second = two
    record = kr.kept_round(root, first, "hgb").kept()
    assert record["decision_rule"]["threshold"] is None
    added = record["decision_rule"]["experiments"]
    assert set(added) == {second} and added[second]["threshold"] == {"policy": "fixed", "value": 0.4}


def test_a_reference_decides_by_the_rule_of_the_experiment_it_names(two):
    root, first, second = two
    assert kept.resolve(f"{first}/hgb", target_root=root).record["decision_rule"]["threshold"] is None
    assert kept.resolve(f"{second}/hgb", target_root=root).record["decision_rule"]["threshold"] == {
        "policy": "fixed", "value": 0.4}
    by_path = kept.resolve(str(kr.kept_round(root, second, "hgb").path), target_root=root)
    assert by_path.record["decision_rule"]["threshold"] is None
    assert "experiments" not in by_path.record["decision_rule"]
