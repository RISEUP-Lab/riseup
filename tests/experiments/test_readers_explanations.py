"""``riseup.experiments.readers`` on explanations, and what ``riseup.run.explain --dry-run`` reports for a page.

The Explain tab lists the explanation runs of a
kept model, draws a chosen one, and plans a new one by the runner's own dry run. On the
supervised root of :mod:`tests.experiments._analyse_roots` (``hgb``, ``logreg``, the floor):

- ``explanations`` lists ``runs/explain-*`` from their manifests, newest first, filtered by the kept model;
- ``explanation`` reads one back (its tables gated, its score), and refuses one not complete;
- an in-sample explanation carries the mark ``models.explain.explanations.IN_SAMPLE``, the other none;
- ``explain_methods`` is ``models.explain.explanations.methods_for`` on a ``kept.json``;
- the dry run's outcome record says on whom, whether in sample, the scoring and the cost, and writes nothing.
"""

from __future__ import annotations

import json

import pytest

from riseup.experiments import readers
from riseup.preprocessing.io import run_marker
from riseup.models.explain import explanations as explanations_mod
from riseup.run import _entry
from tests.experiments import _analyse_roots as ar

pytest.importorskip("shap")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return ar.supervised_root(tmp_path_factory.mktemp("readers-explanations"))


def _explain(root, *argv) -> int:
    from riseup.run import explain as runner

    try:
        code = runner.main(["--data-root", str(root), *[str(a) for a in argv]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


@pytest.fixture(scope="module")
def explained(made):
    root, analysis_id = made
    assert readers.explanations(root) == []
    assert _explain(root, "--kept", f"{analysis_id}/hgb", "--n-repeats", 10, "--n-draws", 20, "--no-figures") == 0
    assert _explain(root, "--kept", f"{analysis_id}/logreg", "--subset", "fit", "--methods", "permutation",
                    "--n-repeats", 10, "--n-draws", 20, "--no-figures") == 0
    return root, analysis_id


def test_explanations_are_listed_from_their_manifests_and_filtered_by_kept_model(explained):
    root, analysis_id = explained
    kept = readers.kept_records(root, analysis_id)
    every = readers.explanations(root)
    assert len(every) == 2 and all(r.run_id.startswith("explain-") and r.status == "complete" for r in every)
    assert every[0].created_utc >= every[1].created_utc  # newest first
    [hgb] = readers.explanations(root, kept_id=kept["hgb"]["kept_id"])
    assert hgb.kept == f"{analysis_id}/hgb" and hgb.model == "hgb" and hgb.subset == "evaluate"
    assert set(hgb.methods) == {"permutation", "shap", "ale"} and hgb.n_people == 12 and hgb.n_units
    assert not hgb.in_sample and hgb.mark is None
    assert readers.explanations(root, kept_id=kept["prior"]["kept_id"]) == []


def test_an_in_sample_explanation_carries_c2s_mark(explained):
    root, analysis_id = explained
    kept = readers.kept_records(root, analysis_id)
    [logreg] = readers.explanations(root, kept_id=kept["logreg"]["kept_id"])
    assert logreg.subset == "fit" and logreg.in_sample and logreg.mark == explanations_mod.IN_SAMPLE
    assert logreg.in_sample_reason and logreg.methods == ("permutation",)


def test_an_explanation_is_read_back_with_its_tables_and_score(explained):
    root, analysis_id = explained
    kept = readers.kept_records(root, analysis_id)
    [run] = readers.explanations(root, kept_id=kept["hgb"]["kept_id"])
    found = readers.explanation(root, run.run_id)
    assert found.run == run
    assert set(found.importance["method"]) == {"permutation", "shap"}
    assert set(found.attributions["method"]) == {"shap"}
    assert found.metrics["metric"] == "auroc" and found.metrics["n_people"] == 12
    assert found.scoring["metric"] == "auroc"
    with pytest.raises(FileNotFoundError):
        readers.explanation(root, "explain-0000000000000000")


def test_an_explanation_not_complete_is_listed_but_not_read(explained):
    root, analysis_id = explained
    [run] = readers.explanations(root, kept_id=readers.kept_records(root, analysis_id)["hgb"]["kept_id"])
    path = root / "runs" / run.run_id / "manifest.json"
    original = path.read_text(encoding="utf-8")
    try:
        path.write_text(json.dumps({**json.loads(original), "status": "running"}), encoding="utf-8", newline="\n")
        with run_marker.hold(path.parent, command="explain"):  # this process: a live run
            assert any(r.status == "running" for r in readers.explanations(root))
            with pytest.raises(FileNotFoundError, match="not complete"):
                readers.explanation(root, run.run_id)
    finally:
        path.write_text(original, encoding="utf-8", newline="\n")


def test_the_methods_offered_are_c2s_for_the_kept_model(made):
    root, analysis_id = made
    kept = readers.kept_records(root, analysis_id)
    assert readers.explain_methods(kept["hgb"]) == ("permutation", "shap", "ale")
    assert readers.explain_methods(kept["logreg"]) == ("permutation", "linear", "ale")
    assert readers.explain_methods(kept["prior"]) == ("permutation",)
    assert readers.explain_subsets() is explanations_mod.SUBSETS  # the gate's own list, not a copy of it


def test_the_dry_run_reports_on_whom_how_and_at_what_cost_and_writes_nothing(made, tmp_path, monkeypatch):
    root, analysis_id = made
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert _explain(root, "--kept", f"{analysis_id}/hgb", "--subset", "select", "--dry-run") == 0
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["exit_code"] == 0 and outcome["run_id"].startswith("explain-")
    assert outcome["kept"] == f"{analysis_id}/hgb" and outcome["model"] == "hgb" and outcome["subset"] == "select"
    assert outcome["in_sample"] is True and outcome["in_sample_reason"]
    assert outcome["methods"] == ["permutation", "shap", "ale"] and outcome["n_people"] == 12
    assert outcome["scoring"]["metric"] == "auroc" and outcome["scoring"]["n_repeats"] >= 10
    assert {"n_predictions", "n_metric_evaluations", "n_attribution_rows"} <= set(outcome["estimate"])
    assert isinstance(outcome["notes"], list) and isinstance(outcome["warnings"], list)
