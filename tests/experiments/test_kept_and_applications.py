"""``readers.kept_models``, ``applications``, ``application_frames`` and ``read_application``.

On the synthetic kept-models root (``tests/models/_kept_root.py``: every invented person ``unwell`` or ``well``
in both sessions, ``unwell`` people walking less; 36 people in ``pretrain_held_out``, parts 0/1/2 the
evaluate/select/fit subsets, and here 12 more, labelled, in the split's ``pretrain_fit`` and ``pretrain_select``
pools), experiments keep models, ``riseup.run.apply`` applies them, and the readers list them and read the
applications back. The scores follow the rule: on the cohort a model was kept on, only the labelled
people its experiment held out for evaluation (a ``single_split`` model's ``task_evaluate``, refitted or not; nobody
for ``nested_cv``'s final round), never the ``pretrain_fit`` or ``pretrain_select`` pools; on another cohort,
everyone labelled, an external check. Scores needing a cut-off are read at the one the model was kept with, and those
depending on the mix of groups on another cohort only as the application's own answer to how its people were
recruited says (``riseup.run.apply --representative``).

The same rule holds on a root of another shape: on the synthetic All of Us root (``_analyse_roots.aou_root``: no
recording sessions, many windows a person), a kept model applied back is scored on its experiment's
``task_evaluate`` people, and predicts each window once for each of its outputs.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pandas as pd
import pytest

from riseup import experiments
from riseup.experiments import readers
from riseup.models import kept
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

RUNGS = {"hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
         "prior": {"model": "dummy_prior", "sources": []}}


@dataclasses.dataclass(frozen=True)
class Kept:
    root: pathlib.Path
    other: pathlib.Path
    single: str
    nested: str
    unrefitted: str
    tuned: str
    fixed: str


#: The root's people: :data:`kr.N_PEOPLE` in ``pretrain_held_out`` (``_kept_root``'s parts and subsets), then six in
#: ``pretrain_fit`` and six in ``pretrain_select``, every one of them labelled and recorded.
N_POOLED = 6


def _pooled_split(root: pathlib.Path) -> None:
    """Freeze the split: the kept-models root's ``pretrain_held_out`` (its parts and subsets), then a ``pretrain_fit``
    and a ``pretrain_select`` pool."""
    from riseup.preprocessing.outcomes import split_files

    ids = kr.people(kr.N_PEOPLE + 2 * N_POOLED)
    sets = ["pretrain_held_out"] * kr.N_PEOPLE + ["pretrain_fit"] * N_POOLED + ["pretrain_select"] * N_POOLED
    parts = [kr.part_of(i) if i < kr.N_PEOPLE else None for i in range(len(ids))]
    frame = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(sets, dtype="string"),
        "task_fold": pd.array(parts, dtype="Int64"),
        "task_set": pd.array([None if p is None else kr.SUBSET_OF_PART[p] for p in parts], dtype="string"),
        "n_valid_days": pd.array([2 * kr.SESSION_DAYS] * len(ids), dtype="Int64"),
    })
    split_files.freeze_split(root, kr.SPLIT, frame, provenance={})


@pytest.fixture(scope="module")
def kept_root(tmp_path_factory) -> Kept:
    directory = tmp_path_factory.mktemp("kept-readers")
    root = kr.write_root(directory / "root", seed=0, n_people=kr.N_PEOPLE + 2 * N_POOLED, split=False)
    _pooled_split(root)
    kr.build_features(root)
    other = kr.write_root(directory / "other", seed=1, acronym="kept_fixture_other")
    kr.build_features(other)
    specs = directory / "specs"
    single = experiments.run(root, kr.spec(specs, rungs=RUNGS, name="single.json"), progress=False)
    nested = experiments.run(root, kr.spec(specs, "nested_cv", "holdout", rungs={"hgb_n": RUNGS["hgb"]},
                                           name="nested.json"), progress=False)
    unrefitted = experiments.run(root, kr.spec(specs, rungs={"hgb_select": RUNGS["hgb"]}, name="select.json",
                                               refit=False), progress=False)
    # The same model kept with a cut-off: tuned on its selection data, and fixed by the experiment.
    tuned = experiments.run(root, kr.spec(specs, rungs={"hgb_t": RUNGS["hgb"]}, name="tuned.json",
                                          threshold_policy=TUNED), progress=False)
    fixed = experiments.run(root, kr.spec(specs, rungs={"hgb_f": RUNGS["hgb"]}, name="fixed.json",
                                          threshold_policy=FIXED), progress=False)
    return Kept(root, other, single.scored["analysis_id"], nested.scored["analysis_id"],
                unrefitted.scored["analysis_id"], tuned.scored["analysis_id"], fixed.scored["analysis_id"])


#: The cut-off policies the fixture keeps models with.
TUNED = {"policy": "tuned", "objective": "youden"}
FIXED = {"policy": "fixed", "value": 0.4}
#: The scores computed at a cut-off between two groups, those depending on the mix of groups among them.
AT_A_CUTOFF = {"recall", "specificity", "balanced_accuracy", "fpr", "fnr", "accuracy", "precision", "f1"}
MIX_AT_A_CUTOFF = {"accuracy", "precision", "f1"}
#: The scores reading the scores that depend on the mix of groups.
MIX_OF_SCORES = {"auprc", "brier", "log_loss"}


def _apply(target: pathlib.Path, reference: str, kept_root: pathlib.Path, representative: str | None = None) -> str:
    """Apply through ``riseup.run.apply`` (complete already is fine: tests share the roots) and return its id."""
    from riseup.models import apply
    from riseup.run import _entry

    answer = ["--representative", representative] if representative is not None else []
    code = kr.run_apply("--data-root", target, "--kept", reference, "--kept-root", kept_root, *answer)
    assert code in (0, _entry.EXIT_ALREADY_COMPLETE)
    run_id = apply.plan(target, reference, kept_root=kept_root, representative=representative).run_id
    assert run_id in set(readers.applications(target)["application_id"])
    return run_id


def _metrics(frames: dict) -> set[str]:
    return set(frames["metrics"]["metric"].astype(str))


def _value(frames: dict, metric: str) -> float:
    rows = frames["metrics"]
    (value,) = rows.loc[(rows["metric"].astype(str) == metric) & (rows["fold"].astype(str) == "all")
                        & (rows["stratum"].astype(str) == "all"), "value"].astype(float)
    return value


def test_kept_models_lists_every_kept_round_the_experiments_write(kept_root):
    listed = readers.kept_models(kept_root.root)
    assert list(listed.columns) == readers.KEPT_MODEL_COLUMNS
    written = {(analysis_id, rung) for analysis_id in (kept_root.single, kept_root.nested, kept_root.unrefitted,
                                                       kept_root.tuned, kept_root.fixed)
               for rung in (kr.record(kept_root.root, analysis_id).get("kept") or {})}
    assert written == {(kept_root.single, "hgb"), (kept_root.single, "prior"), (kept_root.nested, "hgb_n"),
                       (kept_root.unrefitted, "hgb_select"), (kept_root.tuned, "hgb_t"), (kept_root.fixed, "hgb_f")}
    assert set(zip(listed["analysis_id"], listed["rung"])) == written
    for row in listed.itertuples(index=False):
        assert row.reference == f"{row.analysis_id}/{row.rung}"
        assert kept.resolve(row.reference, kept_root=kept_root.root, target_root=kept_root.root).kept_id == row.kept_id
        assert (row.task_kind, row.labelling, row.level) == ("binary", kr.LABELLING, "participant")
        assert row.kept_at is not None
    assert dict(zip(listed["rung"], listed["model"])) == {"hgb": "hgb", "prior": "dummy_prior", "hgb_n": "hgb",
                                                          "hgb_select": "hgb", "hgb_t": "hgb", "hgb_f": "hgb"}
    # Every one kept on this cohort, and on another for the other root, which asks how its people were recruited.
    assert set(listed["cohort"]) == {kr.ACRONYM} and listed["same_cohort"].all()
    elsewhere = readers.kept_models(kept_root.root, target_root=kept_root.other)
    assert list(elsewhere["reference"]) == list(listed["reference"]) and not elsewhere["same_cohort"].any()


def _evaluate_people(root: pathlib.Path, split: str = kr.SPLIT) -> set[str]:
    from riseup.preprocessing.outcomes import split_files

    subsets = split_files.read_frozen_split(root, split).task_sets
    return set(subsets.index[subsets.astype(str) == "task_evaluate"].astype(str))


def _scored_people(root: pathlib.Path, application: str) -> set[str]:
    frames = readers.application_frames(root, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert about["scoring"] == readers.HELD_OUT and bool(about["same_cohort"]) and pd.isna(about["reason"])
    scored = set(frames["scored_rows"]["participant_id"].astype(str))
    assert int(about["n_people_scored"]) == len(scored)
    assert set(frames["predictions"]["participant_id"].astype(str)) == set(kr.people(kr.N_PEOPLE + 2 * N_POOLED))
    assert {"auroc", "brier"} <= set(frames["metrics"]["metric"].astype(str))
    return scored


def test_on_its_own_cohort_a_refit_is_scored_on_test_evaluate_exactly_never_on_the_train_or_val_pool(kept_root):
    application = _apply(kept_root.root, f"{kept_root.single}/hgb", kept_root.root)
    row = readers.applications(kept_root.root).set_index("application_id").loc[application]
    assert bool(row["same_cohort"]) and bool(row["scored"]) and row["reference"] == f"{kept_root.single}/hgb"
    # Every person is labelled and predicted, the pretrain_fit and pretrain_select pools included; only task_evaluate is scored.
    held_out = _evaluate_people(kept_root.root)
    assert _scored_people(kept_root.root, application) == held_out and len(held_out) == kr.N_PEOPLE // kr.N_PARTS


def test_on_another_cohort_everyone_labelled_is_scored_an_external_check(kept_root):
    application = _apply(kept_root.other, f"{kept_root.single}/hgb", kept_root.root, "all")
    row = readers.applications(kept_root.other).set_index("application_id").loc[application]
    assert not bool(row["same_cohort"]) and bool(row["scored"])
    frames = readers.application_frames(kept_root.other, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert about["scoring"] == readers.EXTERNAL_CHECK and not bool(about["same_cohort"])
    assert int(about["n_people_scored"]) == kr.N_PEOPLE
    assert set(frames["scored_rows"]["participant_id"].astype(str)) == set(kr.people())
    auroc = frames["metrics"].loc[frames["metrics"]["metric"].astype(str) == "auroc"]
    assert len(auroc) and (auroc["value"].astype(float) > 0.7).all()  # the planted signal, found on the other cohort
    # Drawn from the population, as answered here: the scores depending on the mix of groups are read too.
    assert about["recruitment"] == "all" and MIX_OF_SCORES <= _metrics(frames)
    # Kept with no cut-off: no score needing one is read, and the about row says there is none.
    assert pd.isna(about["cutoff"]) and pd.isna(about["cutoff_policy"]) and not AT_A_CUTOFF & _metrics(frames)
    assert (about["task_kind"], about["positive_class"]) == ("binary", kr.POSITIVE)


def test_a_final_round_of_nested_cv_scores_nobody_on_its_own_cohort_and_says_why(kept_root):
    application = _apply(kept_root.root, f"{kept_root.nested}/hgb_n", kept_root.root)
    assert not bool(readers.applications(kept_root.root).set_index("application_id").loc[application, "scored"])
    frames = readers.application_frames(kept_root.root, application)
    about = frames["about"].iloc[0]
    assert pd.isna(about["scoring"]) and bool(about["same_cohort"])
    assert "fitted on every part" in about["reason"] and "outer rounds" in about["reason"]
    assert set(frames) == {"about", "predictions"}  # the pretrain_fit and pretrain_select pools, labelled, are not scored either


def test_a_model_kept_without_a_refit_is_scored_on_test_evaluate_too(kept_root):
    """A single_split model, refitted or not, is scored on task_evaluate, never fitted on and
    never chosen on; task_select, which chose it, is not scored."""
    application = _apply(kept_root.root, f"{kept_root.unrefitted}/hgb_select", kept_root.root)
    assert _scored_people(kept_root.root, application) == _evaluate_people(kept_root.root)


def test_an_application_without_labels_is_predictions_only(kept_root, tmp_path):
    bare = kr.write_root(tmp_path / "bare", seed=2, labels=False, split=False, acronym="kept_fixture_bare")
    kr.build_features(bare)
    application = _apply(bare, f"{kept_root.single}/hgb", kept_root.root)
    frames = readers.application_frames(bare, application)
    assert "no labels" in frames["about"].iloc[0]["reason"] and set(frames) == {"about", "predictions"}
    assert list(readers.applications(bare).columns) == readers.APPLICATION_COLUMNS
    with pytest.raises(FileNotFoundError, match="no application"):
        readers.application_frames(bare, "apply-0000000000000000")


# --- an application read back with its scores, and printed by the command ----------------------------------------


def test_read_application_scores_the_frames_by_the_one_definition_the_page_uses(kept_root):
    """``read_application`` composes ``application_frames`` with ``results.application_scores``: the same scores the
    Results tab states, nothing computed a second way; its ``about`` is plain Python, ``None`` where empty."""
    from riseup.experiments import results

    application = _apply(kept_root.other, f"{kept_root.single}/hgb", kept_root.root, "all")
    applied = experiments.read_application(kept_root.other, application, bootstrap_n=20)
    frames = readers.application_frames(kept_root.other, application, bootstrap_n=20)
    pd.testing.assert_frame_equal(applied.scores, results.application_scores(frames["metrics"]))
    assert list(applied.scores.columns) == results.APPLICATION_SCORE_COLUMNS and len(applied.scores)
    pd.testing.assert_frame_equal(applied.metrics, frames["metrics"])
    pd.testing.assert_frame_equal(applied.predictions, frames["predictions"])
    assert applied.about["scoring"] == readers.EXTERNAL_CHECK and applied.about["n_people_scored"] == kr.N_PEOPLE
    assert type(applied.about["n_people_scored"]) is int and type(applied.about["same_cohort"]) is bool
    assert applied.about["cutoff"] is None and applied.about["recruitment"] == "all"
    assert set(applied.about) == set(readers.ABOUT_COLUMNS)


def test_read_application_scored_over_nobody_holds_no_score_and_says_why(kept_root):
    application = _apply(kept_root.root, f"{kept_root.nested}/hgb_n", kept_root.root)
    applied = experiments.read_application(kept_root.root, application, bootstrap_n=20)
    assert applied.about["scoring"] is None and "outer rounds" in applied.about["reason"]
    assert applied.scores.empty and applied.metrics is None and applied.scored_rows is None


def test_read_application_refuses_a_cloud_location_given_without_its_filesystem():
    with pytest.raises(ValueError, match="no filesystem"):
        experiments.read_application("gs://riseup-nowhere/study", "apply-0000000000000000")


def test_the_command_prints_the_scores_over_the_people_they_may_be_read_on(kept_root, capsys):
    """On another cohort, over everyone labelled, each score with its interval, as ``read_application`` reads it;
    on the model's own cohort with nobody held out, the reason instead of a score."""
    reference = f"{kept_root.single}/hgb"
    application = _apply(kept_root.other, reference, kept_root.root, "all")
    capsys.readouterr()
    assert kr.run_apply("--data-root", kept_root.other, "--kept", reference, "--kept-root", kept_root.root,
                        "--representative", "all", "--overwrite") == 0
    out = capsys.readouterr().out
    assert f"scores           : over the {kr.N_PEOPLE:,} people labelled here" in out, out[-3000:]
    scores = experiments.read_application(kept_root.other, application).scores.set_index("metric")
    auroc = scores.loc["auroc"]
    assert (f"  auroc          : {auroc['value']:.3f} [{auroc['ci_low']:.3f}, {auroc['ci_high']:.3f}] on "
            f"{int(auroc['n_participants']):,} people") in out, out[-3000:]
    nested = f"{kept_root.nested}/hgb_n"
    _apply(kept_root.root, nested, kept_root.root)
    capsys.readouterr()
    assert kr.run_apply("--data-root", kept_root.root, "--kept", nested, "--overwrite") == 0
    out = capsys.readouterr().out
    assert "scores           : none: the kept model is nested_cv's final round" in out, out[-3000:]


def test_the_scores_of_an_application_in_memory_are_those_read_back(kept_root):
    """``score_written_application`` states the scores from the frames a run returned, by ``read_application``'s
    rule: the same scores, whom and frames, with nothing read back."""
    from riseup.models import apply as apply_mod

    reference = f"{kept_root.single}/hgb"
    written = apply_mod.apply(kept_root.other, reference, kept_root=kept_root.root, representative="all",
                              overwrite=True)
    held = readers.score_written_application(kept_root.other, written, bootstrap_n=20)
    back = experiments.read_application(kept_root.other, written.run_id, bootstrap_n=20)
    pd.testing.assert_frame_equal(held.scores, back.scores)
    pd.testing.assert_frame_equal(held.metrics, back.metrics)
    assert held.about == back.about and len(held.scores)
    with pytest.raises(ValueError, match="held in memory"):
        readers.application_frames(kept_root.other, "apply-0000000000000000", written=written)


def test_the_command_scores_what_it_wrote_without_reading_it_back(kept_root, monkeypatch, capsys):
    """The application's predictions and scored rows are in memory when it is written: reading them back would be a
    second read, unpriced by the byte budget."""
    from riseup.models.io import runs

    def refused(*args, **kwargs):
        raise AssertionError("read back an application the run holds")

    reference = f"{kept_root.single}/hgb"
    _apply(kept_root.other, reference, kept_root.root, "all")
    monkeypatch.setattr(runs, "read_predictions", refused)
    monkeypatch.setattr(runs, "read_scored_rows", refused)
    capsys.readouterr()
    assert kr.run_apply("--data-root", kept_root.other, "--kept", reference, "--kept-root", kept_root.root,
                        "--representative", "all", "--overwrite") == 0
    assert f"scores           : over the {kr.N_PEOPLE:,} people labelled here" in capsys.readouterr().out


def test_the_command_says_why_the_scores_could_not_be_computed_and_still_succeeds(kept_root, monkeypatch, capsys):
    """The application is written and complete whatever its scoring says: a refusal of its rows is printed with its
    reason, and the command exits 0 with its outcome reported."""
    def refused(*args, **kwargs):
        raise ValueError("the rows hold no such rung")

    reference = f"{kept_root.single}/hgb"
    _apply(kept_root.other, reference, kept_root.root, "all")
    monkeypatch.setattr(readers, "score_written_application", refused)
    capsys.readouterr()
    assert kr.run_apply("--data-root", kept_root.other, "--kept", reference, "--kept-root", kept_root.root,
                        "--representative", "all", "--overwrite") == 0
    out = capsys.readouterr().out
    assert "scores           : could not be computed: the rows hold no such rung" in out, out[-3000:]
    assert "written to       :" in out



# --- how the people were recruited, on another cohort ----------------------------------------------------------


def test_on_another_cohort_the_answer_is_required_where_labels_score_it(kept_root, capsys):
    before = set(kr.applications(kept_root.other))
    code = kr.run_apply("--data-root", kept_root.other, "--kept", f"{kept_root.single}/hgb", "--kept-root",
                        kept_root.root)
    assert code == 2 and "--representative" in capsys.readouterr().err
    assert set(kr.applications(kept_root.other)) == before  # nothing written
    assert kr.run_apply("--data-root", kept_root.other, "--kept", f"{kept_root.single}/hgb", "--kept-root",
                        kept_root.root, "--representative", "several") == 2  # not an answer


def test_on_the_models_own_cohort_its_studys_answer_holds_and_none_is_taken(kept_root, capsys):
    code = kr.run_apply("--data-root", kept_root.root, "--kept", f"{kept_root.single}/hgb", "--representative", "all")
    assert code == 2 and "own cohort" in capsys.readouterr().err


def test_chosen_numbers_reads_no_score_depending_on_the_mix_and_is_another_application(kept_root):
    reference = f"{kept_root.tuned}/hgb_t"
    drawn = _apply(kept_root.other, reference, kept_root.root, "all")
    chosen = _apply(kept_root.other, reference, kept_root.root, "none")
    assert drawn != chosen  # the answer is in the id
    manifest = json.loads((kept_root.other / "runs" / chosen / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["recruitment"] == "none" and manifest["task"]["representative"] is None
    frames = readers.application_frames(kept_root.other, chosen, bootstrap_n=20)
    assert frames["about"].iloc[0]["recruitment"] == "none"
    held = _metrics(frames)
    assert "auroc" in held and not (MIX_OF_SCORES | MIX_AT_A_CUTOFF) & held
    assert AT_A_CUTOFF - MIX_AT_A_CUTOFF <= held  # sensitivity and the rest need no mix
    assert MIX_OF_SCORES | AT_A_CUTOFF <= _metrics(readers.application_frames(kept_root.other, drawn, bootstrap_n=20))


def test_an_application_without_labels_takes_the_answer_without_needing_it(kept_root, tmp_path):
    bare = kr.write_root(tmp_path / "bare", seed=2, labels=False, split=False, acronym="kept_fixture_bare")
    kr.build_features(bare)
    reference = f"{kept_root.single}/hgb"
    unanswered = _apply(bare, reference, kept_root.root)
    answered = _apply(bare, reference, kept_root.root, "none")
    assert unanswered != answered
    assert json.loads((bare / "runs" / answered / "manifest.json").read_text(encoding="utf-8"))["recruitment"] == "none"
    assert "recruitment" not in json.loads((bare / "runs" / unanswered / "manifest.json").read_text(encoding="utf-8"))


def test_an_application_on_another_cohort_recording_no_answer_reads_no_score_depending_on_the_mix(kept_root,
                                                                                                    tmp_path):
    """One written before the answer was asked: who its people are is unknown, so only the scores needing no mix."""
    older = kr.write_root(tmp_path / "older", seed=3, acronym="kept_fixture_older")
    kr.build_features(older)
    application = _apply(older, f"{kept_root.tuned}/hgb_t", kept_root.root, "all")
    path = older / "runs" / application / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["recruitment"]
    path.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    frames = readers.application_frames(older, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert about["scoring"] == readers.EXTERNAL_CHECK and pd.isna(about["recruitment"])
    held = _metrics(frames)
    assert "auroc" in held and AT_A_CUTOFF - MIX_AT_A_CUTOFF <= held and not (MIX_OF_SCORES | MIX_AT_A_CUTOFF) & held


# --- scored at the kept cut-off --------------------------------------------------------------------------------


def _by_hand(frames: dict, cutoff: float) -> tuple[float, float]:
    """Sensitivity and specificity at ``cutoff``, from the scored rows: each person's mean probability of the
    positive group (the kept rule's aggregation), positive at or above the cut-off."""
    rows = frames["scored_rows"]
    rows = rows.loc[(rows["analysis"].astype(str) == "unmatched") & (rows["output"].astype(str) == kr.POSITIVE)]
    people = rows.groupby(rows["participant_id"].astype(str)).agg(score=("value", "mean"),
                                                                    target=("target", "first"))
    decided = people["score"] >= cutoff
    positive = people["target"].astype(str) == kr.POSITIVE
    return float(decided[positive].mean()), float((~decided[~positive]).mean())


def test_an_application_is_scored_at_the_cut_off_its_model_was_kept_with_never_one_chosen_here(kept_root):
    reference = f"{kept_root.tuned}/hgb_t"
    rule = kept.resolve(reference, kept_root=kept_root.root, target_root=kept_root.other).record["decision_rule"]
    assert rule["threshold"]["policy"] == "tuned" and rule["threshold"]["objective"] == "youden"
    application = _apply(kept_root.other, reference, kept_root.root, "all")
    frames = readers.application_frames(kept_root.other, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert float(about["cutoff"]) == pytest.approx(rule["threshold"]["value"])
    assert (about["cutoff_policy"], about["cutoff_objective"]) == ("tuned", "youden")
    assert AT_A_CUTOFF <= _metrics(frames)
    sensitivity, specificity = _by_hand(frames, rule["threshold"]["value"])
    assert _value(frames, "recall") == pytest.approx(sensitivity)
    assert _value(frames, "specificity") == pytest.approx(specificity)
    assert _value(frames, "fnr") == pytest.approx(1 - sensitivity)


def test_a_fixed_cut_off_is_the_experiments_number_on_the_models_own_cohort_too(kept_root):
    application = _apply(kept_root.root, f"{kept_root.fixed}/hgb_f", kept_root.root)
    frames = readers.application_frames(kept_root.root, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert about["scoring"] == readers.HELD_OUT and pd.isna(about["recruitment"])
    assert (float(about["cutoff"]), about["cutoff_policy"]) == (FIXED["value"], "fixed")
    assert pd.isna(about["cutoff_objective"])
    # Its study answered "all" (the fixture's task): on its own cohort that answer holds, so every score is read.
    assert AT_A_CUTOFF | MIX_OF_SCORES <= _metrics(frames)
    sensitivity, _ = _by_hand(frames, FIXED["value"])
    assert _value(frames, "recall") == pytest.approx(sensitivity)


# --- a root with no recording sessions: the synthetic All of Us root ------------------------------------------------


@pytest.fixture(scope="module")
def aou(tmp_path_factory) -> tuple[pathlib.Path, str]:
    """The synthetic All of Us root's classification (``_analyse_roots.aou_root``), its logistic regression applied
    back to the root; about a minute. Returns the root and the application's id."""
    from tests.experiments import _analyse_roots as ar

    root, analysis_id = ar.aou_root(tmp_path_factory.mktemp("kept-aou"))
    return root, _apply(root, f"{analysis_id}/logreg", root)


def test_on_a_root_with_no_sessions_a_kept_model_is_scored_on_test_evaluate_and_predicts_each_window_once(aou):
    """Moved here from the dashboard's Applied models test when Apply left the dashboard, so
    the library keeps it: on its own cohort, only the people its experiment held out for evaluation are scored; the
    predictions hold one row per window and output, and a person has many windows."""
    from tests.experiments import _analyse_roots as ar

    root, application = aou
    frames = readers.application_frames(root, application, bootstrap_n=20)
    about = frames["about"].iloc[0]
    assert about["scoring"] == readers.HELD_OUT and bool(about["same_cohort"]) and pd.isna(about["reason"])
    scored = set(frames["scored_rows"]["participant_id"].astype(str))
    assert scored and scored <= _evaluate_people(root, ar.AOU_SPLIT) and int(about["n_people_scored"]) == len(scored)
    predictions = frames["predictions"]
    window = ["participant_id", "window_start", "window_end"]
    assert not predictions.duplicated([*window, "output"]).any()
    windows = predictions.drop_duplicates(window)
    assert len(predictions) == len(windows) * predictions["output"].nunique()  # every output, every window
    assert windows.groupby(windows["participant_id"].astype(str)).size().max() > 1


def test_an_application_registers_while_it_reads_and_none_starts_while_a_run_writes_the_dataset(kept_root, capsys,
                                                                                                monkeypatch):
    from riseup.models import apply as apply_mod
    from riseup.preprocessing.io import run_marker

    argv = ("--data-root", kept_root.root, "--kept", f"{kept_root.single}/hgb", "--overwrite")
    before = sorted(kr.applications(kept_root.root))
    with run_marker.hold(kept_root.root, command="python -m riseup.run.split --overwrite"):
        assert kr.run_apply(*argv) == 4
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert sorted(kr.applications(kept_root.root)) == before
    seen = []
    run = apply_mod.run

    def watched(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(kept_root.root))
        return run(*args, **kwargs)

    monkeypatch.setattr(apply_mod, "run", watched)
    assert kr.run_apply(*argv) == 0
    ((record),) = seen
    assert record["reads"]["tables"] is True and record["reads"]["splits"] == [kr.SPLIT]
    assert not (kept_root.root / run_marker.READING).exists()
