"""The overall choice across learners, its record, and how leaderboard (b) and the console show it.

Every
experiment runs through ``python -m riseup.run.experiment`` on the invented root of
:mod:`tests.analysis._choice_root`, where each learner's selection and evaluation
scores are known by construction: ``by_sex`` scores 1.0 on ``task_select`` and 0.0 on
``task_evaluate``, ``by_year`` 29/32 and 30/32, ``prior`` exactly 0.5.

What it pins:

- **the record**: ``record["overall_choice"]`` holds ``among``, ``chosen``,
  ``score``, ``tied`` and ``per_round``;
- **the choice** is made on the selection data at the selection level by the
  target -- under ``single_split`` the ``task_select`` scores (the select round's
  ``metrics.json``), under ``nested_cv`` with ``inner: "holdout"`` each round's select
  part, with ``inner: "cv"`` the mean over its inner rounds -- in the target's direction
  (a loss is minimised), and **never revised on ``task_evaluate``'s numbers**: here the
  learner the selection data prefers is the worst on the evaluation data, and it is
  still the choice;
- **one choice per outer round** (``per_round``); under ``nested_cv`` the overall
  ``chosen`` is the learner with the best mean selection score over the outer rounds,
  and ``score`` that mean;
- **every rung but the controls competes** by default, ``choose_among`` narrows,
  replicates compete by their mean (never their best seed), and **a dummy
  winning is said** -- the record and the console say no learner beat the chance floor;
- **a tie** at the best score is listed in ``tied``, drawn with the seed (the
  draw moves with the experiment's seed, and a rescore draws the same) and said;
- **in (b)**, the references (the dummy floors) and the controls are always shown and
  marked, the chosen learner marked; "no chance floor was run for this task" said, in
  the record and on the console, when no dummy rung is in the experiment; no rung added;
- **(b) gains the overall choice's row** -- under ``nested_cv`` scored like a rung
  from each outer round's own pick, under ``single_split`` the chosen learner's own row --
  and under ``nested_cv`` the learner the final mean picks is marked chosen on parts
  that are also its evaluation parts, which the record says;
- **under ``nested_cv`` (b) holds the evaluate parts only**, the overall choice's
  row included;
- **the console** after an experiment names the overall choice.

Conventions these tests assume: ``chosen`` is the rung's name as the
spec writes it (a replicated rung by its base name); ``among`` and ``tied`` list rung
names (a list, or a mapping keyed by name); ``per_round`` is one entry per outer round
(:func:`tests.analysis._choice_root.per_round`); a "reference" is a rung whose model
reads no input (``dummy_random``, ``dummy_prior``); (b) marks a rung in a column beyond
its unmarked ones, so a mark is tested as a difference between two rungs' values
there (:func:`tests.analysis._choice_root.marks`); the overall choice's row is the one
rung name in (b) that is no spec rung (nor a ``<rung>@seeds`` summary); messages are
matched on their meaning (the patterns in ``_choice_root``), never their text.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.analysis import _choice_root as cr

pytest.importorskip("sklearn")

#: The ladder: two learners, two references (one replicated), one control.
LADDER = {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR, "prior": cr.PRIOR, "dummy": cr.DUMMY, "control": cr.CONTROL}
#: The rungs whose model reads no input.
REFERENCES = ("prior", "dummy")
NESTED = {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR, "prior": cr.PRIOR}

#: Random-forest stumps, each seed splitting on one feature drawn among sex and the calendar inputs: replicates of
#: one setting whose selection scores differ by seed.
STUMPS = {"model": "random_forest", "sources": ["demographics[age=age_const,sex=sex]", "calendar"],
          "seeds": [0, 3, 4],
          "params": {"n_estimators": 1, "max_depth": 1, "min_samples_leaf": 1, "max_features": 0.15, "n_jobs": 1}}

#: Four settings of the sex learner: each ranks by sex alone, so all four score 1.0 on task_select, a tie.
TIED = {f"sex_c{label}": {**cr.BY_SEX, "params": {"C": c}}
        for label, c in (("01", 0.1), ("1", 1.0), ("10", 10.0), ("100", 100.0))}
TIE_SEEDS = (0, 1, 2, 3, 4)

#: Under nested_cv: each outer round's pick and its selection score, by construction (module docstring of
#: ``_choice_root``; part 0 is flipped). Inner holdout: round k selects on part (k + 1) mod 3, fitted on the third
#: part; inner cv: round k's score is the mean over its two inner rounds, each fitted on one part, choosing on the other.
Y = cr.YEAR_AUROC
EXPECTED_PER_ROUND = {
    "holdout": [(0, "by_sex", 1.0), (1, "by_year", Y[2]), (2, "by_year", Y[0])],
    "cv": [(0, "by_sex", 1.0), (1, "by_year", (Y[0] + Y[2]) / 2), (2, "by_year", (Y[0] + Y[1]) / 2)],
}


# --- the roots and the experiments -------------------------------------------------------------


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Part 0 (evaluated under single_split) flipped."""
    return cr.write_choice_root(tmp_path_factory.mktemp("choice") / "root")


@pytest.fixture(scope="module")
def flipped_select_root(tmp_path_factory):
    """Part 1 (selected on under single_split) flipped: by_sex scores 0.0 there, below the chance floors."""
    return cr.write_choice_root(tmp_path_factory.mktemp("choice-flipped") / "root", flipped_part=1)


@pytest.fixture(scope="module")
def ladder(root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("ladder")
    return cr.run_experiment(root, cr.spec(directory, "single_split", rungs=LADDER, name="ladder.json"))


@pytest.fixture(scope="module")
def no_floor(root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("no-floor")
    rungs = {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR}
    return cr.run_experiment(root, cr.spec(directory, "single_split", rungs=rungs, name="no_floor.json"))


@pytest.fixture(scope="module")
def narrowed(root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("narrowed")
    rungs = {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR, "prior": cr.PRIOR, "dummy": cr.DUMMY}
    return cr.run_experiment(root, cr.spec(directory, "single_split", rungs=rungs, choose_among=["by_year", "prior"],
                                           name="narrowed.json"))


@pytest.fixture(scope="module")
def by_brier(root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("brier")
    return cr.run_experiment(root, cr.spec(directory, "single_split", rungs=NESTED, target="brier",
                                           name="brier.json"))


@pytest.fixture(scope="module")
def dummy_wins(flipped_select_root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("dummy-wins")
    rungs = {"by_sex": cr.BY_SEX, "prior": cr.PRIOR, "dummy": cr.DUMMY}
    return cr.run_experiment(flipped_select_root, cr.spec(directory, "single_split", rungs=rungs,
                                                          name="dummy_wins.json"))


@pytest.fixture(scope="module")
def replicates(root, tmp_path_factory):
    directory = tmp_path_factory.mktemp("replicates")
    rungs = {"stump": STUMPS, "by_year": cr.BY_YEAR}
    return cr.run_experiment(root, cr.spec(directory, "single_split", rungs=rungs, metrics=("auroc",),
                                           bootstrap={"n": 0, "seed": 0}, name="replicates.json"))


@pytest.fixture(scope="module")
def ties(root, tmp_path_factory):
    """The tie, once per seed (the experiment's and the bootstrap's, so a draw by either moves), and a rescore."""
    directory = tmp_path_factory.mktemp("ties")
    out = {}
    for seed in TIE_SEEDS:
        path = cr.spec(directory, "single_split", rungs={**TIED, "by_year": cr.BY_YEAR}, metrics=("auroc",),
                       bootstrap={"n": 0, "seed": seed}, seed=seed, name=f"tie_{seed}.json")
        out[seed] = cr.run_experiment(root, path)
    out["rescore"] = cr.run_experiment(root, directory / f"tie_{TIE_SEEDS[0]}.json", "--rescore")
    return out


@pytest.fixture(scope="module", params=["holdout", "cv"])
def nested(request, root, tmp_path_factory):
    directory = tmp_path_factory.mktemp(f"nested-{request.param}")
    return request.param, cr.run_experiment(root, cr.spec(directory, "nested_cv", request.param, rungs=NESTED,
                                                           name=f"nested_{request.param}.json"))


# --- helpers ------------------------------------------------------------------------------------


def choice(ran: cr.Ran) -> dict:
    """The record's overall choice, after checking the experiment ran and was recorded."""
    assert ran.code == 0, f"exit {ran.code}\n{ran.err[-3000:]}"
    assert ran.record is not None, "no experiment record was written"
    assert "overall_choice" in ran.record, (
        f"the experiment record holds no 'overall_choice'; its fields are {sorted(ran.record)}")
    return ran.record["overall_choice"]


def select_scores(ran: cr.Ran, metric: str = "auroc") -> dict[str, float]:
    """Each spec rung's score on task_select, from (b) (under single_split the selection side stays in (b)),
    replicates averaged into their base rung."""
    table = cr.headline(ran.results, subset="task_select", metric=metric)
    bases = ran.record["spec"]["rungs"]
    out = {}
    for base, body in bases.items():
        names = [f"{base}@seed{s}" for s in body["seeds"]] if body.get("seeds") else [base]
        out[base] = float(np.mean([table[n] for n in names]))
    return out


def overall_rungs(ran: cr.Ran, rungs: dict) -> set[str]:
    """(b)'s rung names that are no spec rung and no seed summary: the overall choice's row."""
    known = set(cr.expanded(rungs)) | {f"{base}@seeds" for base, body in rungs.items() if "seeds" in body}
    return set(ran.results["rung"].astype(str)) - known


def assert_single_split_overall_row_is_the_chosen_learners(ran: cr.Ran, rungs: dict) -> None:
    """Under single_split, (b) holds at most one rung beyond the spec's, and it is the chosen learner's row."""
    chosen = choice(ran)["chosen"]
    extra = overall_rungs(ran, rungs)
    assert len(extra) <= 1, f"(b) holds {sorted(extra)} beside the spec's rungs"
    for rung in extra:
        evaluate = cr.headline(ran.results, subset="task_evaluate")
        assert rung in evaluate.index, f"the overall choice's row {rung!r} is not scored on task_evaluate"
        for subset in ("task_select", "task_evaluate"):
            mine = cr.headline(ran.results, subset=subset)
            if rung in mine.index:
                assert mine[rung] == pytest.approx(mine[chosen]), (
                    f"(b)'s extra rung {rung!r} is not the overall choice ({chosen}) on {subset}")


def overall_line(ran: cr.Ran, rung: str) -> list[str]:
    """Console lines naming ``rung`` as the overall choice: the rung's name beside a word for the choice, on a line
    the plan does not print."""
    import re

    return [line for line in cr.after_plan(ran)
            if re.search(rf"(?<![\w@]){re.escape(rung)}(?![\w@])", line)
            and re.search(r"\b(overall|chosen|choice|winner|wins|won)\b", line, re.I)]


# --- the record ---------------------------------------------------------------------------------


def test_the_record_holds_the_overall_choice_with_its_fields(ladder):
    got = choice(ladder)
    assert {"among", "chosen", "score", "tied", "per_round"} <= set(got), sorted(got)
    assert isinstance(got["chosen"], str)
    assert np.isfinite(float(got["score"]))


def test_the_choice_is_made_on_test_select_and_never_revised_on_test_evaluate(ladder):
    """by_sex is the best on the selection data and the worst on the evaluation data; it is the choice."""
    got = choice(ladder)
    evaluate = cr.headline(ladder.results, subset="task_evaluate")
    select = cr.headline(ladder.results, subset="task_select")
    # The fixture's premise, read from (b) itself.
    assert select["by_sex"] == pytest.approx(1.0) and select["by_year"] == pytest.approx(cr.YEAR_AUROC[1])
    assert evaluate["by_sex"] == pytest.approx(0.0) and evaluate["by_year"] == pytest.approx(cr.YEAR_AUROC[0])
    assert got["chosen"] == "by_sex"
    assert float(got["score"]) == pytest.approx(1.0)
    assert not cr.names(got["tied"]) - {"by_sex"}, got["tied"]
    # The choice is the selection scores' best, the replicates averaged, the controls left out.
    scores = select_scores(ladder)
    competing = {name: s for name, s in scores.items() if name != "control"}
    assert got["chosen"] == max(competing, key=competing.get)


def test_under_single_split_there_is_one_round_and_its_pick_is_the_choice(ladder):
    """Per round, under every protocol with selection data; single_split has one round."""
    got = choice(ladder)
    rounds = cr.per_round(got)
    assert len(rounds) == 1, rounds
    (_, name, score), = rounds
    assert name == got["chosen"]
    assert score is None or score == pytest.approx(float(got["score"]))


def test_every_rung_but_the_controls_competes_by_default(ladder):
    """The references compete (a dummy may win, and is said); the control models nothing and never competes."""
    got = choice(ladder)
    assert cr.names(got["among"]) == {"by_sex", "by_year", "prior", "dummy"}
    assert got["chosen"] != "control"


def test_choose_among_narrows_the_choice(narrowed):
    """by_sex, the best on task_select, is not among the rungs named, so by_year is chosen; (b) still holds
    every learner on task_evaluate."""
    got = choice(narrowed)
    assert select_scores(narrowed)["by_sex"] > select_scores(narrowed)["by_year"]
    assert cr.names(got["among"]) == {"by_year", "prior"}
    assert got["chosen"] == "by_year"
    assert float(got["score"]) == pytest.approx(cr.YEAR_AUROC[1])
    evaluate = cr.headline(narrowed.results, subset="task_evaluate")
    assert {"by_sex", "by_year", "prior", "dummy@seed0", "dummy@seed1"} <= set(evaluate.index)


def test_replicates_compete_by_their_mean_never_their_best_seed(replicates):
    """The stumps' best seed beats by_year on task_select, their mean does not; by_year is chosen."""
    got = choice(replicates)
    select = cr.headline(replicates.results, subset="task_select")
    seeds = [select[f"stump@seed{s}"] for s in STUMPS["seeds"]]
    if not (max(seeds) > select["by_year"] > float(np.mean(seeds))):
        pytest.skip(f"the stumps' seeds scored {seeds} against by_year's {select['by_year']}: this scikit-learn draws "
                    "them so that the mean and the best seed choose alike, and the test cannot tell them apart")
    assert cr.names(got["among"]) == {"stump", "by_year"}, "a replicated rung competes once, by its base name"
    assert got["chosen"] == "by_year"
    assert float(got["score"]) == pytest.approx(select["by_year"])


def test_the_target_decides_the_direction(by_brier):
    """Chosen by the target in its registered direction: the Brier score is a loss, its lowest wins."""
    got = choice(by_brier)
    scores = select_scores(by_brier, metric="brier")
    best, worst = min(scores, key=scores.get), max(scores, key=scores.get)
    assert best != worst
    assert got["chosen"] == best == "by_sex"
    assert float(got["score"]) == pytest.approx(scores[best])


# --- ties ---------------------------------------------------------------------------------------


def test_a_tie_is_recorded_and_the_chosen_is_drawn_among_the_tied(ties):
    for seed in TIE_SEEDS:
        got = choice(ties[seed])
        assert cr.names(got["tied"]) == set(TIED), (seed, got["tied"])
        assert got["chosen"] in TIED
        assert float(got["score"]) == pytest.approx(1.0)


def test_a_tie_is_said_on_the_console(ties):
    import re

    for seed in TIE_SEEDS:
        assert ties[seed].code == 0, ties[seed].err[-3000:]
        lines = [line for line in cr.console_lines(ties[seed]) if re.search(r"\bti(e|ed|es)\b", line, re.I)
                 and sum(bool(re.search(rf"(?<![\w@]){name}(?![\w@])", line)) for name in TIED) >= 2]
        assert lines, f"seed {seed}: no console line says the overall choice was a tie among {sorted(TIED)}"


def test_the_tie_is_drawn_with_the_seed(ties):
    """The same seed draws the same rung (a rescore reproduces it); the draw moves with the seed (five seeds,
    four tied rungs: one rung every time would be a draw that ignores the seed)."""
    drawn = {seed: choice(ties[seed])["chosen"] for seed in TIE_SEEDS}
    assert choice(ties["rescore"])["chosen"] == drawn[TIE_SEEDS[0]]
    assert len(set(drawn.values())) > 1, f"every seed drew {set(drawn.values())}"


# --- a dummy winning, and no chance floor ---------------------------------------------------------------


def test_a_dummy_winning_is_said_in_the_record_and_on_the_console(dummy_wins):
    """The selection part runs against by_sex here, so a rung reading no input wins: no learner beat chance."""
    got = choice(dummy_wins)
    scores = select_scores(dummy_wins)
    assert scores["by_sex"] == pytest.approx(0.0)
    assert got["chosen"] in REFERENCES
    assert got["chosen"] == max(scores, key=scores.get)
    assert float(got["score"]) == pytest.approx(max(scores.values()))
    assert cr.said(cr.BEAT_CHANCE, cr.strings(dummy_wins.record)), "the record does not say no learner beat chance"
    assert cr.said(cr.BEAT_CHANCE, cr.console_lines(dummy_wins)), "the console does not say no learner beat chance"
    # A chance floor was run, so its absence is not said.
    assert not cr.said(cr.NO_FLOOR, cr.strings(dummy_wins.record) + cr.console_lines(dummy_wins))


def test_no_chance_floor_is_said_when_no_dummy_rung_runs_and_none_is_added(no_floor):
    """The record and the console say no chance floor was run; no rung is added automatically."""
    got = choice(no_floor)
    assert got["chosen"] == "by_sex"
    assert cr.said(cr.NO_FLOOR, cr.strings(no_floor.record)), "the record does not say no chance floor was run"
    assert cr.said(cr.NO_FLOOR, cr.console_lines(no_floor)), "the console does not say no chance floor was run"
    assert sorted(no_floor.record["spec"]["rungs"]) == ["by_sex", "by_year"]
    # Nothing in (b) but the two rungs and, at most, the overall choice's row, which is by_sex's own.
    assert_single_split_overall_row_is_the_chosen_learners(no_floor, {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR})
    assert not cr.said(cr.BEAT_CHANCE, cr.strings(no_floor.record))


def test_with_a_chance_floor_that_loses_neither_message_is_said(ladder):
    got = choice(ladder)
    assert got["chosen"] == "by_sex"
    assert not cr.said(cr.NO_FLOOR, cr.strings(ladder.record) + cr.console_lines(ladder))
    assert not cr.said(cr.BEAT_CHANCE, cr.strings(ladder.record))


# --- leaderboard (b) under single_split -----------------------------------------------------------


def test_b_marks_the_chosen_learner_the_references_and_the_control(ladder):
    """by_year, an unchosen learner, is the plain row every mark is told from."""
    choice(ladder)
    results = ladder.results
    plain = cr.marks(results, "by_year")
    assert cr.marks(results, "by_sex") != plain, "the chosen learner is not marked in (b)"
    for reference in ("prior", "dummy@seed0", "dummy@seed1"):
        assert cr.marks(results, reference) != plain, f"reference {reference} is not marked in (b)"
    assert cr.marks(results, "control") != plain, "the control is not marked in (b)"
    assert cr.marks(results, "control") != cr.marks(results, "prior"), "a control is marked as a reference is"


def test_b_shows_the_references_and_the_controls_always(ladder, narrowed):
    """On both scored subsets, whatever the choice is narrowed to."""
    choice(ladder)
    for subset in ("task_select", "task_evaluate"):
        shown = set(cr.headline(ladder.results, subset=subset).index)
        assert set(cr.expanded(LADDER)) <= shown, (subset, sorted(shown))
    choice(narrowed)
    results = narrowed.results
    assert cr.marks(results, "dummy@seed0") != cr.marks(results, "by_sex"), (
        "a reference left out of choose_among is still marked as one")
    assert cr.marks(results, "by_year") != cr.marks(results, "by_sex"), "the chosen learner is not marked in (b)"


def test_under_single_split_the_overall_choices_row_is_the_chosen_learners_own(ladder):
    """Under single_split the overall choice's row is the chosen learner's own -- the same row, or a row
    equal to it."""
    assert_single_split_overall_row_is_the_chosen_learners(ladder, LADDER)


def test_the_console_marks_the_overall_choice(ladder):
    choice(ladder)
    assert overall_line(ladder, "by_sex"), "no console line names by_sex as the overall choice"


# --- nested_cv: per round, the procedure's row, the evaluate parts only ------------------------------------


def test_under_nested_cv_each_outer_round_chooses_on_its_own_selection_data(nested):
    """Inner holdout from each round's select part, inner cv from the mean over its inner rounds; round 0's
    pick, by_sex, is the worst on its evaluate part (0.0), and still its pick."""
    inner, ran = nested
    got = choice(ran)
    rounds = cr.per_round(got)
    expected = EXPECTED_PER_ROUND[inner]
    assert [(k, name) for k, name, _ in rounds] == [(k, name) for k, name, _ in expected], rounds
    for (_, _, score), (_, _, wanted) in zip(rounds, expected):
        assert score is None or score == pytest.approx(wanted, abs=1e-12)
    assert cr.headline(ran.results, fold="0")["by_sex"] == pytest.approx(0.0)


def test_under_nested_cv_the_choice_is_the_best_mean_selection_score_over_the_rounds(nested):
    """by_year's mean over the three rounds' selection scores beats by_sex's (1 + 0 + 0) / 3."""
    _, ran = nested
    got = choice(ran)
    assert cr.names(got["among"]) == set(NESTED)
    assert got["chosen"] == "by_year"
    assert float(got["score"]) == pytest.approx(float(np.mean(list(cr.YEAR_AUROC.values()))), abs=1e-12)


def test_under_nested_cv_b_gains_the_procedures_row_scored_from_each_rounds_pick(nested):
    """Fold k of the overall choice's row is the evaluate part k scored by round k's own pick; its summary is
    the mean over the folds. Every learner's own pooled row stays."""
    _, ran = nested
    got = choice(ran)
    extra = overall_rungs(ran, NESTED)
    assert len(extra) == 1, f"(b) holds {sorted(extra)} beside the spec's rungs: one row for the overall choice"
    (overall,) = extra
    picks = {k: name for k, name, _ in cr.per_round(got)}
    values = []
    for k in range(cr.N_PARTS):
        fold = cr.headline(ran.results, fold=str(k))
        assert fold[overall] == pytest.approx(fold[picks[k]], abs=1e-12), (k, picks[k])
        values.append(fold[overall])
    summary = cr.headline(ran.results, fold="all")
    assert summary[overall] == pytest.approx(float(np.mean(values)), abs=1e-12)
    # The procedure's estimate is not the mean-chosen learner's own pooled row, which reads its selection parts too.
    assert summary[overall] < summary["by_year"]
    assert set(NESTED) <= set(summary.index)


def test_under_nested_cv_the_mean_chosen_learner_is_marked_chosen_on_its_own_evaluation_parts(nested):
    """Marked in (b), and said in the record."""
    _, ran = nested
    choice(ran)
    assert cr.marks(ran.results, "by_year") != cr.marks(ran.results, "by_sex")
    assert cr.said(cr.SAME_PARTS, cr.strings(ran.record)), (
        "the record does not say the learner the final mean picks was chosen on parts that are also its evaluation "
        "parts")


def test_under_nested_cv_b_holds_the_evaluate_parts_only(nested):
    """No task set; fold k is part k's twelve people, every rung's and the overall choice's; by_year scores
    each part's year ranking exactly."""
    _, ran = nested
    choice(ran)
    results = ran.results
    assert results["task_set"].isna().all()
    rungs = set(NESTED) | overall_rungs(ran, NESTED)
    assert len(rungs) == len(NESTED) + 1
    headline = results.loc[((results["analysis"] == "unmatched") & (results["stratum"] == "all")
                             & (results["metric"] == "auroc")).to_numpy(dtype=bool)]
    for rung in rungs:
        mine = headline.loc[(headline["rung"] == rung).to_numpy(dtype=bool)].set_index("fold")
        assert set(mine.index.astype(str)) == {"0", "1", "2", "all"}, (rung, sorted(mine.index))
        for k in range(cr.N_PARTS):
            assert int(mine.loc[str(k), "n_participants"]) == 12, (rung, k)
    for k in range(cr.N_PARTS):
        assert cr.headline(results, fold=str(k))["by_year"] == pytest.approx(cr.YEAR_AUROC[k], abs=1e-12)


def test_under_nested_cv_the_console_marks_the_overall_choice(nested):
    _, ran = nested
    choice(ran)
    assert overall_line(ran, "by_year"), "no console line names by_year as the overall choice"
