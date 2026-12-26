"""Models ⑤, *Check and launch* (``dashboard.tabs.models_launch.render_step``): the checks run by themselves, and
two buttons remain.

- **the design rests on one fact, checked first**: planning a temporary copy of the specs gives the plan of the saved
  specs (its counts, its identities), so the page may plan before anything is saved and launch without planning
  again;
- **no Check button and no Plan button**: the loaders' check and the runner's plan are lines of one checklist, the
  plan made once per set of choices from a temporary folder that is deleted, nothing written into the dataset;
- **what the checks cannot know** is said (they train nothing), and what the runner warned of (the sessions in the
  label file that have no recordings) is a line in its own plain words;
- **Save without launching** and **Launch** (which saves first): a saved experiment of the same name is replaced only
  on a tick, never asked where the saved file is already what the page composes; Launch plans nothing again;
- **a refusal** stops Launch and is drawn with the library's words to copy; a refused plan can be read again;
- **a foundation model's reading step** is a line with its own button, which saves first and never launches;
- **a governed root** plans nothing and draws no button.

The page tests open ⑤ on the Models tab as a reader does (``_journey.launch_step``).
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import time

import pytest
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard.tabs import models_launch
from riseup.experiments import specs
from riseup.run import _entry
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from riseup.viz.views import results as results_view
from tests.dashboard import _journey as j
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    # Each test owns its temporary folder: the plan's folder (``models_launch.plan_folder``) is made under
    # ``tempfile.gettempdir()``, and the machine's shared one also holds the folders of whatever else is planning at
    # the same time (another test run, a running dashboard), which a test listing ``riseup-plan-*`` would count.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    st.cache_data.clear()


# --- the fact the design rests on -------------------------------------------------------------------------------


def _summary(root, path) -> tuple[dict, object, dict]:
    """The plan of the experiment at ``path`` on ``root``: the dashboard's summary without ``embed_command`` (the one
    field that carries the spec's path), its jobs (every run's identity and state) and what it prices."""
    from riseup import experiments
    from riseup.experiments import compose

    plan = experiments.prepare(root, experiments.load(path))
    summary = compose.plan_summary(plan)
    summary.pop("embed_command", None)
    return summary, plan.jobs, dict(plan.priced)


def _specs_of(path: pathlib.Path) -> tuple[dict, dict]:
    body = json.loads(path.read_text(encoding="utf-8"))
    task = body.pop("task")
    return task, body


@pytest.fixture(scope="module")
def kept_root(tmp_path_factory):
    root = kr.write_root(tmp_path_factory.mktemp("launch") / "root")
    kr.build_features(root)
    return root


@pytest.mark.parametrize("which", ["nested", "hold_out", "clustering"])
def test_planning_a_temporary_copy_of_the_specs_gives_the_plan_of_the_saved_specs(kept_root, tmp_path, which):
    """The same counts, the same run identities and states, the same priced reads: a plan depends on the specs'
    content, never on where their file is or what it is called. The description is left out of the copy, and is
    outside every identity."""
    root = kept_root
    if which == "nested":
        path = kr.spec(tmp_path / "s", "nested_cv", "holdout", rungs=ar.NESTED_SUPERVISED, name="n.json",
                       description="what it asks")
    elif which == "hold_out":
        path = kr.spec(tmp_path / "s", rungs=ar.SUPERVISED, name="h.json")
    else:
        path = ar._clustering_spec(tmp_path / "s", "c", {"kmeans": ar.KMEANS, "dummy": ar.DUMMY}, protocol="descriptive")
    task, experiment = _specs_of(path)
    name = f"saved_{which}"
    specs.write_specs(root, name, task, experiment)
    folder = models_launch.plan_folder(str(root), task, experiment)
    assert folder.parent == pathlib.Path(tempfile.gettempdir()) and folder.name.startswith("riseup-plan-")
    try:
        models_launch.write_plan_copy(folder, task, experiment)
        copy_path = pathlib.Path(models_launch.plan_argv(str(root), folder)[3])  # the spec's path, before the options
        assert "description" not in json.loads(copy_path.read_text(encoding="utf-8"))
        saved = _summary(root, specs.spec_path(root, specs.EXPERIMENTS, name))
        copied = _summary(root, copy_path)
    finally:
        __import__("shutil").rmtree(folder, ignore_errors=True)
    assert copied[0] == saved[0] and saved[0]["n_fits"] > 0
    assert copied[1].equals(saved[1]) and "run_id" in saved[1].columns
    assert copied[2] == saved[2]


def test_the_runners_dry_run_reports_the_same_plan_for_the_copy_and_the_saved_specs(kept_root, tmp_path):
    """The same through the runner's own process, as the page runs it (``jobs.run_now``): the outcome's plan and its
    counts are equal, and only the printed paths differ."""
    root = kept_root
    task, experiment = _specs_of(kr.spec(tmp_path / "s", "nested_cv", "holdout", rungs=ar.NESTED_SUPERVISED,
                                         name="n.json"))
    specs.write_specs(root, "saved_runner", task, experiment)
    folder = models_launch.plan_folder(str(root), task, experiment)
    try:
        models_launch.write_plan_copy(folder, task, experiment)
        copied = jobs.run_now("experiment", [*models_launch.plan_argv(str(root), folder, task, experiment), "--dry-run"],
                              timeout=300)
    finally:
        __import__("shutil").rmtree(folder, ignore_errors=True)
    saved = jobs.run_now("experiment", ["--data-root", str(root), "--experiment",
                                        str(specs.spec_path(root, specs.EXPERIMENTS, "saved_runner")),
                                        *models_view.launch_flags(task, experiment), "--dry-run"], timeout=300)
    assert copied.exit_code == saved.exit_code == 0, copied.errors + saved.errors
    drop = ("command", "embed_command", "started_utc", "finished_utc", "elapsed_s")
    plain = lambda outcome: {k: v for k, v in outcome.items() if k not in drop}  # noqa: E731
    assert copied.outcome["plan"] == saved.outcome["plan"] and copied.outcome["plan"]["n_fits"] > 0
    assert plain(copied.outcome).keys() == plain(saved.outcome).keys()
    assert copied.outcome["states"] == saved.outcome["states"]
    assert copied.outcome["n_fit_runs"] == saved.outcome["n_fit_runs"]
    # What it printed differs only where it prints the spec's path.
    copy_path, saved_path = models_launch.plan_argv(str(root), folder)[3], str(
        specs.spec_path(root, specs.EXPERIMENTS, "saved_runner"))
    assert copied.output.replace(copy_path, "<spec>") == saved.output.replace(saved_path, "<spec>")


def test_the_plans_folder_is_the_same_for_the_same_choices_and_ignores_the_description(tmp_path):
    task, experiment = {"task": "x", "unit": {"length": 1}}, {"rungs": {"a": {"model": "m"}}, "seed": 0}
    one = models_launch.plan_folder("/r", task, experiment)
    assert one == models_launch.plan_folder("/r", dict(task), {"seed": 0, "rungs": {"a": {"model": "m"}}})
    assert one == models_launch.plan_folder("/r", task, {**experiment, "description": "what it asks"})
    assert one == models_launch.plan_folder("/r", task, {**experiment, "task": "../tasks/any.json"})
    assert one != models_launch.plan_folder("/r", task, {**experiment, "seed": 1})
    assert one != models_launch.plan_folder("/r", {**task, "unit": {"length": 2}}, experiment)
    assert one != models_launch.plan_folder("/other", task, experiment)  # two datasets never share a folder


# --- the step on the page ------------------------------------------------------------------------------------------


@pytest.fixture
def dry_runs(monkeypatch):
    """Every dry run the page makes, as the commands it ran (the runner's own process still runs)."""
    seen: list[list[str]] = []
    real = jobs.run_now

    def run_now(runner, argv, **kwargs):
        seen.append(list(argv))
        return real(runner, argv, **kwargs)

    monkeypatch.setattr(jobs, "run_now", run_now)
    return seen


@pytest.fixture
def launched(monkeypatch):
    """What the page launches, recorded and not started: ``(runner, argv)``."""
    seen: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(jobs, "launch", lambda runner, argv, **kwargs: seen.append((runner, list(argv))))
    return seen


def _composed(root, *, model: str | None = "dummy_random"):
    """Study design filled in on the labelled root (Hold-out), Models with a score, no cut-off and one model beside
    the trivial baseline the page lists by default (``model``; ``None`` adds none): the experiment composes, so ⑤
    checks and plans it."""
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    if model is not None:
        return _add_model(app, root, model)
    return j.launch_step(app, root)


def _add_model(app, root, model: str):
    """Add a trivial baseline on ②, then open ⑤ again."""
    j.choose_model(app, root, "none", model)
    j.by_key(app.button, f"riseup.models.add.do.go.{root}").click().run()
    return j.models_step(app, root, 5)


def _button(app, root, name: str):
    return j.by_key(app.button, f"riseup.models.do.{name}.{root}")


_lines = j.checklist

#: What a classification under Hold-out is planned and launched with: each round's model kept, the weights budget.
_FLAGS = models_view.launch_flags({}, {"protocol": "single_split"})


def test_where_the_explain_tab_is_shown_each_rounds_model_is_kept_and_said_with_the_plan(
        tmp_path, dry_runs, monkeypatch):
    monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, "1")
    app = _composed(j.labelled_root(tmp_path))
    assert _lines(app, models_view.CHECK_NOTE) == [models_view.KEEPS_SCORING_WORDS, models_view.NO_TRIAL_WORDS]
    assert "--keep-scoring-models" in dry_runs[-1]


def _plan_folders() -> set[str]:
    """The plan folders in this test's own temporary folder (``_home``), so nothing planned elsewhere is counted."""
    return {p.name for p in pathlib.Path(tempfile.gettempdir()).glob("riseup-plan-*")}


def test_the_checks_run_by_themselves_and_two_buttons_remain(tmp_path, dry_runs, launched):
    root = j.labelled_root(tmp_path)
    before = _plan_folders()
    app = _composed(root)
    assert not j.has_key(app.button, f"riseup.models.do.check.{root}")
    assert not j.has_key(app.button, f"riseup.models.do.plan.{root}")
    assert (_button(app, root, "save").label, _button(app, root, "launch").label) == ("Save without launching", "Launch")
    passed = _lines(app, models_view.CHECK_PASSED)
    assert passed[0] == models_view.SETTINGS_PASSED
    assert passed[1] == ("The dataset holds what this experiment reads: a: 18 windows of 6 people; "
                         "b: 18 windows of 6 people.")
    # Two models: the one added, and the trivial baseline the page lists by default.
    assert passed[2] == ("Launching compares 2 models in one round on the training, model-selection and evaluation "
                         "sets: 4 trainings in all (a model is trained once for each setting it tries, and again "
                         "with the one chosen).")
    # No round's trained model is kept: that is for the Explain tab, which the app does not show unless asked.
    assert _lines(app, models_view.CHECK_NOTE) == [models_view.NO_TRIAL_WORDS]
    assert "--keep-scoring-models" not in dry_runs[-1]
    assert not _lines(app, models_view.CHECK_WAITING) and not _lines(app, models_view.CHECK_REFUSED)
    # Planned once, from a temporary folder outside the dataset that is gone; nothing written into the dataset.
    assert dry_runs[-1][-1] == "--dry-run" and dry_runs[-1][4:-1] == _FLAGS  # planned as it will be launched
    planned_from = pathlib.Path(dry_runs[-1][3])
    assert planned_from.parents[2].name.startswith("riseup-plan-") and str(root) not in str(planned_from)
    assert planned_from.parents[2].parent == pathlib.Path(tempfile.gettempdir())
    assert before == set() and _plan_folders() == set() and not (root / "specs").exists()
    # The plan's tables are still there, folded.
    assert models_view.PLAN_DETAILS_LABEL in [e.label for e in app.expander]
    assert "**The plan**: one round on the training, model-selection and evaluation sets" in j.texts(app)
    # Both buttons wait for a name, and say so.
    assert _button(app, root, "save").disabled and _button(app, root, "launch").disabled
    captions = [c.value for c in app.caption]
    assert "**Launch** waits for: a name for the experiment." in captions
    assert "**Save without launching** waits for: a name for the experiment." in captions
    # A redraw, a name and a description plan nothing again.
    n = len(dry_runs)
    j.by_key(app.text_input, j.models_key("name", root)).input("first").run()
    j.by_key(app.text_input, j.models_key("description", root)).input("what it asks").run()
    assert len(dry_runs) == n and not (root / "specs").exists()
    assert not _button(j.ok(app), root, "save").disabled and not _button(app, root, "launch").disabled
    # Save without launching: the two files, and nothing started.
    _button(app, root, "save").click().run()
    experiment, task = specs.read_experiment(root, "first")
    assert experiment["description"] == "what it asks" and task["labelling"] == "z" and not launched
    assert [s.value for s in j.ok(app).success] == [models_view.saved_words("first")]
    assert any("riseup.run.experiment" in c.value and "first.json" in c.value for c in app.code)
    # ...folded in its closed box: there to copy, in nobody's way.
    (box,) = [e for e in app.expander if e.label == machine_view.COMMAND_LABEL]
    assert not box.proto.expanded and any("first.json" in c.value for c in box.code)
    assert _button(app, root, "save").disabled  # nothing more to save
    # Launch: no tick asked (the saved file is what the page composes), no second plan, the saved file launched.
    assert not [c for c in app.checkbox if c.label == models_view.REPLACE_LABEL]
    assert not _button(app, root, "launch").disabled
    _button(app, root, "launch").click().run()
    assert launched == [("experiment", ["--data-root", str(root), "--experiment",
                                        str(specs.spec_path(root, specs.EXPERIMENTS, "first")), *_FLAGS])]
    assert len(dry_runs) == n


def test_launch_saves_first_and_a_changed_experiment_is_planned_again(tmp_path, dry_runs, launched):
    root = j.labelled_root(tmp_path)
    app = _composed(root, model=None)
    j.by_key(app.text_input, j.models_key("name", root)).input("straight").run()
    _button(j.ok(app), root, "launch").click().run()
    assert launched == [("experiment", ["--data-root", str(root), "--experiment",
                                        str(specs.spec_path(root, specs.EXPERIMENTS, "straight")), *_FLAGS])]
    experiment, _ = specs.read_experiment(root, "straight")
    n = len(dry_runs)
    assert set(experiment["rungs"]) == {"dummy_prior"}
    # Another model: other choices, so another plan; the saved file now differs, and replacing it needs the tick.
    _add_model(app, root, "dummy_random")
    assert len(dry_runs) == n + 1 and dry_runs[-1][3] != dry_runs[-2][3]
    assert "Launching compares 2 models" in " ".join(_lines(j.ok(app), models_view.CHECK_PASSED))
    assert [w.value for w in app.warning if "already saved" in w.value] == [models_view.replace_words("straight")]
    assert _button(app, root, "save").disabled and _button(app, root, "launch").disabled
    assert ("**Launch** waits for: the tick to replace the saved experiment of this name."
            in [c.value for c in app.caption])
    next(c for c in app.checkbox if c.label == models_view.REPLACE_LABEL).check().run()
    assert not _button(j.ok(app), root, "launch").disabled
    _button(app, root, "launch").click().run()
    experiment, _ = specs.read_experiment(root, "straight")
    assert set(experiment["rungs"]) == {"dummy_prior", "dummy_random"} and len(launched) == 2 and len(dry_runs) == n + 1
    # The tick was for that save: it is not kept for the next change.
    assert models_launch.replace_key(str(root), "straight") not in app.session_state


#: A stand-in for ``riseup.run.experiment``, launched in its place: it ends at once, as a finished experiment.
STAND_IN = textwrap.dedent("""
    import sys
    from riseup.run import _entry

    def run(args):
        _entry.report(analysis_id="stand-in")
        return 0

    if __name__ == "__main__":
        sys.exit(_entry.run_main("experiment", run, lambda argv: None, None))
""")


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """``jobs.launch`` starts :data:`STAND_IN` in place of ``riseup.run.experiment``, recorded as the app records it."""
    (tmp_path / "stand_in_experiment.py").write_text(STAND_IN, encoding="utf-8", newline="\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setattr(jobs, "launch", functools.partial(jobs.launch, module="stand_in_experiment"))


def test_once_launched_the_saved_line_no_longer_asks_for_launch(tmp_path, dry_runs, stand_in):
    """After Launch, ⑤ never says *Saving starts nothing: press Launch to run it* under *The last experiment ...
    finished*: the saved line says it was launched, from the runs this app started on the file as it is saved; saved
    again with other choices, it has not been launched, and the line asks for Launch again."""
    root = j.labelled_root(tmp_path)
    app = _composed(root, model=None)
    j.by_key(app.text_input, j.models_key("name", root)).input("straight").run()
    _button(j.ok(app), root, "save").click().run()
    assert [s.value for s in j.ok(app).success] == [models_view.saved_words("straight")]
    assert "press **Launch** to run it" in models_view.saved_words("straight")
    _button(app, root, "launch").click().run()
    record = jobs.latest_for(str(root), "experiment")
    assert record is not None and jobs.wait(record, timeout=60) == jobs.FINISHED, jobs.tail(record)
    app = j.launch_step(j.ok(app.run()), root)
    assert any("The last experiment" in s.value and "finished" in s.value for s in app.success), j.texts(app)
    said = models_view.saved_words("straight", launched=True)
    assert said in [s.value for s in app.success], j.texts(app)
    assert "Launch" not in said and "starts nothing" not in said
    assert said.startswith("Saved as `specs/experiments/straight.json` (and its task, `specs/tasks/straight.json`), "
                           "and launched from this tab.")
    # Saved again with other choices, a second later than the launch began (a run's start is kept to the second):
    # this file has not been launched.
    time.sleep(1.1)
    _add_model(app, root, "dummy_random")
    next(c for c in app.checkbox if c.label == models_view.REPLACE_LABEL).check().run()
    _button(j.ok(app), root, "save").click().run()
    assert [s.value for s in j.ok(app).success if s.value.startswith("Saved as")] == [
        models_view.saved_words("straight")]


def test_the_sessions_without_recordings_are_a_line_in_plain_words(tmp_path):
    """The runner warns that label-file sessions have no recordings and are left out; the checklist says it, in the
    runner's words, with no ``UserWarning`` and no file name of the code."""
    root = j.labelled_root(tmp_path, without_windows=2)
    app = _composed(root)
    (notice,) = _lines(app, models_view.CHECK_NOTICE)
    assert notice.startswith("2 of the 12 sessions in the label file (2 participants) have no recordings, and are "
                             "left out")
    assert "UserWarning" not in j.texts(app) and ".py" not in notice
    assert "a: 15 windows of 5 people; b: 15 windows of 5 people" in _lines(app, models_view.CHECK_PASSED)[1]


def _step_alone():
    import streamlit as st

    from riseup.dashboard.tabs import models_launch

    models_launch.render_step(st.session_state["toy.root"], None, st.session_state["toy.design"],
                              st.session_state["toy.experiment"], default_name="z", fixed=[],
                              waiting=st.session_state["toy.waiting"])


def _alone(root, experiment, waiting=()):
    """⑤ drawn alone, as the tab calls it, on a study and an experiment given whole: the tab itself opens ⑤ only
    once ① to ④ are settled, and sends a reader back to the step a refused choice belongs to."""
    from streamlit.testing.v1 import AppTest

    from riseup.dashboard.tabs import study_design

    app = AppTest.from_function(_step_alone, default_timeout=60)
    app.session_state["toy.root"] = str(root)
    app.session_state["toy.design"] = study_design.Design(
        analysis="classification", question="prediction", task={"task": "trait_supervised", "labelling": "z"},
        target_kind="classes", task_kind="binary", labelled=True, n_classes=2, protocol="single_split",
        how_used="hold_out")
    app.session_state["toy.experiment"] = experiment
    app.session_state["toy.waiting"] = list(waiting)
    return app.run()


def test_before_the_experiment_composes_the_checklist_says_what_is_waiting_and_nothing_is_planned(tmp_path, dry_runs):
    app = _alone(tmp_path, None, waiting=["a model (②)"])
    waiting = _lines(j.ok(app), models_view.CHECK_WAITING)
    assert waiting == ["Still to choose: a model (②).", models_view.SETTINGS_WAITING, models_view.PLAN_WAITING]
    assert not dry_runs and not [b for b in app.button if b.key and ".do.launch." in b.key]
    assert _lines(app, models_view.CHECK_NOTE) == [models_view.NO_TRIAL_WORDS]


def test_a_refused_plan_stops_launch_keeps_the_runners_words_and_can_be_read_again(tmp_path,
                                                                                   monkeypatch, launched):
    root = j.labelled_root(tmp_path)
    refused = jobs.Finished(exit_code=1, output="dataset folder : x\n", outcome=None,
                            errors="Warning: something small\n\nREFUSED: the dataset says no\n")
    real = jobs.run_now
    calls: list[list[str]] = []
    fixed = {"yet": False}  # the dataset's fault, until someone fixes it outside the page

    def run_now(runner, argv, **kwargs):
        calls.append(list(argv))
        return real(runner, argv, **kwargs) if fixed["yet"] else refused

    monkeypatch.setattr(jobs, "run_now", run_now)
    app = _composed(root)
    calls.clear()
    j.by_key(app.text_input, j.models_key("name", root)).input("no").run()
    assert _lines(j.ok(app), models_view.CHECK_REFUSED) == [models_view.PLAN_REFUSED]
    assert any("REFUSED: the dataset says no" in c.value for c in app.code)  # the library's words, to copy
    assert _button(app, root, "launch").disabled and not _button(app, root, "save").disabled
    assert ("**Launch** waits for: the dataset's files, read without a refusal." in [c.value for c in app.caption])
    assert not calls  # a refused plan is kept too: no dry run on every redraw
    # Fixed outside the page (the dataset's own files): read again, on request.
    fixed["yet"] = True
    again = _button(app, root, "replan")
    assert again.label == models_view.PLAN_AGAIN_LABEL
    again.click().run()
    assert len(calls) == 1 and not _lines(j.ok(app), models_view.CHECK_REFUSED)
    assert not _button(app, root, "launch").disabled and not j.has_key(app.button, f"riseup.models.do.replan.{root}")
    assert not launched



# --- ⑤ on the step bar: Not yet, To check, Ready ----------------------------------------------------------------


def _launch_says(app) -> str:
    """What the bar says under ⑤'s button: the one caption among ⑤'s three words."""
    words = [f":orange[:material/radio_button_unchecked: {models_view.LAUNCH_NOT_YET}]",
             f":orange[:material/radio_button_unchecked: {models_view.LAUNCH_TO_CHECK}]",
             f":green[:material/check_circle: {models_view.LAUNCH_READY}]"]
    (said,) = [c.value for c in app.caption if c.value in words]
    return said[said.index(": ") + 2:-1]


def _progress(app) -> str:
    (said,) = [c.value for c in app.caption if "needed step" in c.value]
    return said.split(".")[0]


def test_the_bar_says_launch_is_ready_only_once_its_plan_was_made_and_passed(tmp_path, dry_runs):
    """⑤ says *Not yet* while ①–④ still need something, *To check* once they do not (the plan is made on ⑤ only, so
    nothing is read to say more), and *Ready* once ⑤ was opened and its plan passed; other choices are another
    experiment, whose plan was not made: *To check* again."""
    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_NOT_YET  # ③ is still to choose
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_TO_CHECK and not dry_runs  # settled, and nothing planned
    assert _progress(app) == "3 of 4 needed steps done"
    j.models_step(app, root, 5)
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_READY and len(dry_runs) == 1  # said on the same click
    assert _progress(app) == "All 4 needed steps done"
    j.models_step(app, root, 4)
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_READY and len(dry_runs) == 1  # kept while another step is open
    _add_model(app, root, "dummy_random")  # another experiment: To check on ②, then planned on ⑤
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_READY and len(dry_runs) == 2
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auprc").run()
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_TO_CHECK and len(dry_runs) == 2


def test_the_bar_never_says_ready_where_the_plan_refused(tmp_path, monkeypatch):
    root = j.labelled_root(tmp_path)
    refused = jobs.Finished(exit_code=1, output="", outcome=None, errors="REFUSED: the dataset says no\n")
    real = jobs.run_now
    fixed = {"yet": False}
    monkeypatch.setattr(jobs, "run_now",
                        lambda runner, argv, **kw: real(runner, argv, **kw) if fixed["yet"] else refused)
    app = _composed(root)
    assert _lines(j.ok(app), models_view.CHECK_REFUSED) == [models_view.PLAN_REFUSED]
    assert _launch_says(app) == models_view.LAUNCH_TO_CHECK and _progress(app) == "3 of 4 needed steps done"
    j.models_step(app, root, 4)
    assert _launch_says(j.ok(app)) == models_view.LAUNCH_TO_CHECK  # and not from another step either
    fixed["yet"] = True
    j.models_step(app, root, 5)
    _button(app, root, "replan").click().run()
    assert not _lines(j.ok(app), models_view.CHECK_REFUSED) and _launch_says(app) == models_view.LAUNCH_READY


def test_a_plan_that_passed_is_read_from_the_session_and_nothing_is_run(tmp_path, monkeypatch):
    """``plan_passed``: ``True`` only for the plan of exactly these specs, made this session with exit code 0, and not
    asked for again; it never starts a dry run."""
    monkeypatch.setattr(jobs, "run_now", lambda *a, **k: pytest.fail("plan_passed ran a dry run"))
    root, task, experiment = str(tmp_path), {"name": "t"}, {"rungs": {"a": {}}}
    argv = models_launch.plan_argv(root, models_launch.plan_folder(root, task, experiment))
    key = f"riseup.models::planned.{root}"

    def kept(exit_code, argv=argv):
        st.session_state[key] = {"argv": list(argv), "done": jobs.Finished(exit_code=exit_code, output="",
                                                                          outcome=None, errors="")}

    st.session_state.pop(key, None)
    assert not models_launch.plan_passed(root, task, experiment)  # never made
    kept(0)
    assert models_launch.plan_passed(root, task, experiment)
    assert models_launch.plan_passed(root, task, {**experiment, "description": "words"})  # outside the plan
    assert not models_launch.plan_passed(root, task, {"rungs": {"b": {}}})  # another experiment's plan
    for exit_code in (1, None):  # refused; did not finish in time
        kept(exit_code)
        assert not models_launch.plan_passed(root, task, experiment)
    kept(0)
    st.session_state[f"riseup.models::plan_again.{root}"] = True  # the reader asked for it again
    assert not models_launch.plan_passed(root, task, experiment)
    del st.session_state[f"riseup.models::plan_again.{root}"], st.session_state[key]


@pytest.mark.parametrize("part, label", [("model", models_view.GO_MODELS_LABEL), ("study", "Go to Study design"),
                                         ("dataset", "Go to Dataset"), ("settings", None), ("unknown", None)])
def test_a_refusal_about_one_place_has_a_button_to_it(tmp_path, monkeypatch, part, label):
    """Where the refusal's part (``viz.views.refusals.PARTS``) is changed in one place, a button opens it: ② for a
    model (``steps.go``), another tab for the study or the dataset; a part with no one place has none."""
    from riseup.dashboard import steps

    root = tmp_path
    monkeypatch.setattr(cache, "check_experiment", lambda task, experiment: "rung 'x': not like this")
    monkeypatch.setattr(models_launch, "_show_refusal", lambda text: part)
    app = _alone(root, {"rungs": {}})
    labels = {b.label: b for b in j.ok(app).button if b.key and (".do.go.check." in b.key or "launch_check" in b.key)}
    assert list(labels) == ([label] if label else [])
    if part == "model":
        labels[label].click().run()
        assert app.session_state[steps.step_key("riseup.models", str(root))] == 2


def test_a_refusal_is_drawn_in_plain_words_with_the_librarys_own_folded_under(tmp_path, monkeypatch):
    """Through ``dashboard.refusal.show``: where, what happened and what to try, the original text to copy, and,
    this one being about a model, the button to ②."""
    from riseup.viz.views import refusals

    text = ("night set 'sleep' names sd, and the task's unit is one day: a one-day unit holds one night; name mean "
            "(and n) only")
    said = refusals.plain(text)
    assert said.part == "model"
    root = tmp_path
    monkeypatch.setattr(cache, "check_experiment", lambda task, experiment: text)
    app = _alone(root, {"rungs": {}})
    assert refusals.message(said) in [e.value for e in j.ok(app).error]
    assert refusals.DETAILS_LABEL in [e.label for e in app.expander] and text in [c.value for c in app.code]
    assert j.by_key(app.button, f"riseup.models.do.go.check.{root}").label == models_view.GO_MODELS_LABEL


def test_a_name_that_cannot_be_a_file_name_is_said_under_the_box_and_nothing_is_saved_under_it(tmp_path):
    root = j.labelled_root(tmp_path)
    app = _composed(root)
    j.by_key(app.text_input, j.models_key("name", root)).input("my experiment").run()
    assert models_view.name_invalid_words("my experiment") in [e.value for e in j.ok(app).error]
    assert _button(app, root, "save").disabled and _button(app, root, "launch").disabled
    assert "**Launch** waits for: a name for the experiment." in [c.value for c in app.caption]
    j.by_key(app.text_input, j.models_key("name", root)).input("my_experiment").run()
    assert not j.ok(app).error and not _button(app, root, "launch").disabled


def test_a_plan_that_did_not_finish_says_so_and_launch_waits(tmp_path, monkeypatch):
    root = j.labelled_root(tmp_path)
    monkeypatch.setattr(jobs, "run_now", lambda runner, argv, **kwargs: jobs.Finished(None, "", "", None))
    app = _composed(root)
    assert _lines(app, models_view.CHECK_REFUSED) == [models_view.plan_timed_out_words(600)]
    assert "did not finish within 10 minutes" in models_view.plan_timed_out_words(600)
    assert _button(app, root, "launch").disabled


def test_a_spec_the_loaders_refuse_is_a_line_of_the_checklist_and_nothing_is_planned_or_saved(
        tmp_path, dry_runs, monkeypatch):
    """The live check is ``cache.check_experiment``'s answer, the one every step reads: a refusal stops the plan, the
    save and the launch, and keeps the loaders' words to copy."""
    root = tmp_path
    n = len(dry_runs)
    monkeypatch.setattr(cache, "check_experiment", lambda task, experiment: "rung 'x': not like this")
    app = _alone(root, {"rungs": {}})
    j.by_key(app.text_input, j.models_key("name", root)).input("refused").run()
    assert _lines(j.ok(app), models_view.CHECK_REFUSED) == [models_view.SETTINGS_REFUSED]
    assert any("rung 'x': not like this" in c.value for c in app.code)
    assert _lines(app, models_view.CHECK_WAITING) == [models_view.PLAN_WAITING]
    assert _button(app, root, "save").disabled and _button(app, root, "launch").disabled
    assert "**Launch** waits for: a choice that is not accepted, above." in [c.value for c in app.caption]
    assert ("**Save without launching** waits for: a choice that is not accepted, above."
            in [c.value for c in app.caption])
    assert len(dry_runs) == n and not (root / "specs").exists()


def test_a_governed_root_plans_nothing_and_draws_no_button(tmp_path, dry_runs, monkeypatch):
    root = j.labelled_root(tmp_path)
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    app = _composed(root)
    j.by_key(app.text_input, j.models_key("name", root)).input("governed").run()
    j.ok(app)
    assert not dry_runs
    assert not [b for b in app.button if b.key and (".do.save." in b.key or ".do.launch." in b.key
                                                    or ".do.read." in b.key or ".do.replan." in b.key)]
    assert _lines(app, models_view.CHECK_PASSED) == [models_view.SETTINGS_PASSED]  # the live check reads no data
    assert [i.value for i in app.info if "cloud storage" in i.value] == [models_view.GOVERNED_SAVE_WORDS]
    commands = [c.value for c in app.code if "riseup.run.experiment" in c.value]
    assert commands and "governed.json" in commands[-1]
    assert not (root / "specs").exists()


def test_a_foundation_models_reading_is_a_line_whose_button_saves_first_and_never_launches(
        tmp_path, monkeypatch, launched):
    """Reading the windows is said to be a step before the experiment; its button saves the experiment (the
    reader runs on the saved file) and starts the reader, never the experiment; Launch waits for it."""
    root = j.labelled_root(tmp_path)
    key, model = next(iter(cache.foundation_models().items()))
    monkeypatch.setattr(cache, "foundation_weights_here", lambda: {k: True for k in cache.foundation_models()})
    monkeypatch.setattr(cache, "foundation_library_missing", lambda: {k: False for k in cache.foundation_models()})
    real = jobs.run_now

    def run_now(runner, argv, **kwargs):
        done = real(runner, argv, **kwargs)
        done.outcome["plan"]["embeddings"] = {"fm": {
            "embedder": key, "state": "absent", "n_windows": 12, "estimated_bytes": 4096, "n_runs": 1,
            "n_runs_complete": 0, "channels": ["hr_avg"], "series_length": 1440}}
        return done

    monkeypatch.setattr(jobs, "run_now", run_now)
    app = _composed(root)
    waiting = _lines(app, models_view.CHECK_WAITING)
    assert waiting[0] == f"{foundation_view.READING_HEADING}. {foundation_view.READING_NOT_LAUNCH_WORDS}"
    assert "not the experiment itself" in waiting[0] and "press **Launch**" in waiting[0]
    assert waiting[1].startswith(f"{model.name} must first read 12 windows")
    read = _button(app, root, "read.fm")
    assert read.label == foundation_view.read_label(model) and read.disabled  # no name yet: nothing to save under
    assert foundation_view.READ_WAITS_SAVE_WORDS in [c.value for c in app.caption]
    j.by_key(app.text_input, j.models_key("name", root)).input("reads").run()
    assert foundation_view.read_saves_words("reads") in [c.value for c in j.ok(app).caption]
    assert _button(app, root, "launch").disabled
    assert ("**Launch** waits for: every foundation model to have read the windows."
            in [c.value for c in app.caption])
    _button(app, root, "read.fm").click().run()
    saved = specs.spec_path(root, specs.EXPERIMENTS, "reads")
    assert saved.exists()
    assert launched == [("embed", ["--data-root", str(root), "--experiment", str(saved), "--sets", "fm"])]


# --- the words -------------------------------------------------------------------------------------------------------


def test_a_checklist_line_says_its_state_in_an_icon_and_a_word():
    from streamlit.material_icon_names import ALL_MATERIAL_ICONS

    assert models_view.checklist_line(models_view.CHECK_PASSED, "Fine.") == ":material/check_circle: Fine."
    assert models_view.checklist_line(models_view.CHECK_REFUSED, "No.") == ":material/error: **Refused.** No."
    assert models_view.checklist_line(models_view.CHECK_WAITING, "Soon.").startswith(
        ":material/radio_button_unchecked: **Waiting.** ")
    with pytest.raises(ValueError, match="not a checklist state"):
        models_view.checklist_line("green", "x")
    assert set(models_view.CHECKLIST_ICONS) == set(models_view.CHECKLIST_LEADS) == set(models_view.CHECKLIST_STATES)
    names = {icon.removeprefix(":material/").removesuffix(":") for icon in models_view.CHECKLIST_ICONS.values()}
    assert names <= ALL_MATERIAL_ICONS and len(names) == len(models_view.CHECKLIST_STATES)


def test_the_plans_counts_are_said_in_words():
    plan = {"protocol": "nested_cv", "rounds": 5, "final_round": True, "n_fits": 682, "rungs": [{}, {}, {}],
            "units": [{"class": "patient", "n_units": 1, "n_participants": 1},
                      {"class": "control", "n_units": 1204, "n_participants": 37}]}
    assert models_view.plan_counts_line(plan) == (
        "The dataset holds what this experiment reads: patient: 1 window of 1 person; control: 1,204 windows of "
        "37 people.")
    assert models_view.plan_trained_line(plan) == (
        "Launching compares 3 models over 5 rounds, each holding one part out, then a final round on everyone: 682 "
        "trainings in all (a model is trained once for each setting it tries, and again with the one chosen).")
    assert models_view.plan_trained_line({"protocol": "descriptive", "n_fits": 1, "rungs": [{}]}).startswith(
        "Launching compares 1 model in one round on everyone at once, nobody held out: 1 training in all")
    # A permutation control's draws are rungs of the plan and are never counted as models compared (dummy_prior,
    # logreg, hgb and a control of 20 draws are 3 models, never "23 models").
    controlled = {"protocol": "single_split", "rounds": 1, "n_fits": 46,
                  "rungs": [{"rung": r, "base": r, "role": role} for r, role in
                            (("dummy_prior", "reference"), ("logreg", "learner"), ("hgb", "learner"))]
                  + [{"rung": f"hgb_permuted_s{i}", "base": "hgb_permuted", "role": "control"} for i in range(20)]}
    assert models_view.plan_compared(controlled) == (3, "a permutation control of 20 draws")
    assert models_view.plan_trained_line(controlled) == (
        "Launching compares 3 models, with a permutation control of 20 draws, in one round on the training, "
        "model-selection and evaluation sets: 46 trainings in all (a model is trained once for each setting it tries, "
        "and again with the one chosen; each draw of a control is trained as a model is).")
    assert "With 3 models and a permutation control of 20 draws, that is 23 model rounds (one model, or one draw " \
           "of a control, in one round each)" in models_view.plan_sentence(controlled)
    two = {**controlled, "rungs": controlled["rungs"] + [{"rung": f"p2_s{i}", "base": "p2", "role": "control"}
                                                         for i in range(20)]}
    assert models_view.plan_compared(two) == (3, "2 permutation controls of 20 draws each")
    assert models_view.plan_compared({"rungs": [{}, {}]}) == (2, None)
    assert models_view.plan_counts_line({"units": [{"class": None, "n_units": 9, "n_participants": 3}]}) == (
        "The dataset holds what this experiment reads: 9 windows of 3 people.")
    assert models_view.plan_counts_line({}) == models_view.PLAN_PASSED_PLAINLY


def test_only_the_runners_warnings_are_notices_each_said_once():
    errors = ("Warning: 2 of the 40 sessions have no recordings\nsome other line\n"
              "Warning: 2 of the 40 sessions have no recordings\nWarning:   another  \n\nREFUSED: no\n")
    assert models_view.plan_notices(errors, lead=_entry.WARNING_LEAD) == [
        "2 of the 40 sessions have no recordings", "another"]
    assert models_view.plan_notices(None, lead=_entry.WARNING_LEAD) == []


def test_why_a_button_waits_is_one_line_and_what_the_checks_cannot_know_is_said():
    assert models_view.launch_waits_words([]) is None
    assert models_view.launch_waits_words([models_view.WAITS_NAME, models_view.WAITS_PLAN]) == (
        "**Launch** waits for: a name for the experiment; the dataset's files, read without a refusal.")
    assert "They train nothing" in models_view.NO_TRIAL_WORDS and "can still fail" in models_view.NO_TRIAL_WORDS
    # One model failing does not stop the experiment; only a round in which none could be scored does.
    assert "it is left out of the choice in that round and of the results" in models_view.NO_TRIAL_WORDS
    assert "stops only if no model can be scored in some round" in models_view.NO_TRIAL_WORDS
    # Results names each such model with the rounds it could not be scored in, and why (results_view.unscored_banner,
    # choice_says): the line may say so only while that holds.
    assert "Results says which rounds and why" in models_view.NO_TRIAL_WORDS
    assert callable(results_view.unscored_banner) and callable(results_view.unscored_rungs)
    assert models_view.waiting_line("the score (③).") == "Still to choose: the score (③)."
    assert set(models_view.REFUSAL_TARGETS.values()) == {2, "Study design", "Dataset"}


def test_the_saved_file_is_compared_as_it_would_be_written(tmp_path):
    task, experiment = _specs_of(kr.spec(tmp_path / "s", rungs=ar.SUPERVISED, name="h.json"))
    root = tmp_path / "root"
    assert not models_launch.saved_as_composed(str(root), "mine", task, experiment)  # nothing saved
    specs.write_specs(root, "mine", task, experiment)
    assert models_launch.saved_as_composed(str(root), "mine", task, experiment)
    assert models_launch.saved_as_composed(str(root), "mine", task, {**experiment, "task": "anything"})
    assert not models_launch.saved_as_composed(str(root), "mine", task, {**experiment, "seed": 99})
    assert not models_launch.saved_as_composed(str(root), "mine", task, {**experiment, "description": "new words"})
    assert not models_launch.saved_as_composed(str(root), "mine", {**task, "level": "session"}, experiment)
