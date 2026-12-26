"""Models ⑤ ▸ check and launch: the two specs checked and planned by themselves, then saved and launched.

**It renders; it decides nothing.** :func:`render_step` draws one checklist and two buttons:

- **the live check**: the two specs read by the existing loaders (``riseup.experiments.specs.check_specs``, through
  ``cache.check_experiment``, as every step of the tab reads it) on every redraw; a refusal is a line of the
  checklist, in plain words;
- **the plan, made by itself** once that check passes: ``riseup.run.experiment --dry-run`` in its own process, on a
  **temporary copy of the specs** written by ``specs.write_specs`` (the specs' one writer) into
  :func:`plan_folder`, a folder outside the dataset named by a hash of the specs, deleted once planned. Nothing is
  written into the dataset's ``specs/`` until the reader asks. The plan is kept in the session by its command
  (``pane.checked``) and made again only when the specs change, when a run this app started has ended since, or
  when the reader asks after a refusal. Its counts are said in words (:mod:`riseup.viz.views.models_view`), with
  what the runner warned of (the sessions in the label file that have no recordings);
- **what the checks cannot know**: they train nothing, so a model can still fail on the data;
- **Save without launching**, which writes the specs to ``<root>/specs/``, where a user can open, edit and run them
  from a terminal, and **Launch**, which saves, then runs the experiment detached through ``dashboard.jobs``, as the
  Preprocess tab's builds do: the page can be closed, Stop ends it cleanly, and the same command resumes it. A saved
  experiment of the same name is replaced only on a tick, which neither button asks for where the saved file is
  already what the page composes (:func:`saved_as_composed`). Launch plans nothing again: the plan shown is the
  plan of the same specs, and a plan depends on the specs' content, never on where their file is. Where the saved
  file is what the page composes, a line says so, and, once this app has launched that file as it is saved
  (:func:`_launched_as_saved`), that it was launched, never that Launch is still to press.
- **The options it plans and launches with** (``models_view.launch_flags``): where the question has a label and the
  design holds people out, each round's trained model is kept (``--keep-scoring-models``), so the Explain tab can
  read the model on the people each round held out, said with the plan (``models_view.KEEPS_SCORING_WORDS``), only
  where the app shows that tab (``viz.views.model.explain_shown``); and the weights kept stay within
  ``models_view.LAUNCH_WEIGHTS_BUDGET_GIB`` (``--weights-budget-gib``), the plan refusing above it.

**On a governed (``gs://``) root the page shows the specs and the command, and plans and launches nothing**
(``guards.is_governed_root``).

**Foundation models read the windows first**. An experiment holding a foundation model's embedding set plans it
without computing it (``plan_summary["embeddings"]``, ``["embed_command"]``); each model not read yet is a line of
the checklist saying how many windows it must read and how large its table will be, with a button of its own that
**saves the experiment first** (``riseup.run.embed`` reads a saved file) and runs the reader for its set alone (with
``--download-weights`` where its weights are not on this machine), launched as the experiment is. The words say that
reading is a step before the experiment, never the launch. Launch waits until every set is read, by a fresh plan: the
plan is made again once a reading this app started has ended, and until an experiment is launched after it the top of
the tab says that Launch is next (:func:`render_last`). Once read, each model says how many windows it could not read
(``n_not_embeddable``). Every word is ``viz.views.foundation``'s. On a governed root the reading's command is shown
beside the experiment's, and nothing is launched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import shutil
import tempfile
import time
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import navigation
from riseup.dashboard import pane
from riseup.dashboard import refusal
from riseup.dashboard import steps
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.dashboard.tabs import study_design
from riseup.experiments import places
from riseup.experiments import specs
from riseup.run import _entry
from riseup.viz.views import embed_estimate
from riseup.viz.views import experiment_files as files_view
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from riseup.viz.views import refusals

PREFIX = "riseup.models"
RUNNER = "experiment"
#: The runner a foundation model reads the windows with, before the experiment.
READER = "embed"


def _k(name: str, root: str) -> str:
    return pane.choice(PREFIX, f"{PREFIX}.{name}.{root}")


def _b(name: str, root: str) -> str:
    return f"{PREFIX}.do.{name}.{root}"


def _p(name: str, root: str) -> str:
    return f"{PREFIX}::{name}.{root}"


#: The keys of the ticks replacing a saved experiment start so: one per name (:func:`replace_key`).
_REPLACE: str = f"{PREFIX}.replace."


def replace_key(root: str, name: str) -> str:
    """The key of the tick replacing the saved experiment ``name``: one per name, so a tick given for one name is
    never one for another (and every one is forgotten when an experiment is opened: :func:`forget_replace_ticks`)."""
    return f"{_REPLACE}{name}.{root}"


def forget_replace_ticks(root: str) -> None:
    """Forget every tick replacing a saved experiment on ``root`` (``models.load``: an experiment opened), so a save
    replaces a saved file only on a tick given since."""
    pane.forget(PREFIX, *(key for key in pane.choices(PREFIX)
                          if key.startswith(_REPLACE) and key.endswith(f".{root}")))


#: The name the temporary copy of the specs is written under (``specs/experiments/plan.json`` in :func:`plan_folder`).
PLAN_NAME: str = "plan"


def _json(value: t.Any) -> str:
    """A spec as the cached checks and the plan's hash read it: ``json.dumps(..., sort_keys=True)``."""
    return json.dumps(value, sort_keys=True)


def plan_folder(root: str, task: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> pathlib.Path:
    """The temporary folder the automatic plan reads a copy of the specs from:
    ``<tempfile.gettempdir()>/riseup-plan-<hash>``.

    Deterministic, never a random name: ``pane.checked`` matches a plan by its exact command, which names this
    folder, so the same choices give the same command on every redraw and are planned once. The hash is over the
    dataset and the two specs' JSON **without the experiment's** ``description`` (outside every identity: an edit to
    it must not run the dry run again) and without its ``task`` field (the task is hashed itself). The dataset is in
    it so that two datasets given the same choices never share a folder.
    """
    body = {k: v for k, v in experiment.items() if k not in ("description", "task")}
    digest = hashlib.sha256(_json([root, dict(task), body]).encode("utf-8")).hexdigest()[:16]
    return pathlib.Path(tempfile.gettempdir()) / f"riseup-plan-{digest}"


def plan_argv(root: str, folder: pathlib.Path, task: t.Mapping[str, t.Any] | None = None,
              experiment: t.Mapping[str, t.Any] | None = None) -> list[str]:
    """The command planning the temporary copy in ``folder`` (:func:`plan_folder`) on the dataset ``root``, with the
    options it will be launched with (``models_view.launch_flags``), so the plan counts and refuses what the launch
    would keep."""
    return ["--data-root", root, "--experiment", str(specs.spec_path(folder, specs.EXPERIMENTS, PLAN_NAME)),
            *models_view.launch_flags(task, experiment)]


def write_plan_copy(folder: pathlib.Path, task: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> None:
    """Write the temporary copy of the specs into ``folder``, through the specs' one writer
    (``specs.write_specs``): the experiment without its ``description``, as :func:`plan_folder` hashes it."""
    shutil.rmtree(folder, ignore_errors=True)
    body = {k: v for k, v in experiment.items() if k != "description"}
    specs.write_specs(folder, PLAN_NAME, task, body)


def saved_as_composed(root: str, name: str, task: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> bool:
    """Whether the experiment saved as ``name`` on ``root`` is exactly what ``specs.write_specs`` would write now:
    then a save changes nothing, and neither button asks for the *Replace* tick."""
    try:
        saved = [json.loads(specs.spec_path(root, kind, name).read_text(encoding="utf-8"))
                 for kind in (specs.TASKS, specs.EXPERIMENTS)]
    except (OSError, ValueError):
        return False
    composed = [dict(task), {**dict(experiment), "task": specs.task_reference(name)}]
    return saved == json.loads(json.dumps(composed))


def _is_name(name: str) -> bool:
    """Whether ``name`` can name a saved experiment: the specs' own rule (``specs.task_reference`` refuses one that
    cannot be a file name)."""
    try:
        specs.task_reference(name)
    except ValueError:
        return False
    return True


def _line(state: str, text: str) -> None:
    st.markdown(models_view.checklist_line(state, text))


def _show_refusal(text: str) -> str:
    """Draw a refusal in plain words (``dashboard.refusal.show``: where, what happened, what to try, the library's
    own words folded under) and return the part it is about (``viz.views.refusals.PARTS``)."""
    refusal.show(text)
    return refusals.plain(text).part


def _go_to_part(part: str, root: str, where: str) -> None:
    """A button to where a refusal's part is changed (``models_view.REFUSAL_TARGETS``): a step of this tab, or
    another tab; nothing for a part with no one place."""
    target = models_view.REFUSAL_TARGETS.get(part)
    if isinstance(target, int):
        st.button(models_view.GO_MODELS_LABEL, key=_b(f"go.{where}", root), icon=":material/arrow_back:",
                  on_click=steps.go, args=(PREFIX, root, target))
    elif target is not None:
        navigation.go_to(target, where=f"launch_{where}")


def _ended_since_planned(root: str) -> bool:
    """Whether a reading or an experiment this app started on ``root`` has ended since the plan shown was made: what
    is on disk has changed, so the plan is made again."""
    planned_at = st.session_state.get(_p("planned_at", root))
    if planned_at is None:
        return False
    for runner in (READER, RUNNER):
        record = jobs.latest_for(root, runner)
        if (record is not None and jobs.state(record) != jobs.RUNNING
                and record.started.timestamp() >= planned_at):
            return True
    return False


def _plan_stands(root: str, done: jobs.Finished | None, again: bool) -> bool:
    """Whether the plan kept in the session (``done``) is still the one to show: it was made, the reader has not
    asked for it again (``again``), and no run this app started has ended since it passed."""
    return done is not None and not again and not (done.exit_code == 0 and _ended_since_planned(root))


def plan_passed(root: str, task: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]) -> bool:
    """Whether the plan of exactly these specs was made this session, passed, and still stands: what lets the step
    bar say ⑤ is ready before ⑤ is drawn.

    **It reads the session only and runs nothing**: ``False`` where the plan was never made (⑤ not opened since the
    choices last changed), where it refused or did not finish in time, and where :func:`_auto_plan` would make it
    again (the reader asked, or a run this app started has ended since). Never ``True`` on a governed root, where
    nothing is planned.
    """
    done = pane.checked(plan_argv(root, plan_folder(root, task, experiment), task, experiment), _p("planned", root))
    again = bool(st.session_state.get(_p("plan_again", root), False))
    return done is not None and done.exit_code == 0 and _plan_stands(root, done, again)


def _auto_plan(root: str, task: dict, experiment: dict) -> jobs.Finished | None:
    """The plan of the composed experiment, made by itself: the runner's dry run on a temporary copy of the specs
    (:func:`plan_folder`), kept in the session by its command and made again only when the specs change, when a run
    this app started has ended since, or when the reader asks after a refusal. The folder is deleted once planned.
    ``None`` where the copy could not be written (said on the page)."""
    folder = plan_folder(root, task, experiment)
    argv = plan_argv(root, folder, task, experiment)
    key = _p("planned", root)
    done = pane.checked(argv, key)
    again = st.session_state.pop(_p("plan_again", root), False)
    if _plan_stands(root, done, again):
        return done
    try:
        write_plan_copy(folder, task, experiment)
        st.session_state[_p("planned_at", root)] = time.time()
        return pane.check(RUNNER, argv, key)
    except (specs.SpecsRefused, OSError, ValueError) as error:
        _line(models_view.CHECK_REFUSED, models_view.PLAN_NOT_WRITTEN)
        st.code(str(error), language="text", wrap_lines=True)
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _ask_again(root: str) -> None:
    st.session_state[_p("plan_again", root)] = True


def render_step(root: str, filesystem, design: study_design.Design, experiment: dict | None, *,
                default_name: str, fixed: list[dict], waiting: t.Sequence[str]) -> None:
    """Models ⑤, *Check and launch*: one checklist of what was checked, the experiment's name, and two buttons.

    **No Check button and no Plan button.** The checklist says, in order: what ①–④ still need (``waiting``); the
    loaders' check of the two specs, read from ``cache.check_experiment`` as every step reads it; the runner's plan,
    made by itself (:func:`_auto_plan`) once that check passes, with its counts in words, what it warned of (the
    sessions in the label file that have no recordings) and each foundation model's reading of the windows; and what
    these checks cannot know, since they train nothing. A refusal is drawn in plain words with, where it is about one
    place, a button to it. Then *Save without launching* and *Launch* (which saves, then launches): neither asks for
    the *Replace* tick where the saved file is already what the page composes (:func:`saved_as_composed`), and Launch
    plans nothing again, since the plan shown is the plan of the same specs. A foundation model's reading button
    saves first, under the same rules. **On a governed root** nothing is planned and no button is drawn: the specs
    and the commands, to run from a terminal.

    Parameters
    ----------
    root : str
        The dataset.
    filesystem : pyarrow.fs.FileSystem or None
        How the dataset is reached (not read here: the plan runs in the runner's own process).
    design : study_design.Design
        The study designed on Study design; its task spec is saved beside the experiment.
    experiment : dict or None
        The composed experiment, or ``None`` while ①–④ still need something.
    default_name : str
        The name the box suggests where none is typed.
    fixed : list of dict
        The settings the page does not ask, as table rows (``viz.views.models_view.read_only_settings``).
    waiting : sequence of str
        What ①–④ still need, in words, each with its step: the first lines of the checklist.
    """
    task = design.task
    governed = guards.is_governed_root(root)
    st.caption(models_view.CHECK_INTRO)
    checks, side = st.columns([3, 2], gap="large")
    with side:
        name = st.text_input(models_view.SAVE_NAME_LABEL, key=_k("name", root), placeholder=default_name or "a name",
                             help=models_view.SAVE_NAME_HELP).strip()
        if name and not _is_name(name):
            # Said under the box, and the experiment is then as one without a name: nothing is saved under it.
            st.error(models_view.name_invalid_words(name), icon=":material/error:")
            name = ""
        st.text_input(models_view.DESCRIPTION_LABEL, key=_k("description", root))
        st.caption(models_view.SAVE_NAME_CAPTION)
    exists = bool(name) and name in specs.list_specs(root, specs.EXPERIMENTS)
    same = exists and experiment is not None and saved_as_composed(root, name, task, experiment)
    # The tick's value is read here and its box drawn above the buttons: Streamlit holds a widget's value in the
    # session before the run that draws it, and ``pane.keep`` keeps it.
    replace = bool(exists and not same and st.session_state.get(replace_key(root, name), False))
    saving = _Saving(root=root, name=name, task=task, experiment=experiment, exists=exists, same=same,
                     allowed=bool(name) and experiment is not None and (not exists or same or replace))
    refused: str | None = None
    plan: dict | None = None
    reading = False
    with checks:
        for item in waiting:
            _line(models_view.CHECK_WAITING, models_view.waiting_line(item))
        if experiment is None:
            _line(models_view.CHECK_WAITING, models_view.SETTINGS_WAITING)
        else:
            refused = cache.check_experiment(_json(task), _json(experiment))
            if refused is None:
                _line(models_view.CHECK_PASSED, models_view.SETTINGS_PASSED)
            else:
                _line(models_view.CHECK_REFUSED, models_view.SETTINGS_REFUSED)
                _go_to_part(_show_refusal(refused), root, "check")
        if governed:
            pass  # nothing is read to plan a governed dataset from here: said with the command, below
        elif experiment is None or refused is not None:
            _line(models_view.CHECK_WAITING, models_view.PLAN_WAITING)
        else:
            plan, reading = _render_plan_lines(root, task, experiment, saving)
        _line(models_view.CHECK_NOTE, models_view.NO_TRIAL_WORDS)
    with side:
        if not governed or experiment is None:
            _render_writes(root, name or None, plan)
    with st.expander(models_view.FIXED_SETTINGS_LABEL):
        st.caption(models_view.FIXED_SETTINGS_WORDS)
        st.dataframe(fixed, hide_index=True, width="stretch")
    if experiment is None:
        return
    with st.expander(models_view.SPECS_LABEL):
        st.code(json.dumps(task, indent=2), language="json")
        st.code(json.dumps({**experiment, "task": specs.task_reference(name) if name else None}, indent=2),
                language="json")
    if governed:
        _render_governed(root, name, task, experiment)
        return
    if same:
        st.success(models_view.saved_words(name, launched=_launched_as_saved(root, name)), icon="✅")
        pane.command_box(model_view.command_text(RUNNER, _argv(root, name, task, experiment)))
    elif exists:
        st.warning(models_view.replace_words(name), icon=":material/warning:")
        st.checkbox(models_view.REPLACE_LABEL, key=pane.choice(PREFIX, replace_key(root, name)))
    holds = ([models_view.WAITS_NAME] if not name else []) + (
        [models_view.WAITS_REPLACE] if exists and not same and not replace else [])
    holds_save = holds + ([models_view.WAITS_SETTINGS] if refused is not None else [])
    holds_launch = holds + ([models_view.WAITS_SETTINGS] if refused is not None else
                            [models_view.WAITS_PLAN] if plan is None else
                            [models_view.WAITS_READING] if reading else [])
    for said in (None if same else models_view.launch_waits_words(holds_save, button=models_view.SAVE_LABEL),
                 models_view.launch_waits_words(holds_launch)):
        if said:
            st.caption(said)
    _, b1, b2 = st.columns([2, 1, 1])
    with b1:
        save = st.button(models_view.SAVE_LABEL, key=_b("save", root), help=models_view.SAVE_HELP, width="stretch",
                         disabled=bool(holds_save) or same)
    with b2:
        launch = st.button(models_view.LAUNCH_LABEL, type="primary", key=_b("launch", root), width="stretch",
                           help=models_view.LAUNCH_HELP, disabled=bool(holds_launch),
                           icon=":material/play_arrow:")
    if save and saving.save():
        st.rerun()
    if launch and saving.save():
        _start(RUNNER, root, _argv(root, name, task, experiment))


@dataclasses.dataclass(frozen=True)
class _Saving:
    """What a save of the experiment on the page would do, worked out once for the two buttons and the reading
    step's: its name, whether a file of that name exists, whether that file is already what the page composes
    (``same``: nothing to write), and whether a save is ``allowed`` (a name, and the *Replace* tick where a different
    file would be replaced)."""

    root: str
    name: str
    task: dict
    experiment: dict | None
    exists: bool
    same: bool
    allowed: bool

    def save(self) -> bool:
        """Write the two specs unless the saved file is already the same; ``False``, with the reason on the page,
        where the library refuses."""
        if self.same:
            return True
        if not self.allowed:
            return False
        try:
            specs.write_specs(self.root, self.name, self.task, self.experiment, overwrite=self.exists)
        except (specs.SpecsRefused, FileExistsError, ValueError, OSError) as error:
            st.error(models_view.not_saved_words(str(error)), icon="❌")
            return False
        st.session_state[_p("saved", self.root)] = (self.name, self.task, self.experiment)
        # The tick given for this save is spent: another change to the same name asks for it again.
        pane.forget(PREFIX, replace_key(self.root, self.name))
        return True


def _start(runner: str, root: str, argv: list[str]) -> None:
    """Launch ``runner`` detached on ``argv`` and redraw (the tab then shows it running), unless the runner's own
    parser refuses the command."""
    problem = pane.invalid(runner, argv)
    if problem:
        st.error(f"Not started: {problem}")
        return
    jobs.launch(runner, argv, root=root, command=model_view.command_text(runner, argv))
    st.rerun()


def _render_plan_lines(root: str, task: dict, experiment: dict, saving: _Saving) -> tuple[dict | None, bool]:
    """The plan's lines of the checklist. Returns the plan where it passed (``None`` otherwise: Launch waits), and
    whether a foundation model still has to read the windows."""
    done = _auto_plan(root, task, experiment)
    if done is None:
        return None, False
    if done.exit_code != 0:
        if done.exit_code is None:
            _line(models_view.CHECK_REFUSED, models_view.plan_timed_out_words(pane.CHECK_TIMEOUT))
        else:
            _line(models_view.CHECK_REFUSED, models_view.PLAN_REFUSED)
            words = (done.errors or "").strip() or (done.output or "").strip()
            part = _show_refusal(words or f"(exit code {done.exit_code}, and nothing printed)")
            _go_to_part(part, root, "plan")
        st.button(models_view.PLAN_AGAIN_LABEL, key=_b("replan", root), on_click=_ask_again, args=(root,),
                  icon=":material/refresh:")
        return None, False
    plan = (done.outcome or {}).get("plan") or {}
    _line(models_view.CHECK_PASSED, models_view.plan_counts_line(plan))
    if plan:
        _line(models_view.CHECK_PASSED, models_view.plan_trained_line(plan))
    if models_view.keeps_scoring_models(task, experiment):
        _line(models_view.CHECK_NOTE, models_view.KEEPS_SCORING_WORDS)
    for notice in models_view.plan_notices(done.errors, lead=_entry.WARNING_LEAD):
        _line(models_view.CHECK_NOTICE, notice)
    several = plan.get("several_states")
    if several:
        _line(models_view.CHECK_NOTICE, several["warning"])
    reading = _render_reading_lines(root, plan, saving)
    if plan:
        with st.expander(models_view.PLAN_DETAILS_LABEL):
            _render_plan(plan, several_warning=False)
            st.caption(machine_view.machine_line(cache.this_machine()))
    return plan, reading


def _render_reading_lines(root: str, plan: dict, saving: _Saving) -> bool:
    """The reading step as lines of the checklist: each foundation model of the plan, read or not, how long reading
    takes on the device this machine would read on where that was measured (``viz.views.embed_estimate``), and, for
    each one not read yet, a button of its own that **saves the experiment first** (the reader runs on the saved
    file) and lets the model read the windows (downloading its weights first where they are not on this machine).
    The words say that reading is a step before the experiment, never the launch. Returns whether Launch must wait.
    """
    sets = plan.get("embeddings") or {}
    if not sets:
        return False
    models = cache.foundation_models()
    here = cache.foundation_weights_here()
    missing_library = cache.foundation_library_missing()
    _render_last_reading(root, models)
    waiting = False
    for set_name, entry in sets.items():
        model = models.get(entry["embedder"])
        if model is None:  # a model the catalogue no longer holds: the runner says why
            continue
        if entry["state"] == "complete":
            said = foundation_view.unscored_words(model, n_windows=entry["n_windows"],
                                                  n_not_read=entry.get("n_not_embeddable") or 0,
                                                  by_measure=entry.get("n_channel_unobserved"))
            if said:
                _line(models_view.CHECK_NOTICE, said)
            else:
                _line(models_view.CHECK_PASSED, foundation_view.read_words(
                    model, n_windows=entry["n_windows"], n_runs=int(entry.get("n_runs") or 1)))
            continue
        if not waiting:
            _line(models_view.CHECK_WAITING,
                  f"{foundation_view.READING_HEADING}. {foundation_view.READING_NOT_LAUNCH_WORDS}")
        waiting = True
        seconds = embed_estimate.estimate_seconds(model.key, n_windows=entry["n_windows"],
                                                  slots=entry.get("series_length"), n_channels=len(entry["channels"]),
                                                  engine=cache.this_machine().engine)
        _line(models_view.CHECK_WAITING, foundation_view.reading_needed_words(
            model, n_windows=entry["n_windows"], n_bytes=entry["estimated_bytes"],
            n_runs=int(entry.get("n_runs") or 1), n_runs_done=int(entry.get("n_runs_complete") or 0),
            seconds=seconds))
        if missing_library.get(model.key, False):
            st.caption(foundation_view.library_words(model))
            continue
        download = not here.get(model.key, False)
        label = foundation_view.download_label(model) if download else foundation_view.read_label(model)
        clicked = st.button(label, key=_b(f"read.{set_name}", root), disabled=not saving.allowed,
                            icon=":material/menu_book:")
        st.caption(foundation_view.read_saves_words(saving.name) if saving.allowed
                   else foundation_view.READ_WAITS_SAVE_WORDS)
        if clicked and saving.save():
            _start(READER, root, _reader_argv(root, saving.name, set_name, download=download))
    return waiting


def _render_governed(root: str, name: str, task: dict, experiment: dict) -> None:
    """A dataset in a bucket: nothing saved, planned or launched; the commands to run from a terminal, the reading's
    first where the experiment holds a foundation model."""
    st.info(models_view.GOVERNED_SAVE_WORDS, icon="ℹ️")
    if name:
        where = f"<where you saved it>/{name}.json"
        embedded = sorted({body.get("embedder") for body in (experiment.get("embedding_sets") or {}).values()})
        models = cache.foundation_models() if embedded else {}
        if embedded:
            st.info(foundation_view.governed_reading_words([models[k] for k in embedded if k in models]),
                    icon=":material/terminal:")
            st.code(model_view.command_text(READER, ["--data-root", root, "--experiment", where]),
                    language="bash", wrap_lines=True)
        st.code(model_view.command_text(RUNNER, ["--data-root", root, "--experiment", where,
                                                 *models_view.launch_flags(task, experiment)]),
                language="bash", wrap_lines=True)
    _render_writes(root, None, None)


def _argv(root: str, name: str, task: t.Mapping[str, t.Any] | None = None,
          experiment: t.Mapping[str, t.Any] | None = None) -> list[str]:
    return ["--data-root", root, "--experiment", str(specs.spec_path(root, specs.EXPERIMENTS, name)),
            *models_view.launch_flags(task, experiment)]


def _launched_as_saved(root: str, name: str) -> bool:
    """Whether this app launched the experiment saved under ``name`` as that file is now: a run of the experiment's
    runner on the file (``jobs.runs_for``, any of them, not only the last) that started no earlier than the second the
    file was last written, a run's start being recorded to the second. A file saved again since, with other choices,
    has not been launched. The run's other options (``models_view.launch_flags``) are not compared: the file is what
    was launched. A local root only (the line is not drawn on a governed one)."""
    argv = _argv(root, name)[:4]
    try:
        written = math.floor(pathlib.Path(argv[-1]).stat().st_mtime)
    except OSError:
        return False
    return any(r.runner == RUNNER and list(r.argv)[:4] == argv and r.started.timestamp() >= written
               for r in jobs.runs_for(root))


def _reader_argv(root: str, name: str, set_name: str, *, download: bool) -> list[str]:
    return ["--data-root", root, "--experiment", str(specs.spec_path(root, specs.EXPERIMENTS, name)),
            "--sets", set_name, *(["--download-weights"] if download else [])]


def _render_last_reading(root: str, models: dict) -> None:
    """A reading this app started that did not end well, in words (its parts are kept): one that ran out of memory
    (``_entry.OUT_OF_MEMORY_KEY``) or left no outcome says so, with memory first; any other its own error."""
    record = jobs.latest_for(root, READER)
    if record is None or jobs.state(record) == jobs.RUNNING:
        return
    outcome = jobs.outcome(record)
    if outcome is None:
        st.warning(foundation_view.reading_no_outcome_words(), icon="⚠️")
        return
    code = outcome.get("exit_code")
    if code in (0, _entry.EXIT_ALREADY_COMPLETE):
        return
    names = [models[key].name if key in models else key for key in outcome.get("sets") or {}]
    if outcome.get(_entry.OUT_OF_MEMORY_KEY):
        st.error(foundation_view.reading_out_of_memory_words(names), icon="❌")
        with st.expander("What the reading printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)
        return
    st.error(foundation_view.reading_failed_words(names), icon="❌")
    st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)


def _render_plan(plan: dict, *, several_warning: bool = True) -> None:
    """The plan in words and small tables; ``several_warning``: draw the warning over the table of the people kept in
    more than one state (⑤'s checklist says it as a line of its own)."""
    if not plan:
        return
    st.markdown(models_view.plan_sentence(plan))
    st.markdown(models_view.plan_units(plan))
    people = models_view.plan_people(plan)
    if people is not None:
        st.markdown(people[0])
        st.dataframe(people[1], width="stretch")
    several = plan.get("several_states")
    if several:
        if several_warning:
            st.warning(several["warning"], icon=":material/group:")
        st.dataframe(model_view.several_states_table(several), hide_index=True, width="stretch")
    st.dataframe(models_view.plan_rungs(plan, cache.foundation_models() if plan.get("embeddings") else None),
                 hide_index=True, width="stretch")


def _render_writes(root: str, name: str | None, plan: dict | None) -> None:
    """What launching will write (``viz.views.experiment_files.launch_lines``), where its writers put it
    (``experiments.places.launch_places``): with the plan's counts once planned, the trainings already on disk said
    to be read back."""
    for line in files_view.launch_lines(plan, places.launch_places(root, name)):
        st.markdown(line)


# --- while it runs, and after -----------------------------------------------------------------------


def render_live(root: str, filesystem, status, ours) -> None:
    """A run is writing the dataset: an experiment's own panel, a foundation model's reading of the windows, or the
    Preprocess tab's monitor for another run."""
    if ours is None or ours.runner not in (RUNNER, READER):
        st.caption("Nothing can be launched until it finishes.")
        tables_pane._render_live(root, filesystem, status, ours)
        return
    if ours.runner == READER:
        st.subheader(foundation_view.READING_LIVE_HEADING)
        st.caption(foundation_view.READING_LIVE_WORDS)
    else:
        st.subheader("An experiment is running")
        st.caption("You can close this page; the run carries on. Stop ends it cleanly: the rounds it finished are "
                   "kept, and launching it again resumes it.")
        st.caption(machine_view.progress_words(cache.this_machine()))
    pane.follow(root, ours, key=f"{PREFIX}.do.stop",
                stop_words=(foundation_view.READING_STOP_WORDS if ours.runner == READER
                            else "Stopping… the round being fitted is abandoned; finished rounds are kept."))


#: What to do after an experiment that ran out of memory, or most likely did: free memory and launch it again, which
#: resumes it from the rounds it finished.
MEMORY_NEXT_STEP: str = "The rounds it finished are kept: close other programs and launch it again to resume it."


def render_last(root: str) -> None:
    """How the last experiment this app launched on the dataset ended, in words; or, where a foundation model's
    reading of the windows ended well after it, that the experiment still has to be launched. A stop the plain-words
    catalogue knows (``viz.views.refusals``) is said through it; any other shows what the experiment printed."""
    record = jobs.latest_for(root, RUNNER)
    reading = jobs.latest_for(root, READER)
    if reading is not None and (record is None or reading.started > record.started):
        done = jobs.outcome(reading) or {}
        if done.get("exit_code") in (0, _entry.EXIT_ALREADY_COMPLETE):
            models = cache.foundation_models()
            names = [models[key].name if key in models else key for key in done.get("sets") or {}]
            st.info(foundation_view.launch_now_words(names), icon=":material/play_arrow:")
            return
    if record is None:
        return
    outcome = jobs.outcome(record)
    when = record.started_utc[:16].replace("T", " ")
    if outcome is None:
        if jobs.state(record) != jobs.RUNNING:
            st.warning(f"The last experiment (started {when} UTC) ended without reporting how. "
                       f"{machine_view.NO_OUTCOME_CAUSES} {MEMORY_NEXT_STEP}", icon="⚠️")
        return
    code = outcome.get("exit_code")
    if outcome.get(_entry.OUT_OF_MEMORY_KEY):
        st.error(f"The last experiment ({when} UTC) stopped: {machine_view.OUT_OF_MEMORY} {MEMORY_NEXT_STEP}",
                 icon="❌")
        with st.expander("What the experiment printed"):
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)), language="text", wrap_lines=True)
    elif code == 0 and outcome.get("analysis_id"):
        st.success(f"The last experiment ({when} UTC) finished: its results are on the **Results** tab "
                   f"(`{outcome['analysis_id']}`).", icon="✅")
        navigation.go_to("Results", where="last_experiment")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        st.info(f"The last experiment ({when} UTC) was already recorded: its results are on the **Results** tab.",
                icon="ℹ️")
        navigation.go_to("Results", where="last_experiment")
    elif code == _entry.EXIT_STOPPED:
        st.info(f"The last experiment ({when} UTC) was stopped. The rounds it finished are kept: launching it again "
                "resumes it.", icon="⏹️")
    elif code != 0:
        printed = "\n".join(jobs.tail(record, pane.LOG_LINES))
        if refusals.which(printed) is not None:
            # A stop the plain-words catalogue knows (a round in which no model could be scored): where, what
            # happened and what to try, with what the experiment printed under it.
            st.markdown(f"**The last experiment ({when} UTC) stopped.**")
            refusal.show(printed)
        else:
            st.error(f"The last experiment ({when} UTC) stopped with an error, and said:", icon="❌")
            st.code(printed, language="text", wrap_lines=True)


__all__ = ["PLAN_NAME", "forget_replace_ticks", "plan_argv", "plan_folder", "plan_passed", "render_last", "render_live",
           "render_step", "replace_key", "saved_as_composed", "write_plan_copy"]
