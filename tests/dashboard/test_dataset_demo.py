"""The Dataset tab's **Make a demo dataset** section, end to end through Streamlit's own test harness.

Offered before a dataset is open and in a folder that holds none, off the Workbench only. Its button launches
``riseup.run.demo`` as a long job (``dashboard.jobs.launch``), as the Preprocess tab launches a build; here the job
is a stand-in runner (a module on ``PYTHONPATH`` run through ``_entry.run_main``, as ``test_jobs.py`` does), so a
test makes no real demo. The page then follows the run, says how it ended and offers to open the folder.
"""

from __future__ import annotations

import datetime as dt
import functools
import os
import pathlib
import shutil
import sys
import textwrap
import types

import pytest

from riseup.dashboard import jobs
from riseup.dashboard import state
from riseup.preprocessing.io import workbench
from riseup.viz.views import demo as demo_view
from tests.dashboard import _journey as j
from tests.viz import _fixtures as fx

KIND = "riseup.dataset.demo.kind"
GO = "riseup.dataset.demo.go"
OPEN = "riseup.dataset.demo.open"
STOP = "riseup.dataset.demo.stop"
HEADING = "Make a demo dataset"

#: A stand-in for ``riseup.run.demo``: it writes a description and a participants file, prints, and exits 0.
STAND_IN = textwrap.dedent("""
    import argparse, json, pathlib, sys
    from riseup.run import _entry

    def get_args(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--data-root", required=True)
        parser.add_argument("--kind", required=True)
        return parser.parse_args(argv)

    def run(args):
        root = pathlib.Path(args.data_root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "participants.tsv").write_text("participant_id\\ndemo-001\\n", encoding="utf-8", newline="\\n")
        description = {"Name": "stand-in demo", "Acronym": "demo_stand_in", "TabularFileFormat": "parquet",
                       "RISEUPDemo": {"kind": args.kind, "seed": 0, "participants": 4}}
        (root / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8", newline="\\n")
        print("written", flush=True)
        return 0

    if __name__ == "__main__":
        sys.exit(_entry.run_main("demo", run, get_args, None))
""")


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A computer the reader is sitting at: off the Workbench, a home folder of the test's own, and run records kept
    in the test's folder. The command is checked by the real runner's parser."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(workbench, "on_workbench", lambda: False)
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "records"))
    return home


def _open(root=None):
    return j.run(root, "Dataset", timeout=60)


def _headings(app) -> list[str]:
    return [h.value for h in app.subheader]


def _folder(app):
    [box] = [t for t in app.text_input if (t.key or "").startswith("riseup.dataset.demo.folder.")]
    return box


# --- where it is offered ---------------------------------------------------------------------------------------


def test_with_nothing_open_every_kind_is_offered_with_a_folder_in_the_home_folder(here):
    app = _open()
    assert HEADING in _headings(app)
    radio = j.by_key(app.radio, KIND)
    assert list(radio.options) == [demo_view.title(k) for k in demo_view.kinds()]
    assert _folder(app).value == str(here / "riseup-demo-longitudinal")
    assert any("--kind longitudinal" in c.value and str(here / "riseup-demo-longitudinal") in c.value
               for c in app.code)
    assert j.by_key(app.button, GO).label == "Make the longitudinal demo"
    assert "no clinical meaning" in j.texts(app)


@pytest.mark.parametrize("kind", ["episodic", "sessions"])
def test_choosing_another_kind_brings_its_own_folder_and_command(here, kind):
    app = _open()
    j.by_key(app.radio, KIND).set_value(kind).run()
    app = j.ok(app)
    assert _folder(app).value == str(here / f"riseup-demo-{kind}")
    assert any(f"--kind {kind}" in c.value for c in app.code)


def test_never_offered_on_the_workbench(here, monkeypatch):
    monkeypatch.setattr(workbench, "on_workbench", lambda: True)
    assert HEADING not in _headings(_open())


def test_an_opened_empty_folder_is_suggested_as_it_is(here, tmp_path):
    empty = tmp_path / "for-a-demo"
    empty.mkdir()
    app = _open(empty)
    assert HEADING in _headings(app)
    assert _folder(app).value == str(empty)


def test_an_opened_folder_holding_something_else_gets_a_demo_folder_inside_it(here, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "readme.txt").write_text("not a dataset", encoding="utf-8", newline="\n")
    app = _open(folder)
    assert _folder(app).value == str(folder / "riseup-demo-longitudinal")


def test_not_offered_beside_a_dataset(here, tmp_path):
    root = fx.write_root(tmp_path / "stranger")
    assert HEADING not in _headings(_open(root))


def test_a_bucket_typed_as_the_folder_is_refused_before_anything_runs(here):
    app = _open()
    _folder(app).set_value("gs://some-bucket/demo").run()
    app = j.ok(app)
    assert any("on this computer only" in w.value for w in app.warning)
    assert not j.has_key(app.button, GO)


# --- making one ------------------------------------------------------------------------------------------------


@pytest.fixture
def stand_in(here, tmp_path, monkeypatch):
    """``jobs.launch`` starts the stand-in runner in place of ``riseup.run.demo``."""
    (tmp_path / "stand_in_demo.py").write_text(STAND_IN, encoding="utf-8", newline="\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setattr(jobs, "launch", functools.partial(jobs.launch, module="stand_in_demo"))
    return here


def test_make_launches_the_runner_as_a_long_job_then_offers_to_open_what_it_made(stand_in):
    app = _open()
    folder = _folder(app).value
    j.by_key(app.button, GO).click().run()
    app = j.ok(app)
    record = jobs.latest_for(folder, demo_view.RUNNER)
    assert record is not None and record.argv == ("--data-root", folder, "--kind", "longitudinal")
    assert "riseup.run.demo --data-root" in record.command and record.command.endswith("--kind longitudinal")
    assert jobs.wait(record, timeout=60) == jobs.FINISHED, jobs.tail(record)
    app = j.ok(app.run())
    assert any("is ready in" in s.value for s in app.success)
    assert not j.has_key(app.button, GO)  # made: opening it is what is left
    j.by_key(app.button, OPEN).click().run()
    app = j.ok(app)
    assert str(app.session_state[state.ROOT_KEY]) == str(pathlib.Path(folder).resolve())
    assert HEADING not in _headings(app)


def test_a_demo_made_and_since_deleted_is_offered_again(stand_in):
    app = _open()
    folder = pathlib.Path(_folder(app).value)
    j.by_key(app.button, GO).click().run()
    record = jobs.latest_for(str(folder), demo_view.RUNNER)
    jobs.wait(record, timeout=60)
    shutil.rmtree(folder)
    app = j.ok(app.run())
    assert not app.success and j.has_key(app.button, GO)


# --- while it runs, and how it ended (fabricated records, as test_models_foundation.py does) -----------------------


def _record(folder: str) -> types.SimpleNamespace:
    argv = ("--data-root", folder, "--kind", "longitudinal")
    started = dt.datetime.now(dt.UTC)
    return types.SimpleNamespace(run_id="r1", runner=demo_view.RUNNER, root=folder, argv=argv, started=started,
                                 started_utc=started.isoformat(timespec="seconds"), pid=1, folder=pathlib.Path(folder),
                                 command="python -m riseup.run.demo " + " ".join(argv), done_at_start=0,
                                 outcome_path=pathlib.Path(folder) / "no_outcome_yet.json")


def _ran(monkeypatch, folder: str, *, run_state: str, outcome: dict | None = None, tail=("",)):
    record = _record(folder)
    monkeypatch.setattr(jobs, "latest_for",
                        lambda root, runner=None: record if (root, runner) == (folder, demo_view.RUNNER) else None)
    monkeypatch.setattr(jobs, "state", lambda _r: run_state)
    monkeypatch.setattr(jobs, "outcome", lambda _r: outcome)
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30, **_: list(tail))


def test_a_demo_being_made_is_followed_with_its_bar_and_a_stop(here, monkeypatch):
    folder = str(here / "riseup-demo-longitudinal")
    _ran(monkeypatch, folder, run_state=jobs.RUNNING, tail=("Demo people:  40%|####      | 48/120 [00:04<00:06]",))
    app = _open()
    assert demo_view.RUNNING_WORDS in j.texts(app)
    assert j.has_key(app.button, STOP)
    assert not j.has_key(app.button, GO)
    # The runner's own bar is read into the page's: its count in words, and how far it has come for a screen reader.
    (bar,) = [m.value for m in app.markdown if 'role="progressbar"' in m.value]
    assert "48 of 120 people made" in bar and 'aria-valuenow="40"' in bar


def test_a_refusal_shows_the_runners_own_words(here, monkeypatch):
    folder = str(here / "riseup-demo-longitudinal")
    _ran(monkeypatch, folder, run_state=jobs.FINISHED, outcome={"exit_code": 1},
         tail=("REFUSED: the folder is not empty",))
    app = _open()
    assert any("new or empty folder" in e.value for e in app.error)
    assert "REFUSED: the folder is not empty" in [c.value for c in app.code]
    assert j.has_key(app.button, GO) and not j.has_key(app.button, OPEN)


def test_a_folder_already_holding_this_demo_offers_to_open_it(here, monkeypatch):
    folder = here / "riseup-demo-longitudinal"
    folder.mkdir()
    _ran(monkeypatch, str(folder), run_state=jobs.FINISHED, outcome={"exit_code": 3})
    app = _open()
    assert any("already holds" in i.value for i in app.info)
    assert j.has_key(app.button, OPEN)
