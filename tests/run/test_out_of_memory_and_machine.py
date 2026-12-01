"""What every runner shares about the machine: a plain refusal when memory runs out, the run's peak memory in its
outcome, no torch in the dashboard's process when it builds a runner's parser, and the build record's word on a store
built for some participants only (``riseup.run._entry``)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap

import pytest

from riseup.dashboard import jobs
from riseup.preprocessing.io import canonical, paths
from riseup.run import _entry

#: A stand-in runner, run through ``_entry.run_main`` like every real one, whose run runs out of memory as an
#: allocation on Windows does (a ``MemoryError`` naming the allocation).
OUT_OF_MEMORY = textwrap.dedent("""
    import argparse, sys
    from riseup.run import _entry

    def get_args(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--subjects", nargs="*")
        parser.add_argument("--workers", type=int)
        return parser.parse_args(argv)

    def run(args):
        print("reading the first batch", flush=True)
        _entry.report(n_written=2)
        raise MemoryError("Unable to allocate 3.00 GiB for an array with shape (402653184,) and data type float64")

    if __name__ == "__main__":
        sys.exit(_entry.run_main("oom", run, get_args, None))
""")


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    (tmp_path / "oom_runner.py").write_text(OUT_OF_MEMORY, encoding="utf-8", newline="\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    return tmp_path


def test_a_run_out_of_memory_says_so_plainly_records_it_and_exits_with_its_code(stand_in):
    done = jobs.run_now("axivity", [], timeout=120, module="oom_runner")
    assert done.exit_code == _entry.EXIT_OUT_OF_MEMORY
    assert "Traceback" not in done.errors
    assert "OUT OF MEMORY: this computer ran out of memory" in done.errors
    assert "Unable to allocate 3.00 GiB" in done.errors, "what the allocation said is kept"
    assert "Close other programs" in done.errors
    assert "fewer participants at a time (--subjects)" in done.errors
    assert "fewer worker processes (--workers)" in done.errors
    assert done.outcome[_entry.OUT_OF_MEMORY_KEY] is True and done.outcome["out_of_memory"] is True
    assert done.outcome["exit_code"] == _entry.EXIT_OUT_OF_MEMORY
    assert done.outcome["n_written"] == 2, "what the run reported before is kept"


def test_the_next_steps_name_only_the_options_a_runner_takes():
    assert "--subjects" not in _entry.out_of_memory_words(argparse.Namespace(workers=None))
    assert "--workers" in _entry.out_of_memory_words(argparse.Namespace(workers=None))
    assert "--participants" in _entry.out_of_memory_words(argparse.Namespace(participants=None))
    plain = _entry.out_of_memory_words(None)
    assert "--" not in plain and plain.startswith("this computer ran out of memory")


def test_every_outcome_records_the_runs_peak_memory(tmp_path, monkeypatch):
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert _entry.run_main("axivity", lambda args: 0, lambda argv: None, []) == 0
    peak = json.loads(target.read_text(encoding="utf-8"))["peak_rss_bytes"]
    assert isinstance(peak, int) and peak > 0
    assert _entry.OUT_OF_MEMORY_KEY not in json.loads(target.read_text(encoding="utf-8"))


def test_an_estimate_over_a_memory_ceiling_is_a_refusal_not_the_computer_running_out(tmp_path, monkeypatch, capsys):
    """An array model's arrays over ``--memory-limit-gib`` are refused before anything is allocated: a
    ``MemoryError`` (callers catching those still do), said as a refusal, never as out of memory."""
    from riseup.models.data import arrays
    from riseup.preprocessing.io import processes

    assert issubclass(arrays.MemoryLimitExceeded, processes.MemoryCeiling)
    assert issubclass(processes.MemoryCeiling, MemoryError)
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))

    def run(args):
        arrays.price_memory(n_dense_slots=10 ** 9, n_gathered_slots=10 ** 9, n_channels=4, memory_limit_bytes=1024)

    assert _entry.run_main("explain", run, lambda argv: None, []) == 1
    err = capsys.readouterr().err
    assert "REFUSED: assembling these arrays would hold" in err and "ran out of memory" not in err
    assert _entry.OUT_OF_MEMORY_KEY not in json.loads(target.read_text(encoding="utf-8"))


def test_the_out_of_memory_code_is_its_own():
    assert _entry.EXIT_OUT_OF_MEMORY not in {0, 1, 2, _entry.EXIT_ALREADY_COMPLETE, _entry.EXIT_RUN_IN_PROGRESS,
                                             _entry.EXIT_STOPPED}
    from riseup.run import experiment

    assert _entry.EXIT_OUT_OF_MEMORY != experiment.EXIT_PAUSED


# --- no torch in the dashboard's process ---------------------------------------------------------


def test_building_every_runners_parser_the_dashboard_builds_loads_no_torch():
    """The app has loaded ``skdh``; torch loaded after it would pin OpenMP to one thread for every run it launches
    (``models/openmp``), and stay in the app's memory. Every runner the dashboard names, its parser built as the
    pages build it (``tabs/preprocess._parser``)."""
    script = textwrap.dedent("""
        import os, sys
        before = os.environ.get("OMP_NUM_THREADS")
        import riseup.dashboard.cache
        from riseup.dashboard.tabs import models_launch, preprocess as tables_pane
        from riseup.viz.views import model as model_view, preprocess as pp
        assert "skdh" in sys.modules, "the app's process has loaded skdh"
        names = sorted({step.runner for pathway in pp.PATHWAYS.values() for step in pathway.steps}
                       | {pp.COVERAGE_RUNNER, pp.FEATURES_RUNNER, model_view.LABELS_RUNNER, model_view.SPLIT_RUNNER,
                          model_view.EXPLAIN_RUNNER, models_launch.RUNNER, models_launch.READER})
        assert "embed" in names and "experiment" in names, names
        for name in names:
            tables_pane._parser(name)
            assert "torch" not in sys.modules, f"building riseup.run.{name}'s parser loaded torch"
        assert os.environ.get("OMP_NUM_THREADS") == before, os.environ.get("OMP_NUM_THREADS")
        print("ok", len(names))
    """)
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                          timeout=600, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().startswith("ok")


def test_the_embed_command_still_loads_torch_before_skdh():
    script = textwrap.dedent("""
        import sys
        from riseup.run import embed
        assert "torch" not in sys.modules and "skdh" not in sys.modules, "importing the runner loads neither"
        try:
            embed.main(["--help"])
        except SystemExit:
            pass
        names = list(sys.modules)
        assert "torch" in sys.modules and "skdh" in sys.modules
        assert names.index("torch") < names.index("skdh"), "torch first, as models/openmp requires"
    """)
    pytest.importorskip("torch")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                          timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]


# --- a store built for some participants only ----------------------------------------------------


def _build_record(root, settings: dict) -> None:
    paths.mkdir(canonical.wearables_dir(root), None)
    canonical.build_record_path(root).write_text(
        json.dumps({"build_id": "b", "complete": True, "command": "python -m riseup.run.axivity",
                    "runner": "axivity", "settings": settings}), encoding="utf-8", newline="\n")


def test_a_store_built_for_some_participants_says_how_many_and_how_to_add_the_others(tmp_path):
    _build_record(tmp_path, {"subjects": ["sub-001"]})
    words = _entry.already_complete_words(tmp_path, ["sub-001", "sub-002", "sub-003"], recorded="subjects")
    assert words.startswith("This store was built for 1 of the 3 participants (--subjects)")
    assert "rebuild it with --overwrite" in words


def test_a_store_holding_everyone_asked_for_says_only_how_to_rebuild(tmp_path):
    _build_record(tmp_path, {"subjects": ["sub-001", "sub-002"]})
    assert _entry.already_complete_words(tmp_path, ["sub-002"], recorded="subjects") == "Pass --overwrite to rebuild it."


def test_a_store_built_for_others_says_how_many_it_lacks(tmp_path):
    _build_record(tmp_path, {"participants": ["A_1", "A_2"]})
    words = _entry.already_complete_words(tmp_path, ["A_2", "A_3"], recorded="participants")
    assert "built for 2 participant(s) (--participants)" in words and "1 of the 2" in words


@pytest.mark.parametrize("settings", [None, {"subjects": None}])
def test_where_the_record_cannot_say_a_general_sentence_names_every_subset_option(tmp_path, settings):
    if settings is not None:
        _build_record(tmp_path, settings)
    words = _entry.already_complete_words(tmp_path, ["A_1"], recorded="participants", unrecorded=["--limit"])
    assert words.startswith("Pass --overwrite to rebuild it.")
    assert "(--participants or --limit) counts as complete too" in words


def test_the_raw_sensor_runners_say_a_subset_store_is_complete_in_their_help():
    from riseup.run import axivity, e4, eplus

    for runner, dests in ((axivity, ("subjects",)), (e4, ("participants", "limit")),
                          (eplus, ("participants", "limit"))):
        actions = {a.dest: a for a in runner.build_parser()._actions}
        for dest in dests:
            assert _entry.SUBSET_STORE_HELP in actions[dest].help, (runner.__name__, dest)
