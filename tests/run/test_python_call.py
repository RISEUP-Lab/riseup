"""A raw-sensor build called from Python: the command's own run, its options as keyword arguments.

``axivity.build``, ``e4.build``, ``eplus.build`` and ``eplus_materialize.build``
each hand their options to ``_entry.call``, which writes them as the command line
(``_entry.options_argv``) and runs the runner's own ``get_args`` and ``run`` in this
process. The contract: the same checks, files and record as the command; the
outcome returned; a run that does not finish raised as ``CommandError`` with the
reason it printed; and the caller's process left as it was found.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import pathlib
import signal
import sys
import typing as t

import pytest

from riseup.demo import sessions
from riseup.demo import write
from riseup.preprocessing.io import canonical
from riseup.run import CommandError
from riseup.run import _entry

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

#: Each command with a Python form, ``build``.
CALLS: tuple[str, ...] = ("axivity", "e4", "eplus", "eplus_materialize")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="made-up")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epoch-length-s", type=int, default=60)
    parser.add_argument("--participants", nargs="*", default=None)
    parser.add_argument("--hr-range-bpm", nargs=2, type=float, default=[30.0, 220.0])
    parser.add_argument("--aggregate-to", default="3600")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def test_keyword_arguments_become_the_command_line():
    argv = _entry.options_argv("made_up", _parser(), {
        "data_root": pathlib.Path("folder"), "epoch_length_s": 30, "participants": ["sub-01", "sub-02"],
        "hr_range_bpm": (40, 180.5), "overwrite": True,
    })
    assert argv == ["--data-root", "folder", "--epoch-length-s", "30", "--participants", "sub-01", "sub-02",
                    "--hr-range-bpm", "40", "180.5", "--overwrite"]


def test_an_option_left_at_its_default_off_or_none_is_left_out():
    argv = _entry.options_argv("made_up", _parser(), {"data_root": "f", "overwrite": False, "participants": None})
    assert argv == ["--data-root", "f"]


def test_one_string_is_one_value_of_an_option_taking_several():
    assert _entry.options_argv("made_up", _parser(), {"participants": "sub-01"}) == ["--participants", "sub-01"]


@pytest.mark.parametrize("options, says", [
    ({"epoch_lenght_s": 30}, "riseup.run.made_up takes no option 'epoch_lenght_s'"),
    ({"overwrite": "yes"}, "give True or False"),
    ({"epoch_length_s": [30, 60]}, "takes one value"),
    ({"aggregate_to": None}, "defaults to '3600'"),
    ({"help": True}, "takes no option 'help'"),
])
def test_an_option_the_command_does_not_have_or_a_value_of_the_wrong_kind_is_a_type_error(options, says):
    with pytest.raises(TypeError, match=says):
        _entry.options_argv("made_up", _parser(), options)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_each_python_form_runs_its_own_command(name, monkeypatch):
    module = importlib.import_module(f"riseup.run.{name}")
    seen = {}

    def fake_call(command, run, get_args, build_parser, options):
        seen.update(command=command, run=run, get_args=get_args, build_parser=build_parser, options=options)
        return {"exit_code": 0}

    monkeypatch.setattr(_entry, "call", fake_call)
    assert module.build("folder", overwrite=True) == {"exit_code": 0}
    # eplus_materialize runs one process from Python unless told otherwise (its build adds workers=1).
    one_process = {"workers": 1} if name == "eplus_materialize" else {}
    assert seen == {"command": name, "run": module.run, "get_args": module.get_args,
                    "build_parser": module.build_parser,
                    "options": {"data_root": "folder", **one_process, "overwrite": True}}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_every_option_of_each_command_is_a_keyword_argument(name):
    """Each option's default, given back as a keyword argument, writes words the command parses to that default."""
    module = importlib.import_module(f"riseup.run.{name}")
    parser = module.build_parser()
    actions = [a for a in parser._actions if a.option_strings and a.help != argparse.SUPPRESS and a.dest != "help"]
    options = {a.dest: (a.default if not a.required else "1") for a in actions}
    words = _entry.options_argv(name, parser, options)
    parsed = vars(parser.parse_args(words))
    assert {d: parsed[d] for d in options if options[d] != "1"} == {
        d: v for d, v in options.items() if v != "1"}


# --- the real command, on a demo folder -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    """The sessions demo (Empatica E4 exports), its first participant only."""
    demo = sessions.build(0, n_participants=4)
    first = sorted(demo.participants["participant_id"])[0]

    def recordings():
        for path, data in demo.sourcedata():
            if path.split("/")[1] != first:
                return
            yield path, data

    one = dataclasses.replace(demo, participants=demo.participants[demo.participants["participant_id"] == first]
                              .reset_index(drop=True), sourcedata=recordings, summary=dict(demo.summary))
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-sessions"
    write.write_root(root, one, command="pytest")
    return root


@pytest.fixture(scope="module")
def built(demo_root):
    """The E4 build called from Python, with the process's stop handler and output streams before and after it."""
    from riseup.run import e4

    before = (signal.getsignal(signal.SIGTERM), sys.stdout, sys.stderr)
    outcome = e4.build(demo_root, sensors=["accelerometer"])
    after = (signal.getsignal(signal.SIGTERM), sys.stdout, sys.stderr)
    return outcome, before, after


def test_the_build_writes_the_tables_the_command_would_and_returns_its_outcome(built, demo_root):
    outcome, _, _ = built
    assert outcome["exit_code"] == 0
    assert outcome["command"] == f"python -m riseup.run.e4 --data-root {demo_root} --sensors accelerometer"
    assert outcome["n_written"] == 1 and outcome["complete"] and outcome["refused"] == []
    tables = canonical.read_canonical_tables(demo_root, epoch_length_s=60, validate=True, progress=False)
    assert tables["epochs"]["participant_id"].nunique() == 1
    assert (canonical.read_build_record(demo_root) or {}).get("settings", {}).get("sensors") == ["accelerometer"]


def test_the_callers_process_is_left_as_it_was_found(built):
    _, before, after = built
    assert after == before


def test_a_build_already_done_returns_three_and_writes_nothing(built, demo_root):
    from riseup.run import e4

    stamp = (demo_root / "wearables" / "_BUILD.json").stat().st_mtime_ns
    assert e4.build(demo_root, sensors=["accelerometer"])["exit_code"] == _entry.EXIT_ALREADY_COMPLETE
    assert (demo_root / "wearables" / "_BUILD.json").stat().st_mtime_ns == stamp


def test_a_folder_that_fails_its_checks_raises_with_the_reason(tmp_path):
    from riseup.run import e4

    with pytest.raises(CommandError) as raised:
        e4.build(tmp_path)
    assert raised.value.exit_code == 1
    assert "exit code 1 (refused, or not finished)" in str(raised.value) and "no sourcedata/" in str(raised.value)
    assert raised.value.outcome["exit_code"] == 1


def test_an_option_the_command_refuses_raises_with_the_parsers_words_and_no_usage_block(demo_root):
    from riseup.run import e4

    with pytest.raises(CommandError) as raised:
        e4.build(demo_root, epoch_length_s=7)
    assert raised.value.exit_code == 2
    said = str(raised.value).split("It printed last:\n", 1)[1]
    assert said.startswith("error: argument --epoch-length-s: invalid choice: '7'")
    assert "usage" not in said


@pytest.mark.parametrize("name", CALLS)
def test_the_python_form_hides_no_name_the_commands_own_code_uses(name):
    """No function the runner defines takes the name of a module it imports.

    A ``materialize`` function in ``eplus_materialize`` would have replaced the
    ``materialize`` module its ``run`` calls, after the folder check, where an
    empty folder never reaches.
    """
    import ast

    module = importlib.import_module(f"riseup.run.{name}")
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    imported = {n.asname or n.name.split(".")[0] for node in tree.body
                if isinstance(node, (ast.Import, ast.ImportFrom)) for n in node.names}
    defined = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    assert not imported & set(defined)
    assert defined.count("build") == 1


#: Each command's required options beside the folder, with values it accepts.
REQUIRED: dict[str, dict[str, t.Any]] = {
    "axivity": {}, "e4": {}, "eplus": {"min_block_s": 60}, "eplus_materialize": {"gap_hours": 2, "join_tolerance_days": 1},
}


@pytest.mark.parametrize("name", CALLS)
def test_each_command_really_runs_and_refuses_an_empty_folder_with_its_reason(name, tmp_path):
    """The command's own ``run``, not a stand-in: an empty folder is refused (exit 1), saying so."""
    module = importlib.import_module(f"riseup.run.{name}")
    with pytest.raises(CommandError) as raised:
        module.build(tmp_path, **REQUIRED[name])
    assert raised.value.exit_code == 1, str(raised.value)
    assert "It printed last:" in str(raised.value)


# --- the review's cases ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("values", [
    lambda: ["sub-01", "sub-02"], lambda: ("sub-01", "sub-02"),
    lambda: iter(["sub-01", "sub-02"]), lambda: __import__("numpy").array(["sub-01", "sub-02"]),
    lambda: __import__("pandas").Series(["sub-01", "sub-02"]),
])
def test_any_collection_is_the_values_of_an_option_taking_several(values):
    assert _entry.options_argv("made_up", _parser(), {"participants": values()}) == [
        "--participants", "sub-01", "sub-02"]


def test_a_collection_given_to_an_option_taking_one_value_is_refused():
    import pandas as pd

    with pytest.raises(TypeError, match="takes one value"):
        _entry.options_argv("made_up", _parser(), {"epoch_length_s": pd.Series([30])})


def test_a_command_error_survives_pickling_with_its_code_and_outcome():
    import pickle

    error = CommandError("why", exit_code=1, outcome={"exit_code": 1, "command": "c"})
    back = pickle.loads(pickle.dumps(error))
    assert (str(back), back.exit_code, back.outcome) == ("why", 1, {"exit_code": 1, "command": "c"})


def test_a_build_already_done_returns_only_the_exit_code_and_the_command(built, demo_root):
    from riseup.run import e4

    again = e4.build(demo_root, sensors=["accelerometer"])
    assert again["exit_code"] == _entry.EXIT_ALREADY_COMPLETE and "n_written" not in again
    assert again["command"].startswith("python -m riseup.run.e4 ")


@pytest.mark.parametrize("name", ["axivity", "e4", "eplus"])
def test_a_rate_that_is_not_a_number_is_a_bad_option_not_a_crash(name, tmp_path):
    module = importlib.import_module(f"riseup.run.{name}")
    with pytest.raises(CommandError) as raised:
        module.build(tmp_path, resample_hz="abc", **REQUIRED[name])
    assert raised.value.exit_code == 2 and "--resample-hz" in str(raised.value)


def test_the_call_puts_back_the_command_name_formatting_and_environment(built):
    """Beside the stop handler and the streams (``built``): what ``run_main`` sets for a run."""
    import os
    import warnings

    from riseup.run import e4

    _entry._command = None
    formatwarning, environment = warnings.formatwarning, dict(os.environ)
    with pytest.raises(CommandError):
        e4.build("no-such-folder-here")
    assert _entry._command is None
    assert warnings.formatwarning is formatwarning and dict(os.environ) == environment


def test_a_main_module_naming_another_file_than_the_caller_is_not_a_refusal(tmp_path, monkeypatch):
    """A harness's own ``__main__`` (Streamlit's ``AppTest`` leaves one) is not the script that called: no refusal."""
    import types

    other = tmp_path / "harness_script.py"
    other.write_text("x = 1\n" * 200, encoding="utf-8", newline="\n")
    harness = types.ModuleType("__main__")
    harness.__file__ = str(other)
    monkeypatch.setitem(sys.modules, "__main__", harness)
    assert _entry._unguarded_script_line(8) is None


SCRIPT = """
from riseup.run import e4, CommandError
{body}
"""


@pytest.mark.parametrize("guarded", [False, True])
def test_a_script_asking_for_several_workers_outside_the_main_guard_is_refused_before_anything_runs(guarded, tmp_path):
    """Spawned workers re-run the script; the call is refused (naming the guard) only where that would happen."""
    import multiprocessing
    import subprocess

    if (multiprocessing.get_start_method(allow_none=True) or multiprocessing.get_all_start_methods()[0]) == "fork":
        pytest.skip("this platform's pools fork, so a worker does not run the script again")
    folder = tmp_path / "empty"
    folder.mkdir()
    attempt = (f"try:\n    e4.build({str(folder)!r}, workers=2)\n"
               "except CommandError as e:\n    print('EXIT', e.exit_code)\n    print(e)")
    body = ("if __name__ == '__main__':\n" + "\n".join("    " + line for line in attempt.splitlines())
            if guarded else attempt)
    script = tmp_path / "build.py"
    script.write_text(SCRIPT.format(body=body), encoding="utf-8", newline="\n")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8",
                          timeout=300)
    said = done.stdout + done.stderr
    if guarded:
        assert "EXIT 1" in done.stdout and "no sourcedata/" in said, said
    else:
        assert "EXIT 2" in done.stdout and 'if __name__ == "__main__":' in done.stdout, said
        assert "Checking" not in said
