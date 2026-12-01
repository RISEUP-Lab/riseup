"""The runners in ``riseup/run/``: installed, uniform, and reachable by their old paths."""

from __future__ import annotations

import ast
import importlib
import pathlib
import subprocess
import sys

import pytest

import riseup.run
from tests._requires import AOU, needs_aou

RUN_DIR = pathlib.Path(riseup.run.__file__).parent
REPO = pathlib.Path(__file__).resolve().parents[2]

#: Every runner, with the ``scripts/`` path that must keep working.
RUNNERS: dict[str, str] = {
    "e4": "scripts/e4/run_e4.py",
    "eplus_materialize": "scripts/eplus/run_eplus_materialize.py",
    "eplus": "scripts/eplus/run_eplus.py",
    "aou": "scripts/aou/run_aou.py",
    "aou_materialize": "scripts/aou/run_aou_materialize.py",
    "windowing": "scripts/run_windowing.py",
}

#: All of Us's runners, which ship only where its pathway is installed (the public package leaves them out):
#: each test of one skips elsewhere.
AOU_RUNNERS = {"aou", "aou_materialize"}


def _names(names):
    """Runner names as parameters, All of Us's marked to skip where its pathway is not installed."""
    return [pytest.param(name, marks=needs_aou) if name in AOU_RUNNERS else name for name in sorted(names)]


#: Optional extras (pyproject.toml): never imported at module level by a runner,
#: so importing one never requires an extra it does not use.
EXTRAS = {"google", "duckdb", "gcsfs", "db_dtypes", "fastavro", "neurokit2", "torch",
          "streamlit", "plotly", "datashader", "sklearn", "xgboost", "shap", "captum"}


#: Modules of ``riseup/run/`` that are helpers, not runners.
HELPERS = {"status"}

#: Runners with no ``scripts/`` path that must keep working: each is run as ``python -m riseup.run.<name>``.
NEW_RUNNERS = {"axivity", "check_tables", "coverage", "pretrain", "predict", "experiment", "split", "learners",
               "labels", "leaderboard", "apply", "explain", "embed", "demo", "compare_clusters"}


def test_every_module_on_disk_is_listed():
    on_disk = {p.stem for p in RUN_DIR.glob("*.py") if not p.stem.startswith("_")}
    assert on_disk == (set(RUNNERS) | HELPERS | NEW_RUNNERS) - (set() if AOU else AOU_RUNNERS)


@pytest.mark.parametrize("name", _names(set(RUNNERS) | NEW_RUNNERS))
def test_every_runner_has_the_same_four_entry_points(name):
    module = importlib.import_module(f"riseup.run.{name}")
    for attr in ("build_parser", "get_args", "run", "main"):
        assert callable(getattr(module, attr)), attr
    parser = module.build_parser()
    assert parser.format_help()


@pytest.mark.parametrize("name", _names(set(RUNNERS) | HELPERS | NEW_RUNNERS))
def test_no_runner_imports_an_extra_or_src_at_module_level(name):
    tree = ast.parse((RUN_DIR / f"{name}.py").read_text(encoding="utf-8"))
    top = set()
    for node in tree.body:  # module level only; imports inside functions are fine
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            top.add(node.module.split(".")[0])
    assert not top & EXTRAS, top & EXTRAS
    assert "src" not in top and "scripts" not in top


@pytest.mark.parametrize("name, wrapper", [
    pytest.param(name, wrapper, marks=needs_aou) if name in AOU_RUNNERS else (name, wrapper)
    for name, wrapper in sorted(RUNNERS.items())
])
def test_the_old_script_path_is_a_wrapper_around_the_module(name, wrapper):
    namespace = {}
    exec(compile((REPO / wrapper).read_text(encoding="utf-8"), wrapper, "exec"), namespace)
    module = importlib.import_module(f"riseup.run.{name}")
    assert namespace["main"] is module.main and namespace["run"] is module.run


@pytest.mark.parametrize("how", ["module", "script"])
def test_help_runs_both_ways(how):
    """One subprocess each way is enough to prove both entry styles start."""
    cmd = ([sys.executable, "-m", "riseup.run.axivity", "--help"] if how == "module"
           else [sys.executable, str(REPO / "scripts/run_windowing.py"), "--help"])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert "--data-root" in result.stdout


#: The runners whose ``--help`` prints only the first line of their docstring, and so ends with usage examples.
ONE_LINE_RUNNERS = ("apply", "compare_clusters", "embed", "experiment", "explain", "leaderboard", "predict", "pretrain")


def _example_commands(examples: str, name: str) -> list[list[str]]:
    """The arguments of each ``python -m riseup.run.<name>`` command in ``examples``, its continued lines joined."""
    import shlex

    commands, current = [], ""
    for line in examples.splitlines():
        line = line.strip()
        if not current and not line.startswith(f"python -m riseup.run.{name} "):
            continue
        current += " " + line.removesuffix("\\")
        if not line.endswith("\\"):
            commands.append(shlex.split(current)[3:])
            current = ""
    return commands


@pytest.mark.parametrize("name", ONE_LINE_RUNNERS)
def test_a_one_line_help_ends_with_examples_its_own_parser_takes(name):
    """Every line of the examples is printed as typed, and every example parses: a renamed flag fails here."""
    parser = importlib.import_module(f"riseup.run.{name}").build_parser()
    lines = parser.format_help().splitlines()
    assert parser.epilog and all(line in lines for line in parser.epilog.splitlines())
    commands = _example_commands(parser.epilog, name)
    assert commands
    for argv in commands:
        parser.parse_args(argv)


# --- a root flag is never empty ---------------------------------------------------------------------------------

#: The flags naming a root, in any runner.
ROOT_FLAGS = {"--data-root", "--cache-root", "--kept-root", "--root"}

#: Runners that take no root at all.
ROOTLESS = {"learners"}


def _root_actions(parser):
    return [action for action in parser._actions if set(action.option_strings) & ROOT_FLAGS]


@pytest.mark.parametrize("name", _names(set(RUNNERS) | NEW_RUNNERS))
def test_every_root_flag_parses_through_the_one_definition(name):
    from riseup.run import _entry

    actions = _root_actions(importlib.import_module(f"riseup.run.{name}").build_parser())
    assert bool(actions) == (name not in ROOTLESS)
    for action in actions:
        assert action.type in (_entry.dataset_root, _entry.dataset_root_path), (name, action.option_strings)


def test_no_runner_spells_the_gs_prefix_test_itself():
    """Whether a root is governed is ``paths.is_gcs``'s one answer; a runner asks it rather than testing the prefix."""
    from riseup.preprocessing.io import paths

    spelled = [f"{path.name}:{node.lineno}" for path in sorted(RUN_DIR.glob("*.py"))
               for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "startswith"
               and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == paths.GCS_PREFIX]
    assert spelled == []


@pytest.mark.parametrize("value", ["", "   ", "\t"])
@pytest.mark.parametrize("name", _names((set(RUNNERS) | NEW_RUNNERS) - ROOTLESS))
def test_an_empty_root_is_refused_as_bad_arguments(name, value, capsys):
    """Refused at the flag itself, before any other argument is looked at: never read as the current directory."""
    parser = importlib.import_module(f"riseup.run.{name}").build_parser()
    for action in _root_actions(parser):
        flag = action.option_strings[0]
        with pytest.raises(SystemExit) as raised:
            parser.parse_args([flag, value])
        assert raised.value.code == 2
        error = capsys.readouterr().err
        assert f"argument {flag}: is empty" in error, error


def test_a_named_root_parses_unchanged():
    from riseup.run import _entry

    assert _entry.dataset_root("gs://bucket-x") == "gs://bucket-x"
    assert _entry.dataset_root(" data/x ") == " data/x "  # blank only when nothing but whitespace
    assert _entry.dataset_root_path("data/E4") == pathlib.Path("data/E4")


#: The pathway runners, whose ``--data-root`` once defaulted to a folder of the repository.
PATHWAY_RUNNERS = ("axivity", "e4", "eplus", "eplus_materialize")


@pytest.mark.parametrize("name", PATHWAY_RUNNERS)
def test_a_pathway_runner_requires_its_data_root_as_bad_arguments(name, capsys):
    """No default: it would name a folder of the repository, which an installed copy does not have, and read
    wherever the command ran from. Omitted, the flag is refused by argparse (exit 2), naming it."""
    parser = importlib.import_module(f"riseup.run.{name}").build_parser()
    (action,) = [a for a in parser._actions if "--data-root" in a.option_strings]
    assert action.required and action.default is None
    with pytest.raises(SystemExit) as raised:
        parser.parse_args([])
    assert raised.value.code == 2
    assert "--data-root" in capsys.readouterr().err


def test_check_tables_refuses_an_empty_data_root_with_exit_2(capsys):
    """The Workbench case: ``--data-root "$TRAINING"`` with ``$TRAINING`` unset."""
    from riseup.run import check_tables

    with pytest.raises(SystemExit) as raised:
        check_tables.main(["--data-root", ""])
    assert raised.value.code == 2
    assert "argument --data-root: is empty" in capsys.readouterr().err


# --- the device list is the training engine's ------------------------------------------------------

#: The runners whose ``--device`` reads ``models.train.config.DEVICES``, the list ``TrainConfig`` refuses outside.
DEVICE_RUNNERS = ("apply", "embed", "experiment", "explain", "predict", "pretrain")


def _device_choices_spelled(name: str) -> list[int]:
    """Lines where a runner's ``--device`` spells its choices as a literal list instead of reading the engine's."""
    lines = []
    for node in ast.walk(ast.parse((RUN_DIR / f"{name}.py").read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "--device"):
            lines += [node.lineno for k in node.keywords
                      if k.arg == "choices" and isinstance(k.value, (ast.List, ast.Tuple, ast.Set))]
    return lines


@pytest.mark.parametrize("name", DEVICE_RUNNERS)
def test_every_device_flag_offers_the_training_engines_devices(name):
    from riseup.models.train import config

    parser = importlib.import_module(f"riseup.run.{name}").build_parser()
    (action,) = [a for a in parser._actions if "--device" in a.option_strings]
    assert list(action.choices) == list(config.DEVICES)
    assert not _device_choices_spelled(name), "the device list is read from models.train.config.DEVICES"
