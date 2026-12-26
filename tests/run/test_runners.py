"""The runners in ``riseup/run/``: installed, uniform, and reachable by their old paths."""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import json
import pathlib
import pkgutil
import re
import subprocess
import sys
import tomllib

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


def _normalised(name: str) -> str:
    """A distribution's name as packaging compares it: lower case, runs of ``-``, ``_`` and ``.`` as one ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


#: The import name of each optional dependency whose name differs from its package's, by normalised package
#: name, so the sweep knows it where the package is not installed (installed, its own record says it too).
IMPORT_ALIASES: dict[str, str] = {
    "scikit-learn": "sklearn", "pillow": "PIL", "ruamel-yaml": "ruamel", "chronos-forecasting": "chronos",
    "mantis-tsfm": "mantis",
}
#: Package-name prefixes whose packages all import under one namespace (``google-cloud-bigquery`` as ``google``).
NAMESPACE_PREFIXES: dict[str, str] = {"google-": "google"}


def _import_names(name: str, provided: dict[str, set[str]]) -> set[str]:
    """The import names of the package ``name`` (normalised): its installed record's, its alias, its namespace,
    and its name as an identifier."""
    names = set(provided.get(name, ())) | {name.replace("-", "_")}
    if name in IMPORT_ALIASES:
        names.add(IMPORT_ALIASES[name])
    names |= {space for prefix, space in NAMESPACE_PREFIXES.items() if name.startswith(prefix)}
    return names


def _extras() -> set[str]:
    """The import names of every optional dependency in ``pyproject.toml`` (each extra's packages, not
    ``riseup`` itself): an import name may differ from the package's (``scikit-learn`` imports as ``sklearn``),
    so each is read from the installed package's own record where there is one, and from
    :data:`IMPORT_ALIASES` and :data:`NAMESPACE_PREFIXES` whether or not it is installed."""
    optional = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    wanted = {_normalised(re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0))
              for requirements in optional.values() for requirement in requirements} - {"riseup"}
    provided: dict[str, set[str]] = {}
    for module, distributions in importlib.metadata.packages_distributions().items():
        for distribution in distributions:
            provided.setdefault(_normalised(distribution), set()).add(module)
    return set().union(*(_import_names(name, provided) for name in wanted))


#: Optional extras (pyproject.toml), by import name: never imported at module level by a runner,
#: so importing one never requires an extra it does not use.
EXTRAS: set[str] = _extras()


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


def test_the_extras_are_every_optional_dependency_by_its_import_name():
    """Read from ``pyproject.toml``, so an extra added there is swept with no edit here; where a package is
    installed its import names are its own record's, which a name differing from the package's needs."""
    for module in ("sklearn", "PIL", "chronos", "mantis", "huggingface_hub", "optuna", "comorbidipy", "pgeocode",
                   "pydantic", "torch", "streamlit"):
        if importlib.util.find_spec(module) is not None:
            assert module in EXTRAS, module
    assert not {"riseup", "numpy", "pandas", "pyarrow", "scipy", "tqdm", "skdh"} & EXTRAS  # the core stays importable


def test_the_extras_keep_their_import_names_where_nothing_is_installed(monkeypatch):
    """With no package's record to read (an install without the extras), the names that differ from their
    package's still come from the aliases, so the sweep still catches ``import sklearn`` or ``import google``."""
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: {})
    bare = _extras()
    assert {"sklearn", "PIL", "google", "ruamel", "chronos", "mantis", "huggingface_hub", "db_dtypes", "torch",
            "streamlit", "optuna"} <= bare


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


#: The runners whose ``--help`` ends with its usage examples, after the options; the others' are in the docstring.
EXAMPLES_LAST_RUNNERS = ("apply", "compare_clusters", "embed", "experiment", "explain", "leaderboard", "predict", "pretrain")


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


@pytest.mark.parametrize("name", EXAMPLES_LAST_RUNNERS)
def test_a_help_ends_with_examples_its_own_parser_takes(name):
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


#: An id of the right form that names nothing, for the commands that take one.
_NO_ID: str = "0123456789abcdef"

#: Every command that reads a dataset folder, with the options each requires besides ``--data-root``, valid, so
#: that the folder is the one thing wrong. ``demo`` is not among them: it makes the folder.
FOLDER_COMMANDS: dict[str, tuple[str, ...]] = {
    "axivity": (), "e4": (), "eplus": ("--min-block-s", "60"),
    "eplus_materialize": ("--gap-hours", "6", "--join-tolerance-days", "7"), "coverage": (), "check_tables": (),
    "split": ("--name", "x", "--n-folds", "2"),
    "windowing": ("--signal-column", "steps", "--max-gap-days", "1", "--descriptive-gate", "observed",
                  "--hourly-wear-rule", "flag", "--max-signal-value", "none", "--cosinor-transform", "log1p"),
    "labels": ("--labelling", "x", "--column", "x", "--mode", "session"),
    "pretrain": ("--max-gap-days", "7", "--day-start-hour", "0", "--model", "dummy", "--objective", "next_token",
                 "--dry-run"),
    "experiment": ("--experiment", str(REPO / "docs" / "user-guide" / "examples" / "group-single-split.json")),
    "apply": ("--kept", f"ex-{_NO_ID}/logreg"), "explain": ("--kept", f"ex-{_NO_ID}/logreg"),
    "compare_clusters": ("--experiment-id", f"ex-{_NO_ID}", "--labelling", "x", "--sampling", "population"),
    "leaderboard": ("--task", f"task-x-{_NO_ID}"),
    "predict": ("--run", f"pretrain-{_NO_ID}", "--split", "pretrain_held_out"),
    "embed": ("--experiment", str(REPO / "docs" / "user-guide" / "examples" / "chronos-readout.json")),
    "aou": ("--local", "--wear-rule", "hr_coverage"),
}


@pytest.mark.parametrize("name", _names(FOLDER_COMMANDS))
def test_a_missing_dataset_folder_gets_one_answer_from_every_command(name, tmp_path, capsys):
    """A mistyped path is a usage error: exit 2 and one ``error:`` line naming it, before anything is read, from
    every command that reads a dataset folder (``_entry.refuse_missing_folder``). Nothing is printed before it but
    ``aou``'s mode lines, which say whether the folder is the one given or the local default."""
    missing = tmp_path / "no-such-folder"
    code = importlib.import_module(f"riseup.run.{name}").main(["--data-root", str(missing), *FOLDER_COMMANDS[name]])
    out, err = capsys.readouterr()
    assert code == 2
    assert err.strip() == f"error: no such dataset folder: {missing}"
    if name == "aou":
        assert out.splitlines()[0].split() == ["mode", ":", "local"]
    else:
        assert out == ""
    assert not missing.exists()


@pytest.mark.parametrize("name", ["split", "windowing"])
@pytest.mark.parametrize(("description", "words"), [(None, "REFUSED: missing "),
                                                    ({"Acronym": "x"}, "TabularFileFormat must be one of")],
                         ids=["no-description", "no-format"])
def test_a_folder_without_a_usable_description_is_refused_alike_by_split_and_windowing(
        name, description, words, tmp_path, capsys):
    """A folder that exists but declares no format for its tables: one ``REFUSED:`` line naming the file, exit 2,
    and nothing printed before it (``windowing`` used to print its settings and then raise)."""
    folder = tmp_path / "study"
    folder.mkdir()
    if description is not None:
        (folder / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8", newline="\n")
    code = importlib.import_module(f"riseup.run.{name}").main(["--data-root", str(folder), *FOLDER_COMMANDS[name]])
    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    (line,) = err.strip().splitlines()
    assert line.startswith("REFUSED: ") and words in line and "dataset_description.json" in line


@pytest.mark.parametrize("name", ["split", "labels", "e4", "coverage"])
def test_the_missing_folder_is_named_in_one_form_whatever_was_typed(name, tmp_path, monkeypatch, capsys):
    """``./x/`` and ``x`` name one folder, and every command writes it as ``pathlib.Path`` does, whether it holds
    the path as typed or resolved."""
    monkeypatch.chdir(tmp_path)
    code = importlib.import_module(f"riseup.run.{name}").main(["--data-root", "./no-such-folder/",
                                                               *FOLDER_COMMANDS[name]])
    assert code == 2
    assert capsys.readouterr().err.strip() == "error: no such dataset folder: no-such-folder"


def test_a_supplied_label_file_is_not_written_into_a_folder_that_does_not_exist(tmp_path, capsys):
    """``labels --from-file`` reads nothing else from the folder, and still refuses a missing one rather than make
    a folder that holds a label file and nothing a command could read it with."""
    from riseup.run import labels

    supplied = tmp_path / "mine.csv"
    supplied.write_text("participant_id,session_id,label_state\np1,s1,a\n", encoding="utf-8", newline="\n")
    missing = tmp_path / "no-such-folder"
    code = labels.main(["--data-root", str(missing), "--labelling", "mine", "--from-file", str(supplied)])
    assert code == 2
    assert capsys.readouterr().err.strip() == f"error: no such dataset folder: {missing}"
    assert not missing.exists()


def test_every_command_that_takes_a_dataset_folder_answers_a_missing_one():
    """Each runner whose parser has ``--data-root`` is in :data:`FOLDER_COMMANDS`, but ``demo``, which makes the
    folder; so a command added later is held to the same answer."""
    taking = set()
    for module in pkgutil.iter_modules(riseup.run.__path__):
        if module.name.startswith("_") or (module.name in AOU_RUNNERS and not AOU):
            continue
        runner = importlib.import_module(f"riseup.run.{module.name}")
        # Keyed on the option and on where it lands, so a runner that names its dataset folder otherwise is caught.
        if hasattr(runner, "build_parser") and any(
                "--data-root" in action.option_strings or action.dest == "data_root"
                for action in runner.build_parser()._actions):
            taking.add(module.name)
    expected = set(FOLDER_COMMANDS) if AOU else set(FOLDER_COMMANDS) - AOU_RUNNERS
    assert taking - {"demo"} == expected


def test_a_bucket_or_a_present_folder_is_not_refused_as_missing(tmp_path, capsys):
    """The check is for a folder on this computer: a ``gs://`` root, as typed or with its filesystem, goes on to the
    listing that answers it; a file in the folder's place is refused as a missing folder."""
    import pyarrow.fs as pafs

    from riseup.run import _entry

    assert _entry.refuse_missing_folder("gs://a-bucket/a-study") is None
    assert _entry.refuse_missing_folder(str(tmp_path / "absent"), pafs.LocalFileSystem()) is None
    assert _entry.refuse_missing_folder(tmp_path) is None
    assert capsys.readouterr().err == ""
    (tmp_path / "a-file").write_text("", encoding="utf-8", newline="\n")
    assert _entry.refuse_missing_folder(tmp_path / "a-file") == _entry.EXIT_BAD_OPTIONS == 2
    assert capsys.readouterr().err == f"error: no such dataset folder: {tmp_path / 'a-file'}\n"


@pytest.mark.parametrize("name", ["check_tables", "coverage"])
def test_a_folder_read_through_a_filesystem_keeps_the_answer_of_its_listing(name, tmp_path, monkeypatch, capsys):
    """The check above is for a folder on this computer: a ``gs://`` folder (here a local one reached through a
    ``pyarrow`` filesystem, as a bucket is) is still answered by the command's own check of the folder, exit 1."""
    import pyarrow.fs as pafs

    from riseup.preprocessing.io import paths, workbench

    filesystem = pafs.LocalFileSystem()
    monkeypatch.setattr(workbench, "resolve_data_root", lambda root, **_: (root, filesystem))
    monkeypatch.setattr(paths, "resolve", lambda root: (root, filesystem))
    code = importlib.import_module(f"riseup.run.{name}").main(["--data-root", str(tmp_path / "no-such-folder")])
    out, err = capsys.readouterr()
    assert code == 1
    assert "no such dataset folder" not in out + err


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
