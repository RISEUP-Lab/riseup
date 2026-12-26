"""The runners name the folder they read a *dataset folder*, the word the documentation uses.

What it pins:

- every runner that reads a dataset folder prints it under ``dataset folder``, and says ``could not resolve the dataset
  folder`` when it cannot: no printed line and no option's help says ``store root`` or ``target root``;
- what ``apply`` prints from the library (a kept model's refusals, the notices on the two dataset folders) says
  ``dataset folder`` too, though the library's docstrings keep *target root* as their term; so do the refusals it
  prints from outside ``models.apply``: a kept model not found, kept in cloud storage or named by a path that is no
  round directory (``models.kept``), and a folder declaring no ``Acronym`` (``models.io.runs.require_cohort``, which
  every runner prints);
- the Models tab still finds the refusal after either wording, since a run written before prints the old one.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re

import pytest

from riseup.viz.views import refusals
from tests._requires import needs_aou, needs_path

RUN = pathlib.Path(__file__).resolve().parents[2] / "riseup" / "run"

#: The runners that print the folder they read. A pathway's own runner, which a release may leave out, has its own
#: test below, skipped where it is absent.
RUNNERS = ("apply", "compare_clusters", "embed", "experiment", "explain", "labels", "leaderboard", "predict", "pretrain",
           "split")

#: A string literal in a ``print`` call, as the runners write their lines.
_PRINTED = re.compile(r"print\(\s*f?\"(?P<text>[^\"]*)\"")


@pytest.mark.parametrize("name", RUNNERS)
def test_a_runner_prints_dataset_folder_and_never_store_root(name):
    source = (RUN / f"{name}.py").read_text(encoding="utf-8")
    printed = [m["text"] for m in _PRINTED.finditer(source)]
    assert not [text for text in printed if "store root" in text or "target root" in text], name
    assert any(text.startswith("could not resolve the dataset folder: ") for text in printed), name


@pytest.mark.parametrize("name", [n for n in RUNNERS if n not in ("compare_clusters", "explain", "leaderboard")])
def test_a_runner_heads_its_plan_with_the_dataset_folder(name):
    source = (RUN / f"{name}.py").read_text(encoding="utf-8")
    assert re.search(r"print\(f\"dataset folder +: \{", source), name


@needs_aou
@needs_path(RUN / "aou.py", what="the All of Us pathway's runner")
def test_the_aou_runner_heads_its_plan_with_the_dataset_folder():
    source = (RUN / "aou.py").read_text(encoding="utf-8")
    assert "dataset folder : {" in source and "store root" not in source


@pytest.mark.parametrize("words", ["could not resolve the dataset folder", "could not resolve a store root"])
def test_the_models_tab_finds_the_refusal_after_either_wording(words):
    """The refusal read out of a run's output starts at its line, after the plan printed before it."""
    assert refusals._refusal(f"plan line\n{words}: no such folder: /nowhere\n") == (
        f"{words}: no such folder: /nowhere")


#: An option's help as a runner writes it.
_HELP = re.compile(r"help=f?\"(?P<text>[^\"]*)\"")

OLD_WORDS = ("store root", "target root")


@pytest.mark.parametrize("name", RUNNERS)
def test_no_options_help_says_store_root(name):
    source = (RUN / f"{name}.py").read_text(encoding="utf-8")
    helps = [m["text"] for m in _HELP.finditer(source)]
    assert helps and not [text for text in helps if any(w in text.lower() for w in OLD_WORDS)], name


def _strings_but_docstrings(path: pathlib.Path) -> list[str]:
    """Every string literal of a module, f-strings' literal parts included, but its docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]


@pytest.mark.parametrize("module", ["models/apply.py", "models/data/domain.py"])
def test_what_apply_prints_from_the_library_says_dataset_folder(module):
    strings = _strings_but_docstrings(RUN.parent / module)
    assert not [text for text in strings if any(w in text for w in OLD_WORDS)], module
    assert any("dataset folder" in text for text in strings), module


#: *root* as a word of a sentence: not part of a flag's name (``--kept-root``) or an identifier (``data_root``).
_ROOT_WORD = re.compile(r"(?<![-\w])roots?\b")


@pytest.mark.parametrize("module", ["models/kept.py", "models/io/runs.py"])
def test_what_apply_prints_from_outside_models_apply_never_says_root(module):
    """A kept model's refusals and the cohort check, which ``apply`` prints as the library words them; a string
    with no space is a key or a name, not a sentence."""
    sentences = [text for text in _strings_but_docstrings(RUN.parent / module) if " " in text]
    assert not [text for text in sentences if _ROOT_WORD.search(text)], module
    assert any("dataset folder" in text for text in sentences), module


def test_a_folder_declaring_no_acronym_is_refused_as_a_dataset_folder(tmp_path):
    from riseup.models.io import runs

    (tmp_path / "dataset_description.json").write_text('{"Name": "a study"}', encoding="utf-8", newline="\n")
    with pytest.raises(runs.NoCohort) as refused:
        runs.require_cohort(tmp_path)
    assert str(refused.value).startswith("the dataset folder declares no Acronym in dataset_description.json: ")


@pytest.mark.parametrize("acronym", ["", "   ", "\t"])
def test_a_blank_acronym_is_refused_as_an_absent_one_is(tmp_path, acronym):
    """It names no cohort, and the folder check and every build refuse it already."""
    from riseup.models.io import runs

    description = tmp_path / "dataset_description.json"
    description.write_text(json.dumps({"Name": "a study", "Acronym": acronym}), encoding="utf-8", newline="\n")
    with pytest.raises(runs.NoCohort) as refused:
        runs.require_cohort(tmp_path)
    assert str(refused.value).startswith("the dataset folder declares no Acronym in dataset_description.json ")
    description.write_text(json.dumps({"Name": "a study", "Acronym": "mystudy"}), encoding="utf-8", newline="\n")
    assert runs.require_cohort(tmp_path) == "mystudy"


def test_a_kept_models_refusals_name_the_dataset_folder_and_keep_the_flag(tmp_path):
    from riseup.models import kept

    with pytest.raises(kept.KeptRefused) as refused:  # an experiment that keeps nothing in this folder
        kept.resolve("ex-0123456789abcdef/classical", target_root=tmp_path)
    assert str(refused.value).endswith("check the analysis id, or name the dataset folder that holds it (--kept-root)")
    with pytest.raises(kept.KeptRefused) as refused:  # kept in cloud storage, asked for here: refused untouched
        kept.resolve("ex-0123456789abcdef/classical", kept_root="gs://a-bucket/a-study", target_root=tmp_path)
    assert str(refused.value) == (
        "the kept model is on gs://a-bucket/a-study, in cloud storage: a model kept there is applied to that dataset "
        "folder only, and applying it elsewhere waits until the data's terms allow trained weights to leave governed "
        "storage. Nothing was read")
    with pytest.raises(kept.KeptRefused) as refused:  # any remote address, not a gs:// one only (``paths.is_remote``)
        kept.resolve("ex-0123456789abcdef/classical", kept_root="s3://a-bucket/a-study", target_root=tmp_path)
    assert "on s3://a-bucket/a-study, in cloud storage:" in str(refused.value) and "gs://" not in str(refused.value)
    with pytest.raises(kept.KeptRefused) as refused:  # a path that is no round directory
        kept.resolve(str(tmp_path / "somewhere"), target_root=tmp_path)
    assert "(<dataset folder>/runs/task-*/learner-*/setting-*/round-*)" in str(refused.value)
