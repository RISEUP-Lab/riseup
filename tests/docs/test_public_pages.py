"""The public pages and the public docstrings: their examples run, and they link only to public pages.

The public documentation (``docs/index.md``, ``docs/getting-started.md``, ``docs/user-guide/``,
``docs/reference/``) promises that every example was run on a demo dataset and shows the output it
gave. These tests hold it to that promise on every run, so a change to the code that breaks an
example fails:

- every ``python`` block with ``>>>`` prompts on a public page is a doctest, run in a folder
  holding the demo datasets :data:`DEMO_COMMANDS` makes; the blocks of one page share their names;
- every ``python`` block without prompts compiles;
- every ``bash`` line that makes or processes a demo dataset is one of :data:`DEMO_COMMANDS`,
  so a page cannot show a demo this test does not build; where a demo command names an experiment
  or a task folder by placeholder (``{experiment:<file stem>}``, ``{task:<file stem>}``), the page
  writes ``<experiment id>`` or ``<task folder>``, as a reader would put their own;
- every example experiment spec in ``docs/user-guide/examples/`` passes
  ``riseup.experiments.load``, names its own file stem as its ``description``, and is copied
  into the folder the demo commands run in, which run those they name;
- a ``json`` block on a public page that holds a whole experiment spec (its ``task``,
  ``protocol`` and ``rungs``) is an inclusion of one of those files, so the spec shown is
  the spec checked and run;
- the docstring of every function an API card documents (its ``:::`` line) runs as a doctest
  in the same folder, and its ``bash`` demo lines are held to the same list;
- every relative link on a public page reaches a public page or file.

A shown output may be shortened with ``…``, which matches anything, as doctest's ``...`` does.
Building the demo datasets and running their experiments takes about three minutes.
"""

from __future__ import annotations

import doctest
import importlib
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
#: The example experiment specs the pages include and the demo commands run.
EXAMPLES = DOCS / "user-guide" / "examples"

#: The public track, as ``properdocs.yml`` serves it: the home page, getting started and two folders.
PUBLIC_DIRS = ("index.md", "getting-started.md", "user-guide", "reference")


def _public_files(pattern: str) -> list[Path]:
    """The public track's files matching ``pattern``: the home page itself, and those under each folder."""
    paths = [DOCS / d for d in PUBLIC_DIRS]
    return [p for path in paths for p in ([path] if path.is_file() else path.rglob(pattern))]

#: The commands that make the demo datasets every example reads, in the order they run.
DEMO_COMMANDS: tuple[str, ...] = (
    "python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4",
    "python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4",
    "python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4",
    "python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer",
    "python -m riseup.run.check_tables --data-root riseup-demo-longitudinal",
    "python -m riseup.run.check_tables --data-root riseup-demo-longitudinal --unit-lengths 1,7,28 --max-gap-days 0",
    "python -m riseup.run.coverage --data-root riseup-demo-longitudinal",
    "python -m riseup.run.coverage --data-root riseup-demo-longitudinal --verify",
    "python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20",
    "python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session",
    ("python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state "
     "--mode session"),
    ("python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score "
     "--mode session --kind value"),
    ("python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 "
     "--stratify-labelling group"),
    ("python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 "
     "--descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none "
     "--cosinor-transform steps=log1p,hr_avg=raw"),
    "python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60",
    "python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session",
    ("python -m riseup.run.labels --data-root riseup-demo-models --labelling lifestyle --column lifestyle "
     "--mode session"),
    ("python -m riseup.run.labels --data-root riseup-demo-models --labelling symptom_score --column symptom_score "
     "--mode session --kind value"),
    ("python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 "
     "--stratify-labelling group"),
    ("python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 "
     "--descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none "
     "--cosinor-transform steps=log1p,hr_avg=raw"),
    "python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json --dry-run",
    "python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json",
    "python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json",
    "python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json",
    "python -m riseup.run.experiment --data-root riseup-demo-models --experiment symptom-regression.json",
    ("python -m riseup.run.compare_clusters --data-root riseup-demo-models "
     "--experiment-id {experiment:lifestyle-clusters} --labelling lifestyle --sampling population"),
    "python -m riseup.run.apply --data-root riseup-demo-models --kept {experiment:group-single-split}/logreg_steps",
    "python -m riseup.run.leaderboard --data-root riseup-demo-models --task {task:group-nested}",
    "python -m riseup.run.embed --data-root riseup-demo-models --experiment chronos-readout.json --dry-run",
)

#: A placeholder in a demo command for what only exists once the earlier commands have run: the id of the
#: experiment record whose spec's ``description`` is the file stem, or that record's task folder under ``runs/``.
PLACEHOLDER = re.compile(r"\{(experiment|task):([\w-]+)\}")
#: How a page writes each placeholder: as a reader would put their own id or folder.
PAGE_PLACEHOLDER = {"experiment": "<experiment id>", "task": "<task folder>"}

#: A ``bash`` line that makes or processes a demo dataset: it must be one of DEMO_COMMANDS.
DEMO_LINE = re.compile(r"^python -m riseup\.run\.\w+ .*--data-root riseup-demo-\w+")

FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
#: A ``json`` block that is a whole example spec, included from its file.
INCLUSION = re.compile(r'^--8<-- "docs/user-guide/examples/([\w-]+\.json)"$')
#: The fields that make a ``json`` block a whole experiment spec rather than a fragment of one.
WHOLE_SPEC_FIELDS = ("task", "protocol", "rungs")
LINK = re.compile(r"\]\(([^)\s]+)\)")
OPTIONS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def public_pages() -> list[Path]:
    return sorted(_public_files("*.md"))


def api_targets() -> list[str]:
    """The dotted names the API cards document, from their ``::: name`` lines."""
    targets = []
    for page in sorted((DOCS / "reference" / "api").glob("*.md")):
        targets += re.findall(r"^:::\s*(\S+)", page.read_text(encoding="utf-8"), re.MULTILINE)
    return targets


def _resolve(dotted: str):
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _blocks(text: str, language: str) -> list[str]:
    return [body for lang, body in FENCE.findall(text) if lang == language]


def example_specs() -> list[Path]:
    return sorted(EXAMPLES.glob("*.json"))


def _as_on_a_page(command: str) -> str:
    """A demo command as a page writes it: each placeholder as ``<experiment id>`` or ``<task folder>``."""
    return PLACEHOLDER.sub(lambda m: PAGE_PLACEHOLDER[m.group(1)], command)


#: The demo commands as pages write them.
PAGE_DEMO_COMMANDS = frozenset(_as_on_a_page(c) for c in DEMO_COMMANDS)


def _resolve_placeholders(command: str, folder: Path) -> str:
    """``command`` with each placeholder replaced from the records the earlier demo commands wrote."""
    if not PLACEHOLDER.search(command):
        return command
    from riseup import experiments

    root = folder / re.search(r"--data-root (\S+)", command).group(1)

    def experiment_id(stem: str) -> str:
        found = [aid for aid in experiments.list_experiments(root)
                 if experiments.read_experiment(root, aid).record["spec_source"].get("description") == stem]
        assert len(found) == 1, f"{command}: {len(found)} experiment records describe {stem!r}, not one"
        return found[0]

    def task_folder(stem: str) -> str:
        nodes = experiments.recorded_task_nodes(root)
        wanted = experiment_id(stem)
        return next(row.task_node for row in nodes.itertuples() if wanted in row.analysis_ids)

    resolve = {"experiment": experiment_id, "task": task_folder}
    return PLACEHOLDER.sub(lambda m: resolve[m.group(1)](m.group(2)), command)


def _bash_demo_lines(text: str) -> list[str]:
    lines = []
    for body in _blocks(text, "bash"):
        for line in body.splitlines():
            line = " ".join(line.split())
            if DEMO_LINE.match(line):
                lines.append(line)
    return lines


def _run_doctest(source: str, name: str, globs: dict) -> doctest.TestResults:
    test = doctest.DocTestParser().get_doctest(source.replace("…", "..."), globs, name, name, 0)
    runner = doctest.DocTestRunner(optionflags=OPTIONS)
    runner.run(test)
    return runner.summarize(verbose=False)


@pytest.fixture(scope="module")
def demo_folder(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("demos")
    # Beside the demo folders, never inside one: the demo command writes only into an empty folder.
    for spec in example_specs():
        shutil.copy(spec, folder / spec.name)
    for command in DEMO_COMMANDS:
        command = _resolve_placeholders(command, folder)
        argv = [sys.executable, *command.split()[1:]]
        done = subprocess.run(argv, cwd=folder, capture_output=True, text=True, encoding="utf-8")
        assert done.returncode == 0, f"{command} failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
    return folder


def _page_id(page: Path) -> str:
    return page.relative_to(DOCS).as_posix()


@pytest.mark.parametrize("page", public_pages(), ids=_page_id)
def test_page_doctests_run(page: Path, demo_folder: Path, monkeypatch) -> None:
    source = "\n".join(b for b in _blocks(page.read_text(encoding="utf-8"), "python") if ">>>" in b)
    if not source:
        pytest.skip("no doctest on this page")
    monkeypatch.chdir(demo_folder)
    result = _run_doctest(source, _page_id(page), {})
    assert result.failed == 0, f"{result.failed} of {result.attempted} examples failed (output above)"


@pytest.mark.parametrize("page", public_pages(), ids=_page_id)
def test_page_python_blocks_compile(page: Path) -> None:
    for body in _blocks(page.read_text(encoding="utf-8"), "python"):
        if ">>>" not in body:
            compile(body, _page_id(page), "exec")


@pytest.mark.parametrize("page", public_pages(), ids=_page_id)
def test_page_demo_commands_are_the_tests(page: Path) -> None:
    lines = _bash_demo_lines(page.read_text(encoding="utf-8"))
    unknown = [line for line in lines if line not in PAGE_DEMO_COMMANDS]
    assert not unknown, f"demo commands this test does not run: {unknown}; add them to DEMO_COMMANDS"


@pytest.mark.parametrize("page", public_pages(), ids=_page_id)
def test_page_whole_specs_are_inclusions(page: Path) -> None:
    examples = {spec.name for spec in example_specs()}
    bad = []
    for body in _blocks(page.read_text(encoding="utf-8"), "json"):
        included = INCLUSION.match(body.strip())
        if included:
            if included.group(1) not in examples:
                bad.append(f"includes {included.group(1)}, which docs/user-guide/examples/ does not hold")
        elif all(re.search(rf'"{field}"\s*:', body) for field in WHOLE_SPEC_FIELDS):
            bad.append(f"a whole spec written in the page: {body[:80]!r}…")
    assert not bad, ("a json block holding a whole experiment spec must include its file "
                     '(--8<-- "docs/user-guide/examples/<name>.json"): ' + "; ".join(bad))


@pytest.mark.parametrize("spec", example_specs(), ids=lambda p: p.name)
def test_example_specs_load(spec: Path) -> None:
    from riseup import experiments

    experiments.load(spec)
    description = json.loads(spec.read_text(encoding="utf-8")).get("description")
    assert description == spec.stem, (f"{spec.name}: its description is {description!r}; it names its own file "
                                      "stem, which the demo commands' placeholders find its record by")


def test_demo_commands_name_example_specs() -> None:
    named = {m for c in DEMO_COMMANDS for m in re.findall(r"--experiment (\S+\.json)", c)}
    missing = sorted(named - {spec.name for spec in example_specs()})
    assert not missing, f"demo commands name specs docs/user-guide/examples/ does not hold: {missing}"
    stems = {m.group(2) for c in DEMO_COMMANDS for m in PLACEHOLDER.finditer(c)}
    unrun = sorted(stem for stem in stems if f"{stem}.json" not in named)
    assert not unrun, f"placeholders name experiments no demo command runs: {unrun}"


@pytest.mark.parametrize("page", public_pages(), ids=_page_id)
def test_page_links_stay_public(page: Path) -> None:
    public = {p.resolve() for p in _public_files("*") if p.is_file()}
    bad = []
    for target in LINK.findall(page.read_text(encoding="utf-8")):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue
        path = (page.parent / target.split("#", 1)[0]).resolve()
        if path not in public:
            bad.append(target)
    assert not bad, f"links to pages that are not public, or do not exist: {bad}"


@pytest.mark.parametrize("dotted", api_targets())
def test_api_docstring_examples_run(dotted: str, demo_folder: Path, monkeypatch) -> None:
    docstring = inspect.getdoc(_resolve(dotted)) or ""
    unknown = [line for line in _bash_demo_lines(docstring) if line not in PAGE_DEMO_COMMANDS]
    assert not unknown, f"demo commands this test does not run: {unknown}"
    if ">>>" not in docstring:
        pytest.fail(f"{dotted} has an API card, so its docstring needs Examples")
    monkeypatch.chdir(demo_folder)
    result = _run_doctest(docstring, dotted, {})
    assert result.failed == 0, f"{result.failed} of {result.attempted} examples failed (output above)"
