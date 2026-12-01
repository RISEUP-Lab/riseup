"""The dry run prints, per rung and per round, the trials against the people per class the target is computed on.

The counts are exact, and nothing is refused: a small part can give AUROC a standard
error near 0.10, and the best of 50 equal settings scores up to 0.2 above them, so a
reader must see both numbers side by side before running a search.

What is pinned: in the dry run's output, inside the block of lines a searched rung prints
(its ``rung <name>`` line and the indented lines under it), for **every outer round** a
line holding the round's trial count (``<T> trials``) beside the exact number of people of
each class on the round's selection data at the selection level -- ``task_select`` under
``single_split``; the select part, (*k* + 1) mod *K*, of outer round *k* under ``nested_cv``
with ``inner: "holdout"``. The invented root's parts are unequal (``_root``), so each round
is told apart by its counts. No refusal, however few the people; nothing written.

Conventions these tests assume: a count may be written ``3 unwell`` or ``unwell:
3``; the round's own name or part number is not required on the line; ``inner: "cv"`` (whose
target is a mean over inner rounds, each on another part) is left to the builder's wording
and not pinned here. The expected counts are read from the plan's own units table, so they
are exact by construction.
"""

from __future__ import annotations

import re

import pytest

from riseup import experiments
from riseup.models.tasks import units as task_units
from riseup.run import experiment as runner
from tests.models.search import _root

pytest.importorskip("sklearn")

GRID = {"method": "grid", "seed": 0, "parameters": {"learning_rate": {"values": [0.05, 0.1, 0.3, 0.5]}}}
RANDOM = {"method": "random", "seed": 0, "n_trials": 5,
          "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3}}}
CLASSES = ("unwell", "well")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _root.write_root(tmp_path_factory.mktemp("dry-run-counts") / "root")


def _main(argv) -> int:
    try:
        return runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def _block(out: str, rung: str) -> list[str]:
    """The lines a rung prints: its ``rung <name>`` line and the indented lines under it."""
    lines = out.splitlines()
    starts = [i for i, line in enumerate(lines) if re.search(rf"\brung\s+{re.escape(rung)}\b", line)]
    assert starts, f"the dry run names no rung {rung!r}:\n{out}"
    block = [lines[starts[0]]]
    for line in lines[starts[0] + 1:]:
        if re.match(r"^\S", line) or re.match(r"^\s*rung\s", line):
            break
        block.append(line)
    return block


def _says(line: str, n: int, cls: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){n}\s+{cls}\b", line) or re.search(rf"\b{cls}\b\W{{1,3}}{n}(?![\w.])", line))


def _selection_people(plan) -> list[dict[str, int]]:
    """Per outer round, the people per class of its selection data, read from the plan's units."""
    units = plan.task_units.units
    people = units.drop_duplicates(["participant_id"])
    out = []
    for rnd in plan.rounds:
        if rnd.outer == "final":
            continue
        if rnd.subsets is not None:
            mine = people.loc[(people[task_units.TASK_SET_COLUMN] == rnd.subsets["select"]).to_numpy(dtype=bool)]
        else:
            mine = people.loc[(people["outer_fold"] == rnd.select_part).to_numpy(dtype=bool)]
        held = mine["target"].astype(str).value_counts()
        out.append({c: int(held.get(c, 0)) for c in CLASSES})
    return out


@pytest.mark.parametrize("protocol, inner, block, n_trials", [
    ("single_split", None, GRID, 4),
    ("nested_cv", "holdout", GRID, 4),
    ("nested_cv", "holdout", RANDOM, 5),
], ids=["single_split-grid", "inner-holdout-grid", "inner-holdout-random"])
def test_the_dry_run_prints_each_rounds_trials_against_its_selection_people_per_class(
        root, tmp_path, capsys, protocol, inner, block, n_trials):
    rungs = {"tuned": {**{"model": "hgb", "params": _root.HGB, "sources": ["calendar"]}, "search": block},
             "prior": {"model": "dummy_prior", "sources": []}}
    path = _root.spec(tmp_path, protocol, inner, rungs=rungs)
    plan = experiments.prepare(root, experiments.load(path))
    expected = _selection_people(plan)
    assert len({tuple(e.values()) for e in expected}) == len(expected), "the fixture tells the rounds apart"

    assert _main(["--data-root", root, "--experiment", path, "--dry-run"]) == 0
    out = capsys.readouterr().out
    lines = _block(out, "tuned")
    for counts in expected:
        found = [line for line in lines if re.search(rf"(?<![\w.]){n_trials}\s+trials?\b", line)
                 and all(_says(line, n, cls) for cls, n in counts.items())]
        assert found, (f"no line of rung 'tuned' sets its {n_trials} trials against {counts} people:\n"
                       + "\n".join(lines))
    assert not (root / "runs").exists() and not (root / "analysis").exists()


def test_few_people_are_printed_never_refused(root, tmp_path, capsys):
    """2.9: no refusal, however small the selection data (here 3 against 6 or 7 people, 50 trials)."""
    many = {"method": "random", "seed": 0, "n_trials": 50,
            "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3}}}
    rungs = {"tuned": {"model": "hgb", "params": _root.HGB, "sources": ["calendar"], "search": many}}
    path = _root.spec(tmp_path, "single_split", rungs=rungs, name="many.json")
    assert _main(["--data-root", root, "--experiment", path, "--dry-run"]) == 0
    lines = _block(capsys.readouterr().out, "tuned")
    assert any(re.search(r"(?<![\w.])50\s+trials?\b", line) and _says(line, 3, "unwell") and _says(line, 7, "well")
               for line in lines), "\n".join(lines)
