"""A small root on which every learner's selection and evaluation scores are known by construction.

Written for the leaderboard tests, before the
code. Thirty-six invented people in three parts, twelve per part, four ``unwell`` and
eight ``well`` in each, every person recorded for one session of 21 days (three
units of 7 days each, so every person holds the same number of units: the base rate
``dummy_prior`` gives everyone the same score and its AUROC is exactly 0.5). The
split's task sets are the default mapping over the parts: part 0 evaluates, part
1 selects, part 2 fits (``single_split``); under ``nested_cv`` with ``inner:
"holdout"`` outer round *k* evaluates part *k* and selects on part (*k* + 1) mod 3.

Two inputs carry the signal, each read by one learner:

- **sex**, a participants column read through ``demographics[age=age_const,sex=sex]``
  (its age role points at a constant column), separates the classes perfectly:
  ``unwell`` people are ``F`` and ``well`` people ``M`` in every part but one, the
  *flipped* part, where it is the other way round. So :data:`BY_SEX` scores an AUROC
  of exactly 1.0 on a part whose sex runs the way it was fitted on, and exactly 0.0
  on one that runs the other way.
- **the year** a person was recorded in, read through the ``calendar`` source (every
  session starts on 5 January, so the month and the days since the first day are the
  same for everyone), separates them almost, the same way in every part: the AUROC of
  the year ranking within part *p* is :data:`YEAR_AUROC` ``[p]`` (30/32, 29/32,
  31/32), so :data:`BY_YEAR`, a logistic regression on the calendar inputs, scores
  exactly that on part *p* whatever it was fitted on (every person's year is distinct
  within a part). (Two ``demographics`` sources cannot share an experiment: both give
  an ``age`` column.)

With the flipped part 0 (the default) the learner the selection data prefers is not
the one the evaluation data prefers: under ``single_split`` :data:`BY_SEX` scores
1.0 on ``task_select`` (part 1) and 0.0 on ``task_evaluate`` (part 0), where
:data:`BY_YEAR` scores 30/32. With ``flipped_part=1`` the selection part itself is
flipped, so :data:`BY_SEX` scores 0.0 there and a chance floor wins.

Everything is invented: ids ``lb000``..., dates from 2024 to 2060. Written through the
package's own store writer; the split as the split tests write one.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic

LABELLING = "mood"
SPLIT = "choice_v1"
POSITIVE = "unwell"
N_PARTS = 3
SESSION_DAYS = 21

TASK = {
    "task": "trait_supervised",
    "labelling": LABELLING,
    "level": "participant",
    "classes": {"unwell": ["unwell"], "well": ["well"]},
    "positive_class": POSITIVE,
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": SPLIT,
    "representative": "all",
}

#: The years the eight ``well`` people of every part were recorded in.
WELL_YEARS = (2024, 2028, 2030, 2032, 2036, 2040, 2044, 2048)
#: The years of the four ``unwell`` people of each part: one overlaps the well years, by a different amount per part.
UNWELL_YEARS = {0: (2042, 2050, 2055, 2060), 1: (2038, 2050, 2055, 2060), 2: (2046, 2050, 2055, 2060)}
#: The AUROC of the year ranking within each part: (unwell, well) pairs with the unwell person later, of 32.
YEAR_AUROC = {0: 30 / 32, 1: 29 / 32, 2: 31 / 32}

#: Logistic regression on sex alone (its age role reads a constant column).
BY_SEX = {"model": "logreg", "sources": ["demographics[age=age_const,sex=sex]"]}
#: Logistic regression on the calendar inputs, of which only the year varies between people.
BY_YEAR = {"model": "logreg", "sources": ["calendar"]}
#: The base rate: reads no input, AUROC exactly 0.5 here.
PRIOR = {"model": "dummy_prior", "sources": []}
#: Random scores, two replicates: reads no input.
DUMMY = {"model": "dummy_random", "seeds": [0, 1], "sources": []}
#: BY_YEAR's permutation control: each person's class permuted within their part.
CONTROL = {**BY_YEAR, "permute_targets": "persons"}

#: The results-table columns that are not marks (``models.schema.EXPERIMENT_RESULT_COLUMNS`` without them): a
#: column beyond these is where (b) can mark a row.
CORE_RESULT_COLUMNS = ("analysis_id", "rung", "fold", "task_set", "stratum", "analysis", "metric", "value",
                       "ci_low", "ci_high", "n_participants", "n_positive", "n_negative")


def part_people(part: int) -> list[tuple[str, int]]:
    """Part ``part``'s people as (state, year), in the order their ids are dealt."""
    return [(POSITIVE, y) for y in UNWELL_YEARS[part]] + [("well", y) for y in WELL_YEARS]


def write_choice_root(directory: pathlib.Path, *, flipped_part: int = 0, disclosure_floor: int | None = None,
                      seed: int = 0) -> pathlib.Path:
    """Write the root (module docstring) and return it."""
    from riseup.models.data import split_files

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    description = {"Name": "Choice fixture", "Acronym": "choice_fixture", "RISEUPVersion": "0.1.0",
                   "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}
    if disclosure_floor is not None:
        description["DisclosureFloor"] = int(disclosure_floor)
    (directory / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people, folds = [], [], [], []
    i = 0
    for part in range(N_PARTS):
        for state, year in part_people(part):
            pid = f"lb{i:03d}"
            i += 1
            start = pd.Timestamp(f"{year}-01-05")
            epochs.append(_episodic._epochs(pid, [("ses-1", start, state, SESSION_DAYS)], rng))
            labels.append({"participant_id": pid, "label_start": start,
                           "label_end": start + pd.Timedelta(SESSION_DAYS - 1, "D"), "label_state": state})
            female = (state == POSITIVE) != (part == flipped_part)
            people.append({"participant_id": pid, "age_const": 40.0, "sex": "F" if female else "M"})
            folds.append(part)
    canonical.write_canonical_tables({"epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)},
                                     directory)
    (directory / "labels").mkdir()
    pd.DataFrame(labels).astype({"participant_id": "string", "label_state": "string",
                                 "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"}).to_parquet(
        directory / "labels" / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(people).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    ids = [p["participant_id"] for p in people]
    split = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string"),
        "task_fold": pd.array(folds, dtype="Int64"),
        "n_valid_days": pd.array([SESSION_DAYS] * len(ids), dtype="Int64"),
    })
    _episodic.write_split(directory, split, name=SPLIT)
    split_files.add_subsets(directory, SPLIT)
    return directory


def spec(directory: pathlib.Path, protocol: str, inner: str | None = None, *, rungs: dict,
         metrics: tuple[str, ...] = ("auroc", "brier"), target: str = "auroc", name: str = "experiment.json",
         **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK`, chosen by ``target`` at level ``participant``; ``fields`` override."""
    if inner is not None:
        fields["inner"] = inner
    fields.setdefault("selection", {"metric": target, "level": "participant"})
    return _episodic.experiment_spec(directory, rungs=rungs, protocol=protocol, task=dict(TASK), metrics=metrics,
                                     name=name, **fields)


def expanded(rungs: t.Mapping[str, dict]) -> list[str]:
    """The rung names the rows carry: ``<rung>``, or ``<rung>@seed<k>`` for each replicate seed."""
    out = []
    for name, body in rungs.items():
        out += [f"{name}@seed{s}" for s in body["seeds"]] if "seeds" in body else [name]
    return out


# --- running an experiment through the runner, its console captured -------------------------------


class Ran(t.NamedTuple):
    """One experiment run through ``python -m riseup.run.experiment``: its exit code, console and record."""

    code: int
    out: str
    err: str
    analysis_id: str | None
    record: dict | None
    results: pd.DataFrame | None
    root: pathlib.Path | None = None
    spec_path: pathlib.Path | None = None

    @property
    def console(self) -> str:
        return self.out + "\n" + self.err

    def __repr__(self) -> str:
        return f"Ran(code={self.code}, analysis_id={self.analysis_id})"


def run_experiment(root: pathlib.Path, spec_path: pathlib.Path, *extra: str) -> Ran:
    """Run the experiment runner in-process, capturing what it prints; read its record back.

    The record is the one whose ``ex-<16 hex>`` id the runner printed as the directory it
    wrote (``.../analysis/<id>``), or the one id it printed.
    """
    from riseup.run import experiment as runner

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = runner.main(["--data-root", str(root), "--experiment", str(spec_path), *extra])
    ids = sorted(set(re.findall(r"analysis[/\\](ex-[0-9a-f]{16})", out.getvalue()))
                 or set(re.findall(r"ex-[0-9a-f]{16}", out.getvalue())))
    analysis_id = ids[0] if len(ids) == 1 else None
    record = results = None
    if analysis_id is not None and (root / "analysis" / analysis_id / "record.json").exists():
        directory = root / "analysis" / analysis_id
        record = json.loads((directory / "record.json").read_text(encoding="utf-8"))
        results = pd.read_parquet(directory / "results.parquet")
    return Ran(code, out.getvalue(), err.getvalue(), analysis_id, record, results, pathlib.Path(root),
               pathlib.Path(spec_path))


def after_plan(ran: Ran) -> list[str]:
    """The console lines of ``ran`` its plan does not print: those of a ``--dry-run`` of the same spec left out.

    What the runner prints once the experiment is scored is told from the plan this way, whatever
    either says, so a plan line naming a rung is never read as the overall choice.
    """
    from riseup.run import experiment as runner

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = runner.main(["--data-root", str(ran.root), "--experiment", str(ran.spec_path), "--dry-run"])
    assert code == 0, err.getvalue()[-2000:]
    plan = set((out.getvalue() + "\n" + err.getvalue()).splitlines())
    return [line for line in console_lines(ran) if line not in plan]


# --- reading leaderboard (b) and the overall choice -------------------------------------------------


def headline(results: pd.DataFrame, *, subset: str | None = None, metric: str = "auroc",
             fold: str = "all") -> pd.Series:
    """Rung -> value of (b)'s unmatched, ``all``-stratum row of ``metric`` at ``fold`` on ``subset``."""
    mask = ((results["analysis"] == "unmatched") & (results["stratum"] == "all") & (results["metric"] == metric)
            & (results["fold"].astype(str) == fold)).to_numpy(dtype=bool)
    if subset is None:
        mask &= results["task_set"].isna().to_numpy(dtype=bool)
    else:
        mask &= (results["task_set"] == subset).fillna(False).to_numpy(dtype=bool)
    table = results.loc[mask]
    assert not table["rung"].duplicated().any(), "two headline rows for one rung"
    return table.set_index(table["rung"].astype(str))["value"].astype(float)


def _plain(value: t.Any) -> t.Any:
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_plain(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _plain(v)) for k, v in value.items()))
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if hasattr(value, "item") else value


def marks(results: pd.DataFrame, rung: str) -> frozenset:
    """What (b) marks a rung's headline rows with: the values of every column beyond today's, as a set of tuples.

    (b) "marks" the chosen learner, the references and the controls; no column is pinned
    for it, so the substance tested is that a rung's marks differ from another's.
    """
    extra = [c for c in results.columns if c not in CORE_RESULT_COLUMNS]
    assert extra, ("leaderboard (b) has no column beyond today's, so it marks nothing (the chosen learner, the "
                   "references and the controls are marked in (b))")
    mine = results.loc[((results["rung"] == rung) & (results["analysis"] == "unmatched")
                        & (results["stratum"] == "all") & (results["metric"] == "auroc")).to_numpy(dtype=bool)]
    assert len(mine), f"no headline row for rung {rung!r} in (b)"
    return frozenset(tuple(_plain(v) for v in row) for row in mine[extra].itertuples(index=False, name=None))


def names(value: t.Any) -> set[str]:
    """Rung names in an ``among`` or ``tied`` field: a list of names, a mapping keyed by name, or entries naming one."""
    if value is None:
        return set()
    if isinstance(value, dict):
        return {str(k) for k in value}
    out = set()
    for item in value:
        if isinstance(item, dict):
            out.add(str(next(item[k] for k in ("rung", "name", "chosen", "learner") if k in item)))
        else:
            out.add(str(item))
    return out


def per_round(choice: t.Mapping[str, t.Any]) -> list[tuple[int, str, float | None]]:
    """``per_round`` as (outer round, the rung chosen in it, its score), in round order.

    Read as one entry per outer round: a list in round order, or a mapping keyed by the
    round; each entry the round's chosen rung (``chosen``, like the top level) with its
    ``score``, or the bare name. An entry for ``nested_cv``'s ``final`` round, if one is
    listed, is no outer round and is left out.
    """
    raw = choice["per_round"]
    items = list(raw.items()) if isinstance(raw, dict) else list(enumerate(raw))
    out = []
    for key, entry in items:
        if isinstance(entry, dict):
            name = next(entry[k] for k in ("chosen", "rung", "learner") if k in entry)
            score = entry.get("score")
            rnd = next((entry[k] for k in ("outer_round", "outer", "round") if k in entry), key)
        else:
            name, score, rnd = entry, None, key
        if str(rnd) == "final":
            continue
        out.append((int(rnd), str(name), None if score is None else float(score)))
    return sorted(out)


def strings(value: t.Any) -> list[str]:
    """Every string anywhere in a JSON value (keys excluded): where a record can say something."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in strings(v)]
    return []


#: "no learner beat the chance floor", as meaning rather than text.
BEAT_CHANCE = re.compile(
    r"\b(no|none of the|not one)\b[^\n]{0,80}?\b(learners?|rungs?|models?)\b[^\n]{0,80}?"
    r"\b(beat|beats|outperform\w*|better than|above|exceed\w*)\b[^\n]{0,60}?\bchance\b"
    r"|\bchance\b[^\n]{0,60}?\b(won|wins|was chosen|is chosen|was not beaten|not beaten)\b", re.I)

#: "no chance floor was run for this task".
NO_FLOOR = re.compile(
    r"\bno chance floor\b|\bchance floor\b[^\n]{0,40}?\b(was|is) not\b[^\n]{0,40}?\b(run|ran|fitted|included)\b"
    r"|\bwithout (a|any) chance floor\b|\bno (dummy|chance)[- ](rungs?|floors?|references?)\b", re.I)

#: The learner the final mean picks is "chosen on parts that are also its evaluation parts".
SAME_PARTS = re.compile(
    r"\b(chosen|selected|picked)\b[^\n]{0,60}?\bparts?\b[^\n]{0,60}?\b(also|same)\b[^\n]{0,60}?\bevaluat"
    r"|\bevaluat\w*\b[^\n]{0,60}?\b(also|same)\b[^\n]{0,60}?\b(chose|chosen|choose|choosing|select\w*)\b", re.I)


def said(pattern: re.Pattern, texts: t.Iterable[str]) -> bool:
    return any(pattern.search(text) for text in texts)


def console_lines(ran: Ran) -> list[str]:
    return ran.console.splitlines()


# --- the task node's view ------------------------------------------------------------------------

# Three experiments on one task node (``tests/analysis/test_task_view.py``): ``first`` asks by_sex, by_year and
# prior, chosen by AUROC; ``second`` searches by_year's learner over two other settings, beside prior; ``third``
# asks by_year alone, chosen by the Brier score (another target).

#: A grid over two settings the first experiment did not try.
GRID = {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.1, 10.0]}}}

EXPERIMENTS = {
    "first": dict(rungs={"by_sex": BY_SEX, "by_year": BY_YEAR, "prior": PRIOR}),
    "second": dict(rungs={"year_searched": {**BY_YEAR, "search": GRID}, "prior": PRIOR}),
    "third": dict(rungs={"by_year": BY_YEAR}, target="brier", metrics=("auroc", "brier")),
}

#: Settings tried in total under (single_split, auroc), per learner: the year learner one in ``first``, two in
#: ``second`` (``third`` tries ``first``'s again), whether "in total" is read across the node or per target.
SETTINGS_TRIED = {"sex": 1, "year": 3, "prior": 1}

#: The view's columns this file reads (names assumed: only the view is pinned, not its columns).
VIEW_COLUMNS = {"protocol", "target", "learner", "n_settings"}
H16 = re.compile(r"[0-9a-f]{16}")


def run_experiments(root: pathlib.Path, directory: pathlib.Path, which=EXPERIMENTS) -> dict:
    """Each experiment of ``which`` run on ``root`` through the library; name -> its scored record."""
    from riseup import experiments

    out = {}
    for name, body in which.items():
        body = dict(body)
        path = spec(directory, "single_split", rungs=body.pop("rungs"), name=f"{name}.json", **body)
        out[name] = experiments.run(root, path, progress=False).scored
    return out


def task_node(root: pathlib.Path) -> str:
    """The one task node under ``runs/`` (the experiments ask one task of one split)."""
    nodes = sorted(p.name for p in (root / "runs").glob("task-*") if p.is_dir())
    assert len(nodes) == 1, f"expected one task node under runs/, found {nodes} (the run tree)"
    return nodes[0]


def learners(root: pathlib.Path, node: str) -> dict[str, pathlib.Path]:
    """The learner nodes under ``node``, told apart by what their ``learner.json`` says they read."""
    out = {}
    for directory in sorted((root / "runs" / node).glob("learner-*")):
        text = (directory / "learner.json").read_text(encoding="utf-8")
        if "dummy_prior" in text:
            name = "prior"
        elif "age_const" in text:
            name = "sex"
        elif "calendar" in text:
            name = "year"
        else:
            raise AssertionError(f"{directory.name}'s learner.json names none of this test's inputs: {text[:300]}")
        assert name not in out, f"two learner nodes read the {name} learner's inputs: {out[name].name}, {directory.name}"
        out[name] = directory
    assert set(out) == set(SETTINGS_TRIED), sorted(out)
    return out


def hash_of(directory: pathlib.Path) -> str:
    """A run-tree directory's 16-hex hash: the last part of its name."""
    return directory.name.rsplit("-", 1)[-1]


def rows_of(view: pd.DataFrame, learner_dir: pathlib.Path) -> pd.DataFrame:
    """The view's rows of one learner node: its ``learner`` value holds the node's hash."""
    mask = view["learner"].astype(str).str.contains(hash_of(learner_dir), regex=False).to_numpy(dtype=bool)
    return view.loc[mask]


def in_target(view: pd.DataFrame, target: str) -> pd.DataFrame:
    """The view's rows under one target (its ``target`` value names the metric)."""
    return view.loc[view["target"].astype(str).str.contains(rf"\b{target}\b", regex=True).to_numpy(dtype=bool)]
