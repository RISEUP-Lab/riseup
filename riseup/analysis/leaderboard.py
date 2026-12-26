"""Leaderboards: the settings within a learner, the overall choice across learners, the view across experiments.

An experiment answers with two leaderboards and one choice,
and the experiments on one task node gather into one view:

- **(a), within a learner** -- every setting a rung's search tried, in every
  outer round, scored on the round's selection data (the target and every
  tracked metric), the chosen one marked (:func:`trials_table`). It **chooses**
  the setting.
- **the overall choice, across learners** -- the rung the selection data
  prefer, by the target, per outer round and (under ``nested_cv``) by the mean
  over the rounds (:func:`overall_choice`, from :func:`selection_scores`).
  It **chooses** the learner, and is never revised on ``task_evaluate``.
- **(b), across learners** -- one row per rung at its chosen setting: the
  results table (``models.schema.EXPERIMENT_RESULT_COLUMNS``), which under
  ``single_split`` holds both scored subsets, each rung marked by
  :func:`marks` (its ``role`` and ``choice``), and under ``nested_cv`` the
  procedure's row (:func:`overall_rows`). It **reports**, and never
  chooses.
- **the task view** -- every learner's best across the experiments recorded on
  one task node, with the settings it has tried there in total
  (:func:`task_view`, :func:`experiments_view`). It displays.
  :func:`recorded_task_nodes` lists the nodes holding a recorded experiment,
  and :func:`headline` is leaderboard (b)'s headline rows, what a reader is
  shown first (the runner's console and the dashboard's Results tab).

(a) is read from the **search records** a search writes under its learner,
``runs/task-*/learner-*/searches/search-<h16>.json`` (``models.io.runs.write_search``,
read through ``runs.read_search``, the gate): one record per search and outer
round, one visit per trial. Under ``nested_cv`` with ``inner: "cv"`` a learner
with nothing to choose has a one-visit record too, so the overall choice reads
every learner from one place. :func:`trials_table` lays them out long, one row
per (rung, outer round, trial, inner round, metric)
(``models.schema.EXPERIMENT_TRIALS_COLUMNS``); :func:`ties` lists the ties for
the record and the console (a tie is flagged).

The scores are measured on selection data (``task_select`` under
``single_split``, a select part or the inner rounds under ``nested_cv``), the
training device a choice is made with: the chosen trial's score is the
best of the trials there, so optimistic, which is why leaderboard (b) reads
``task_evaluate`` beside ``task_select``.
"""

from __future__ import annotations

import json
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate, selection
from riseup.analysis.io import results as results_store
from riseup.models import schema
from riseup.models.io import runs
from riseup.preprocessing.io import paths

__all__ = ["EXPERIMENTS_VIEW_COLUMNS", "EXPERIMENTS_VIEW_DTYPES", "OVERALL_RUNG", "TASK_NODE_PATTERN",
           "TASK_VIEW_COLUMNS", "TASK_VIEW_DTYPES", "experiments_view", "headline", "marks", "overall_choice",
           "overall_rows", "record_task_node", "recorded_task_nodes", "selection_scores", "settings_tried",
           "task_view", "threshold_policy_of", "ties", "trials_table"]


def _runs_root(search_path: paths.StorePath) -> paths.StorePath:
    """``runs/`` of a record at ``runs/task-*/learner-*/searches/search-<h16>.json``."""
    where = search_path
    for _ in range(4):
        where = paths.parent(where)
    return where


def _iteration(runs_root: paths.StorePath, round_id: str, filesystem) -> int | None:
    """The iteration count early stopping kept in a round (its manifest's ``chosen_iteration``), when recorded."""
    if not schema.ROUND_ID_PATTERN.fullmatch(round_id):
        return None
    manifest = runs.read_manifest(paths.join(runs_root, *round_id.split("/")), filesystem=filesystem)
    value = None if manifest is None else manifest.get("chosen_iteration")
    return None if value is None else int(value)


def trials_table(searches: t.Mapping[str, t.Sequence[paths.StorePath]], *, filesystem=None) -> pd.DataFrame | None:
    """Leaderboard (a): every trial of every rung's searches, long, the chosen and tied ones marked.

    Parameters
    ----------
    searches : mapping
        Rung name -> its search records' paths (one per outer round; the
        experiment record's ``runs`` entries name them), in the order the
        table lists them.
    filesystem : pyarrow.fs.FileSystem, optional
        For a bucket root.

    Returns
    -------
    pandas.DataFrame or None
        ``models.schema.EXPERIMENT_TRIALS_COLUMNS``, ``analysis_id``
        ``"pending"`` (stamped when the record is written), gated; ``None``
        when no rung has a record.

    Each visit gives one row per scalar (its target and tracked metrics on the
    selection data; under ``inner: "cv"`` their means over the inner rounds),
    ``inner_round`` null, and under ``inner: "cv"`` one row of the target per
    inner round (``inner_scores``), ``inner_round`` 0, 1, .... A failed trial
    keeps its rows, its target's at least, with no value. ``chosen_iteration``
    is read from the rounds a visit lists (``rounds``), when it lists them.

    Raises
    ------
    ValueError
        A record off its shape (``runs.read_search``).
    """
    rows: list[dict[str, t.Any]] = []
    for rung, paths_ in searches.items():
        for path in paths_:
            record = runs.read_search(path, filesystem=filesystem)
            target = record["target"]["name"]
            chosen = record["chosen"] or {}
            tied = set(chosen.get("tied") or [])
            tied = tied if len(tied) > 1 else set()
            runs_root = _runs_root(path)
            for visit in record["visits"]:
                trial = int(visit["trial"])
                rounds = list(visit.get("rounds") or [])
                iterations = [_iteration(runs_root, r, filesystem) for r in rounds]
                inner = visit["inner_scores"]
                common = {"analysis_id": "pending", "rung": rung, "outer_round": str(record["outer_round"]),
                          "trial": trial, "setting": visit["setting"], "status": visit["status"],
                          "chosen": trial == chosen.get("trial"), "tied": trial in tied,
                          "seconds": visit["seconds"]}
                # The trial's own rows: the iteration count of its one round, none on a mean over several.
                one = iterations[0] if inner is None and len(iterations) == 1 else None
                scalars = dict(visit["scalars"])
                if target not in scalars:  # a failed trial keeps its target's row, without a value
                    scalars[target] = None
                for metric, value in scalars.items():
                    rows.append({**common, "inner_round": None, "metric": metric, "value": value,
                                 "is_target": metric == target, "chosen_iteration": one})
                for i, value in enumerate(inner or []):
                    rows.append({**common, "inner_round": i, "metric": target, "value": value, "is_target": True,
                                 "chosen_iteration": iterations[i] if i < len(iterations) else None})
    if not rows:
        return None
    table = pd.DataFrame(rows)
    table["value"] = pd.to_numeric(table["value"], errors="raise").astype("float64")
    table["seconds"] = pd.to_numeric(table["seconds"], errors="raise").astype("float64")
    for column in ("inner_round", "chosen_iteration"):
        table[column] = pd.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)
                                  for v in table[column]], dtype="Int64")
    table = table[schema.EXPERIMENT_TRIALS_COLUMNS].astype(schema.EXPERIMENT_TRIALS_DTYPES)
    schema.assert_experiment_trials(table)
    return table


def ties(table: pd.DataFrame | None) -> list[dict[str, t.Any]]:
    """Each (rung, outer round) whose choice was a tie: the tied trials, their target score, and the one drawn.

    What the experiment record keeps as ``ties`` and the runner prints.
    ``round`` is the outer round (a number, or ``"final"``).
    Empty without leaderboard (a), or without a tie.
    """
    if table is None or not table["tied"].any():
        return []
    out = []
    target = table.loc[(table["tied"] & table["is_target"] & table["inner_round"].isna()).to_numpy(dtype=bool)]
    for (rung, outer), group in target.groupby(["rung", "outer_round"], sort=False):
        per_trial = group.groupby("trial")["value"].first()
        drawn = group.loc[group["chosen"].to_numpy(dtype=bool), "trial"]
        out.append({"rung": str(rung), "round": int(outer) if str(outer).isdigit() else str(outer),
                    "trials": [int(i) for i in per_trial.index], "score": float(per_trial.iloc[0]),
                    "drawn": int(drawn.iloc[0])})
    return out


# --- the overall choice across learners ----------------------------------------------------------

#: The rung name of the overall choice's row in leaderboard (b) under ``nested_cv``: each outer
#: round's evaluate part scored by the learner chosen in that round. ``@`` lies outside the rung-name alphabet
#: (``preprocessing.schema.ID_PATTERN``), so no spec rung can carry it, and it is no replicate's name.
OVERALL_RUNG: str = "overall_choice@rounds"

#: What a part was to the outer rounds that did not evaluate it, said in the overall choice under ``nested_cv``:
#: under ``inner: "holdout"`` the select part of one of them; under ``inner: "cv"`` selection data in the inner
#: rounds of every one of them.
INNER_HOLDOUT_PARTS: str = "each part is the select part of one outer round and the evaluate part of another"
INNER_CV_PARTS: str = ("each part is selection data in the inner rounds of the other K - 1 outer rounds and the "
                       "evaluate part of its own")

#: How a rung's selection score failed to be read, when its round has none to give.
_NO_SELECT_ROUND = "the job names no select round"
_NO_SEARCH = "the job names no search record (inner cv)"
_NO_METRICS = "its select round holds no metrics.json entry for this experiment's scoring"


def _round_names(round_id: str) -> dict[str, str]:
    """A round id's ``task``, ``learner`` and ``setting`` directory names."""
    return runs.split_round_id(round_id)


def _round_score(entry: t.Mapping[str, t.Any], *, root, scoring: t.Mapping[str, t.Any], inner_cv: bool,
                 filesystem) -> dict[str, t.Any]:
    """One job's selection score: its chosen setting's, on the round's selection data."""
    out: dict[str, t.Any] = {"score": None, "status": "failed", "reason": None, "setting": None, "learner": None,
                             "task": None}
    scoring_round = entry.get("run_id")
    select = list((entry.get("rounds") or {}).get("select") or [])
    for round_id in [scoring_round, *select]:
        if isinstance(round_id, str) and schema.ROUND_ID_PATTERN.fullmatch(round_id):
            names = _round_names(round_id)
            out["learner"], out["task"] = names["learner"], names["task"]
            break
    if entry.get("state") == "failed":
        # A job that chose no model in its round (an unscorable model): the record says why, the job's own reason.
        return {**out, "reason": str(entry.get("reason") or "the job chose no model")}
    if inner_cv:
        # The inner rounds' mean, from the search record (a learner with nothing to choose has a one-visit one).
        if not entry.get("search"):
            return {**out, "reason": _NO_SEARCH}
        record = runs.read_search(runs.search_path(root, entry["search"]), filesystem=filesystem)
        chosen = record.get("chosen")
        if not chosen:
            reasons = sorted({str(v.get("reason")) for v in record["visits"] if v.get("reason")})
            return {**out, "reason": "; ".join(reasons) or "no trial of its search succeeded"}
        return {**out, "status": "ok", "score": float(chosen["score"]), "setting": str(chosen["setting"])}
    if not select:
        return {**out, "reason": _NO_SELECT_ROUND}
    names = _round_names(select[0])
    out["setting"] = names["setting"].rsplit("-", 1)[-1]
    entry_ = runs.read_metrics(runs.run_dir(root, select[0]), scoring=scoring, filesystem=filesystem)
    if entry_ is None:
        return {**out, "reason": _NO_METRICS}
    if entry_["status"] != "ok":
        return {**out, "reason": str(entry_.get("reason"))}
    return {**out, "status": "ok", "score": float(entry_["target"]["value"])}


def selection_scores(runs_record: t.Mapping[str, t.Sequence[t.Mapping[str, t.Any]]], *, root,
                     scoring: t.Mapping[str, t.Any], inner_cv: bool, filesystem=None) -> list[dict[str, t.Any]]:
    """Each rung's selection score in each outer round: what the overall choice reads.

    Parameters
    ----------
    runs_record : mapping
        The experiment record's ``runs``: rung -> its jobs, one per round
        (``models.experiment.run_experiment``), each naming its rounds.
    root, filesystem
        The dataset root the rounds live under.
    scoring : mapping
        The experiment's scoring configuration (``models.io.runs.metrics_scoring``):
        which ``metrics.json`` entry is read.
    inner_cv : bool
        ``nested_cv`` with ``inner: "cv"``: the score is the inner rounds' mean
        of the chosen setting, read from the job's search record;
        otherwise the chosen setting's select round's ``metrics.json``
        target (``single_split``'s ``task_select``, a select part).

    Returns
    -------
    list of dict
        One per (rung, outer round): ``rung``, ``outer_round``, ``score``
        (``None`` when it could not be read), ``status`` (``"ok"`` or
        ``"failed"``), ``reason``, ``setting`` (the chosen setting's 16-hex
        hash), ``learner`` and ``task`` (the run tree's directory names).
        ``nested_cv``'s final round is no outer round and is left out.
    """
    out = []
    for rung, entries in runs_record.items():
        for entry in entries:
            outer = entry.get("outer")
            if str(outer) == runs.FINAL:
                continue
            out.append({"rung": str(rung), "outer_round": int(outer),
                        **_round_score(entry, root=root, scoring=scoring, inner_cv=inner_cv, filesystem=filesystem)})
    return out


def _fmt(value: float | None) -> str:
    return "none" if value is None else f"{value:.6g}"


def overall_choice(
    scores: t.Sequence[t.Mapping[str, t.Any]],
    *,
    rungs: t.Mapping[str, t.Mapping[str, t.Any]],
    target: t.Mapping[str, t.Any],
    protocol: str,
    seed: int,
    draw: t.Callable[..., tuple[int, tuple[int, ...]]],
    selection_data: str,
    inner: str | None = None,
) -> dict[str, t.Any]:
    """The overall choice across learners, made on the selection data.

    Parameters
    ----------
    scores : sequence of dict
        :func:`selection_scores`' rows.
    rungs : mapping
        Each spec rung's base name -> ``{"role", "model", "competes", "seeds"}``:
        its role (``models.schema.RESULT_ROLES``: ``learner``, ``reference``
        -- a model reading no input -- or ``control``), its model's key,
        whether it competes (every rung but the controls, narrowed by
        ``choose_among``), and the names its rows carry (``<base>`` or each
        ``<base>@seed<k>``, the first listed first). In the spec's order.
    target : mapping
        ``{"name", "level", "greater_is_better"}``: the experiment's
        ``selection`` and its direction from the metric registry.
    protocol : str
        ``single_split`` (one round) or ``nested_cv`` (one per outer round).
    seed : int
        The experiment's seed: a tie is drawn with it.
    draw : callable
        ``(scores, *, greater_is_better, seed) -> (index, tied indices)``: the
        tie rule (``models.search.choose``, lent by
        ``riseup.experiments``), so trials and learners are drawn alike.
    selection_data : str
        What the rounds were chosen on, in words, for the record.
    inner : {"holdout", "cv"} or None
        ``nested_cv``'s inner scheme (``None`` otherwise): it decides what the
        record says a part was to the rounds that did not evaluate it.

    Returns
    -------
    dict
        The record's ``overall_choice``: ``among`` (the competing rungs),
        ``chosen`` (a rung's base name, or ``None`` when none could be
        scored -- under ``nested_cv``, when no rung was scored in every round,
        though each round's own choice is in ``per_round``), ``score`` (its selection score: ``task_select``'s under
        ``single_split``, the mean over the outer rounds under ``nested_cv``),
        ``tied`` (the rungs tied at that score, the chosen one among them;
        empty without a tie), ``per_round`` (one entry per outer round: its
        ``outer_round``, ``chosen``, ``score`` and ``tied``), ``target``,
        ``selection_data``, ``rungs`` (each rung's role, model, learner node,
        and its score and chosen setting per round, controls included) and
        ``says`` (what the console says too: a reference winning, a tie, a
        rung that could not compete).

    A replicated rung competes by the mean of its seeds' scores, never its
    best seed; a rung missing a round's score does not compete in that
    round, nor, under ``nested_cv``, overall. The choice reads selection data
    only and is never revised on ``task_evaluate``'s numbers.
    """
    greater = bool(target["greater_is_better"])
    by_rung: dict[str, dict[int, dict[str, t.Any]]] = {}
    for row in scores:
        by_rung.setdefault(row["rung"], {})[int(row["outer_round"])] = dict(row)
    outer_rounds = sorted({int(r["outer_round"]) for r in scores})
    says: list[str] = []
    detail: dict[str, dict[str, t.Any]] = {}
    for base, info in rungs.items():
        rounds = []
        for k in outer_rounds:
            seeds = [by_rung.get(name, {}).get(k) for name in info["seeds"]]
            failed = [s for s in seeds if s is None or s["status"] != "ok"]
            first = next((s for s in seeds if s is not None), {}) or {}
            entry = {"outer_round": k, "setting": first.get("setting"), "status": "ok", "reason": None,
                     "score": None}
            if len(info["seeds"]) > 1:
                entry["seeds"] = {name: (None if s is None else s["score"]) for name, s in zip(info["seeds"], seeds)}
            if failed:
                entry["status"] = "failed"
                entry["reason"] = "; ".join(dict.fromkeys(
                    "no job for this round" if s is None else str(s["reason"]) for s in failed))
            else:
                entry["score"] = float(np.mean([float(s["score"]) for s in seeds]))
            rounds.append(entry)
        ok = [r["score"] for r in rounds if r["status"] == "ok"]
        learner = next((s["learner"] for name in info["seeds"] for s in by_rung.get(name, {}).values()
                        if s.get("learner")), None)
        detail[base] = {"role": info["role"], "model": info["model"], "competes": bool(info["competes"]),
                        "learner": learner, "rounds": rounds,
                        "mean": float(np.mean(ok)) if ok and len(ok) == len(rounds) else None}
    among = [base for base, info in rungs.items() if info["competes"]]

    def pick(candidates: dict[str, float]) -> tuple[str | None, float | None, list[str]]:
        if not candidates:
            return None, None, []
        names = list(candidates)
        index, tied = draw([candidates[n] for n in names], greater_is_better=greater, seed=int(seed))
        tied_names = [names[i] for i in tied] if len(tied) > 1 else []
        return names[index], float(candidates[names[index]]), tied_names

    per_round = []
    for i, k in enumerate(outer_rounds):
        candidates = {b: detail[b]["rounds"][i]["score"] for b in among if detail[b]["rounds"][i]["status"] == "ok"}
        for b in among:
            if detail[b]["rounds"][i]["status"] != "ok":
                says.append(f"rung {b} has no selection score in round {k} ({detail[b]['rounds'][i]['reason']}): it "
                            "does not compete there")
        chosen_k, score_k, tied_k = pick(candidates)
        per_round.append({"outer_round": k, "chosen": chosen_k, "score": score_k, "tied": tied_k})
        if tied_k and protocol != "single_split":
            says.append(f"round {k}: a tie at {target['name']} {_fmt(score_k)} among {', '.join(tied_k)}; "
                        f"{chosen_k} drawn with the experiment's seed {seed}")
    if protocol == "single_split":
        chosen, score, tied = (per_round[0]["chosen"], per_round[0]["score"], per_round[0]["tied"]) if per_round \
            else (None, None, [])
    else:
        chosen, score, tied = pick({b: detail[b]["mean"] for b in among if detail[b]["mean"] is not None})
    if tied:
        says.append(f"a tie at {target['name']} {_fmt(score)} among {', '.join(tied)} on the selection data; "
                    f"{chosen} drawn with the experiment's seed {seed}")
    every_round_chose = bool(per_round) and all(r["chosen"] is not None for r in per_round)
    if chosen is None and protocol == "nested_cv" and every_round_chose and among:
        # Each round chose among the rungs it could score, and no rung was scored in every round, so none
        # has a mean over the rounds: no rung is chosen overall, and the procedure's row still scores each round.
        says.append(f"nothing was chosen overall: no competing rung was scored on the selection data in every "
                    f"round, so none has a mean over the rounds; each round chose among the rungs it could score, "
                    f"and (b)'s row {OVERALL_RUNG} scores that procedure")
    elif chosen is None:
        says.append("nothing was chosen: no competing rung could be scored on the selection data")
    elif detail[chosen]["role"] == "reference":
        # Beaten only by a learner that competed: one scored on the selection data (in the round under
        # single_split, in every round under nested_cv, as the choice reads them).
        learners = [b for b in among if detail[b]["role"] == "learner"]
        scored = [b for b in learners if detail[b]["mean"] is not None]
        if scored:
            says.append(f"no learner beat the chance floor: the rung chosen on the selection data, {chosen} "
                        f"({detail[chosen]['model']}), reads no input")
        elif learners:  # every learner failed to be scored: none was beaten
            says.append(f"the rung chosen, {chosen} ({detail[chosen]['model']}), reads no input: every learner in "
                        f"the choice ({', '.join(learners)}) failed to be scored on the selection data, so none "
                        "competed")
        else:  # only references competed (a spec of floors, or choose_among): nothing was beaten
            says.append(f"the rung chosen, {chosen} ({detail[chosen]['model']}), reads no input: no learner "
                        "competed")
    if not any(info["role"] == "reference" for info in rungs.values()):
        says.append("no chance floor was run for this task: no rung is a reference (a model reading no input, "
                    "models.registry.NO_INPUT_MODELS), and none is added")
    if not any(info["role"] == "control" for info in rungs.values()):
        says.append("no permutation control was run for this task (a rung with permute_targets), and none is added")
    if protocol == "nested_cv" and chosen is not None:
        # What each part was to the rounds that did not evaluate it, under each inner scheme.
        how = (INNER_CV_PARTS if inner == "cv" else INNER_HOLDOUT_PARTS)
        says.append(f"the overall choice's performance is estimated by the procedure's row: (b)'s row {OVERALL_RUNG} "
                    f"scores each outer round's evaluate part with the rung chosen in that round; {chosen}'s own "
                    f"pooled row was chosen on parts that are also its evaluation parts ({how}), so it is no estimate "
                    "of what the choice delivers (optimistic in expectation)")
    return {"among": among, "chosen": chosen, "score": score, "tied": tied, "per_round": per_round,
            "target": {"name": str(target["name"]), "level": str(target["level"]), "greater_is_better": greater},
            "selection_data": selection_data, "rungs": detail, "says": says}


def marks(choice: t.Mapping[str, t.Any] | None, rungs: t.Mapping[str, t.Mapping[str, t.Any]], *,
          protocol: str) -> dict[str, tuple[str, str]]:
    """Each rung's ``(role, choice)`` in leaderboard (b) (``models.schema.RESULT_ROLES``, ``RESULT_CHOICES``).

    ``rungs`` as :func:`overall_choice` takes them. The chosen rung is
    ``chosen`` under ``single_split`` (its own row is the overall choice's)
    and ``chosen_on_its_evaluation_parts`` under ``nested_cv``,
    where :data:`OVERALL_RUNG` is the ``chosen`` row; a rung that competed
    and lost ``not_chosen``; a control, or a rung left out by
    ``choose_among``, ``not_competing``. Without a choice (``choice`` ``None``,
    or nothing chosen) every rung is ``no_choice``. Under ``nested_cv``
    :data:`OVERALL_RUNG` is marked whenever every round chose a rung, so its
    rows exist (:func:`overall_rows`), a choice overall or not.
    """
    chosen = None if choice is None else choice.get("chosen")
    out: dict[str, tuple[str, str]] = {}
    for base, info in rungs.items():
        if chosen is None:
            mark = "no_choice"
        elif base == chosen:
            mark = "chosen" if protocol == "single_split" else "chosen_on_its_evaluation_parts"
        else:
            mark = "not_chosen" if info["competes"] else "not_competing"
        out[base] = (str(info["role"]), mark)
    picks = [] if choice is None else [r.get("chosen") for r in choice.get("per_round") or []]
    if protocol == "nested_cv" and picks and all(p is not None for p in picks):
        out[OVERALL_RUNG] = ("overall_choice", "chosen")
    return out


def overall_rows(rows: pd.DataFrame, thresholds: pd.DataFrame | None, choice: t.Mapping[str, t.Any],
                 rungs: t.Mapping[str, t.Mapping[str, t.Any]]) -> tuple[pd.DataFrame, pd.DataFrame | None] | None:
    """The scored rows of :data:`OVERALL_RUNG` under ``nested_cv``, and their thresholds.

    Fold *k*'s rows are outer round *k*'s pick's rows on its evaluate part
    (fold *k*), renamed: each part scored by the learner chosen in its own
    round, so (b) scores the row like a rung -- per fold, then the mean over
    the folds with its people-resampling interval. A replicated pick lends
    its first listed seed's rows, the replicate its kept model is.
    ``None`` when a round chose nothing: the procedure has no prediction for
    that part.
    """
    picks = {int(r["outer_round"]): r["chosen"] for r in choice["per_round"]}
    if not picks or any(p is None for p in picks.values()):
        return None
    folds = rows["fold"].astype(int).to_numpy()
    names = rows["rung"].astype(str).to_numpy()
    take = np.zeros(len(rows), dtype=bool)
    for k, base in picks.items():
        take |= (folds == k) & (names == rungs[base]["seeds"][0])
    out = rows.loc[take].copy()
    out["rung"] = pd.array([OVERALL_RUNG] * len(out), dtype=rows["rung"].dtype)
    cut = None
    if thresholds is not None:
        mine = np.zeros(len(thresholds), dtype=bool)
        t_folds = thresholds["fold"].astype(int).to_numpy()
        t_names = thresholds["rung"].astype(str).to_numpy()
        for k, base in picks.items():
            mine |= (t_folds == k) & (t_names == rungs[base]["seeds"][0])
        cut = thresholds.loc[mine].copy()
        cut["rung"] = pd.array([OVERALL_RUNG] * len(cut), dtype=thresholds["rung"].dtype)
    return out.reset_index(drop=True), cut


# --- the task node's view across experiments ------------------------------------------------------

#: A task node's directory name below ``runs/``, ``task-<labelling>-<h16>`` (``models.io.runs.LEVEL_DIR_PATTERNS``, the
#: tree's one grammar).
TASK_NODE_PATTERN: re.Pattern[str] = runs.LEVEL_DIR_PATTERNS["task"]

#: The task view's columns (:func:`task_view`), one row per (protocol, inner, target, level, threshold policy,
#: learner).
TASK_VIEW_COLUMNS: list[str] = ["protocol", "inner", "target", "level", "threshold_policy", "learner", "model", "role",
                                "setting", "score", "setting_score", "analysis_id", "rung", "chosen_overall",
                                "n_experiments", "n_settings"]
TASK_VIEW_DTYPES: dict[str, str] = {
    "protocol": "string", "inner": "string", "target": "string", "level": "string", "threshold_policy": "string",
    "learner": "string",
    "model": "string", "role": "string", "setting": "string", "score": "float64", "setting_score": "float64",
    "analysis_id": "string", "rung": "string", "chosen_overall": "bool", "n_experiments": "int64",
    "n_settings": "int64"}


def record_task_node(record: t.Mapping[str, t.Any]) -> str | None:
    """The task node an experiment's rounds live under, from its record's ``runs`` entries."""
    for entries in (record.get("runs") or {}).values():
        for entry in entries:
            for round_id in [entry.get("run_id"), *((entry.get("rounds") or {}).get("select") or [])]:
                if isinstance(round_id, str) and schema.ROUND_ID_PATTERN.fullmatch(round_id):
                    return runs.split_round_id(round_id)["task"]
    return None


def _final_setting(record: t.Mapping[str, t.Any], rung: str) -> tuple[str | None, float | None]:
    """Under ``nested_cv``, a rung's final round: its setting and that setting's own selection score.

    The score is the final round's choice's (the record's entry for the round,
    as its manifest's ``chosen``): under ``inner: "holdout"`` the setting's mean
    over the outer rounds' select parts (``chosen.means``), under ``inner:
    "cv"`` its mean over the final round's inner rounds (``chosen.score``).
    ``(None, None)`` until the record names a complete final round.
    """
    for entry in (record.get("runs") or {}).get(rung) or []:
        round_id = entry.get("run_id")
        if (str(entry.get("outer")) == runs.FINAL and entry.get("state") == "complete" and isinstance(round_id, str)
                and schema.ROUND_ID_PATTERN.fullmatch(round_id)):
            setting = runs.split_round_id(round_id)["setting"].rsplit("-", 1)[-1]
            chosen = entry.get("chosen") or {}
            score = (chosen.get("means") or {}).get(setting, chosen.get("score"))
            return setting, None if score is None else float(score)
    return None, None


def settings_tried(root: paths.StorePath, task_node: str, *, filesystem=None) -> dict[str, int]:
    """Each learner node under ``task_node`` -> the distinct settings it has tried: its setting directories.

    Every setting fitted under the learner node counts, whichever experiment
    fitted it, under any target or protocol, and whether or not that
    experiment was recorded: each one tried adds to the optimism of the best.
    The learners and settings are the directories the run tree's
    walker reads (``models.io.runs.list_level``), never a stray directory
    beside them. Reads directory listings only.
    """
    node = paths.join(runs.runs_dir(root), task_node)
    return {learner: len(runs.list_level(paths.join(node, learner), "setting", filesystem=filesystem))
            for learner in runs.list_level(node, "learner", filesystem=filesystem)}


def threshold_policy_of(record: t.Mapping[str, t.Any], target: str) -> str | None:
    """The threshold policy ``target`` was computed at in an experiment, as JSON text; ``None`` when it reads none.

    A target computed at a threshold (``metrics.registry.Metric.needs_threshold``:
    sensitivity, specificity, ...) is scored at the threshold the spec's policy
    sets (``metrics.threshold_policy``), so two experiments under two policies
    measured two things under one name. A target reading the scores alone (an
    AUROC, a Brier score), or one the registry does not hold for the record's
    task kind (``units.task_kind``), reads no policy.

    Under a unit aggregation that decides at the cut-off (``majority_vote``,
    the spec's ``level_aggregation.units``), each person's score is the share
    of their windows at or above it, so a target read per person (a selection
    level other than ``unit``) reads the policy whatever it is, an AUROC
    too. Its policy then names the aggregation (``"units": "majority_vote"``
    beside the policy's own fields), so a vote's scores are never ranked with
    a mean's, under the same policy or none.

    A novelty experiment's target is always read at a threshold: the one its
    calibration sets at the spec's false-alarm ``budget``. Its policy is that
    budget (``{"budget": <the spec's>}``), so two experiments of one task node
    under two budgets are never ranked together. The budget's ``secondary``
    entry is left out (``analysis.novelty.calibrate.SECONDARY``): a secondary
    budget is read at the configuration already chosen and moves no target, so
    two experiments that differ only in it are ranked together.
    """
    from riseup.analysis.metrics import registry as metric_registry

    budget = (record.get("spec") or {}).get("budget")
    if budget is not None:
        from riseup.analysis.novelty.calibrate import SECONDARY

        if isinstance(budget, t.Mapping):
            budget = {k: v for k, v in budget.items() if k != SECONDARY}
        return json.dumps({"budget": budget}, sort_keys=True)
    task_kind = (record.get("units") or {}).get("task_kind")
    if task_kind is None:
        return None
    try:
        metric = metric_registry.get_metric(str(target), str(task_kind))
    except metric_registry.MetricError:
        return None
    spec = record.get("spec") or {}
    units = (spec.get("level_aggregation") or {}).get("units")
    level = (spec.get("selection") or {}).get("level")
    voting = (units in aggregate.AGGREGATORS and aggregate.AGGREGATORS[units].needs_threshold
              and (level is None or selection.canonical_level(str(level)) != "unit"))
    if not metric.needs_threshold and not voting:
        return None
    policy = (spec.get("metrics") or {}).get("threshold_policy")
    if policy is None:
        return None
    return json.dumps({**policy, "units": units} if voting else policy, sort_keys=True)


def task_view(root: paths.StorePath, task_node: str, *, filesystem=None) -> pd.DataFrame:
    """Gather every model tried on one question, each at its best across the experiments that tried it.

    Several experiments may ask the same question, each comparing models of
    its own, and the same model may be tried in more than one of them, under
    another name or with other settings. A *task folder*,
    ``runs/task-<label>-<16 hex>/`` in the dataset folder, gathers every
    experiment that asked one question
    (``riseup.experiments.recorded_task_nodes`` lists them). This function
    gives one row per model tried in a task folder, for each *protocol* (a
    single split or nested cross-validation) and target: the experiment in
    which the model scored best on its *selection data*, the people its
    experiment chose on and never the evaluation set (the model-selection
    set under a single split, each round's own under nested
    cross-validation, or, for a model that fits nothing across people, the
    training and model-selection sets together), the setting it keeps
    there, whether that experiment chose it, and how many settings of it
    have been tried in the folder in total. A model that scored the same in
    two experiments takes its row from the experiment whose id comes first;
    two scores count as the same to within 10⁻¹² (or within 10⁻¹² of their
    size for a score above one), since one score can be stored as two numbers
    a rounding error apart. It is the table of every model
    tried on the question in the dashboard's Results tab, and the task view
    ``python -m riseup.run.leaderboard`` prints.

    It chooses nothing: each experiment's own choice stands, and its kept
    models are unchanged. Its scores are on the selection data, where the
    choices were made, so a row's best is optimistic, and each setting tried
    adds to that: ``n_settings`` counts them. A model's scores on the
    evaluation set are in its experiment's results
    (``riseup.experiments.read_experiment``; ``riseup.experiments.headline``
    picks the rows reported first).

    Scores are ranked only within one protocol, inner scheme (how each round
    of nested cross-validation chose), target, level and cut-off policy:
    scores under two protocols, two targets or two cut-off policies measure
    different things, and are never ranked together. Within each, the models are ranked best first, in the target's
    direction, with any model given no score after them; a permutation
    control (a model trained again with the labels shuffled among the
    people) is listed after them all and never ranked among them, since it
    models nothing. A descriptive experiment, which fits every model on
    everyone and chooses nothing, has each of its models listed at its
    setting, under protocol ``descriptive``, with no target and no score. An
    experiment that applies kept models (protocol ``apply``) fits nothing in
    a task folder and is never listed.

    It reads each *experiment record*, ``analysis/ex-<16 hex>/record.json``
    in the dataset folder, and the names of the folders under the task
    folder, never a results table.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/`` and ``runs/``. A
        cloud location such as ``"gs://bucket/study"`` is read when
        ``filesystem`` is given.
    task_node : str
        The task folder's name, ``task-<label>-<16 hex>``, as
        ``riseup.experiments.recorded_task_nodes`` gives it in its
        ``task_node`` column: the name alone, not its path.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    pandas.DataFrame
        One row per model for each protocol, inner scheme, target, level and
        cut-off policy it was tried under, with these columns, each empty
        where it does not apply:

        - ``protocol`` (str): ``single_split``, ``nested_cv`` or
          ``descriptive``.
        - ``inner`` (str): under nested cross-validation, how each round
          chose: ``holdout``, on one fold set aside for it, or ``cv``, by a
          cross-validation over the remaining folds.
        - ``target`` (str): the metric the experiments chose on, the spec's
          ``selection.metric``, such as ``auroc``.
        - ``level`` (str): what the target scored, the spec's
          ``selection.level``: ``unit``, each window's score as it is, or
          ``person``, one score per person (per session, for a task at
          session level). A spec's ``participant``, a synonym of
          ``person``, is shown as ``person``.
        - ``threshold_policy`` (str): the policy that set the cut-off, as
          JSON text, where one applies. For a target computed at a cut-off,
          such as ``recall`` (the sensitivity), it is the spec's
          ``metrics.threshold_policy``, such as
          ``'{"policy": "fixed", "value": 0.3}'``; an experiment whose spec
          sets its cut-offs another way holds that setting here, whatever the
          target. Under a majority vote, which decides each window at the
          cut-off, a target scored per person reads it whatever the target,
          and the policy names the vote: ``'{"policy": "fixed", "units":
          "majority_vote", "value": 0.5}'``. Empty where no cut-off policy
          applies, as for a target that reads the scores alone, such as the
          AUROC or the Brier score, which no cut-off changes.
        - ``learner`` (str): the folder the model's fits are in,
          ``learner-<model>-<16 hex>``, whose fingerprint covers the learner,
          its inputs and how it is fitted (how people are weighted, and, for
          a permutation control, the shuffling of the labels), not its
          settings. The same learner reading the same inputs, fitted the same
          way, is one model, whatever each experiment named it, and so one
          row.
        - ``model`` (str): the learner, by its name in the spec, such as
          ``logreg``.
        - ``role`` (str): ``learner`` (a model that reads inputs),
          ``reference`` (a trivial baseline, which reads no input and
          predicts from the training labels alone or at random) or
          ``control`` (a permutation control).
        - ``setting`` (str): the setting the row's experiment keeps for the
          model, by the 16 hexadecimal characters of its folder,
          ``setting-<16 hex>``: under a single split, the one chosen on the
          selection data; under nested cross-validation, the final
          round's, the one the kept model is fitted with, empty until the
          final round is complete; in a descriptive experiment, its one
          setting.
        - ``score`` (float): the model's score on ``target``, on the
          selection data, in the experiment where it was best: under a single
          split, its chosen setting's score on the model-selection set (on the
          training and model-selection sets together, for a model that fits
          nothing across people); under nested cross-validation, the mean
          over the rounds of the score each
          round's own chosen setting gave on that round's selection data, the
          score the experiment's choice compared. For a model run with several
          seeds, such as a permutation control's draws, the mean over its
          seeds. Empty in a descriptive experiment, and where the model was
          given no score on the selection data (under nested
          cross-validation, in some round).
        - ``setting_score`` (float): the score of the setting in
          ``setting``, on the selection data: the same as ``score`` under a
          single split; under nested cross-validation, the score the final
          round chose that setting by, which may differ from ``score``, the
          mean of each round's own choice.
        - ``analysis_id`` (str): the id of the experiment the row comes from,
          ``ex-<16 hex>``.
        - ``rung`` (str): the model's name in that experiment, its key in the
          spec's ``rungs``.
        - ``chosen_overall`` (bool): whether that experiment chose the model;
          under nested cross-validation, the one the mean over the rounds
          picked.
        - ``n_experiments`` (int): how many experiments tried the model under
          the row's protocol, inner scheme, target, level and cut-off policy
          (in a descriptive experiment, at the row's setting).
        - ``n_settings`` (int): how many settings of the model have been
          tried in the task folder in total: its setting folders, whichever
          experiment fitted them, under any protocol or target, recorded or
          not.

        The rows are grouped by ``protocol``, ``inner``, ``target``,
        ``level`` and ``threshold_policy``, sorted by each in turn with empty
        values first, and ranked within each group as above. Empty, with
        these columns, when no experiment in the task folder is read.

    Raises
    ------
    ValueError
        If ``task_node`` is not a task folder's name, as a path or a label
        file's name is not; if ``root`` is a cloud location and no
        ``filesystem`` is given.
    FileNotFoundError
        If ``runs/`` in the dataset folder holds no task folder of that name.
    NotADirectoryError
        If ``analysis`` in the dataset folder is a file, not a folder.

    See Also
    --------
    - ``riseup.experiments.recorded_task_nodes``: the task folders that
      hold a recorded experiment.
    - ``riseup.experiments.experiments_view``: each experiment in the task
      folder, with its own choice.
    - ``riseup.experiments.read_experiment``: one experiment in full, its
      scores on the evaluation set included.

    Notes
    -----
    Where a model scored equally well in two experiments, its row comes from
    the one whose id sorts first. An id is a fingerprint of what the
    experiment ran, so that order says nothing about when each ran.

    A selection level of ``participant`` is read as ``person``, the level
    it is a synonym of, so an experiment that wrote one word and one that
    wrote the other are ranked together.

    Examples
    --------
    The examples use the models demo ``riseup-demo-models``: 60 invented
    people with label files, a split, feature sets and recorded experiments.
    These commands recorded the experiments the examples read, each from an
    example spec file:

    ```bash
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    ```

    ``group-nested.json`` compares four models of ``group`` under nested
    cross-validation: a trivial baseline, logistic regression on step
    features, the same on steps and heart rate, and gradient boosting on step
    features. ``group-single-split.json`` asks the same question under a
    single split, with the baseline, the logistic regression on step
    features, and a permutation control of it with 20 draws. The two share a
    task folder:

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> task = experiments.task_view("riseup-demo-models", node)
    >>> columns = ["protocol", "rung", "role", "score", "chosen_overall", "n_experiments"]
    >>> print(task[columns].round(2).to_string(index=False))
        protocol                  rung      role  score  chosen_overall  n_experiments
       nested_cv             hgb_steps   learner   0.67            True              1
       nested_cv       logreg_steps_hr   learner   0.65           False              1
       nested_cv          logreg_steps   learner   0.64           False              1
       nested_cv              baseline reference   0.50           False              1
    single_split          logreg_steps   learner   0.61            True              1
    single_split              baseline reference   0.50           False              1
    single_split logreg_steps_shuffled   control   0.57           False              1

    Each protocol is ranked on its own. The permutation control is listed
    last, with the mean of its 20 draws, and is never ranked. The logistic
    regression on step features ran in both experiments: the same learner
    reading the same inputs, its two rows, one per protocol, name one learner
    folder, in which one setting was fitted:

    >>> logreg = task.loc[task["rung"] == "logreg_steps"]
    >>> logreg["learner"].nunique(), logreg["n_settings"].tolist()
    (1, [1, 1])
    """
    # Reads record.json only (overall_choice, described) and the node's listings (settings_tried); the policy is
    # threshold_policy_of's, the nested_cv setting score _final_setting's. A record without an overall choice is left
    # out (rescoring it adds one).
    _require_task_node(root, task_node, filesystem)
    tried = settings_tried(root, task_node, filesystem=filesystem)
    candidates = []
    for analysis_id in results_store.list_experiments(root, filesystem=filesystem):
        record = results_store.read_record(root, analysis_id, filesystem=filesystem)
        if record.get("described") and record_task_node(record) == task_node:
            # A descriptive experiment chooses nothing: its rungs are listed with no score.
            for rung, info in record["described"].items():
                candidates.append({
                    "protocol": str(record["spec"]["protocol"]), "inner": None, "target": None, "level": None,
                    "threshold_policy": None, "greater": True, "learner": info["learner"], "model": info["model"], "role": info["role"],
                    "setting": info["setting"], "score": None, "setting_score": None, "analysis_id": analysis_id,
                    "rung": rung, "chosen_overall": False})
            continue
        choice = record.get("overall_choice")
        if not choice or not choice.get("rungs") or record_task_node(record) != task_node:
            continue
        protocol = str(record["spec"]["protocol"])
        inner = record["spec"].get("inner")
        for rung, info in choice["rungs"].items():
            if info.get("learner") is None:
                continue
            first = info["rounds"][0] if info["rounds"] else {}
            single = protocol == "single_split"
            setting, setting_score = (first.get("setting"), first.get("score")) if single else _final_setting(
                record, rung)
            candidates.append({
                "protocol": protocol, "inner": inner, "target": choice["target"]["name"],
                # One level under either word, so the two are grouped and ranked together.
                "level": selection.canonical_level(str(choice["target"]["level"])),
                "threshold_policy": threshold_policy_of(record, choice["target"]["name"]),
                "greater": bool(choice["target"]["greater_is_better"]),
                "learner": info["learner"], "model": info["model"], "role": info["role"],
                "setting": setting, "score": first.get("score") if single else info.get("mean"),
                "setting_score": setting_score, "analysis_id": analysis_id,
                "rung": rung, "chosen_overall": rung == choice.get("chosen")})
    rows = []
    group_key = ("protocol", "inner", "target", "level", "threshold_policy", "learner")
    groups: dict[tuple, list[dict]] = {}
    for c in candidates:
        # A descriptive experiment's settings are its rungs, each listed (nothing chose among them).
        groups.setdefault(tuple(c[k] for k in group_key) + ((c["setting"],) if c["target"] is None else ()),
                          []).append(c)
    for members in groups.values():
        greater = members[0]["greater"]
        scored = sorted((m for m in members if m["score"] is not None), key=lambda m: m["analysis_id"])
        # The best score in the target's direction; on a tie (schema.scores_tie: one score stored as two floats is
        # one score), the first experiment by id.
        best = members[0]
        if scored:
            top = max(scored, key=lambda m: m["score"] if greater else -m["score"])["score"]
            best = next(m for m in scored if schema.scores_tie(m["score"], top))
        order = np.inf if best["score"] is None else (-best["score"] if greater else best["score"])
        rows.append({**{k: v for k, v in best.items() if k != "greater"}, "_order": order,
                     # A control models nothing: listed after the learners, never ranked among them.
                     "_control": best["role"] == "control",
                     "n_experiments": len({m["analysis_id"] for m in members}),
                     "n_settings": int(tried.get(best["learner"], 0))})
    view = pd.DataFrame(rows, columns=[*TASK_VIEW_COLUMNS, "_control", "_order"])
    view = view.sort_values(["protocol", "inner", "target", "level", "threshold_policy", "_control", "_order",
                             "learner"],
                            na_position="first", kind="stable").drop(columns=["_control", "_order"])
    for column in ("score", "setting_score"):
        view[column] = pd.to_numeric(view[column], errors="raise")
    return view.astype(TASK_VIEW_DTYPES).reset_index(drop=True)


def _require_task_node(root: paths.StorePath, task_node: str, filesystem) -> None:
    """Refuse what :func:`task_view` and :func:`experiments_view` cannot read alike: a root named as a URI with no
    filesystem (``paths.location``, the one definition), a name that is not a task node's, a task node ``runs/``
    does not hold. One check, so the two views refuse the same names the same way."""
    paths.location(root, filesystem)
    if not TASK_NODE_PATTERN.fullmatch(str(task_node)):
        raise ValueError(f"{task_node!r} is not a task node's name (task-<labelling>-<16 hex>, a directory under "
                         "runs/)")
    if not paths.exists(paths.join(runs.runs_dir(root), task_node), filesystem):
        raise FileNotFoundError(f"no task node {task_node!r} under {runs.runs_dir(root)}")


def _models_named(rungs: t.Iterable[str]) -> int:
    """How many models ``rungs`` names: a model run with several seeds (``<base>@seed<k>``, ``schema.SEED_RUNG``)
    once, as an overall choice's ``rungs`` count it."""
    return len({found["base"] if (found := schema.SEED_RUNG.match(str(name))) else str(name) for name in rungs})


#: What the experiments view says a descriptive experiment chose on.
DESCRIBED_SELECTION: str = "nothing: the descriptive mode chooses nothing"

#: :func:`recorded_task_nodes`' columns.
RECORDED_TASK_NODE_COLUMNS: tuple[str, ...] = ("task_node", "labelling", "split", "n_experiments", "analysis_ids",
                                               "protocols")

#: Their dtypes, the views' convention (pandas strings, ``<NA>`` where empty), whether a row is found or none: the two
#: lists stay ``object``, one Python list per row.
RECORDED_TASK_NODE_DTYPES: dict[str, str] = {"task_node": "string", "labelling": "string", "split": "string",
                                             "n_experiments": "int64", "analysis_ids": "object",
                                             "protocols": "object"}


def recorded_task_nodes(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """List the task folders of a dataset folder that hold a recorded experiment.

    An experiment fits its models under ``runs/`` in the dataset folder, in
    one *task folder* for the question it asks,
    ``runs/task-<label>-<16 hex>/``. The question is the task the experiment
    spec states (the label file it reads, its groups, its windows), asked of
    one split's people, with the label file, the split and the canonical
    tables as they stand; the 16 hexadecimal characters are a fingerprint of
    all of these. Every experiment that asks the same question fits its
    models in the same task folder, whatever its protocol and its models, so
    the folder gathers them; a change to any of these, a new build of the
    canonical tables included, starts another. Use this function to find the
    task folder to pass to ``riseup.experiments.experiments_view`` and
    ``riseup.experiments.task_view``, or to the ``--task`` option of
    ``python -m riseup.run.leaderboard``. The dashboard's Results tab offers
    the same folders as its questions.

    It reads each *experiment record*, ``analysis/ex-<16 hex>/record.json``
    in the dataset folder, and opens no other file. Only complete records are
    read, those holding ``record.json``, and a task folder is listed only
    where a complete record names it: a folder whose experiment stopped
    before its record was written is left out, since there is nothing in it
    to read. An experiment that applies kept models (protocol ``apply``) fits
    nothing in a task folder, so it names none and is not counted.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` is read when ``filesystem`` is given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    pandas.DataFrame
        One row per task folder, sorted by its name, with these columns,
        each typed as in ``riseup.experiments.task_view``'s table: text as
        pandas strings, empty as ``<NA>``:

        - ``task_node`` (str): the task folder's name. Its label is the
          task's label file (``task-group-…``), with ``.clustering`` after it
          for a clustering, ``clustering`` alone for a clustering with no
          label file (``task-clustering-…``), and ``task`` for any other
          question with no label file. Any character other than a letter, a
          digit, ``.``, ``_`` or ``-`` is written as ``_``.
        - ``labelling`` (str): the label file the question reads, as the
          experiment spec names it; empty where it names none, as for a
          clustering with no label file.
        - ``split`` (str): the split whose people the question is asked of;
          empty where the spec names none.
        - ``n_experiments`` (int): how many complete experiment records name
          the folder.
        - ``analysis_ids`` (list of str): their ids, ``ex-<16 hex>``, sorted.
        - ``protocols`` (list of str): each protocol those experiments ran
          under, once, in the order of their ids: ``single_split``,
          ``nested_cv`` or ``descriptive``.

        Empty, with these columns and types, when the dataset folder holds
        no complete experiment record, and when the folder itself does not
        exist (see Notes).

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given.
    NotADirectoryError
        If ``analysis`` in the dataset folder is a file rather than a folder.

    See Also
    --------
    - ``riseup.experiments.experiments_view``: the experiments recorded in
      one task folder, each with the model it chose.
    - ``riseup.experiments.task_view``: every model tried on the question,
      at its best across those experiments.
    - ``riseup.experiments.list_experiments``: the ids of every complete
      experiment record, whatever its task folder.

    Notes
    -----
    An experiment's id is a fingerprint of what it ran, so the order of the
    ids, in ``analysis_ids`` and in ``protocols``, says nothing about when
    each experiment ran: find a task folder by its columns, as the examples
    do, never by its position.

    Two rows may share a label file and a split: the question then differs
    in something else the task states (its windows or its groups, say), or
    the label file, the split or the canonical tables were written again
    between the experiments. Each experiment's record, which
    ``riseup.experiments.read_experiment`` reads, tells them apart: its
    spec, and the versions of what it read, such as the canonical tables'
    build (``canonical_build_id``) and the split's assignment
    (``split_id``).

    A dataset folder that does not exist gives an empty frame rather than an
    error, as a folder with no experiment does: check the folder's name when
    you expected task folders and get none.

    Examples
    --------
    The examples use the models demo ``riseup-demo-models``: 60 invented
    people with label files, a split, feature sets and recorded experiments.
    These commands recorded the experiments the examples read, each from an
    example spec file:

    ```bash
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment symptom-regression.json
    ```

    ``group-nested.json`` compares four models of ``group`` under nested
    cross-validation, and ``group-single-split.json`` asks the same question
    under a single split. ``lifestyle-clusters.json`` clusters the people,
    with no label file, and chooses nothing. ``symptom-regression.json``
    predicts ``symptom_score``, a number, under a single split.

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> print(nodes[["task_node", "labelling", "split", "n_experiments"]].to_string(index=False))
                              task_node     labelling           split  n_experiments
       task-clustering-…          <NA> by_group_5folds              1
            task-group-…         group by_group_5folds              2
    task-symptom_score-… symptom_score by_group_5folds              1

    The two experiments on ``group`` asked one question, under two
    protocols, so they share a task folder. Find it by its label file:

    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> node
    'task-group-…'
    >>> sorted(nodes.loc[nodes["labelling"] == "group", "protocols"].iloc[0])
    ['nested_cv', 'single_split']

    A dataset folder with no experiment lists no task folder:

    >>> experiments.recorded_task_nodes("riseup-demo-longitudinal").empty
    True
    """
    # Reads each record's ``runs`` (``record.json`` only, as task_view does); the node is record_task_node's.
    paths.location(root, filesystem)
    found: dict[str, dict[str, t.Any]] = {}
    for analysis_id in results_store.list_experiments(root, filesystem=filesystem):
        record = results_store.read_record(root, analysis_id, filesystem=filesystem)
        node = record_task_node(record)
        if node is None:
            continue
        task_spec = record["spec"].get("task_spec") or {}
        entry = found.setdefault(node, {"task_node": node, "labelling": task_spec.get("labelling"),
                                        "split": task_spec.get("split"), "analysis_ids": [], "protocols": []})
        entry["analysis_ids"].append(analysis_id)
        protocol = record["spec"].get("protocol")
        if protocol is not None and protocol not in entry["protocols"]:
            entry["protocols"].append(protocol)
    rows = [{**e, "n_experiments": len(e["analysis_ids"])} for _, e in sorted(found.items())]
    return pd.DataFrame(rows, columns=list(RECORDED_TASK_NODE_COLUMNS)).astype(RECORDED_TASK_NODE_DTYPES)


def headline(results: pd.DataFrame, *, metric: str, analysis: str = "unmatched") -> tuple[str | None, pd.DataFrame]:
    """Pick the rows an experiment reports first from its results: each model's score with its interval.

    An experiment's results table holds, for every model, a row for each
    fold and one for the mean over the folds, for each set of people it was
    scored on, each *stratum* (everyone scored, or some of them, such as the
    people drawn from the population), each *reading* (every case against
    every control, or within matched sets) and each metric, with counts
    beside them. What an experiment reports first is a few of those rows:
    for each model, the mean over the folds, on everyone scored, for one
    metric. This function picks them, as ``python -m riseup.run.experiment``
    does for the table it prints as *leaderboard (b)*, and the dashboard's
    Results tab for its table of what the experiment found, so you need not
    filter the long table by hand. It reads no file: pass it the results
    that ``riseup.experiments.read_experiment`` returns.

    It keeps the rows of ``metric`` in the reading ``analysis`` at fold
    ``all``, the mean over the folds, on everyone scored (stratum ``all``)
    where the results hold the metric there. Some scores depend on how
    common each group is among the people evaluated, such as precision and
    the Brier score, and are computed only on the people drawn from the
    population the question is about (the task's ``representative``); where
    the results hold such a score only for them, their rows (stratum
    ``representative``) are kept instead. Every model has one row for each
    set it was scored on, except where its score could not be computed in
    some fold: where the metric is undefined there, as precision is when
    nobody is decided positive, or, in the ``representative`` stratum, where
    the fold lacks one of the groups. The results then hold only a count
    row for that model (``<metric>:n_folds_undefined`` or
    ``n_folds_one_class``), which this function does not return.

    Parameters
    ----------
    results : pandas.DataFrame
        An experiment's results table, as the ``results`` attribute of
        ``riseup.experiments.read_experiment``'s answer.
    metric : str
        The metric, by its name in the spec's ``metrics.report``, such as
        ``"auroc"``.
    analysis : str, default "unmatched"
        The reading. ``"unmatched"`` scores everyone of each fold together
        (for two groups, every case against every control). An experiment
        that scored a split's *matched sets* (each case with the controls it
        is compared with) also holds ``"matched"``, each set scored over its
        case's dates, or ``"matched_common"``, each set over the dates all
        its members cover, or both, as its spec asks.

    Returns
    -------
    stratum : str or None
        The stratum the rows are on: ``"all"`` (everyone scored),
        ``"representative"`` (only the people drawn from the population), or
        ``None`` when the results hold neither for ``metric`` in
        ``analysis``, as for a metric the experiment did not report.
    rows : pandas.DataFrame
        One row per model and set scored, but for the models left out as
        said above, in the results' order, with these columns:

        - ``rung`` (str): the model, by its name in the spec's ``rungs``.
          Two kinds of name are added. Under nested cross-validation,
          ``overall_choice@rounds`` is *the procedure's row*: each round's
          choice scored on that round's evaluation fold. It, and not the
          chosen model's own row, estimates how the chosen model does on
          people like these it has not seen, since every fold helps choose in
          another round. A model run with several
          seeds, such as a permutation control's draws, has one row per seed,
          ``<name>@seed<k>``, and one for their mean, ``<name>@seeds``.
        - ``role`` (str): ``learner`` (a model that reads inputs),
          ``reference`` (a trivial baseline, which reads no input and
          predicts from the training labels alone or at random), ``control``
          (a permutation control: the model trained again with the labels
          shuffled among the people) or ``overall_choice`` (the procedure's
          row).
        - ``choice`` (str): where the model stands in the experiment's
          choice: ``chosen`` (the chosen model under a single split, the
          procedure's row under nested cross-validation),
          ``chosen_on_its_evaluation_parts`` (under nested cross-validation,
          the model the mean over the rounds picked: its own row is
          optimistic, since it was chosen on folds that are also its
          evaluation folds), ``not_chosen`` (it competed and another was
          chosen), ``not_competing`` (a permutation control, or a model the
          spec's ``choose_among`` leaves out) or ``no_choice`` (nothing was
          chosen, as in a descriptive experiment).
        - ``task_set`` (str): the set scored. Under a single split, every
          model is scored on ``task_select``, the model-selection set, where
          the choice was made, so that its scores there are optimistic, and
          on ``task_evaluate``, the evaluation set; the chosen model's score
          on the evaluation set estimates how it does on people like these it
          has not seen. ``descriptive`` for a descriptive experiment, scored
          on everyone it was fitted on. Empty under nested cross-validation,
          where every row is over the rounds' evaluation folds, and for an
          experiment that applies kept models.
        - ``value`` (float): the score, the mean over the folds of each
          fold's score; under a single split each set is one fold, and its
          value that fold's.
        - ``ci_low``, ``ci_high`` (float): the bounds of the interval, the
          range the score would plausibly take with other people like these.
          RISE UP draws the people of each fold again, with replacement, as
          many times as the spec's ``bootstrap.n`` says, scores each draw,
          and keeps the middle 95 %; the trained models stay as they are. So
          the interval leaves out how the score would move with another
          training run, and under nested cross-validation, where each fold
          also trained the other rounds' models, it is narrower than it
          should be, most of all near chance. Where the question has groups,
          each draw keeps the number of people in each; for
          ``matched_concordance``, a matched reading's share of pairs in
          which the case scores higher, the matched sets are drawn again
          instead of the people. Empty where the score has no interval: where
          ``bootstrap.n`` is 0; where no draw could differ from the people
          scored, as when each group of every fold holds one person; for a
          score the fitted model computes itself, such as a clustering's
          silhouette; and on a ``<name>@seeds`` row, since the seeds' spread
          is no interval.
        - ``n_participants`` (int): the people the score is computed on, over
          every fold; on a ``<name>@seeds`` row, the fewest of any seed.

        Empty, with these columns typed as the results type them, when
        ``stratum`` is ``None``.

    Raises
    ------
    KeyError
        If ``results`` lacks a column named above, or ``analysis``,
        ``metric``, ``fold`` or ``stratum``, as a table that is not an
        experiment's results does.

    See Also
    --------
    - ``riseup.experiments.read_experiment``: an experiment's record and its
      tables, the results among them.
    - ``riseup.experiments.experiments_view``: the experiments of one
      question, to find the one to read.
    - ``riseup.experiments.task_view``: every model tried on the question,
      at its best on the selection data.

    Notes
    -----
    Under nested cross-validation the dashboard's Results tab also shows,
    beside this interval, a corrected interval across the rounds; this
    function does not compute it. Neither interval says whether a model
    beats chance: comparing its score with a permutation control's draws
    does, with at least 99 draws before the comparison is reported.

    Examples
    --------
    The examples use the models demo ``riseup-demo-models``: 60 invented
    people with label files, a split, feature sets and recorded experiments.
    These commands recorded the experiments the examples read, each from an
    example spec file:

    ```bash
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    ```

    ``group-nested.json`` compares four models of ``group`` under nested
    cross-validation, over five folds. Find the experiment and read its
    results:

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> analysis_id = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
    >>> results = experiments.read_experiment("riseup-demo-models", analysis_id).results
    >>> len(results)
    90
    >>> stratum, rows = experiments.headline(results, metric="auroc")
    >>> stratum
    'all'
    >>> columns = ["rung", "role", "choice", "value", "ci_low", "ci_high"]
    >>> print(rows[columns].round(2).to_string(index=False))
                     rung           role                         choice  value  ci_low  ci_high
                 baseline      reference                     not_chosen   0.50    0.50     0.50
             logreg_steps        learner                     not_chosen   0.65    0.49     0.79
          logreg_steps_hr        learner                     not_chosen   0.64    0.49     0.80
                hgb_steps        learner chosen_on_its_evaluation_parts   0.62    0.45     0.77
    overall_choice@rounds overall_choice                         chosen   0.63    0.47     0.78
    >>> rows["n_participants"].tolist()
    [60, 60, 60, 60, 60]

    Each row is the mean over the five evaluation folds, on all 60 people.
    The gradient boosting model was chosen on the selection data; the
    procedure's row scores each round's choice on that round's evaluation
    fold.

    ``group-single-split.json`` asks the same question under a single split,
    where every model is scored on the model-selection set and on the
    evaluation set:

    >>> single = view.loc[view["protocol"] == "single_split", "analysis_id"].iloc[0]
    >>> results = experiments.read_experiment("riseup-demo-models", single).results
    >>> stratum, rows = experiments.headline(results, metric="auroc")
    >>> models = rows.loc[rows["role"] != "control", ["rung", "choice", "task_set", "value"]]
    >>> print(models.round(2).to_string(index=False))
            rung     choice      task_set  value
        baseline not_chosen   task_select   0.50
    logreg_steps     chosen   task_select   0.61
        baseline not_chosen task_evaluate   0.50
    logreg_steps     chosen task_evaluate   0.64

    Its permutation control, with 20 draws, has a row per draw and per set,
    and one for the mean of its draws on each set, with no interval:

    >>> mean = rows.loc[rows["rung"] == "logreg_steps_shuffled@seeds", ["task_set", "value", "ci_low"]]
    >>> print(mean.round(2).to_string(index=False))
         task_set  value  ci_low
      task_select   0.57     NaN
    task_evaluate   0.51     NaN

    A metric the experiment did not report has no rows:

    >>> stratum, rows = experiments.headline(results, metric="precision")
    >>> stratum is None, rows.empty
    (True, True)
    """
    # Pure. The headline rows: the reading, fold models.schema.FOLD_ALL, stratum "all" or else "representative" (a
    # prevalence-dependent metric reported on the representative sample only).
    reported = results.loc[((results["analysis"] == analysis) & (results["metric"] == metric)
                            & (results["fold"] == schema.FOLD_ALL)).to_numpy(dtype=bool)]
    stratum = next((s for s in ("all", "representative") if (reported["stratum"] == s).any()), None)
    columns = ["rung", "role", "choice", "task_set", "value", "ci_low", "ci_high", "n_participants"]
    if stratum is None:
        # No row, typed as the rows found would be: the results' own columns.
        return None, reported.loc[:, columns].iloc[0:0].reset_index(drop=True)
    return stratum, reported.loc[(reported["stratum"] == stratum).to_numpy(dtype=bool), columns].reset_index(drop=True)


#: The experiments view's columns (:func:`experiments_view`): one row per experiment recorded on a task node.
EXPERIMENTS_VIEW_COLUMNS: list[str] = ["analysis_id", "protocol", "inner", "target", "level", "selection_data",
                                       "chosen", "score", "tied", "among", "n_rungs", "task_kind"]
EXPERIMENTS_VIEW_DTYPES: dict[str, str] = {
    "analysis_id": "string", "protocol": "string", "inner": "string", "target": "string", "level": "string",
    "selection_data": "string", "chosen": "string", "score": "float64", "tied": "string", "among": "string",
    "n_rungs": "int64", "task_kind": "string"}


def experiments_view(root: paths.StorePath, task_node: str, *, filesystem=None) -> pd.DataFrame:
    """List the experiments recorded in one task folder, each with the model it chose.

    An experiment compares several models on one question and chooses one of
    them, its *overall choice*, on its *selection data*, never on the
    evaluation set: the model-selection set under a single split; under
    nested cross-validation, each round's own (one fold set aside, or the
    inner folds of a cross-validation over the others); or, for models that
    fit nothing across people, the training and model-selection sets
    together. A *task folder*, ``runs/task-<label>-<16 hex>/`` in the
    dataset folder, gathers every experiment that asked the same question
    (``riseup.experiments.recorded_task_nodes`` lists them). This function
    gives one row per experiment recorded in one task folder: its protocol,
    the metric its choice was made on, the model chosen and that model's
    score. Use it to see what each experiment chose before reading one in
    full with ``riseup.experiments.read_experiment``, and to find an
    experiment's id from what the experiment is: the id is a fingerprint,
    which tells you nothing about it. ``riseup.experiments.task_view``
    gathers the same experiments model by model, and
    ``python -m riseup.run.leaderboard`` prints both.

    It reads each *experiment record*, ``analysis/ex-<16 hex>/record.json``
    in the dataset folder, and opens no other file. An experiment is listed
    when its record names the task folder and either made a choice or is
    descriptive. A descriptive experiment, which fits every model on
    everyone and chooses nothing, is listed with no target, no choice and no
    score. An experiment that applies kept models (protocol ``apply``)
    chooses nothing and fits nothing in a task folder, so it is never
    listed.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` is read when ``filesystem`` is given.
    task_node : str
        The task folder's name, ``task-<label>-<16 hex>``, as
        ``riseup.experiments.recorded_task_nodes`` gives it in its
        ``task_node`` column: the name alone, not its path.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    pandas.DataFrame
        One row per experiment, in the order of their ids (see Notes), with
        these columns, each empty where it does not apply:

        - ``analysis_id`` (str): the experiment's id, ``ex-<16 hex>``; its
          record is ``analysis/<id>/``.
        - ``protocol`` (str): ``single_split``, ``nested_cv`` or
          ``descriptive``.
        - ``inner`` (str): under nested cross-validation, how each round
          chose: ``holdout``, on one fold set aside for it, or ``cv``, by a
          cross-validation over the remaining folds.
        - ``target`` (str): the metric the choice was made on, the spec's
          ``selection.metric``, such as ``auroc``.
        - ``level`` (str): what the target scored, such as ``unit``, each
          window's score as it is, or ``person``, one score per person (per
          session, for a task at session level). A spec that wrote the
          synonym ``participant`` is listed as ``person``, as
          :func:`task_view` lists it, so one experiment reads one word
          everywhere ``riseup.run.leaderboard`` prints it.
        - ``selection_data`` (str): what the choice was made on, in words,
          such as ``task_select`` (the model-selection set) under a single
          split, ``each outer round's select part`` under nested
          cross-validation with ``holdout``, and ``nothing: the descriptive
          mode chooses nothing``.
        - ``chosen`` (str): the model chosen, by its name in the spec's
          ``rungs``. Empty where nothing was chosen: in a descriptive
          experiment, and where no competing model could be scored on the
          selection data (under nested cross-validation, where none was
          scored in every round).
        - ``score`` (float): the chosen model's score on ``target``, on the
          selection data: under a single split, on the model-selection set
          (on the training and model-selection sets together, for models
          that fit nothing across people); under nested cross-validation, the
          mean over the rounds of its score on each round's selection data.
          It is the best of the models compared, and so optimistic: an
          experiment's results hold the scores on the evaluation set
          (``riseup.experiments.read_experiment``;
          ``riseup.experiments.headline`` picks the rows reported first).
        - ``tied`` (str): the models tied with the chosen one at that score,
          the chosen one among them, separated by ``", "``; an empty string
          where there was no tie. A tie is drawn with the spec's ``seed``.
        - ``among`` (str): the models that competed for the choice, in the
          spec's order, separated by ``", "``: every model but the
          permutation controls (models trained again with the labels
          shuffled among the people), or only those the spec's
          ``choose_among`` names. An empty string for a descriptive
          experiment.
        - ``n_rungs`` (int): how many models the spec names, permutation
          controls included. A model run with several seeds counts once.
        - ``task_kind`` (str): the kind of analysis, as the experiment's task
          decides it, such as ``binary`` (two groups), ``multiclass``,
          ``regression`` or ``clustering``.

        Empty, with these columns and types, when no experiment in the task
        folder is listed.

    Raises
    ------
    ValueError
        If ``task_node`` is not a task folder's name, as a path or a label
        file's name is not; if ``root`` is a cloud location and no
        ``filesystem`` is given.
    FileNotFoundError
        If ``runs/`` in the dataset folder holds no task folder of that
        name, as ``riseup.experiments.task_view`` refuses it.
    NotADirectoryError
        If ``analysis`` in the dataset folder is a file, not a folder.

    See Also
    --------
    - ``riseup.experiments.recorded_task_nodes``: the task folders that
      hold a recorded experiment.
    - ``riseup.experiments.task_view``: every model tried on the question,
      at its best across these experiments.
    - ``riseup.experiments.read_experiment``: one experiment in full, by its
      id.

    Notes
    -----
    An experiment's id is a fingerprint of what it ran, so the rows' order
    says nothing about when each experiment ran: select a row by its
    columns, as the examples do, never by its position.

    Examples
    --------
    The examples use the models demo ``riseup-demo-models``: 60 invented
    people with label files, a split, feature sets and recorded experiments.
    These commands recorded the experiments the examples read, each from an
    example spec file:

    ```bash
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
    ```

    ``group-nested.json`` compares four models of ``group`` under nested
    cross-validation, and ``group-single-split.json`` asks the same question
    under a single split, so the two share a task folder.
    ``lifestyle-clusters.json`` clusters the people, with no label file, and
    chooses nothing.

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> columns = ["protocol", "inner", "selection_data", "chosen", "n_rungs"]
    >>> print(view.sort_values("protocol")[columns].to_string(index=False))
        protocol   inner                 selection_data       chosen  n_rungs
       nested_cv holdout each outer round's select part    hgb_steps        4
    single_split    <NA>                    task_select logreg_steps        3

    The single split names three models: a trivial baseline, a logistic
    regression and its permutation control, whose 20 draws count as one.
    Find the nested cross-validation's id by its protocol, and read what its
    choice was made among:

    >>> analysis_id = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
    >>> nested = view.loc[view["analysis_id"] == analysis_id].iloc[0]
    >>> nested["among"]
    'baseline, logreg_steps, logreg_steps_hr, hgb_steps'
    >>> round(float(nested["score"]), 2)
    0.67

    The clustering is in a task folder of its own, and chose nothing:

    >>> clusters = nodes.loc[nodes["labelling"].isna(), "task_node"].iloc[0]
    >>> described = experiments.experiments_view("riseup-demo-models", clusters)
    >>> described[["protocol", "chosen", "n_rungs", "task_kind"]]
          protocol chosen  n_rungs   task_kind
    0  descriptive   <NA>        2  clustering
    """
    # Reads record.json only (overall_choice, described, units.task_kind). A novelty experiment's choice is one rung
    # across detectors, which its readers label (models.novelty.experiment.ACROSS_DETECTORS).
    _require_task_node(root, task_node, filesystem)
    rows = []
    for analysis_id in results_store.list_experiments(root, filesystem=filesystem):
        record = results_store.read_record(root, analysis_id, filesystem=filesystem)
        if record.get("described") and record_task_node(record) == task_node:
            # Listed, with nothing chosen.
            rows.append({"analysis_id": analysis_id, "protocol": record["spec"]["protocol"], "inner": None,
                         "target": None, "level": None, "selection_data": DESCRIBED_SELECTION,
                         "chosen": None, "score": None, "tied": "", "among": "",
                         "n_rungs": _models_named(record["described"]),
                         "task_kind": (record.get("units") or {}).get("task_kind")})
            continue
        choice = record.get("overall_choice")
        if not choice or record_task_node(record) != task_node:
            continue
        rows.append({"analysis_id": analysis_id, "protocol": record["spec"]["protocol"],
                     "inner": record["spec"].get("inner"), "target": choice["target"]["name"],
                     "level": selection.canonical_level(str(choice["target"]["level"])),
                     "selection_data": choice["selection_data"],
                     "chosen": choice["chosen"], "score": choice["score"], "tied": ", ".join(choice["tied"]),
                     "among": ", ".join(choice["among"]), "n_rungs": len(choice["rungs"]),
                     "task_kind": (record.get("units") or {}).get("task_kind")})
    view = pd.DataFrame(rows, columns=EXPERIMENTS_VIEW_COLUMNS)
    view["score"] = pd.to_numeric(view["score"], errors="raise")
    return view.astype(EXPERIMENTS_VIEW_DTYPES).reset_index(drop=True)
