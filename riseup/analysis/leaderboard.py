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
        says.append(f"the overall choice's expected performance is the procedure's: (b)'s row {OVERALL_RUNG} scores "
                    f"each outer round's evaluate part with the rung chosen in that round; {chosen}'s own pooled "
                    f"row was chosen on parts that are also its evaluation parts ({how}), so it is no estimate of "
                    "what the choice delivers (optimistic in expectation)")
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
    """
    from riseup.analysis.metrics import registry as metric_registry

    task_kind = (record.get("units") or {}).get("task_kind")
    if task_kind is None:
        return None
    try:
        metric = metric_registry.get_metric(str(target), str(task_kind))
    except metric_registry.MetricError:
        return None
    if not metric.needs_threshold:
        return None
    policy = ((record.get("spec") or {}).get("metrics") or {}).get("threshold_policy")
    return None if policy is None else json.dumps(policy, sort_keys=True)


def task_view(root: paths.StorePath, task_node: str, *, filesystem=None) -> pd.DataFrame:
    """The task node's view: every learner's winner across the experiments recorded on one task node.

    Parameters
    ----------
    root : Path or str
        The dataset root.
    task_node : str
        A task node's directory name below ``runs/``
        (``task-<labelling>-<h16>``): one task's data, on one split's people.
    filesystem : pyarrow.fs.FileSystem, optional
        For a bucket root.

    Returns
    -------
    pandas.DataFrame
        :data:`TASK_VIEW_COLUMNS`, one row per (``protocol``, ``inner``,
        ``target``, ``level``, ``threshold_policy``, ``learner``; the policy
        only for a target computed at a threshold, :func:`threshold_policy_of`,
        null otherwise): among the experiments recorded on
        the node whose rounds are its own, the one where the learner scored best
        on the selection data by that target in its direction (``score``,
        what the overall choice compared: ``task_select``'s under
        ``single_split``; under ``nested_cv`` the mean over the outer rounds of
        each round's own chosen setting), the setting it keeps
        (``setting``: under ``nested_cv`` the final round's, null until one is
        recorded) and that setting's own selection score (``setting_score``:
        equal to ``score`` under ``single_split``; under ``nested_cv`` the
        final round's, :func:`_final_setting`, which differs from ``score``
        when the rounds chose other settings), the experiment
        (``analysis_id``) and the rung's name there,
        whether that rung was its experiment's overall choice
        (``chosen_overall``), how many experiments ran the learner under the
        same protocol, target and policy (``n_experiments``), and **how many distinct
        settings the learner has tried on the node in total**
        (``n_settings``, :func:`settings_tried`), every one of which adds to
        the optimism of the best. Within a (protocol, inner, target, level)
        the learners are ranked best first; a permutation control's learner
        (``role`` ``control``) is listed after them and never ranked among
        them, since it models nothing. Scores of two protocols, two
        targets or two threshold policies are never compared. The view displays: each experiment's own
        winner is still its kept model.

    Raises
    ------
    ValueError
        ``task_node`` is not a task node's name.
    FileNotFoundError
        No such node under ``runs/``.

    It reads each record's ``overall_choice`` (``record.json`` only, never a
    results table) and the node's directory listings. A record without an
    overall choice is left out; rescoring it adds one. A
    descriptive experiment chooses nothing: its
    rungs are listed under protocol ``descriptive`` with no target and no score
    (the record's ``described``).
    """
    if not TASK_NODE_PATTERN.fullmatch(str(task_node)):
        raise ValueError(f"{task_node!r} is not a task node's name (task-<labelling>-<16 hex>, a directory under "
                         "runs/)")
    if not paths.exists(paths.join(runs.runs_dir(root), task_node), filesystem):
        raise FileNotFoundError(f"no task node {task_node!r} under {runs.runs_dir(root)}")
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
                "level": choice["target"]["level"],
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
        # The best score in the target's direction; on a tie, the first experiment by id (max keeps the first).
        best = max(scored, key=lambda m: m["score"] if greater else -m["score"]) if scored else members[0]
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


#: What the experiments view says a descriptive experiment chose on.
DESCRIBED_SELECTION: str = "nothing: the descriptive mode chooses nothing"

#: :func:`recorded_task_nodes`' columns.
RECORDED_TASK_NODE_COLUMNS: tuple[str, ...] = ("task_node", "labelling", "split", "n_experiments", "analysis_ids",
                                               "protocols")


def recorded_task_nodes(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """The task nodes experiments are recorded on: what a reader picks before an experiment.

    Read from each experiment record's ``runs`` (``record.json`` only, as
    :func:`task_view` reads them): a node with no recorded experiment is left
    out, since there is nothing on it to read.

    Returns
    -------
    pandas.DataFrame
        ``task_node``, ``labelling`` and ``split`` (the label file and the
        split its task reads, from the record's task spec; ``None`` for none),
        ``n_experiments``, ``analysis_ids`` (a list) and ``protocols`` (each
        protocol its experiments ran under, once, in the order first met),
        sorted by node. Two nodes may share a labelling: what tells them apart
        for a reader is the split, then the protocols.
    """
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
    return pd.DataFrame(rows, columns=list(RECORDED_TASK_NODE_COLUMNS))


def headline(results: pd.DataFrame, *, metric: str, analysis: str = "unmatched") -> tuple[str | None, pd.DataFrame]:
    """Leaderboard (b)'s headline: every rung's pooled result on ``metric``, on each scored subset. **Pure.**

    The rows a reader is shown first: the ``analysis`` reading, the result
    over every fold (``models.schema.FOLD_ALL``), on everyone (stratum
    ``all``) or, for a prevalence-dependent metric reported on the
    representative sample only, on that sample.

    Returns
    -------
    tuple
        The stratum read (``"all"``, ``"representative"``, or ``None`` when
        the results hold neither), and its rows: ``rung``, ``role``,
        ``choice``, ``task_set``, ``value``, ``ci_low``, ``ci_high``,
        ``n_participants``, in the results' order.
    """
    reported = results.loc[((results["analysis"] == analysis) & (results["metric"] == metric)
                            & (results["fold"] == schema.FOLD_ALL)).to_numpy(dtype=bool)]
    stratum = next((s for s in ("all", "representative") if (reported["stratum"] == s).any()), None)
    columns = ["rung", "role", "choice", "task_set", "value", "ci_low", "ci_high", "n_participants"]
    if stratum is None:
        return None, pd.DataFrame(columns=columns)
    return stratum, reported.loc[(reported["stratum"] == stratum).to_numpy(dtype=bool), columns].reset_index(drop=True)


#: The experiments view's columns (:func:`experiments_view`): one row per experiment recorded on a task node.
EXPERIMENTS_VIEW_COLUMNS: list[str] = ["analysis_id", "protocol", "inner", "target", "level", "selection_data",
                                       "chosen", "score", "tied", "among", "n_rungs", "task_kind"]
EXPERIMENTS_VIEW_DTYPES: dict[str, str] = {
    "analysis_id": "string", "protocol": "string", "inner": "string", "target": "string", "level": "string",
    "selection_data": "string", "chosen": "string", "score": "float64", "tied": "string", "among": "string",
    "n_rungs": "int64", "task_kind": "string"}


def experiments_view(root: paths.StorePath, task_node: str, *, filesystem=None) -> pd.DataFrame:
    """The experiments recorded on one task node, each with its overall choice: what the task view gathers.

    :data:`EXPERIMENTS_VIEW_COLUMNS`, one row per experiment (by id): its
    protocol, inner scheme, target and level, what it chose on, the rung it
    chose and that rung's selection score (``task_select``'s, or the mean over
    the outer rounds), the rungs tied with it and those that competed (comma
    lists), how many rungs it ran, and its task kind (the record's
    ``units.task_kind``: a ``novelty`` experiment's choice is one rung across
    detectors, which its readers label, ``models.novelty.experiment.ACROSS_DETECTORS``).
    Records without an overall choice are left out, as in
    :func:`task_view`; a descriptive experiment, which chooses nothing, is listed
    with no target, no choice and no score.
    """
    if not TASK_NODE_PATTERN.fullmatch(str(task_node)):
        raise ValueError(f"{task_node!r} is not a task node's name (task-<labelling>-<16 hex>, a directory under "
                         "runs/)")
    rows = []
    for analysis_id in results_store.list_experiments(root, filesystem=filesystem):
        record = results_store.read_record(root, analysis_id, filesystem=filesystem)
        if record.get("described") and record_task_node(record) == task_node:
            # Listed, with nothing chosen.
            rows.append({"analysis_id": analysis_id, "protocol": record["spec"]["protocol"], "inner": None,
                         "target": None, "level": None, "selection_data": DESCRIBED_SELECTION,
                         "chosen": None, "score": None, "tied": "", "among": "", "n_rungs": len(record["described"]),
                         "task_kind": (record.get("units") or {}).get("task_kind")})
            continue
        choice = record.get("overall_choice")
        if not choice or record_task_node(record) != task_node:
            continue
        rows.append({"analysis_id": analysis_id, "protocol": record["spec"]["protocol"],
                     "inner": record["spec"].get("inner"), "target": choice["target"]["name"],
                     "level": choice["target"]["level"], "selection_data": choice["selection_data"],
                     "chosen": choice["chosen"], "score": choice["score"], "tied": ", ".join(choice["tied"]),
                     "among": ", ".join(choice["among"]), "n_rungs": len(choice["rungs"]),
                     "task_kind": (record.get("units") or {}).get("task_kind")})
    view = pd.DataFrame(rows, columns=EXPERIMENTS_VIEW_COLUMNS)
    view["score"] = pd.to_numeric(view["score"], errors="raise")
    return view.astype(EXPERIMENTS_VIEW_DTYPES).reset_index(drop=True)
