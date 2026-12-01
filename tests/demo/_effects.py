"""Measure the longitudinal demo root's planted effects from its written tables, and run the route a user takes.

Each measure reads what a user would read: the canonical tables and the
participants file on disk. Group differences are Cohen's d between the groups'
person-level means, with the pooled SD; people with fewer than
:data:`MIN_VALID_DAYS` valid days are left out, and the people without a
heart-rate sensor from the heart-rate measure. Two measures need what no file
holds: W1 the onset days (``DemoRoot.summary["onsets"]``), R1 the severity
course (``longitudinal.episodes``, recomputed from the seed).
"""

from __future__ import annotations

import subprocess
import sys
import typing as t
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from riseup.demo import cohort, episodic, longitudinal
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import participants as participants_table

MIN_VALID_DAYS: int = 28
#: E2's hours: those starting at 02:00 and 03:00, so the two hours 02:00-04:00.
NIGHT_HOURS: tuple[int, ...] = (2, 3)


def cohens_d(case: np.ndarray, control: np.ndarray) -> float:
    """``(mean case - mean control) / pooled SD``."""
    case, control = np.asarray(case, float), np.asarray(control, float)
    n1, n2 = len(case), len(control)
    pooled = np.sqrt(((n1 - 1) * case.var(ddof=1) + (n2 - 1) * control.var(ddof=1)) / (n1 + n2 - 2))
    return float((case.mean() - control.mean()) / pooled)


def read(root: Path) -> dict[str, pd.DataFrame]:
    """The canonical tables and the participants file, one row per person in ``people``."""
    tables = canonical.read_canonical_tables(root, epoch_length_s=longitudinal.EPOCH_LENGTH_S, progress=False)
    participants = participants_table.read_participants(root)
    people = participants.drop_duplicates("participant_id").set_index("participant_id")
    tables["people"] = people
    tables["participants"] = participants
    return tables


def _d_by_group(per_person: pd.Series, people: pd.DataFrame) -> float:
    group = people["group"].astype(str).reindex(per_person.index)
    return cohens_d(per_person[group == "case"].to_numpy(), per_person[group == "control"].to_numpy())


def effects(root: Path, *, seed: int, onsets: t.Mapping[str, int] | None = None) -> dict[str, float]:
    """E1-E4, W1 (the share of cases with an onset whose ratio is at most 0.85, and the median ratio) and R1."""
    tables = read(root)
    daily, epochs, nights, people = tables["daily"], tables["epochs"], tables["intervals"], tables["people"]
    valid = daily[daily["is_valid_day"]]
    n_valid = valid.groupby("participant_id").size()
    kept = n_valid[n_valid >= MIN_VALID_DAYS].index.astype(str)
    out: dict[str, float] = {}

    steps = valid.groupby("participant_id")["steps_total"].mean()
    out["E1"] = _d_by_group(steps[steps.index.isin(kept)], people)

    hours = epochs["timestamp"].dt.hour
    night = epochs[(epochs["wear_flag"].fillna(False)) & hours.isin(NIGHT_HOURS) & epochs["hr_avg"].notna()]
    hr = night.groupby("participant_id")["hr_avg"].mean()
    out["E2"] = _d_by_group(hr[hr.index.isin(kept)], people)

    onset = nights["sleep_onset"]
    clock = (onset - onset.dt.normalize()).dt.total_seconds() / 60.0
    clock = clock.where(clock >= 720.0, clock + 1440.0)  # unwrapped at noon
    spread = clock.groupby(nights["participant_id"]).std(ddof=1)
    out["E3"] = _d_by_group(spread[spread.index.isin(kept)], people)

    tst = nights.groupby("participant_id")["TST"].mean()
    out["E4"] = _d_by_group(tst[tst.index.isin(kept)], people)

    if onsets:
        first = daily.groupby("participant_id")["date"].min()
        ratios = []
        for pid, day in onsets.items():
            mine = daily[(daily["participant_id"] == pid)]
            day_of = ((mine["date"] - first.loc[pid]) / pd.Timedelta(days=1)).astype(int)
            after = mine.loc[day_of.between(day + 14, day + 41) & mine["is_valid_day"], "steps_total"]
            before = mine.loc[day_of.between(day - 56, day - 15) & mine["is_valid_day"], "steps_total"]
            if len(after) and len(before):
                ratios.append(after.mean() / before.mean())
        ratios = np.array(ratios)
        out["W1_share"] = float((ratios <= 0.85).mean()) if len(ratios) else float("nan")
        out["W1_median"] = float(np.median(ratios)) if len(ratios) else float("nan")
        out["W1_n"] = float(len(ratios))

    participants = tables["participants"]
    roster = cohort.draw_people(int(people.shape[0]), seed=seed, id_format="demo-{:03d}")
    full_days = int(participants["visit"].max()) * longitudinal.SESSION_DAYS  # the record: whole sessions
    severity, _ = longitudinal.episodes(roster, seed=seed, n_days=full_days)
    row_of = {pid: k for k, pid in enumerate(roster["participant_id"].astype(str))}
    cases = participants[participants["group"].astype(str) == "case"]
    mean_sev = []
    for pid, visit in zip(cases["participant_id"].astype(str), cases["visit"].astype(int)):
        last = visit * longitudinal.SESSION_DAYS - 1
        mean_sev.append(severity[row_of[pid], last - longitudinal.SCORE_WINDOW_DAYS + 1:last + 1].mean())
    out["R1"] = float(stats.spearmanr(cases["symptom_score"].to_numpy(), np.array(mean_sev)).statistic)
    return out


# --- the route a user takes: feature stores, label files, splits, experiments ----------------------------------

#: The feature stores' settings (two signals at once), as the docs give them for hourly data.
WINDOWING: tuple[str, ...] = (
    "--epoch-length-s", "3600", "--signal-column", "steps,hr_avg", "--window-length", "7", "--window-step-size", "7",
    "--max-gap-days", "1", "--descriptive-gate", "observed", "--hourly-wear-rule", "steps=flag_or_signal,hr_avg=flag",
    "--max-signal-value", "steps=15000,hr_avg=none", "--cosinor-transform", "steps=log1p,hr_avg=raw",
)
UNIT: dict[str, int] = {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}
STORES: tuple[str, ...] = ("features:E3600_L7_S7_steps", "features:E3600_L7_S7_hr_avg")
FOLDS: str = "demo_folds"
HOLDOUT: str = "demo_holdout"


def runner(name: str, *argv: str) -> subprocess.CompletedProcess:
    """``python -m riseup.run.<name> <argv>`` in a fresh interpreter, its output captured."""
    return subprocess.run([sys.executable, "-m", f"riseup.run.{name}", *argv], capture_output=True, text=True,
                          encoding="utf-8", timeout=1800)


def _ok(result: subprocess.CompletedProcess) -> subprocess.CompletedProcess:
    assert result.returncode == 0, (result.args, result.stdout[-3000:], result.stderr[-3000:])
    return result


#: The label files the acceptance makes: each state column, and the score as values.
STATE_LABELS: tuple[str, ...] = ("group", cohort.SUBTYPE_COLUMN, "mood_state")


def prepare(root: Path, *, states: t.Sequence[str] = STATE_LABELS, score: bool = True, holdout: bool = True) -> None:
    """Feature stores, label files (``states``, and the score as values) and the splits (five folds balanced on
    group; with ``holdout``, a fit/select/evaluate split too), each made by its runner."""
    _ok(runner("windowing", "--data-root", str(root), *WINDOWING))
    for column in states:
        _ok(runner("labels", "--data-root", str(root), "--labelling", column, "--column", column, "--mode", "session"))
    if score:
        _ok(runner("labels", "--data-root", str(root), "--labelling", "symptom_score", "--column", "symptom_score",
                   "--mode", "session", "--kind", "value"))
    _ok(runner("split", "--data-root", str(root), "--name", FOLDS, "--n-folds", "5", "--stratify-column", "group"))
    if holdout:
        _ok(runner("split", "--data-root", str(root), "--name", HOLDOUT, "--fractions",
                   "fit=0.6,select=0.2,evaluate=0.2"))


def specs_for(kind: str, *, unit: t.Mapping[str, int] = UNIT, stores: t.Sequence[str] = STORES,
              cluster_stores: t.Sequence[str] | None = None, folds: str = FOLDS) -> tuple[dict, dict, str]:
    """The task and experiment specs of one acceptance experiment, composed as the Study design and Models tabs
    compose them, and the metric read: ``classification`` (``group``, per person, ``logreg`` beside
    ``dummy_prior``), ``mood`` (``mood_state``, per session, ``logreg`` beside ``dummy_prior``), ``regression``
    (``symptom_score``, per session, ``ridge`` beside ``dummy_mean``) or ``clustering`` (``kmeans``, k = 2, per
    person, beside ``dummy_cluster``, read against the subtype through a labelled clustering: the learner reads no
    label). ``unit``, ``stores`` (and the clustering's own ``cluster_stores``, ``stores`` by default) and ``folds``
    are the longitudinal root's unless given."""
    from riseup.experiments import compose

    stores = list(stores)
    if kind in ("classification", "mood"):
        column, classes, positive, level = (
            ("group", {"case": ["case"], "control": ["control"]}, "case", "participant") if kind == "classification"
            else ("mood_state", {"episode": ["episode"], "well": ["well"]}, "episode", "session"))
        task = compose.task_dict(labelling=column, labelling_mode="session", level=level, unit=unit, split=folds,
                                 target_kind="classes", classes=classes, positive_class=positive, representative="all")
        rungs = {"dummy": compose.rung_body("dummy_prior"), "model": compose.rung_body("logreg", sources=stores)}
        return task, compose.experiment_dict(target_kind="classes", protocol="nested_cv", inner="holdout", seed=0,
                                             metric="auroc", rungs=rungs, task=task), "auroc"
    if kind == "regression":
        task = compose.task_dict(labelling="symptom_score", labelling_mode="session", level="session", unit=unit,
                                 split=folds, target_kind="value", representative="all")
        rungs = {"dummy": compose.rung_body("dummy_mean"), "model": compose.rung_body("ridge", sources=stores)}
        return task, compose.experiment_dict(target_kind="value", protocol="nested_cv", inner="holdout", seed=0,
                                             metric="r2", rungs=rungs, task=task), "r2"
    levels = list(cohort.SUBTYPES)
    task = compose.clustering_task_dict(labelling=cohort.SUBTYPE_COLUMN, labelling_mode="session", level="participant",
                                        unit=unit, split=folds, classes={lv: [lv] for lv in levels},
                                        positive_class=levels[0], representative="all")
    rungs = {"dummy": compose.clustering_rung_body("dummy_cluster", values={"n_clusters": [2]}),
             "model": compose.clustering_rung_body("kmeans", sources=list(cluster_stores or stores),
                                                   values={"n_clusters": [2]})}
    return task, compose.clustering_experiment_dict(protocol="nested_cv", inner="holdout", seed=0, metric="ami",
                                                    rungs=rungs, groupings=["group"], labelled=True,
                                                    n_classes=2), "ari"


def experiment(root: Path, kind: str, *, compose_specs: t.Callable[[str], tuple[dict, dict, str]] = specs_for,
               groupings: bool = False) -> dict[str, float]:
    """Write one acceptance experiment's specs (``compose_specs(kind)``: the longitudinal root's by default), run it
    with ``riseup.run.experiment``, and read its metric pooled over the outer rounds' evaluate parts: ``{"dummy":
    ..., "kmeans" | "logreg" | "ridge": ...}``; with ``groupings``, a clustering's agreement with ``group`` too
    (``"model_vs_group"``)."""
    from riseup.experiments import specs

    task, body, metric = compose_specs(kind)
    name = f"demo_{kind}"
    specs.write_specs(root, name, task, body, overwrite=True)
    result = _ok(runner("experiment", "--data-root", str(root), "--experiment",
                        str(specs.spec_path(root, "experiments", name))))
    analysis = [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("analysis ")]
    assert len(analysis) == 1, result.stdout[-2000:]
    table = pd.read_parquet(Path(root) / "analysis" / analysis[0] / "results.parquet")
    rows = table[(table["metric"] == metric) & (table["fold"].astype(str) == "all") & (table["stratum"] == "all")
                 & table["rung"].isin(["dummy", "model"])]
    model = body["rungs"]["model"]["model"]
    out = {("dummy" if rung == "dummy" else model): float(value) for rung, value in zip(rows["rung"], rows["value"])}
    if groupings:
        by_group = table[(table["metric"] == metric) & (table["fold"].astype(str) == "all")
                         & (table["stratum"] == "grouping:group") & (table["rung"] == "model")]
        out["model_vs_group"] = float(by_group["value"].iloc[0])
    return out


# --- the episodic root's route and measures ------------------------------------------------------------------------

#: The episodic root's one-day unit, its three feature sets' descriptive family (the only family a one-day set
#: offers), and the clustering's movement set.
EPISODIC_UNIT: dict[str, int] = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
EPISODIC_STORES: tuple[str, ...] = tuple(f"features:E60_L1_S1_{signal}[descriptive]"
                                         for signal in episodic.FEATURE_SIGNALS)
EPISODIC_CLUSTER_STORES: tuple[str, ...] = ("features:E60_L1_S1_enmo[descriptive]",)
#: The label files the episodic acceptance makes (the score as values beside them).
EPISODIC_STATE_LABELS: tuple[str, ...] = ("group", cohort.SUBTYPE_COLUMN, "mood_state")


def prepare_episodic(root: Path) -> None:
    """The episodic root's feature sets (``episodic.FEATURE_ARGS``), label files and its five folds balanced on
    ``mood_state`` and ``group``, each made by its runner."""
    _ok(runner("windowing", "--data-root", str(root), *episodic.FEATURE_ARGS))
    for column in EPISODIC_STATE_LABELS:
        _ok(runner("labels", "--data-root", str(root), "--labelling", column, "--column", column, "--mode", "session"))
    _ok(runner("labels", "--data-root", str(root), "--labelling", "symptom_score", "--column", "symptom_score",
               "--mode", "session", "--kind", "value"))
    _ok(runner("split", "--data-root", str(root), "--name", FOLDS, "--n-folds", "5", "--stratify-labelling",
               "mood_state", "--stratify-column", "group"))


def episodic_specs_for(kind: str) -> tuple[dict, dict, str]:
    """:func:`specs_for` with the episodic root's unit and sources."""
    return specs_for(kind, unit=EPISODIC_UNIT, stores=EPISODIC_STORES, cluster_stores=EPISODIC_CLUSTER_STORES)


#: The episodic root's acceptance ranges for its planted effects (case against control, person-level means; within
#: a case, an episode visit against the same person's well visits; the score against severity; the visit's leak).
EPISODIC_ACCEPT: dict[str, tuple[float, float]] = {
    "EP1": (-0.85, -0.45), "EP2": (0.45, 0.90), "EP3": (-0.90, -0.45), "EP4": (-0.30, 0.30),
    "W1": (0.0, 0.97), "W2": (2.0, float("inf")), "W3": (0.0, 0.90), "R1": (0.80, 1.0), "V1": (0.0, 0.10),
}


def episodic_planned_nights(*, seed: int, n_participants: int) -> int:
    """How many of the plan's nights lie wholly inside a deployment of ``episodic.build(seed, n_participants=...)``:
    the night rows its ``intervals`` must hold. The people, visits and plan are made as ``build`` makes them; a night
    running past its deployment's end (13:00) is not counted, as it has no row."""
    people = cohort.draw_people(n_participants, seed=seed, id_format=episodic.ID_FORMAT)
    first = episodic.first_visits(people, seed=seed)
    missed = set(longitudinal.quality_cases(people, {}, names=episodic.QUALITY_CASES)["missed_visit"])
    severity, _ = episodic.episodes(people, seed=seed)
    start = episodic.severity_column(0)
    plan = cohort.plan(people, start=first, n_days=episodic.SPAN_DAYS,
                       severity=severity[:, start:start + episodic.SPAN_DAYS], seed=seed)
    span = pd.Timedelta(hours=episodic.SESSION_HOURS)
    count = 0
    for pid, nights in plan.nights.groupby("participant_id"):
        n_visits = episodic.N_VISITS - (1 if str(pid) in missed else 0)
        for day in episodic.visit_days(first[str(pid)], n_visits):
            begin = day + pd.Timedelta(hours=episodic.SESSION_START_HOUR)
            count += int(((nights["sleep_onset"] >= begin) & (nights["wake_time"] <= begin + span)).sum())
    return count


def episodic_effects(root: Path, *, seed: int) -> dict[str, float]:
    """The episodic root's planted effects, read from its written tables (the severity for R1 recomputed from the
    seed): EP1 worn-minute ENMO over the visits' valid days, EP2 worn-minute pulse rate 02:00-04:00, EP3 RMSSD, EP4
    total sleep time, each a Cohen's d of cases against controls; W1-W3 the medians, over the cases holding both
    states, of an episode visit's mean ENMO (ratio), pulse rate (difference) and tonic conductance (ratio) against
    their well visits'; R1 Spearman of the cases' scores with their visits' 14-day mean severity; V1 the share of
    visits in an episode, highest visit less lowest."""
    tables = canonical.read_canonical_tables(root, epoch_length_s=episodic.EPOCH_LENGTH_S, progress=False)
    epochs, nights, daily = tables["epochs"], tables["intervals"], tables["daily"]
    participants = participants_table.read_participants(root)
    people = participants.drop_duplicates("participant_id").set_index("participant_id")
    valid = daily.loc[daily["is_valid_day"], ["participant_id", "date"]]
    worn = epochs[epochs["wear_flag"].fillna(False)]
    day_worn = worn.assign(date=worn["timestamp"].dt.normalize()).merge(valid, on=["participant_id", "date"])
    out: dict[str, float] = {}
    out["EP1"] = _d_by_group(day_worn.groupby("participant_id")["enmo"].mean(), people)
    night = worn[worn["timestamp"].dt.hour.isin(NIGHT_HOURS) & worn["hr_avg"].notna()]
    out["EP2"] = _d_by_group(night.groupby("participant_id")["hr_avg"].mean(), people)
    out["EP3"] = _d_by_group(nights.groupby("participant_id")["prv_rmssd_mean"].mean(), people)
    out["EP4"] = _d_by_group(nights.groupby("participant_id")["TST"].mean(), people)

    visits = day_worn.groupby(["participant_id", "session_id"])[["enmo", "hr_avg", "eda_scl_mean"]].mean()
    visits = visits.reset_index().merge(participants[["participant_id", "session_id", "mood_state"]],
                                        on=["participant_id", "session_id"])
    both = visits.groupby("participant_id")["mood_state"].nunique()
    by_state = visits[visits["participant_id"].isin(both[both == 2].index)].groupby(
        ["participant_id", "mood_state"])[["enmo", "hr_avg", "eda_scl_mean"]].mean().unstack()
    out["W1"] = float((by_state[("enmo", "episode")] / by_state[("enmo", "well")]).median())
    out["W2"] = float((by_state[("hr_avg", "episode")] - by_state[("hr_avg", "well")]).median())
    out["W3"] = float((by_state[("eda_scl_mean", "episode")] / by_state[("eda_scl_mean", "well")]).median())
    out["W_n"] = float(len(by_state))

    roster = cohort.draw_people(int(people.shape[0]), seed=seed, id_format=episodic.ID_FORMAT)
    severity, _ = episodic.episodes(roster, seed=seed)
    row_of = {pid: k for k, pid in enumerate(roster["participant_id"].astype(str))}
    cases = participants[participants["group"].astype(str) == "case"]
    window = longitudinal.SCORE_WINDOW_DAYS
    means = []
    for pid, visit in zip(cases["participant_id"].astype(str), cases["visit"].astype(int)):
        column = episodic.severity_column((visit - 1) * episodic.VISIT_EVERY_DAYS)
        means.append(severity[row_of[pid], column - window + 1:column + 1].mean())
    out["R1"] = float(stats.spearmanr(cases["symptom_score"].to_numpy(), np.array(means)).statistic)
    share = participants.groupby("visit")["mood_state"].apply(lambda s: float((s == "episode").mean()))
    out["V1"] = float(share.max() - share.min())
    return out
