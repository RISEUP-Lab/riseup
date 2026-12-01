"""A small synthetic **episodic** root whose people change state between recording sessions.

What the session level exists for: each invented person wears a device for two
separate sessions, weeks apart, and a span-mode label file gives each session's
days one state -- some people are ``well`` in one session and ``unwell`` in the
other. A task at ``level: "participant"`` is refused there (a person holds two
classes); at ``level: "session"`` each session is scored once. A planted effect
(fewer steps while ``unwell``) lets a table or an array rung find the signal.

With ``nights=True`` the store holds an ``intervals`` table too (:func:`night_rows`): one night
per recorded day, ``unwell`` nights shorter, every :data:`QC_FAILING_EVERY`-th night failing
``night_qc_pass``, pulse-rate variability on every :data:`PRV_EVERY`-th night only, and no
``midpoint`` and no ``prv_sdnn_mean`` anywhere (two columns not available on this root).

With ``occasions=True`` each visit is recorded as **two sessions** back to back
(``ses-1a`` for its first 14 days, ``ses-1b`` for its last 7: a device swapped
mid-visit), and a session-mode label file whose ``occasion_id`` groups them
(:data:`LABELLING_VISITS`) sits beside the span file: ``level: "occasion"``
scores each visit once, ``level: "session"`` twice. The unit
windows are the same either way (3 whole weeks per visit).

Everything is invented: ids ``ep000``..., dates in 2031, no real participant.
Written through the package's own store writer; the split is written as the
split tests write one (``tests/preprocessing/outcomes/test_split_files.write_split``).
The labels are a **span-mode** file whose spans follow the sessions (each
session's days are one span), so a session-level task here is the span-mode
reading; the same question asked of a session-mode file gives exactly these
units (``tests/models/tasks/test_session_labels.py``).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import split_files
from tests.preprocessing.outcomes.test_split_files import write_split

#: The split's name and the label file's stem.
SPLIT = "episodic_v1"
LABELLING = "mood_by_session"

#: The session-mode file with occasions, written with ``occasions=True``.
LABELLING_VISITS = "mood_by_visit"

#: With ``occasions=True``, each visit's two sessions: (suffix, first day offset, days).
VISIT_PARTS = (("a", 0, 14), ("b", 14, 7))

#: Each session's length and the gap between the two, in days.
SESSION_DAYS = 21
GAP_DAYS = 40

#: The task spec this root answers, at session level, read from the span-mode file.
TASK = {
    "task": "trait_supervised",
    "labelling": LABELLING,
    "level": "session",
    "classes": {"unwell": ["unwell"], "well": ["well", "remitted"]},
    "positive_class": "unwell",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": SPLIT,
    "representative": "all",
}


def _states(i: int) -> tuple[str, str]:
    """The two sessions' states, four patterns in turn: well then unwell, unwell then well, well then
    remitted (both ``well`` in :data:`TASK`, a third class in :data:`MULTICLASS_TASK`), unwell twice."""
    return [("well", "unwell"), ("unwell", "well"), ("well", "remitted"), ("unwell", "unwell")][i % 4]


#: The same question with three classes: no positive class, so no balance report.
MULTICLASS_TASK = {**{k: v for k, v in TASK.items() if k != "positive_class"},
                   "classes": {"unwell": ["unwell"], "well": ["well"], "remitted": ["remitted"]}}


#: The same question at level occasion, read from :data:`LABELLING_VISITS` (``occasions=True``).
OCCASION_TASK = {**TASK, "labelling": LABELLING_VISITS, "labelling_mode": "session", "level": "occasion"}


#: With ``nights=True``: every this many nights of a session fails ``night_qc_pass``.
QC_FAILING_EVERY = 7
#: With ``nights=True``: pulse-rate variability is recorded on every this many nights of a session.
PRV_EVERY = 3


def night_rows(pid: str, sessions: list[tuple], rng: np.random.Generator, *, source: str) -> pd.DataFrame:
    """Conformant ``intervals`` rows for ``sessions`` (as :func:`_epochs` takes them): one night per recorded day.

    A night is dated the evening it begins, so a session's last night ends the morning after
    it. ``unwell`` nights are shorter (TST about 380 min against 430). Every
    :data:`QC_FAILING_EVERY`-th night fails QC (``TRUNCATED_DAY_WINDOW``); ``prv_rmssd_mean``
    is recorded on every :data:`PRV_EVERY`-th night; ``midpoint`` and ``prv_sdnn_mean`` on none.
    """
    frames = []
    for session_id, start, state, *days in sessions:
        n = days[0] if days else SESSION_DAYS
        dates = pd.date_range(start, periods=n, freq="D")
        onset = dates + pd.Timedelta(hours=23) + pd.to_timedelta(rng.normal(0.0, 30.0, n).round(), unit="min")
        tst = rng.normal(380.0 if state == "unwell" else 430.0, 25.0, n).round(1)
        waso = rng.normal(40.0, 8.0, n).clip(5.0).round(1)
        index = np.arange(n)
        failing = index % QC_FAILING_EVERY == QC_FAILING_EVERY - 1
        frames.append(pd.DataFrame({
            "participant_id": pid, "session_id": session_id, "night_date": dates, "sleep_onset": onset,
            "wake_time": onset + pd.to_timedelta(tst + waso, unit="min"), "TST": tst, "WASO": waso,
            "sleep_efficiency": (100.0 * tst / (tst + waso)).round(1), "sleep_latency": rng.normal(12.0, 4.0, n).round(1),
            "midpoint": pd.NaT, "coverage_fraction": 1.0, "TST_epoch": np.nan, "WASO_epoch": np.nan,
            "sleep_latency_epoch": np.nan, "sleep_efficiency_epoch": np.nan, "night_qc_pass": ~failing,
            "night_qc_flags": np.where(failing, "TRUNCATED_DAY_WINDOW", ""), "source": source,
            "prv_rmssd_mean": np.where(index % PRV_EVERY == 0, rng.normal(40.0, 8.0, n).round(1), np.nan),
            "prv_rmssd_sd": np.nan, "prv_sdnn_mean": np.nan, "prv_sdnn_sd": np.nan, "prv_n_windows_valid": pd.NA,
            "prv_n_windows_total": pd.NA, "prv_window_length_s": pd.NA,
        }))
    return pd.concat(frames, ignore_index=True)[schema.SLEEP_EPISODE_COLUMNS].astype(schema.SLEEP_EPISODE_DTYPES)


def _epochs(pid: str, sessions: list[tuple], rng: np.random.Generator) -> pd.DataFrame:
    frames = []
    for session_id, start, state, *days in sessions:
        n = (days[0] if days else SESSION_DAYS) * 24
        hours = pd.date_range(start, periods=n, freq="3600s")
        diurnal = np.where((hours.hour >= 8) & (hours.hour < 22), 400.0, 20.0)
        steps = rng.poisson(diurnal * (0.45 if state == "unwell" else 1.0)).astype("float64")
        frames.append(pd.DataFrame({
            "participant_id": pid, "session_id": session_id, "timestamp": hours, "epoch_length_s": 3600,
            "enmo": np.nan, "mad": np.nan, "steps": steps, "hr_avg": rng.normal(68.0, 6.0, n).round(1),
            "temp_avg": np.nan, "eda_scl_mean": np.nan, "eda_valid_fraction": np.nan, "eda_scr_count": np.nan,
            "eda_scr_amplitude_sum": np.nan, "bvp_quality_mean": np.nan, "n_valid_minutes": pd.NA,
            "wear_flag": True, "sleep_stage": pd.NA, "source": "episodic_fixture",
        }))
    return pd.concat(frames, ignore_index=True)


def write_episodic_root(directory: pathlib.Path, *, n_people: int = 24, n_folds: int = 3, seed: int = 0,
                        occasions: bool = False, nights: bool = False) -> pathlib.Path:
    """Write the root and return it: epochs (and the coverage the store derives), labels, a frozen split.

    ``occasions``: each visit recorded as two sessions, and :data:`LABELLING_VISITS` written beside
    the span file (module docstring). ``nights``: an ``intervals`` table too (:func:`night_rows`),
    drawn from its own generator, so the epochs are those of ``nights=False``.
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Episodic fixture", "Acronym": "episodic_fixture", "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    night_rng = np.random.default_rng(seed + 1000)
    epochs, labels, visits, people, intervals = [], [], [], [], []
    for i in range(n_people):
        pid = f"ep{i:03d}"
        first = pd.Timestamp("2031-01-05") + pd.Timedelta(int(rng.integers(0, 10)), "D")
        second = first + pd.Timedelta(SESSION_DAYS + GAP_DAYS, "D")
        states = _states(i)
        sessions = [("ses-1", first, states[0]), ("ses-2", second, states[1])]
        recorded = sessions
        if occasions:
            # Each visit as two sessions back to back; the visit is the occasion.
            recorded = [(f"{name}{suffix}", start + pd.Timedelta(offset, "D"), state, days)
                        for name, start, state in sessions for suffix, offset, days in VISIT_PARTS]
            visits += [{"participant_id": pid, "session_id": name, "occasion_id": f"visit-{name[4]}",
                        "label_state": state} for name, _, state, _ in recorded]
        epochs.append(_epochs(pid, recorded, rng))
        if nights:
            intervals.append(night_rows(pid, recorded, night_rng, source="episodic_fixture"))
        for _, start, state in sessions:
            labels.append({"participant_id": pid, "label_start": start,
                           "label_end": start + pd.Timedelta(SESSION_DAYS - 1, "D"), "label_state": state})
        people.append({"participant_id": pid, "age": float(30 + i % 25), "sex": "F" if i % 2 else "M"})
    table = pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)
    tables = {"epochs": table}
    if nights:
        tables["intervals"] = pd.concat(intervals, ignore_index=True)
    canonical.write_canonical_tables(tables, directory)
    label_dir = directory / "labels"
    label_dir.mkdir()
    rows = pd.DataFrame(labels)
    rows = rows.astype({"participant_id": "string", "label_state": "string",
                        "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"})
    if occasions:
        from riseup.preprocessing.outcomes import labels as label_files

        # Through the package's writer, which catalogues both files.
        label_files.write_label_file(directory, LABELLING, rows, mode="span")
        label_files.write_label_file(directory, LABELLING_VISITS, pd.DataFrame(visits).astype("string"),
                                     mode="session")
    else:
        rows.to_parquet(label_dir / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(people).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    ids = [p["participant_id"] for p in people]
    split = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string"),
        # Deal people round-robin within their pattern of states, so every fold holds every class.
        "task_fold": pd.array([(i // 4) % n_folds for i in range(len(ids))], dtype="Int64"),
        "n_valid_days": pd.array([2 * SESSION_DAYS] * len(ids), dtype="Int64"),
    })
    write_split(directory, split, name=SPLIT)
    assert (directory / split_files.SPLITS_DIRNAME / f"{SPLIT}.parquet").exists()
    return directory


def experiment_spec(tmp_path: pathlib.Path, *, rungs: dict, protocol: str = "nested_cv", task: dict | None = None,
                    metrics: tuple[str, ...] = ("auroc", "auprc", "brier"), threshold_policy=None,
                    name: str = "experiment.json", **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK` (or ``task``), written to ``tmp_path``; ``fields`` override.

    ``nested_cv`` takes ``inner: "holdout"`` unless ``fields`` give an ``inner``."""
    if protocol == "nested_cv" and "inner" not in fields:
        fields["inner"] = "holdout"
    spec = {
        "task": dict(TASK if task is None else task), "protocol": protocol, "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": rungs,
        "selection": {"metric": "auroc", "level": "participant"},
        "metrics": {"report": list(metrics), "threshold_policy": threshold_policy},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0,
        **fields,
    }
    path = tmp_path / name
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    return path
