"""A synthetic dataset root for a cohort this project has never seen.

**Why this exists.** A view model reasoned from the few roots that happen to
sit on a developer's disk is reasoned from a small and biased sample. A
capability report written against them would pass every test here and mislead
the first researcher who pointed the app at their own directory.

So this module writes a **plausible root we have never seen**, and the view
models are tested against it. The roots on a developer's disk become a
regression suite rather than the specification. The argument is the one made
about adapters: an intention not to overfit does not survive many cohorts, and
a check on the output does.

Chosen to match nothing a guess would expect:

- 16 participant columns (the 15 declared below plus one all-null column,
  because a column that exists and tells a reader nothing is the normal case,
  not an edge one)
- German column names, so nothing can be matched by a name we would guess
- a free-text clinical column called ``aufnahme_notiz``, which no denylist
  built from known roots would contain
- **no accelerometer**: ``hr_avg`` and ``temp_avg`` carry values while
  ``enmo``, ``mad`` and ``steps`` are all-null throughout
- optional variants for the states a real root cannot show on demand: no
  participants file at all, identifiers outside the permitted charset, an
  undeclared deployment regime, and a mid-rebuild (stale) store

Pure apart from the writing it is asked to do, and seeded, so a failure here
is reproducible without any data access.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

#: The invented cohort's acronym. Nothing in the package may branch on it.
ACRONYM: str = "nordklinik"

#: 14 participant columns besides the id, in German. The point is that no rule
#: keyed on a name we have seen can find anything here.
PARTICIPANT_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "kohorte",
    "alter_jahre",
    "geschlecht",
    "studienarm",
    "bmi_klasse",
    "rauchstatus",
    "medikation_aktuell",
    "hads_gesamt",
    "aufnahme_notiz",
    "medikamente",
    "geraet_typ",
    "tragestelle",
    "studienabbruch",
    "letzter_kontakt",
)

#: The free-text column, named nothing a denylist would hold.
FREE_TEXT_COLUMN: str = "aufnahme_notiz"

#: Free text that does not look like it: short drug names on almost every row
#: and one paragraph on the last. The shape a medication column can have, and
#: the one a rule about long, mostly-distinct values lets through.
MOSTLY_SHORT_FREE_TEXT_COLUMN: str = "medikamente"

#: Channels this cohort measures. Its device has no accelerometer, so the
#: three movement channels are null throughout here.
POPULATED_CHANNELS: tuple[str, ...] = ("hr_avg", "temp_avg")
UNPOPULATED_CHANNELS: tuple[str, ...] = ("enmo", "mad", "steps")


def participant_ids(n: int, *, illegal: bool = False) -> list[str]:
    """``["NK-01", ...]``, or ids that fail the permitted charset.

    The illegal variant is what a real stranger's spreadsheet produces: a
    space, a slash and an accented character, each of which would land in a
    filename or a path segment.
    """
    ids = [f"NK-{i + 1:02d}" for i in range(n)]
    if illegal:
        ids[0] = "NK 01"  # a space
        if n > 1:
            ids[1] = "NK/02"  # a path separator
        if n > 2:
            ids[2] = "NKÖ3"  # outside [A-Za-z0-9._-]
    return ids


def make_participants(
    ids: list[str], *, seed: int = 17, n_visits: int = 1
) -> pd.DataFrame:
    """A participants file with 15 declared columns plus one all-null.

    ``n_visits > 1`` makes it genuinely *long* -- several rows per participant,
    which is the shape a study with repeated visits has, and which anything reducing to
    one row per person has to handle. A long file **must** carry ``session_id``
    (or ``timestamp``): those are what extend the uniqueness key, and without
    one a repeated ``participant_id`` is a duplicate key rather than a second
    visit. So the column appears exactly when it is needed, which is also the
    honest shape -- a single-visit study has no session to name.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for visit in range(n_visits):
        rows.append(
            pd.DataFrame(
                {
                    "participant_id": ids,
                    **(
                        {"session_id": [f"visit-{visit + 1:02d}"] * len(ids)}
                        if n_visits > 1
                        else {}
                    ),
                    # Two arms and three cohorts: these genuinely partition.
                    "kohorte": rng.choice(["nord", "sued", "mitte"], size=len(ids)),
                    "alter_jahre": rng.integers(19, 71, size=len(ids)),
                    "geschlecht": rng.choice(["w", "m", "d"], size=len(ids)),
                    "studienarm": rng.choice(["kontrolle", "intervention"], size=len(ids)),
                    "bmi_klasse": rng.choice(["unter", "normal", "ueber"], size=len(ids)),
                    # Constant: the profiler should call this uninformative.
                    "rauchstatus": ["unbekannt"] * len(ids),
                    "medikation_aktuell": rng.choice([True, False], size=len(ids)),
                    "hads_gesamt": rng.integers(0, 43, size=len(ids)).astype(float),
                    # Free text, one distinct value per row: the disclosure-
                    # critical column, and its name is the whole point.
                    FREE_TEXT_COLUMN: [
                        f"Aufnahme {i}: Teilnehmer berichtet ueber Schlafstoerungen."
                        for i in range(len(ids))
                    ],
                    MOSTLY_SHORT_FREE_TEXT_COLUMN: [
                        *rng.choice(["sertralin", "lithium", "keine"], size=len(ids) - 1),
                        "Seit Januar abgesetzt wegen Nebenwirkungen, jetzt nur bei Bedarf.",
                    ],
                    "geraet_typ": rng.choice(["brustgurt-a", "brustgurt-b"], size=len(ids)),
                    "tragestelle": ["brust"] * len(ids),
                    "studienabbruch": rng.choice([True, False], size=len(ids)),
                    "letzter_kontakt": pd.to_datetime("2026-03-01")
                    + pd.to_timedelta(rng.integers(0, 40, size=len(ids)), unit="D"),
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True)
    frame["participant_id"] = frame["participant_id"].astype(schema.ID_DTYPE)
    # All-null throughout: a column that exists and tells a reader nothing.
    frame["serum_marker"] = pd.Series([pd.NA] * len(frame), dtype="Float64")
    return frame


def make_epochs(
    ids: list[str], *, n_days: int = 3, epoch_length_s: int = 60, seed: int = 17
) -> pd.DataFrame:
    """Conformant ``epochs`` for a device with no accelerometer."""
    rng = np.random.default_rng(seed + 1)
    per_day = 86_400 // epoch_length_s
    n = per_day * n_days
    frames = []
    for pid in ids:
        frames.append(
            pd.DataFrame(
                {
                    "participant_id": [pid] * n,
                    "session_id": ["ses-01"] * n,
                    "timestamp": pd.date_range(
                        "2026-03-02", periods=n, freq=f"{epoch_length_s}s"
                    ),
                    "epoch_length_s": [epoch_length_s] * n,
                    "enmo": [float("nan")] * n,
                    "mad": [float("nan")] * n,
                    "steps": [float("nan")] * n,
                    "hr_avg": rng.normal(66.0, 7.0, size=n).round(1),
                    "temp_avg": rng.normal(33.5, 0.6, size=n).round(2),
                    "eda_scl_mean": [float("nan")] * n,
                    "eda_valid_fraction": [float("nan")] * n,
                    "eda_scr_count": [float("nan")] * n,
                    "eda_scr_amplitude_sum": [float("nan")] * n,
                    "bvp_quality_mean": [float("nan")] * n,
                    "n_valid_minutes": [pd.NA] * n,
                    "wear_flag": [True] * n,
                    "sleep_stage": [pd.NA] * n,
                    "source": [f"{ACRONYM}_vendor"] * n,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).astype(schema.EPOCH_DTYPES)


def make_intervals(ids: list[str], *, n_nights: int = 2, seed: int = 17) -> pd.DataFrame:
    """Conformant ``intervals``. No PRV: this device ships no PPG waveform."""
    rng = np.random.default_rng(seed + 2)
    frames = []
    for pid in ids:
        n = n_nights
        onset = pd.date_range("2026-03-02 23:00", periods=n, freq="D")
        frames.append(
            pd.DataFrame(
                {
                    "participant_id": [pid] * n,
                    "session_id": ["ses-01"] * n,
                    "night_date": pd.date_range("2026-03-02", periods=n, freq="D"),
                    "sleep_onset": onset,
                    "wake_time": onset + pd.to_timedelta(7, unit="h"),
                    "TST": rng.normal(410, 25, size=n).round(1),
                    "WASO": rng.normal(35, 8, size=n).round(1),
                    "sleep_efficiency": rng.normal(88, 4, size=n).round(1),
                    "sleep_latency": [float("nan")] * n,
                    "midpoint": onset + pd.to_timedelta(210, unit="m"),
                    "coverage_fraction": [1.0] * n,
                    "TST_epoch": [float("nan")] * n,
                    "WASO_epoch": [float("nan")] * n,
                    "sleep_latency_epoch": [float("nan")] * n,
                    "sleep_efficiency_epoch": [float("nan")] * n,
                    "night_qc_pass": [True] * n,
                    "night_qc_flags": [""] * n,
                    "source": [f"{ACRONYM}_vendor"] * n,
                    "prv_rmssd_mean": [float("nan")] * n,
                    "prv_rmssd_sd": [float("nan")] * n,
                    "prv_sdnn_mean": [float("nan")] * n,
                    "prv_sdnn_sd": [float("nan")] * n,
                    "prv_n_windows_valid": [pd.NA] * n,
                    "prv_n_windows_total": [pd.NA] * n,
                    "prv_window_length_s": [pd.NA] * n,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).astype(schema.SLEEP_EPISODE_DTYPES)


def make_daily(ids: list[str], *, n_days: int = 3, seed: int = 17) -> pd.DataFrame:
    """Conformant ``daily``. ``steps_total`` is null: nothing counts steps here."""
    rng = np.random.default_rng(seed + 3)
    frames = []
    for pid in ids:
        n = n_days
        frames.append(
            pd.DataFrame(
                {
                    "participant_id": [pid] * n,
                    "session_id": ["ses-01"] * n,
                    "date": pd.date_range("2026-03-02", periods=n, freq="D"),
                    "steps_total": [float("nan")] * n,
                    "wear_minutes": rng.normal(1350, 40, size=n).round(1),
                    "resting_hr": rng.normal(57, 4, size=n).round(1),
                    "n_valid_hours": [22] * n,
                    "is_valid_day": [True] * n,
                    "min_wear_fraction_per_hour": [0.5] * n,
                    "min_valid_hours_per_day": [16] * n,
                    "source": [f"{ACRONYM}_vendor"] * n,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).astype(schema.DAILY_DTYPES)


def make_tables(
    ids: list[str], *, n_days: int = 3, epoch_length_s: int = 60, seed: int = 17
) -> dict[str, pd.DataFrame]:
    """The three produced canonical tables. ``participants`` is supplied, not produced."""
    return {
        "epochs": make_epochs(
            ids, n_days=n_days, epoch_length_s=epoch_length_s, seed=seed
        ),
        "intervals": make_intervals(ids, seed=seed),
        "daily": make_daily(ids, n_days=n_days, seed=seed),
    }


def write_root(
    directory: pathlib.Path,
    *,
    n_participants: int = 6,
    n_days: int = 3,
    epoch_length_s: int = 60,
    tabular_format: str = "parquet",
    declare_regime: bool = False,
    with_participants: bool = True,
    with_dictionary: bool = False,
    illegal_ids: bool = False,
    n_visits: int = 1,
    with_store: bool = True,
    stale: bool = False,
    extra_entries: tuple[str, ...] = (),
    seed: int = 17,
) -> pathlib.Path:
    """Write the stranger root and return its path.

    Parameters
    ----------
    directory : pathlib.Path
        Where to write. Created if absent.
    declare_regime : bool, optional
        Write a ``DeploymentRegime``. Default **False** -- undeclared is a
        legitimate state, and a root whose protocol nobody has observed is the
        case the form has to leave room for.
    with_participants : bool, optional
        Write the supplied participants file at all. Default True; ``False``
        is the state a brand-new user's directory is in, and exploration must
        still work there.
    illegal_ids : bool, optional
        Use identifiers outside ``[A-Za-z0-9._-]``. These are written into the
        **participants file only** -- the canonical gates would refuse them,
        which is the point: the supplied file is the one a stranger hands over
        unvalidated.
    stale : bool, optional
        Leave the store mid-rebuild: the finished single files beside unmarked
        shard directories, so a read returns the previous build.
    extra_entries : tuple of str, optional
        Root-level names to create, for the "reported rather than ignored"
        path. A name ending in ``/`` is created as a directory.

    Returns
    -------
    pathlib.Path
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    description = {
        "Name": "Nordklinik Wearable Study",
        "Acronym": ACRONYM,
        "RISEUPVersion": "0.1.0",
        "License": "CC-BY-4.0",
        "TabularFileFormat": tabular_format,
        "Authors": ["A. Beispiel"],
    }
    if declare_regime:
        description["DeploymentRegime"] = "episodic"
    (directory / "dataset_description.json").write_text(json.dumps(description, indent=2), encoding="utf-8", newline="\n")

    store_ids = participant_ids(n_participants)
    if with_participants:
        supplied = make_participants(
            participant_ids(n_participants, illegal=illegal_ids),
            seed=seed,
            n_visits=n_visits,
        )
        supplied.to_parquet(directory / "participants.parquet", index=False)
    if with_dictionary:
        (directory / "participants.json").write_text(
            json.dumps({c: {"Description": ""} for c in PARTICIPANT_COLUMNS}, indent=2), encoding="utf-8", newline="\n"
        )

    if with_store:
        tables = make_tables(
            store_ids, n_days=n_days, epoch_length_s=epoch_length_s, seed=seed
        )
        canonical.write_canonical_tables(tables, directory)
        if stale:
            _leave_mid_rebuild(directory, tables, epoch_length_s=epoch_length_s)

    for name in extra_entries:
        target = directory / name.rstrip("/")
        if name.endswith("/"):
            target.mkdir(exist_ok=True)
        else:
            target.write_text("", encoding="utf-8", newline="\n")

    return directory


def _leave_mid_rebuild(
    directory: pathlib.Path,
    tables: dict[str, pd.DataFrame],
    *,
    epoch_length_s: int,
) -> None:
    """Write shards and never finalise them, beside the existing single files.

    What shards written over a finished table and interrupted leave (a build
    begun without ``--overwrite`` over a finished store, or a rebuild by a
    version of RISE UP whose ``--overwrite`` kept the single files): the
    previous build's single file still readable, the new shards unmarked.
    Reproduced here rather
    than borrowed from a live root, because a live root's state changes the
    moment its run finishes.
    """
    plan = canonical.plan_shards(
        tables["epochs"]["participant_id"], persons_per_shard=2
    )
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        batch = {
            name: frame[frame["participant_id"].isin(members)]
            for name, frame in tables.items()
        }
        canonical.write_canonical_shard(
            batch, directory, shard_idx=shard_idx, shard_index=plan
        )


# --- a recording with every shape the recording views must draw honestly ------

#: The participant of :func:`write_recording_root` whose record has every
#: awkward shape at once.
RECORDING_ID: str = "NK-01"


def make_recording_epochs(*, epoch_length_s: int = 3600) -> pd.DataFrame:
    """One participant, two deployments, and every state a view can mistake.

    - ``ses-01`` starts at **14:00** on 2026-03-02 (a partial first day) and
      runs to the end of 2026-03-04;
    - a **66-day** gap, then ``ses-02`` covers 2026-05-10 and 2026-05-11;
    - inside ``ses-01``, 2026-03-03 06:00-09:00 is **not worn** and
      2026-03-03 12:00-18:00 is **not known** (``<NA>``), and the epochs of
      2026-03-04 10:00-12:00 are **missing** altogether;
    - ``hr_avg`` and ``temp_avg`` carry values; ``enmo`` is all-null, as on
      every root of this invented cohort.
    """
    step = pd.Timedelta(epoch_length_s, unit="s")
    first = pd.date_range("2026-03-02 14:00", "2026-03-04 23:59", freq=step)
    first = first[~((first >= "2026-03-04 10:00") & (first < "2026-03-04 12:00"))]
    second = pd.date_range("2026-05-10 00:00", "2026-05-11 23:59", freq=step)
    stamps = first.append(second)
    n = len(stamps)
    rng = np.random.default_rng(5)
    wear = pd.array([True] * n, dtype="boolean")
    wear[(stamps >= "2026-03-03 06:00") & (stamps < "2026-03-03 09:00")] = False
    wear[(stamps >= "2026-03-03 12:00") & (stamps < "2026-03-03 18:00")] = pd.NA
    frame = pd.DataFrame(
        {
            "participant_id": [RECORDING_ID] * n,
            "session_id": ["ses-01" if t < pd.Timestamp("2026-04-01") else "ses-02" for t in stamps],
            "timestamp": stamps,
            "epoch_length_s": [epoch_length_s] * n,
            "enmo": [float("nan")] * n,
            "mad": [float("nan")] * n,
            "steps": [float("nan")] * n,
            "hr_avg": rng.normal(66.0, 7.0, size=n).round(1),
            "temp_avg": rng.normal(33.5, 0.6, size=n).round(2),
            "eda_scl_mean": [float("nan")] * n,
            "eda_valid_fraction": [float("nan")] * n,
            "eda_scr_count": [float("nan")] * n,
            "eda_scr_amplitude_sum": [float("nan")] * n,
            "bvp_quality_mean": [float("nan")] * n,
            "n_valid_minutes": [pd.NA] * n,
            "wear_flag": wear,
            "sleep_stage": [pd.NA] * n,
            "source": [f"{ACRONYM}_vendor"] * n,
        }
    )
    return frame.astype(schema.EPOCH_DTYPES)


def write_recording_root(
    directory: pathlib.Path, *, declare_regime: bool = True, epoch_length_s: int = 3600
) -> pathlib.Path:
    """The stranger root, with :data:`RECORDING_ID` replaced by the awkward record.

    Its participants file carries label spans for that participant: ``stabil``
    for 2026-03-02 to 2026-03-03, ``episode`` for 2026-03-04 to 2026-05-11 --
    German-flavoured state names nobody would hardcode.
    """
    directory = write_root(
        directory, declare_regime=declare_regime, epoch_length_s=epoch_length_s,
        with_store=False,
    )
    others = participant_ids(6)[1:]
    tables = make_tables(others, epoch_length_s=epoch_length_s)
    tables["epochs"] = pd.concat(
        [make_recording_epochs(epoch_length_s=epoch_length_s), tables["epochs"]],
        ignore_index=True,
    )
    mine = make_intervals([RECORDING_ID])
    tables["intervals"] = pd.concat([mine, tables["intervals"]], ignore_index=True)
    mine_daily = make_daily([RECORDING_ID])
    mine_daily.loc[1, "is_valid_day"] = False
    tables["daily"] = pd.concat([mine_daily, tables["daily"]], ignore_index=True)
    canonical.write_canonical_tables(tables, directory)

    supplied = pd.read_parquet(directory / "participants.parquet")
    labels = pd.DataFrame(
        {
            "participant_id": pd.array([RECORDING_ID] * 2, dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime(["2026-03-02", "2026-03-04"]),
            "label_end": pd.to_datetime(["2026-03-03", "2026-05-11"]),
            "label_state": pd.array(["stabil", "episode"], dtype=schema.ID_DTYPE),
        }
    )
    pd.concat([supplied, labels], ignore_index=True).to_parquet(
        directory / "participants.parquet", index=False
    )
    return directory


# --- a feature set and a QC record for the recording views ----------------------

#: The slug of the fixture's feature set.
FEATURE_SLUG: str = "E3600_L2_S1_hr_avg"
#: The slug of a set too short to ask the rhythm question at all.
NOT_APPLICABLE_SLUG: str = "E3600_L1_S1_hr_avg"


def _feature_tables(windows: list[tuple[str, str, str]], *, length: int) -> dict[str, pd.DataFrame]:
    """``(session_id, window_start, qc_fail_reasons)`` -> both feature tables for RECORDING_ID."""
    from riseup.preprocessing.windowing import classical

    rhythm_nan = set(classical._NAN_CIRCADIAN_FEATURES)
    feats, qcs = [], []
    for i, (session, start, reasons) in enumerate(windows):
        start = pd.Timestamp(start)
        codes = {c for c in reasons.split(",") if c}
        computable = not (codes & {classical.QC_REASON_INSUFFICIENT_VALID_DAYS,
                                   classical.QC_REASON_INSUFFICIENT_PROFILE_BINS,
                                   classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE})
        row = {
            "participant_id": RECORDING_ID, "session_id": session,
            "window_start": start, "window_end": start + pd.Timedelta(days=length),
            "coverage_fraction": 0.9, "source": f"{ACRONYM}_vendor", "cosinor_transform": "raw",
        }
        for c in schema.WINDOWED_FEATURE_COLUMNS:
            if c not in row:
                row[c] = (float("nan") if c in rhythm_nan and not computable
                          else 0.4 + 0.01 * i)
        feats.append(row)
        qcs.append({
            "participant_id": RECORDING_ID, "session_id": session,
            "window_start": row["window_start"], "window_end": row["window_end"],
            "length_days": length, "step_size_days": 1, "min_wear_fraction_per_hour": 0.5,
            "min_valid_hours_per_day": 16, "min_valid_days_per_window": 2,
            "min_populated_profile_bins": 16, "n_hours_total": 24 * length,
            "n_valid_hours": 20 * length, "valid_hours_fraction": 0.8, "n_days_total": length,
            "n_valid_days": length, "n_populated_profile_bins": 24, "n_epochs_implausible": 0,
            "timezone": pd.NA, "n_dst_transition_days": int("DST_TRANSITION" in codes),
            "dst_affected": "DST_TRANSITION" in codes, "qc_pass": not codes,
            "qc_fail_reasons": reasons, "source": f"{ACRONYM}_vendor",
        })
    return {
        "windowed_features": pd.DataFrame(feats, columns=schema.WINDOWED_FEATURE_COLUMNS)
        .astype(schema.WINDOWED_FEATURE_DTYPES),
        "window_qc": pd.DataFrame(qcs, columns=schema.WINDOW_QC_COLUMNS)
        .astype(schema.WINDOW_QC_DTYPES),
    }


def write_feature_sets(directory: pathlib.Path) -> pathlib.Path:
    """Two finished feature sets for :data:`RECORDING_ID` on a :func:`write_recording_root`.

    :data:`FEATURE_SLUG` (2-day windows, rhythm asked): in ``ses-01`` a
    passing window, one with two measured reasons, one with a clock change;
    in ``ses-02`` one passing window. :data:`NOT_APPLICABLE_SLUG` (1-day
    windows): every window ``CIRCADIAN_NOT_APPLICABLE``.
    """
    from riseup.preprocessing.io import features as features_io
    from riseup.preprocessing.windowing import classical

    plan = canonical.plan_shards([RECORDING_ID], persons_per_shard=1)
    for slug, length, windows in (
        (FEATURE_SLUG, 2, [
            ("ses-01", "2026-03-02", ""),
            ("ses-01", "2026-03-03", ",".join([classical.QC_REASON_INSUFFICIENT_VALID_DAYS,
                                               classical.QC_REASON_INSUFFICIENT_PROFILE_BINS])),
            ("ses-01", "2026-03-04", classical.QC_REASON_DST_TRANSITION),
            ("ses-02", "2026-05-10", ""),
        ]),
        (NOT_APPLICABLE_SLUG, 1, [
            ("ses-01", d, classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE)
            for d in ("2026-03-02", "2026-03-03", "2026-03-04")
        ]),
    ):
        config = features_io.store_config(
            epoch_length_s=3600, length=length, step_size=1, signal_column="hr_avg",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16,
            min_valid_days_per_window=2, min_populated_profile_bins=16,
            cosinor_transform="raw", max_gap_days=1, descriptive_gate="observed",
            hourly_wear_rule="flag", max_signal_value=None,
        )
        features_io.write_feature_shard(
            _feature_tables(windows, length=length), directory, slug=slug, shard_idx=0,
            shard_index=plan, config=config,
        )
        features_io.finalize_feature_store(directory, slug, plan)
    return directory


#: A QC record of the raw-sensor shape, with one key no runner writes. Its
#: ``days.n_days`` is deliberately absurd, so a headline that read it would show.
QC_RECORD: dict = {
    "participant_id": RECORDING_ID,
    "subject_id": RECORDING_ID,
    "dataset": ACRONYM,
    "raw_signal_qc": {"calibrated": False, "frac_accel_axis_saturated": 6.7e-07,
                      "accel_rails_g": [-8.0, 7.99609375], "accel_range_g": 8.0, "wear_fraction_recorded": 0.9},
    "time_axis": "recorded",
    "fs": 25.0,
    "wear_method": "vendor",
    "timezone": "Europe/Berlin",
    "single_timezone_assumed": True,
    "resampling": {"backend": "none"},
    "n_sessions": 2,
    "n_sessions_calibrated": 1,
    "n_sessions_calibrated_above_target": 0,
    "n_sessions_without_night": 0,
    "sessions": [{"session_id": "ses-01", "n_samples": 10, "fs": 25.0}],
    "sleep_nights": {"n_nights": 2, "n_nights_qc_fail": 1,
                     "night_qc_flag_counts": {"TSO_TOO_SHORT": 1},
                     "bounds": {"min_tso_duration_min": 240.0, "max_tso_duration_min": 600.0,
                                "min_night_coverage_fraction": 0.6,
                                "sleep_efficiency_bounds": [0.0, 100.0]}},
    "days": {"n_days": 999, "n_valid_days": 2},
    "modalities": {"eda": {"valid_fraction": 0.5, "break_seconds": 3600.0,
                           "parameters": {"scr_amplitude_min_us": 0.05}}},
    "nordklinik_extra": {"pruefung": 3},
}


def write_qc_record(directory: pathlib.Path, record: dict | None = None) -> pathlib.Path:
    """Write :data:`QC_RECORD` (or ``record``) as :data:`RECORDING_ID`'s QC record."""
    path = canonical.qc_path(directory, RECORDING_ID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record if record is not None else QC_RECORD), encoding="utf-8", newline="\n")
    return path


# --- an outcome layer: per-visit states for the task layer ----------------------------------------

#: The outcome root's coded column in the participants file: one code per visit, a float as a
#: spreadsheet stores it (``2.0``), missing where the assessment was not done.
CODE_COLUMN: str = "befund"
#: The study's own visit code, one per participants row. One visit spans two sessions.
VISIT_COLUMN: str = "besuch"
#: The session-mode label file the outcome root writes from :data:`CODE_COLUMN`.
OUTCOME_LABELLING: str = "befund_besuch"
#: The codes, as canonical text: ``1`` stable, ``2`` depressive, ``3`` manic, ``9`` unknown (no
#: class of any task below holds it).
CODE_STABLE, CODE_DEPRESSIVE, CODE_MANIC, CODE_UNKNOWN = "1", "2", "3", "9"
#: Recording sessions per participant, and their length and spacing in days.
OUTCOME_SESSIONS: tuple[str, ...] = ("ses-01", "ses-02", "ses-03")
OUTCOME_SESSION_DAYS: int = 2
OUTCOME_GAP_DAYS: int = 30
#: The participant whose second visit spans two recording sessions (``ses-02`` and ``ses-03``).
SPANNING_VISIT_ID: str = "NK-01"

#: Per-visit codes, cycled over participants: people change state between visits; ``None`` is a
#: missing assessment (no label row); ``9`` is a code no class holds.
_CODE_PATTERNS: tuple[tuple[float | None, ...], ...] = (
    (1.0, 2.0, 1.0),
    (2.0, 1.0, 3.0),
    (3.0, 1.0, 2.0),
    (1.0, 3.0, None),
    (2.0, 9.0, 1.0),
    (1.0, 1.0, 2.0),
)


def outcome_codes(n_participants: int) -> pd.DataFrame:
    """``participant_id``, ``session_id``, ``besuch``, ``befund``: the study's per-session codes.

    :data:`SPANNING_VISIT_ID`'s ``ses-03`` belongs to the visit of its ``ses-02`` (one visit,
    two recording sessions, one assessment), so both rows carry that visit's code and state.
    """
    rows = []
    for i, pid in enumerate(participant_ids(n_participants)):
        pattern = _CODE_PATTERNS[i % len(_CODE_PATTERNS)]
        for k, session in enumerate(OUTCOME_SESSIONS):
            visit, code = f"B{k + 1}", pattern[k]
            if pid == SPANNING_VISIT_ID and k == 2:
                visit, code = "B2", pattern[1]
            rows.append({"participant_id": pid, "session_id": session, VISIT_COLUMN: visit,
                         CODE_COLUMN: np.nan if code is None else code})
    return pd.DataFrame(rows).astype({"participant_id": schema.ID_DTYPE, "session_id": schema.ID_DTYPE,
                                      VISIT_COLUMN: "string", CODE_COLUMN: "float64"})


def outcome_label_rows(codes: pd.DataFrame) -> pd.DataFrame:
    """The study's converter: a session-mode label file from :data:`CODE_COLUMN`.

    Codes become canonical text (``"2"``, never ``"2.0"``); a missing assessment gives no row
    (a missing label is no row, never a state). The study's visit code :data:`VISIT_COLUMN` is
    each session's ``occasion_id``, so :data:`SPANNING_VISIT_ID`'s visit held as
    two sessions is one occasion.
    """
    kept = codes[codes[CODE_COLUMN].notna()]
    return pd.DataFrame({
        "participant_id": kept["participant_id"].astype(schema.ID_DTYPE),
        "session_id": kept["session_id"].astype(schema.ID_DTYPE),
        "occasion_id": kept[VISIT_COLUMN].astype(schema.ID_DTYPE),
        "label_state": kept[CODE_COLUMN].astype(int).astype(str).astype(schema.ID_DTYPE),
    }).reset_index(drop=True)


def make_outcome_epochs(ids: list[str], *, seed: int = 17) -> pd.DataFrame:
    """One-minute epochs over :data:`OUTCOME_SESSIONS` per participant, no accelerometer."""
    rng = np.random.default_rng(seed + 4)
    per_session = OUTCOME_SESSION_DAYS * 1440
    frames = []
    for i, pid in enumerate(ids):
        first = pd.Timestamp("2026-03-02") + pd.Timedelta(i % 5, "D")
        for k, session in enumerate(OUTCOME_SESSIONS):
            start = first + pd.Timedelta(k * (OUTCOME_SESSION_DAYS + OUTCOME_GAP_DAYS), "D")
            frames.append(pd.DataFrame({
                "participant_id": pid, "session_id": session,
                "timestamp": pd.date_range(start, periods=per_session, freq="60s"),
                "epoch_length_s": 60, "enmo": np.nan, "mad": np.nan, "steps": np.nan,
                "hr_avg": rng.normal(66.0, 7.0, size=per_session).round(1),
                "temp_avg": rng.normal(33.5, 0.6, size=per_session).round(2),
                "eda_scl_mean": np.nan, "eda_valid_fraction": np.nan, "eda_scr_count": np.nan,
                "eda_scr_amplitude_sum": np.nan, "bvp_quality_mean": np.nan, "n_valid_minutes": pd.NA,
                "wear_flag": True, "sleep_stage": pd.NA, "source": f"{ACRONYM}_vendor",
            }))
    return pd.concat(frames, ignore_index=True).astype(schema.EPOCH_DTYPES)


def write_outcome_root(directory: pathlib.Path, *, n_participants: int = 30, seed: int = 17) -> pathlib.Path:
    """The stranger root with an outcome layer: per-visit states a task scores by session.

    Everything :func:`write_root` makes a stranger (German column names, no accelerometer,
    one-minute epochs, an invented acronym), plus:

    - three recording sessions per participant, a month apart (``DeploymentRegime``
      ``"episodic"``), in the canonical store;
    - a participants file **per visit** (keyed by ``session_id``) carrying the per-visit
      ``alter_jahre`` and ``geschlecht``, the study's visit code :data:`VISIT_COLUMN` and its
      coded state :data:`CODE_COLUMN` (floats, as a spreadsheet stores them);
    - ``labels/befund_besuch.parquet``, a session-mode label file written from the codes by the
      package's own writer (``labels.write_label_file``, which seals the catalogue): codes as
      text, people who change state between visits, a missing assessment (no row), and an
      unknown code ``9`` that no task's class holds;
    - one visit spanning two sessions (:data:`SPANNING_VISIT_ID`; its two rows share a visit
      code and a state), and the visit code written as the label file's ``occasion_id``, for the
      occasion level;
    - **no** split (a test draws one with ``riseup.run.split``), no matched sets, no covariates.

    Everything is invented; nothing is shared with AoU.
    """
    from riseup.preprocessing.outcomes import labels

    directory = write_root(directory, n_participants=n_participants, declare_regime=True,
                           with_store=False, seed=seed)
    ids = participant_ids(n_participants)
    canonical.write_canonical_tables({"epochs": make_outcome_epochs(ids, seed=seed)}, directory)
    codes = outcome_codes(n_participants)
    supplied = make_participants(ids, seed=seed, n_visits=len(OUTCOME_SESSIONS))
    supplied = supplied.drop(columns=["session_id"]).assign(
        session_id=np.repeat(list(OUTCOME_SESSIONS), len(ids)).tolist())
    supplied = supplied.merge(codes, on=["participant_id", "session_id"], validate="one_to_one")
    supplied["session_id"] = supplied["session_id"].astype(schema.ID_DTYPE)
    supplied.to_parquet(directory / "participants.parquet", index=False)
    labels.write_label_file(
        directory, OUTCOME_LABELLING, outcome_label_rows(codes), mode="session",
        entry={"description": "Befund je Besuch: 1 stabil, 2 depressiv, 3 manisch, 9 unbekannt"})
    return directory
