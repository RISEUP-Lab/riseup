"""E4 test fixtures, built here rather than shipped in the package.

The pathway ships a writer of its CSV export (``datasets/e4/synthetic.py``);
the adapter's fixtures are built here instead, as the stated exception for an
adapter developed against real recordings. The two properties a package
fixture generator would buy are kept --

- ``adapt()`` is exercised with ``data/E4/`` unreachable, which is the whole
  point of the fetch/adapt split; and
- the golden fixture is reproducible from a seed rather than from a real root
  that CI does not have.

Everything below writes files the way an **Empatica E4 actually writes them**
(row 0 = ``t0`` in UNIX seconds UTC, row 1 = the rate, rows 2+ = samples; ACC
as signed 1/64 g integers), so a fixture that passes here is a fixture the real
parser would accept. A generator that emits the *parsed* shape instead would
exercise a path the real data never takes.

Both layouts the pathway reads are written here (``fetch.detect_layout``): the
**vendor** export, ``sourcedata/<export code>/ACC.csv``, which every fixture
wrote before the generic one existed and still writes by default, and the
**generic** layout a release lays out, ``sourcedata/sub-XX/ses-YY/wearable/
acc.csv``. A test meant to hold in both takes the ``layout`` argument of
:func:`write_root` and names its ids through :func:`ids` and :func:`label`: the
vendor parameter writes exactly the root it always wrote, and the generic one
the same recordings under the folder names that layout needs (``sub-``/``ses-``
prefixed). :func:`write_release_root` writes a release-shaped root, and
:func:`write_malformed` the malformed folders ``check_root`` fails.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from riseup.preprocessing.datasets import layout as sourcedata_layout
from riseup.preprocessing.datasets.e4 import fetch

#: A plausible clinic start: 2021-09-27 13:30 Europe/Berlin.
DEFAULT_T0_UNIX: float = 1632742200.0
DEFAULT_TIMEZONE: str = "Europe/Berlin"
DEFAULT_DEVICE_SN: str = "X00000"
DEFAULT_ACRONYM: str = "study_e4"

#: The two layouts, vendor first: the order a parametrised test runs them in.
LAYOUTS: tuple[str, ...] = (fetch.LAYOUT_VENDOR, fetch.LAYOUT_GENERIC)

#: How a stream file's name is cased: as the device exports it, or as a release
#: lays it out (lowercase names).
NAMES_UPPER: str = "upper"
NAMES_LOWER: str = "lower"

ACC_HZ: float = 32.0
TEMP_HZ: float = 4.0
EDA_HZ: float = 4.0
BVP_HZ: float = 64.0


def make_acc(n_samples: int, *, seed: int = 0) -> np.ndarray:
    """Integer 1/64 g ACC samples with gravity on z, as ``ACC.csv`` holds them.

    ``z`` sits near +64 counts (= 1 g) so the fixture is a device lying still,
    the same sanity property ICL's golden fixture asserts.
    """
    rng = np.random.default_rng(seed)
    x = rng.integers(-4, 5, n_samples)
    y = rng.integers(-4, 5, n_samples)
    z = 64 + rng.integers(-2, 3, n_samples)
    return np.column_stack([x, y, z]).astype("int64")


def make_temp(n_samples: int, *, seed: int = 0) -> np.ndarray:
    """Slowly varying skin temperature in degrees Celsius."""
    rng = np.random.default_rng(seed + 1)
    base = 32.0 + 0.5 * np.sin(np.linspace(0, 2 * np.pi, max(n_samples, 1)))
    return np.round(base + rng.normal(0, 0.01, n_samples), 2)


def make_eda(n_samples: int, *, seed: int = 0) -> np.ndarray:
    """Plausible wrist EDA in microsiemens, with a few responses on a drift.

    Deliberately inside Kleckner's 0.05-60 microsiemens range and slow enough
    not to trip the 10 microsiemens/s slew rule, so a fixture session is
    *valid* signal by default. A test that wants invalid signal makes it so
    explicitly, rather than inheriting it from a fixture nobody checked.
    """
    rng = np.random.default_rng(seed + 2)
    t = np.linspace(0, 1, max(n_samples, 1))
    base = 0.8 + 0.3 * np.sin(2 * np.pi * 3 * t)
    return np.round(np.clip(base + rng.normal(0, 0.005, n_samples), 0.06, 59.0), 6)


def make_bvp(n_samples: int, *, seed: int = 0, heart_rate: float = 70.0) -> np.ndarray:
    """A simple periodic pulse wave in the E4's own arbitrary units.

    Not ``nk.ppg_simulate``: a fixture generator must run without the optional
    ``riseup[e4]`` extra installed, and this only has to
    be *pulsatile*, not physiologically faithful -- the physiological checks
    live in ``tests/preprocessing/sensors/bvp/``, which does use NeuroKit.
    """
    rng = np.random.default_rng(seed + 3)
    t = np.arange(max(n_samples, 1)) / BVP_HZ
    wave = np.sin(2 * np.pi * (heart_rate / 60.0) * t)
    return np.round(50.0 * wave + rng.normal(0, 0.5, n_samples), 4)


def make_session_dict(
    *,
    session_id: str = "1000003",
    participant_id: str = "ZZZ_055",
    t0_unix: float = DEFAULT_T0_UNIX,
    n_acc: int = 5,
    acc_hz: float = ACC_HZ,
    temp_hz: float = TEMP_HZ,
    n_temp: int | None = None,
    with_temperature: bool = True,
    timezone: str | None = DEFAULT_TIMEZONE,
    device_sn: str = DEFAULT_DEVICE_SN,
    dataset_acronym: str | None = DEFAULT_ACRONYM,
    seed: int = 0,
) -> dict:
    """One session in exactly the shape ``fetch.fetch_session`` returns.

    In memory, so ``adapt`` can be tested with no filesystem at all.
    """
    streams = {
        "ACC": {
            "t0_unix": float(t0_unix),
            "fs": float(acc_hz),
            "values": make_acc(n_acc, seed=seed).astype("float64"),
            "n_samples": int(n_acc),
        }
    }
    if with_temperature:
        count = n_temp if n_temp is not None else max(1, round(n_acc * temp_hz / acc_hz))
        streams["TEMP"] = {
            "t0_unix": float(t0_unix),
            "fs": float(temp_hz),
            "values": make_temp(count, seed=seed),
            "n_samples": int(count),
        }
    return {
        "streams": streams,
        "meta": {
            "participant_id": participant_id,
            "timezone": timezone,
            "device_sn": device_sn,
        },
        "session_id": session_id,
        "participant_id": participant_id,
        "dataset_acronym": dataset_acronym,
    }


def _write_stream(path: Path, t0_unix: float, fs: float, values: np.ndarray) -> None:
    """Write one stream in Empatica's own headerless three-part CSV layout."""
    values = np.asarray(values)
    width = 1 if values.ndim == 1 else values.shape[1]
    lines = [
        ",".join([f"{t0_unix:.6f}"] * width),
        ",".join([f"{fs:.6f}"] * width),
    ]
    if values.ndim == 1:
        lines += [f"{v}" for v in values]
    else:
        lines += [",".join(str(v) for v in row) for row in values]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_session(
    session_dir: Path,
    *,
    t0_unix: float = DEFAULT_T0_UNIX,
    hours: float = 2.0,
    acc_hz: float = ACC_HZ,
    temp_hz: float = TEMP_HZ,
    seed: int = 0,
    temp_short_by_s: float = 30.0,
    names: str = NAMES_UPPER,
) -> Path:
    """Write one session directory of real-format E4 CSVs.

    ``temp_short_by_s`` reproduces the measured fact that a real E4's streams do
    **not** end together (tens of seconds apart within one session), so any test using
    this exercises :func:`adapt.align_to_grid`'s tail clamp rather than a tidy
    equal-length case the device never produces. ``names`` is
    :data:`NAMES_UPPER` (``ACC.csv``, as the device exports) or
    :data:`NAMES_LOWER` (``acc.csv``, as a release lays out); ``tags.csv`` and
    ``info.txt`` are lowercase either way, as the device writes them.
    """
    if names not in (NAMES_UPPER, NAMES_LOWER):
        raise ValueError(f"names must be {NAMES_UPPER!r} or {NAMES_LOWER!r}, not {names!r}")

    session_dir = Path(session_dir)

    def stream(name: str) -> Path:
        return session_dir / f"{name if names == NAMES_UPPER else name.lower()}.csv"

    session_dir.mkdir(parents=True, exist_ok=True)
    n_acc = int(round(hours * 3600 * acc_hz))
    # max(0, ...) so a deliberately tiny session (the duration-gate tests)
    # cannot ask for a negative number of samples.
    n_temp = max(0, int(round((hours * 3600 - temp_short_by_s) * temp_hz)))
    _write_stream(stream("ACC"), t0_unix, acc_hz, make_acc(n_acc, seed=seed))
    _write_stream(stream("TEMP"), t0_unix, temp_hz, make_temp(n_temp, seed=seed))
    # Full-length: EDA and BVP are read by real pipelines, so a one-second
    # token stream would let the multi-rate path pass a test it has not
    # actually exercised. Their sample counts are derived from the same
    # `hours` as ACC, which is what makes the frames legitimately different
    # lengths -- 32, 4 and 64 Hz over one span.
    n_eda = max(0, int(round(hours * 3600 * EDA_HZ)))
    n_bvp = max(0, int(round(hours * 3600 * BVP_HZ)))
    _write_stream(stream("BVP"), t0_unix, BVP_HZ, make_bvp(n_bvp, seed=seed))
    _write_stream(stream("EDA"), t0_unix, EDA_HZ, make_eda(n_eda, seed=seed))
    _write_stream(stream("HR"), t0_unix + 10.0, 1.0, np.zeros(4))
    stream("IBI").write_text(f"{t0_unix:.6f}, IBI\n1.000000,0.812500\n", encoding="utf-8", newline="\n")
    (session_dir / "tags.csv").write_text("", encoding="utf-8", newline="\n")
    (session_dir / "info.txt").write_text("Empatica E4 boilerplate\n", encoding="utf-8", newline="\n")
    return session_dir


# --- the two layouts ----------------------------------------------------------


def ids(layout: str, participant_id: str, session_id: str) -> tuple[str, str]:
    """The (participant_id, session_id) a fixture recording carries in ``layout``.

    The vendor layout's as given. The generic layout names a recording by its
    folders, so each id gains the ``sub-``/``ses-`` prefix it lacks: the vendor
    fixture ``ZZZ_001``/``1000001`` is ``sub-ZZZ_001``/``ses-1000001`` there.
    """
    if layout == fetch.LAYOUT_VENDOR:
        return str(participant_id), str(session_id)
    fetch._check_layout(layout)
    sub, ses = sourcedata_layout.SUBJECT_PREFIX, sourcedata_layout.SESSION_PREFIX
    participant_id, session_id = str(participant_id), str(session_id)
    return (
        participant_id if participant_id.startswith(sub) else sub + participant_id,
        session_id if session_id.startswith(ses) else ses + session_id,
    )


def pid(layout: str, participant_id: str) -> str:
    """The participant id a fixture participant carries in ``layout`` (:func:`ids`)."""
    return ids(layout, participant_id, "x")[0]


def sid(layout: str, session_id: str) -> str:
    """The session id a fixture session carries in ``layout`` (:func:`ids`)."""
    return ids(layout, "x", session_id)[1]


def label(layout: str, participant_id: str, session_id: str) -> str:
    """How the pathway names this fixture recording in ``layout`` (``fetch.recording_label``)."""
    return fetch.recording_label(*ids(layout, participant_id, session_id), layout_name=layout)


def write_recording(
    root: Path,
    participant_id: str,
    session_id: str,
    *,
    layout: str = fetch.LAYOUT_VENDOR,
    names: str | None = None,
    **kwargs,
) -> Path:
    """Write one recording's folder where ``layout`` puts it, with no participants row.

    ``names`` defaults to the layout's own casing: uppercase for the vendor
    export, lowercase for the generic layout. ``kwargs`` go to
    :func:`write_session`.
    """
    names = names or (NAMES_UPPER if layout == fetch.LAYOUT_VENDOR else NAMES_LOWER)
    participant_id, session_id = ids(layout, participant_id, session_id)
    directory = fetch.recording_dir(root, participant_id, session_id, layout_name=layout)
    return write_session(directory, names=names, **kwargs)


def participants_frame(root: Path) -> pd.DataFrame:
    """The root's participants file, whichever format it was written in."""
    path = _participants_path(root)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str)


def write_participants(root: Path, frame: pd.DataFrame) -> Path:
    """Replace the root's participants file, keeping its format."""
    path = _participants_path(root)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False, lineterminator="\n")
    return path


def _participants_path(root: Path) -> Path:
    [path] = [p for p in Path(root).glob("participants.*") if p.suffix in (".parquet", ".csv")]
    return path


def write_root(
    root: Path,
    *,
    sessions: list[dict] | None = None,
    hours: float = 2.0,
    tabular_format: str = "parquet",
    acronym: str = DEFAULT_ACRONYM,
    layout: str = fetch.LAYOUT_VENDOR,
    names: str | None = None,
    participants_format: str | None = None,
) -> Path:
    """Write a complete E4 dataset root: description, participants, sourcedata.

    Parameters
    ----------
    sessions : list of dict, optional
        One entry per row of the participants file:
        ``{"session_id", "participant_id", "t0_unix", "on_disk", "timezone",
        "hours"}``. ``on_disk=False`` writes the row but not the directory, so
        the reconciliation's "expected data never arrived" direction is
        exercised. Extra directories with no row are added by the caller
        (:func:`write_recording`).
    layout : str, optional
        ``fetch.LAYOUT_VENDOR`` (default: exactly the root this always wrote)
        or ``fetch.LAYOUT_GENERIC``, where every id is given its folder name's
        prefix (:func:`ids`).
    names : str, optional
        The stream files' casing; the layout's own by default
        (:func:`write_recording`).
    participants_format : str, optional
        ``"parquet"`` or ``"csv"``: parquet for the vendor layout, whose 7-digit
        codes a CSV would read back as integers, and csv for the generic one,
        as a release ships it.
    """
    root = Path(root)
    (root / "sourcedata").mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "E4 test fixture",
                "Acronym": acronym,
                "RISEUPVersion": "0.1.0",
                "TabularFileFormat": tabular_format,
            },
            indent=2,
        ), encoding="utf-8", newline="\n"
    )

    sessions = sessions if sessions is not None else [
        {"session_id": "1000001", "participant_id": "ZZZ_001"},
        {"session_id": "1000002", "participant_id": "ZZZ_002"},
    ]
    rows = []
    for i, spec in enumerate(sessions):
        participant_id, session_id = ids(layout, spec["participant_id"], spec["session_id"])
        rows.append(
            {
                "participant_id": participant_id,
                "session_id": session_id,
                "timezone": spec.get("timezone", DEFAULT_TIMEZONE),
                "device_sn": spec.get("device_sn", DEFAULT_DEVICE_SN),
                # A clinical column the adapter never reads: the study's to carry.
                "clinical_score": 3,
            }
        )
        if spec.get("on_disk", True):
            write_recording(
                root,
                participant_id,
                session_id,
                layout=layout,
                names=names,
                t0_unix=spec.get("t0_unix", DEFAULT_T0_UNIX + i * 86400),
                hours=spec.get("hours", hours),
                seed=i,
            )

    frame = pd.DataFrame(rows)
    for column in ("participant_id", "session_id"):
        frame[column] = frame[column].astype("string")
    participants_format = participants_format or (
        "parquet" if layout == fetch.LAYOUT_VENDOR else "csv"
    )
    if participants_format == "parquet":
        frame.to_parquet(root / "participants.parquet", index=False)
    else:
        frame.to_csv(root / "participants.csv", index=False, lineterminator="\n")
    return root


# --- a release-shaped root, and the malformed folders -------------------------

#: The recordings :func:`write_release_root` writes: two participants sharing a
#: session id, one of them with a second session.
RELEASE_SESSIONS: tuple[dict, ...] = (
    {"participant_id": "sub-001", "session_id": "ses-01"},
    {"participant_id": "sub-001", "session_id": "ses-02"},
    {"participant_id": "sub-002", "session_id": "ses-01"},
)

#: A release's folder of recordings with no participant: not a ``sub-*``
#: folder, so not a participant and not processed. The pathway knows only
#: that; ``rec-001`` inside it is an invented name, carrying no rule.
NO_METADATA_DIR: str = "unassigned"


def write_release_root(root: Path, *, hours: float = 2.0, **kwargs) -> Path:
    """A root laid out as a release lays it out.

    :data:`RELEASE_SESSIONS` under ``sourcedata/sub-XX/ses-YY/wearable/`` with
    lowercase names, ``participants.csv``, and a :data:`NO_METADATA_DIR`
    folder holding one more recording that no participant owns. ``kwargs`` go
    to :func:`write_root`.
    """
    sessions = [
        {**spec, "t0_unix": DEFAULT_T0_UNIX + i * 7 * 86400}
        for i, spec in enumerate(RELEASE_SESSIONS)
    ]
    root = write_root(root, sessions=sessions, hours=hours, layout=fetch.LAYOUT_GENERIC, **kwargs)
    write_session(
        root / "sourcedata" / NO_METADATA_DIR / "rec-001" / sourcedata_layout.MODALITY_DIR,
        hours=min(hours, 1.0),
        names=NAMES_LOWER,
    )
    return root


#: The malformed folders :func:`write_malformed` writes, each a ``check_root``
#: failure naming the folder: a recording with no session level, a session
#: folder with no ``wearable/``, a participant folder holding no session, the
#: vendor layout beside the generic one, and two stream files differing only
#: by case.
MALFORMED_CASES: tuple[str, ...] = (
    "no_session_level", "no_modality_dir", "no_sessions", "mixed", "case_collision",
)


def write_malformed(root: Path, case: str) -> str:
    """Add one malformed folder to a generic-layout root; return the name it is reported by.

    ``case_collision`` needs a case-sensitive file system: on one that is not
    (macOS by default) ``ACC.csv`` and ``acc.csv`` are one file, and the caller
    should skip (:func:`case_sensitive`).
    """
    source = Path(root) / "sourcedata"
    modality = sourcedata_layout.MODALITY_DIR
    if case == "no_session_level":
        write_session(source / "sub-009" / modality, hours=0.05, names=NAMES_LOWER)
        return "sub-009"
    if case == "no_modality_dir":
        write_session(source / "sub-008" / "ses-01" / "files", hours=0.05, names=NAMES_LOWER)
        return "sub-008/ses-01"
    if case == "no_sessions":
        (source / "sub-007").mkdir(parents=True)
        return "sub-007"
    if case == "mixed":
        write_session(source / "1234567", hours=0.05, names=NAMES_UPPER)
        return "1234567"
    if case == "case_collision":
        [first] = sorted(source.glob(f"sub-*/ses-*/{modality}"))[:1]
        (first / "ACC.csv").write_bytes((first / "acc.csv").read_bytes())
        return f"{first.parent.parent.name}/{first.parent.name}"
    raise ValueError(f"unknown malformed case {case!r}; known: {MALFORMED_CASES}")


def case_sensitive(directory: Path) -> bool:
    """Whether ``directory``'s file system tells ``a`` from ``A``."""
    probe = Path(directory) / ".case_probe"
    probe.write_text("", encoding="utf-8", newline="\n")
    try:
        return not (Path(directory) / ".CASE_PROBE").exists()
    finally:
        probe.unlink()
