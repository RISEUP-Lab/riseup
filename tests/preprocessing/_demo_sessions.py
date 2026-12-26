"""A short copy of the sessions demo, for tests that change an E4 recording before processing it.

:func:`write_demo` writes the demo generator's ``sessions`` root (``python -m riseup.run.demo --kind sessions``)
with only its first people and a short session each, so a test can edit a stream file (:func:`set_stream`,
:func:`remove_stream`, :func:`empty_stream`), give one person a second session (:func:`second_session`), and run the
E4 command on it in seconds. :func:`epochs` reads the minute table back through its gate.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from riseup.demo import sessions, write
from riseup.preprocessing.io import canonical

#: Each recording's length: long enough for the E4 command's six-hour minimum and a night's sleep window.
SESSION_HOURS: int = 7


def write_demo(root: Path, *, people: int = 1, session_hours: int = SESSION_HOURS) -> Path:
    """Write the sessions demo's first ``people`` people (of four), each with one recording of ``session_hours``."""
    demo = sessions.build(0, n_participants=4, session_hours=session_hours)
    kept = sorted(demo.participants["participant_id"])[:people]

    def recordings():
        for path, data in demo.sourcedata():
            if path.split("/")[1] not in kept:
                return
            yield path, data

    participants = demo.participants[demo.participants["participant_id"].isin(kept)].reset_index(drop=True)
    write.write_root(root, dataclasses.replace(demo, participants=participants, sourcedata=recordings,
                                               summary=dict(demo.summary)), command="pytest")
    return root


def copy_root(source: Path, destination: Path) -> Path:
    """A copy of the root at ``source``, at ``destination`` (which must not exist)."""
    shutil.copytree(source, destination)
    return destination


def stream_file(root: Path, participant_id: str, stream: str, session_id: str = sessions.SESSION_ID) -> Path:
    """A recording's stream file (``acc``, ``temp``, ``eda`` or ``bvp``), as the demo lays it out."""
    return Path(root) / "sourcedata" / participant_id / session_id / "wearable" / f"{stream}.csv"


def set_stream(path: Path, start_s: float, end_s: float, value: str) -> None:
    """Write ``value``, as the file's text, into every sample of the scalar stream at ``path`` from ``start_s`` to
    ``end_s`` seconds after the recording's start. Rows 0 and 1 (the start and the rate) are kept."""
    lines = path.read_text(encoding="ascii").splitlines()
    rate = float(lines[1])
    first, last = 2 + int(start_s * rate), 2 + int(end_s * rate)
    lines[first:last] = [value] * (min(last, len(lines)) - first)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def remove_stream(path: Path) -> None:
    """Delete the stream file at ``path``."""
    path.unlink()


def empty_stream(path: Path) -> None:
    """Keep only the two header rows (the start and the rate) of the stream file at ``path``: a file with no
    samples."""
    lines = path.read_text(encoding="ascii").splitlines()[:2]
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def zero_stream(path: Path) -> None:
    """Empty the stream file at ``path`` to no bytes at all: a file with no header and no samples."""
    path.write_bytes(b"")


def second_session(root: Path, *, into: str, source: str, session_id: str) -> None:
    """Make ``source``'s recording a second session of ``into``, named ``session_id``.

    The recording's folder moves under ``into``'s, and ``source``'s row of the participants file becomes a copy of
    ``into``'s naming that session. The demo starts each person's recording on a later day, so the two sessions do
    not overlap.
    """
    root = Path(root)
    moved = root / "sourcedata" / source
    shutil.move(str(moved / sessions.SESSION_ID), str(root / "sourcedata" / into / session_id))
    moved.rmdir()
    path = root / "participants.tsv"
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    row = table[table["participant_id"] == into].iloc[[0]].assign(session_id=session_id)
    table = pd.concat([table[table["participant_id"] != source], row], ignore_index=True)
    table.to_csv(path, sep="\t", index=False, lineterminator="\n")


def recording_start(path: Path) -> pd.Timestamp:
    """The recording's start in the demo's time zone, read from row 0 of its stream file at ``path``, as the
    tables' local wall-clock time."""
    t0 = float(path.read_text(encoding="ascii").split("\n", 1)[0])
    return pd.Timestamp(t0, unit="s", tz="UTC").tz_convert(sessions.TIMEZONE).tz_localize(None)


def epochs(root: Path, participant_id: str) -> pd.DataFrame:
    """The participant's minute epochs, read through the table's gate, indexed by time."""
    table = canonical.read_canonical_tables(root, epoch_length_s=60, validate=True, progress=False)["epochs"]
    mine = table[table["participant_id"] == participant_id]
    return mine.set_index("timestamp").sort_index()


def finite_share(values: pd.Series) -> float:
    """The share of ``values`` that are finite numbers."""
    numbers = values.to_numpy(dtype="float64", na_value=np.nan)
    return float(np.isfinite(numbers).mean()) if numbers.size else 0.0
