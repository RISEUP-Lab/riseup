"""The demo's one writer: a ``DemoRoot`` written into an empty folder.

A demo root plays the dataset owner of a synthetic dataset, so this module
writes what RISE UP otherwise never writes, the **supplied files**
(``dataset_description.json``, the participants file and its dictionary
``participants.json``), and it writes them **into an empty folder only**
(:func:`is_empty`): it can never overwrite anyone's own files. Everything else
goes through the folder's own writer: the canonical tables through
``io.canonical.write_canonical_tables`` inside a recorded build, so every gate
runs and ``coverage`` is derived by the store, and recordings under
``sourcedata/`` through ``io.paths.write_bytes``.

The order is fixed, and a run that stops part-way is recognisable whatever
kind it was making: the writer first leaves a small file, :data:`UNFINISHED`,
and removes it as its very last step, after the description. A folder holding
it is an interrupted demo (Ctrl-C, a stop from the dashboard, or a crash; the
run marker is released on the way out, so it cannot say so). The supplied files
are created exclusively (``open(..., "x")``), so even a folder filled between
the check and the write is never overwritten.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from riseup.demo.root import DemoRoot
from riseup.preprocessing import schema
from riseup.preprocessing.build_settings import BuildSettings
from riseup.preprocessing.io import canonical, paths, run_marker
from riseup.preprocessing.tables import participants as participants_table

#: Entries an operating system drops into a folder by itself: a folder holding only these is empty.
IGNORED_ENTRIES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})

#: The participants file a demo root holds: tab-separated text, readable in any editor.
PARTICIPANTS_FILENAME: str = f"{participants_table.PARTICIPANTS_STEM}.tsv"

#: The build record's runner name.
RUNNER: str = "demo"

#: The canonical tables' file format on a demo root.
TABULAR_FORMAT: str = "parquet"

#: The file a demo being written holds until its last step: present, the demo was interrupted.
UNFINISHED: str = "_DEMO_UNFINISHED"


class FolderNotEmpty(RuntimeError):
    """The folder holds something: a demo root is written into an absent or empty folder only."""


def is_empty(root: Path) -> bool:
    """Whether ``root`` is absent, or a directory holding nothing but :data:`IGNORED_ENTRIES`.

    A path that exists and is not a directory is not empty, and nor is a link to
    nothing (a dangling symbolic link: a folder cannot be made there).
    """
    root = Path(root)
    if root.is_symlink() and not root.exists():
        return False
    if not root.exists():
        return True
    if not root.is_dir():
        return False
    return all(entry.name in IGNORED_ENTRIES for entry in root.iterdir())


def _json_text(payload: object) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _create(path: Path, text: str) -> None:
    """Write a new file: refused (``FileExistsError``) when the path already exists, so nothing is overwritten."""
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def is_unfinished(root: Path) -> bool:
    """Whether ``root`` holds a demo whose writing stopped before its last step (:data:`UNFINISHED`)."""
    return (Path(root) / UNFINISHED).exists()


def refuse_a_live_run(root: Path) -> None:
    """Raise ``run_marker.RunInProgress`` when another run holds ``root``'s marker and is alive (or unverifiable).

    A stale marker, left by a run that died, is not refused here: such a folder
    is not empty, and is refused as an interrupted demo.
    """
    root = Path(root)
    marker = run_marker.read_marker(root) if root.is_dir() else None
    if marker is not None and run_marker.marker_state(marker) != run_marker.STALE:
        raise run_marker.RunInProgress(marker, run_marker.marker_state(marker), run_marker.marker_path(root))


def participants_text(demo: DemoRoot) -> str:
    """The participants file's text: tab-separated, ``n/a`` for a missing value, dates as ``YYYY-MM-DD``."""
    return demo.participants.to_csv(sep="\t", index=False, na_rep="n/a", lineterminator="\n",
                                    date_format="%Y-%m-%d")


def _check_participants(root: Path) -> None:
    """Read the participants file back through its reader and check it and its dictionary; raise on a problem."""
    frame = participants_table.read_participants(root)
    problems = participants_table.check_participants(frame)
    problems += participants_table.check_dictionary(frame, participants_table.read_dictionary(root))
    if problems:
        raise schema.SchemaError("the demo's participants file does not pass its checks:\n  - "
                                 + "\n  - ".join(problems))


def _measure(root: Path) -> tuple[int, int]:
    """The files under ``root`` and their bytes."""
    files = size = 0
    for folder, _, names in os.walk(root):
        for name in names:
            files += 1
            size += (Path(folder) / name).stat().st_size
    return files, size


def write_root(root: Path, demo: DemoRoot, *, command: str) -> None:
    """Write ``demo`` into ``root``, which must be absent or empty.

    In this order, holding the run marker throughout: :data:`UNFINISHED`, the
    canonical tables and any coarser epochs table (inside a recorded build,
    runner :data:`RUNNER`), the
    recordings under ``sourcedata/``, the participants file and
    ``participants.json`` (read back and checked), ``dataset_description.json``,
    and last the removal of :data:`UNFINISHED`. Afterwards ``demo.summary``
    gains the written ``files`` and ``bytes``.

    Parameters
    ----------
    root : Path
        A local folder, absent or empty (:func:`is_empty`).
    demo : DemoRoot
        What to write.
    command : str
        The command line, for the run marker and the build record.

    Raises
    ------
    run_marker.RunInProgress
        Another run is writing ``root``.
    FolderNotEmpty
        ``root`` holds something.
    FileExistsError
        A supplied file appeared while the demo was written: it is left as it is.
    schema.SchemaError
        A table fails its gate, or the participants file its checks: the folder
        is then left without a description, which marks it unfinished.
    """
    root = Path(root)
    refuse_a_live_run(root)
    if not is_empty(root):
        raise FolderNotEmpty(f"{root} is not empty: a demo dataset is written into an empty folder only")
    root.mkdir(parents=True, exist_ok=True)
    with run_marker.hold(root, command=command):
        _create(root / UNFINISHED, "A demo dataset is being written here. If this file remains, the run stopped "
                                   "before it finished: delete the folder and make the demo again.\n")
        if demo.canonical is not None:
            build_id = canonical.start_build(root, command=command, overwrite=False,
                                             settings=BuildSettings(runner=RUNNER, settings=demo.settings))
            canonical.write_canonical_tables(demo.canonical, root, tabular_format=TABULAR_FORMAT)
            if demo.epochs_aggregated is not None:
                # A second call: one call carries one epochs frame, so two resolutions cannot land in one file.
                canonical.write_canonical_tables({"epochs": demo.epochs_aggregated}, root,
                                                 tabular_format=TABULAR_FORMAT)
            canonical.finish_build(root, build_id)
        if demo.sourcedata is not None:
            # No bar of its own: the recordings are made as they are iterated, and the builder's bar counts
            # them (one bar, not one nested in another).
            for path, data in demo.sourcedata():
                if path.startswith("/") or not path.startswith("sourcedata/") or ".." in path.split("/"):
                    raise ValueError(f"a recording's path must lie under sourcedata/, relative to the root: {path!r}")
                paths.write_bytes(root.joinpath(*path.split("/")), data, None)
        _create(root / PARTICIPANTS_FILENAME, participants_text(demo))
        _create(root / participants_table.DICTIONARY_FILENAME, _json_text(demo.dictionary))
        _check_participants(root)
        _create(root / canonical.DESCRIPTION_NAME, _json_text(demo.description))
        (root / UNFINISHED).unlink()
    files, size = _measure(root)
    demo.summary.update(files=files, bytes=size)


__all__ = ["FolderNotEmpty", "IGNORED_ENTRIES", "PARTICIPANTS_FILENAME", "RUNNER", "TABULAR_FORMAT", "UNFINISHED",
           "is_empty", "is_unfinished", "participants_text", "refuse_a_live_run", "write_root"]
