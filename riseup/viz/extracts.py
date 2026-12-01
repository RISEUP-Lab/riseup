"""Saving a page's tables into a dataset root: the one writer of ``<root>/extracts/``.

The figures writer's twin (:mod:`riseup.viz.figures`) for tables: a page that
offers its tables as a download on a local root saves them here on a
governed one, where a download would copy individual-level rows off the
platform. The tables are built elsewhere (``viz.views.cohort_export``); this
module writes and never builds.

**The layout mirrors the dashboard's tabs**, as ``figures/`` does::

    extracts/cohort/<name>.zip

**An extract is one zip that describes itself**: its tables as CSV, and inside
it a record of what the page showed (``about.json``) and what every column
means (``columns.csv``). So it needs no sidecar beside it, and it stays
readable wherever a copy of it goes.

**Nothing is overwritten silently.** A name already taken refuses the save
unless ``overwrite=True`` is passed deliberately.

**Saving is not exporting.** On a governed root the zip lands in the root's
own bucket, inside the perimeter, through ``pyarrow.fs`` and never through the
machine's disk. Taking it out is the researcher's own act, under their data
use agreement; a disclosure floor, where a dataset declares one, belongs to a
separate export step.
"""

from __future__ import annotations

import typing as t

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: The folder under a dataset root this module owns.
EXTRACTS_DIRNAME: str = "extracts"

#: One folder per dashboard tab that saves tables.
TAB_COHORT: str = "cohort"
TABS: tuple[str, ...] = (TAB_COHORT,)

#: An extract's extension: one zip of tables.
EXTENSION: str = "zip"


class ExtractExistsError(FileExistsError):
    """A save would replace a file already there, and ``overwrite`` was not set."""


def extract_dir(root: paths.StorePath, tab: str) -> paths.StorePath:
    """The folder an extract saved from ``tab`` goes into.

    Raises
    ------
    ValueError
        A tab not in :data:`TABS`.
    """
    if tab not in TABS:
        raise ValueError(f"tab must be one of {TABS}, got {tab!r}.")
    return paths.join(root, EXTRACTS_DIRNAME, tab)


def check_name(name: str) -> str:
    """Validate an extract's name: the file name without its extension.

    The character set of participant identifiers (``schema.ID_PATTERN``),
    since it becomes a file name. An extension is refused rather than
    stripped, so ``cohort.zip`` cannot quietly become ``cohort.zip.zip``.
    """
    if not name or not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"An extract's name {name!r} can use only letters, digits, '.', '_' and '-', "
                         "and cannot be empty.")
    if name.lower().endswith(f".{EXTENSION}"):
        raise ValueError(f"Give the name without its extension ({name!r} ends in '.{EXTENSION}').")
    return name


def extract_path(root: paths.StorePath, *, tab: str, name: str) -> paths.StorePath:
    """Where an extract of this name, saved from ``tab``, is written."""
    return paths.join(extract_dir(root, tab), f"{check_name(name)}.{EXTENSION}")


def save_extract(
    data: bytes,
    root: paths.StorePath,
    *,
    tab: str,
    name: str,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> paths.StorePath:
    """Save an extract's bytes under ``<root>/extracts/<tab>/<name>.zip``.

    Parameters
    ----------
    data : bytes
        The zip, as built (``viz.views.cohort_export.zip_bytes``).
    root : Path or str
        The dataset root, or a bucket URI with ``filesystem``.
    tab : str
        One of :data:`TABS`: the tab the tables were saved from.
    name : str
        The file name without its extension.
    overwrite : bool, default False
        Replace a file already there. Without it, a clash refuses the save.
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a bucket root.

    Returns
    -------
    Path or str
        The file written.

    Raises
    ------
    ExtractExistsError
        The file exists and ``overwrite`` is ``False``. Nothing is written.
    ValueError
        A bad tab or name. Nothing is written.
    """
    root = paths.location(root, filesystem)
    target = extract_path(root, tab=tab, name=name)
    if not overwrite and paths.exists(target, filesystem):
        raise ExtractExistsError(f"An extract named {name!r} is already saved here ({paths.basename(target)}). "
                                 "Choose another name, or replace it deliberately.")
    paths.write_bytes(target, data, filesystem)
    return target


__all__ = [
    "EXTENSION",
    "EXTRACTS_DIRNAME",
    "ExtractExistsError",
    "TABS",
    "TAB_COHORT",
    "check_name",
    "extract_dir",
    "extract_path",
    "save_extract",
]
