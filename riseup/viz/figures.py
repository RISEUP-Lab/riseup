"""Saving figures into a dataset root: the one writer of ``<root>/figures/``.

Each folder of a root has one writer, as ``io/canonical.py`` is ``wearables/``'s
and ``io/features.py`` is ``features/``'s, so the layout cannot drift between the
dashboard, a notebook and a script. A renderer returns a figure and never
writes one; this module writes and never draws.

**The layout mirrors the dashboard's tabs** -- the tab a figure was saved
from is the rule for where it goes, so there is never a question::

    figures/dataset/<name>.{png,svg,pdf,json}
    figures/cohort/<name>.{...}
    figures/recording/<participant_id>/<name>.{...}
    figures/explain/<run_id>/<name>.{...}
    figures/analyse/<name>.{...}

``explain`` is not a tab: it holds an explanation run's figures
(``riseup.run.explain``), one folder per run, named
by the run's id (``explain-<h16>``), on the root whose people it explained.

A Results figure (a rung's ROC or calibration curve) is about one experiment
recorded on this root; its sidecar names the experiment (``analysis_id``) and
the rung, and the suggested name carries both. A pre-training run's figures
have no folder here.

**Every figure travels with a sidecar** ``<name>.json``: what was drawn, from
what, with which settings, by which version of RISE UP, and a fingerprint of
the file it read. A picture alone cannot be reproduced or reported in a
methods section; a picture and its sidecar can. The sidecar holds parameters
only, never data values.

**Every file of one name is one drawing, which its sidecar describes.** A
figure saved again under its name in a format not yet saved (a PDF, then the
same figure as a PNG) adds that format, and the sidecar then lists every
format saved. "The same figure" is a sidecar recording the same provenance and
the same RISE UP version (:func:`_same_drawing`); anything else under the name
is a different figure.

**Nothing is overwritten silently.** Every target is checked before anything
is written, and a clash refuses the whole set unless ``overwrite=True`` is
passed deliberately: a format already saved, or a different figure under the
name. With ``overwrite``, the formats chosen are written anew; the name's
other formats are kept when they are the same figure, and removed when they
are a different one, so the sidecar stays true of every file it sits beside.
Every format is rendered in memory first, so a failed render writes nothing;
the sidecar is written last, so a figure without its sidecar is a save that
did not finish.

**Saving is not exporting.** On a governed root the files land in the
root's own bucket, inside the perimeter, through ``pyarrow.fs`` and never
through the machine's disk. A disclosure floor, where a dataset declares one,
belongs to a separate export step.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import io
import json
import os
import re
import typing as t

from matplotlib import rc_context

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs
    from matplotlib.figure import Figure

#: The folder under a dataset root this module owns.
FIGURES_DIRNAME: str = "figures"

#: One folder per dashboard tab that saves figures, in tab order.
TAB_DATASET: str = "dataset"
TAB_COHORT: str = "cohort"
TAB_RECORDING: str = "recording"
TAB_ANALYSE: str = "analyse"
TABS: tuple[str, ...] = (TAB_DATASET, TAB_COHORT, TAB_RECORDING, TAB_ANALYSE)

#: The folder of an explanation run's figures, one subfolder per run (module docstring).
TAB_EXPLAIN: str = "explain"
#: An explanation run's id, the name of its figures' folder.
_EXPLAIN_RUN = re.compile(r"^explain-[0-9a-f]{16}$")

#: Formats a figure can be saved in. PNG is the default; SVG and PDF are
#: vector, for papers.
FORMATS: tuple[str, ...] = ("png", "svg", "pdf")

#: PNG resolution. Print quality.
PNG_DPI: int = 300

#: The sidecar's extension.
SIDECAR_EXTENSION: str = "json"

#: The version of the sidecar's shape, so a reader can tell old from new.
SIDECAR_VERSION: int = 1


#: Sidecar keys that say when and in what a figure was saved, not what was drawn:
#: left out when deciding whether two saves are the same figure.
_SAVE_KEYS: frozenset[str] = frozenset({"formats", "created_utc"})


class FigureExistsError(FileExistsError):
    """A save would replace files already on disk, and ``overwrite`` was not set.

    Attributes
    ----------
    existing : tuple of str
        The files of that name already there.
    different : bool
        ``True`` when they are a different figure (another drawing, or no
        readable sidecar), ``False`` when they are this figure in a format
        the save asked for again.
    """

    def __init__(self, message: str, *, existing: t.Sequence[str] = (), different: bool = False) -> None:
        super().__init__(message)
        self.existing = tuple(existing)
        self.different = different


def figure_dir(
    root: paths.StorePath, tab: str, participant_id: str | None = None, run_id: str | None = None
) -> paths.StorePath:
    """The folder a figure saved from ``tab`` goes into.

    ``tab`` :data:`TAB_EXPLAIN` takes the explanation run's ``run_id``
    (``explain-<h16>``) and nothing else.

    Raises
    ------
    ValueError
        An unknown tab; a recording figure without a participant, or a
        cohort/dataset figure with one; a participant id outside
        ``schema.ID_PATTERN`` (it becomes a folder name); an explanation's
        figure without its run's id, or a run id with another tab.
    """
    if tab == TAB_EXPLAIN:
        if run_id is None or not _EXPLAIN_RUN.fullmatch(str(run_id)) or participant_id is not None:
            raise ValueError(f"An explanation's figure is saved under its run's id (explain-<16 hex>), and takes no "
                             f"participant_id; got run_id {run_id!r}.")
        return paths.join(root, FIGURES_DIRNAME, tab, str(run_id))
    if run_id is not None:
        raise ValueError(f"run_id names an explanation's folder ({TAB_EXPLAIN!r}), not a {tab} figure's.")
    if tab not in TABS:
        raise ValueError(f"tab must be one of {TABS}, got {tab!r}.")
    if tab == TAB_RECORDING:
        if participant_id is None:
            raise ValueError("A recording figure is saved under its participant: pass participant_id.")
        if not schema.ID_PATTERN.fullmatch(str(participant_id)):
            raise ValueError(
                f"participant_id {participant_id!r} is not a usable folder name: it must "
                "use only letters, digits, '.', '_' and '-'."
            )
        return paths.join(root, FIGURES_DIRNAME, tab, str(participant_id))
    if participant_id is not None:
        raise ValueError(
            f"A {tab} figure is about more than one person, so it takes no participant_id."
        )
    return paths.join(root, FIGURES_DIRNAME, tab)


def check_name(name: str) -> str:
    """Validate a figure name: the file name without its extension.

    Same character set as participant identifiers, for the same reason -- it
    becomes a file name. An extension is refused rather than stripped, so
    ``age.png`` cannot quietly become ``age.png.png``.
    """
    if not name or not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(
            f"Figure name {name!r} can use only letters, digits, '.', '_' and '-', "
            "and cannot be empty."
        )
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix in (*FORMATS, SIDECAR_EXTENSION):
        raise ValueError(
            f"Give the figure name without an extension ({name!r} ends in '.{suffix}'); "
            "the format is chosen separately."
        )
    return name


def suggest_name(*parts: object) -> str:
    """A valid figure name built from what is on screen.

    ``suggest_name("age", "distribution") -> "age_distribution"``. Characters
    outside the permitted set become ``_``; the user can always type a better
    name.
    """
    text = "_".join(str(p) for p in parts if p is not None and str(p) != "")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    text = re.sub(r"_+", "_", text)
    return text or "figure"


def figure_paths(
    root: paths.StorePath,
    *,
    tab: str,
    name: str,
    formats: t.Sequence[str] = ("png",),
    participant_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, paths.StorePath]:
    """Every path one save writes: ``{format: path}`` plus ``"json"``."""
    check_name(name)
    formats = _check_formats(formats)
    directory = figure_dir(root, tab, participant_id, run_id)
    out = {fmt: paths.join(directory, f"{name}.{fmt}") for fmt in formats}
    out[SIDECAR_EXTENSION] = paths.join(directory, f"{name}.{SIDECAR_EXTENSION}")
    return out


def fingerprint(
    path: paths.StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str:
    """``"sha256:<hex>"`` of a file's bytes -- which version of the data a figure read.

    A content hash rather than a modification time: a copy or a sync changes
    the time and not the data. For the participants file and other small
    files; a store table gets its own fingerprint when recording figures
    arrive.
    """
    return "sha256:" + hashlib.sha256(paths.read_bytes(path, filesystem)).hexdigest()


def relative_to_root(root: paths.StorePath, path: paths.StorePath) -> str:
    """``path`` as written inside ``root``, for a sidecar.

    A sidecar names the files a figure read relative to the dataset root, so
    it never carries a machine's absolute path -- which holds a user name --
    and stays true when the dataset folder is moved or copied. Written with
    forward slashes on every OS, so a sidecar made on Windows names its files
    as one made on macOS does.
    """
    base, text = str(root), str(path)
    if os.sep != "/" and not paths.is_remote(base):  # Windows: `C:\data\my_study\wearables\...`
        base, text = base.replace(os.sep, "/"), text.replace(os.sep, "/")
    base = base.rstrip("/") + "/"
    return text[len(base):] if text.startswith(base) else paths.basename(path)


def _check_formats(formats: t.Sequence[str]) -> tuple[str, ...]:
    formats = tuple(dict.fromkeys(f.lower() for f in formats))
    if not formats:
        raise ValueError("Choose at least one format.")
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise ValueError(f"Unknown format(s) {unknown}; choose from {FORMATS}.")
    return formats


def _render(fig: "Figure", fmt: str) -> bytes:
    buffer = io.BytesIO()
    kwargs: dict[str, t.Any] = {"format": fmt}
    if fmt == "png":
        kwargs["dpi"] = PNG_DPI
    else:
        # No creation date inside the file: the sidecar records when, and a
        # figure saved twice from the same inputs stays byte-identical.
        kwargs["metadata"] = {"Date": None} if fmt == "svg" else {"CreationDate": None}
    # A fixed salt for SVG element ids, which are otherwise random per save.
    with rc_context({"svg.hashsalt": "riseup"}):
        fig.savefig(buffer, **kwargs)
    return buffer.getvalue()


def riseup_version() -> str:
    """The installed RISE UP's version, as a saved file's record names it; ``"unknown"`` when not installed."""
    try:
        return importlib.metadata.version("riseup")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


def _same_drawing(
    path: paths.StorePath, sidecar: t.Mapping[str, t.Any], filesystem: "pyarrow.fs.FileSystem | None"
) -> bool:
    """Whether the sidecar at ``path`` describes the drawing ``sidecar`` describes.

    Every key but :data:`_SAVE_KEYS` must agree. A sidecar missing, unreadable
    or not a JSON object is never the same drawing.
    """
    try:
        recorded = json.loads(paths.read_text(path, filesystem))
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, dict):
        return False
    drawing = {k: v for k, v in sidecar.items() if k not in _SAVE_KEYS}
    return {k: v for k, v in recorded.items() if k not in _SAVE_KEYS} == drawing


def save_figure(
    fig: "Figure",
    root: paths.StorePath,
    *,
    tab: str,
    name: str,
    provenance: dict[str, t.Any],
    formats: t.Sequence[str] = ("png",),
    participant_id: str | None = None,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    run_id: str | None = None,
) -> dict[str, paths.StorePath]:
    """Save a figure and its sidecar under ``<root>/figures/``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    root : Path or str
        The dataset root, or a bucket URI with ``filesystem``.
    tab : str
        One of :data:`TABS`: the tab the figure was saved from; or
        :data:`TAB_EXPLAIN`, an explanation run's figure (with ``run_id``).
    name : str
        The file name without extension -- a :func:`suggest_name` the user
        may have changed.
    provenance : dict
        What was drawn and from what, as JSON-serialisable parameters: at
        least ``"figure"`` (the renderer) and usually ``"inputs"`` and
        ``"source"`` (see :func:`fingerprint`). Never data values.
    formats : sequence of str, default ("png",)
        Any of :data:`FORMATS`.
    participant_id : str, optional
        Required for a recording figure, refused otherwise.
    overwrite : bool, default False
        Replace files already there. Without it, any clash refuses the save: a
        format already saved, or a different figure under ``name``. A format
        not yet saved of the same figure is not a clash: it is added, and the
        sidecar lists every format saved (module docstring).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a bucket root.
    run_id : str, optional
        Required for :data:`TAB_EXPLAIN` (``explain-<h16>``), refused otherwise.

    Returns
    -------
    dict
        ``{format: path}`` for every file written, the sidecar under
        ``"json"``. Formats kept from an earlier save of the same figure are
        not in it; the sidecar's ``formats`` lists them.

    Raises
    ------
    FigureExistsError
        A clash and ``overwrite`` is ``False``. Nothing is written.
    ValueError
        A bad name, tab, participant, format or provenance. Nothing is written.
    """
    root = paths.location(root, filesystem)
    targets = figure_paths(
        root, tab=tab, name=name, formats=formats, participant_id=participant_id, run_id=run_id
    )
    if "figure" not in provenance:
        raise ValueError("provenance must name the figure it describes ('figure').")
    reserved = {"sidecar_version", "tab", "name", "participant_id", "formats",
                "riseup_version", "created_utc", "run_id"}
    clash = reserved & set(provenance)
    if clash:
        raise ValueError(f"provenance may not set {sorted(clash)}; save_figure records them.")

    chosen = [f for f in targets if f != SIDECAR_EXTENSION]
    sidecar = {
        "sidecar_version": SIDECAR_VERSION,
        **provenance,
        "tab": tab,
        "name": name,
        "participant_id": participant_id,
        # Only an explanation's figure has a run, so every other sidecar keeps its shape.
        **({"run_id": run_id} if run_id is not None else {}),
        "formats": chosen,
        "riseup_version": riseup_version(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    try:
        sidecar_text = json.dumps(sidecar, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"provenance must be plain JSON (text, numbers, lists, dicts): {exc}") from exc

    directory = paths.parent(targets[SIDECAR_EXTENSION])
    saved = {fmt: paths.join(directory, f"{name}.{fmt}") for fmt in FORMATS}
    saved = {fmt: path for fmt, path in saved.items() if paths.exists(path, filesystem)}
    sidecar_there = paths.exists(targets[SIDECAR_EXTENSION], filesystem)
    # Compared as JSON reads it back, so a tuple in the provenance matches the list it was saved as.
    same = sidecar_there and _same_drawing(targets[SIDECAR_EXTENSION], json.loads(sidecar_text), filesystem)
    if same:
        # The same figure: its other formats stay, and the sidecar lists them all.
        clash = [fmt for fmt in chosen if fmt in saved]
        stale: list[str] = []
        sidecar["formats"] = [f for f in FORMATS if f in chosen or f in saved]
        sidecar_text = json.dumps(sidecar, indent=2, allow_nan=False)
    else:
        # Another figure, or files with no sidecar to say what they are: all of them clash.
        clash = list(saved)
        stale = [fmt for fmt in saved if fmt not in chosen]

    existing = [paths.basename(saved[fmt]) for fmt in clash]
    if not same and sidecar_there:
        existing.append(paths.basename(targets[SIDECAR_EXTENSION]))
    if existing and not overwrite:
        raise FigureExistsError(
            f"A figure named {name!r} is already saved here ({', '.join(existing)})"
            + ("; it was drawn differently" if not same else "")
            + ". Choose another name, or replace it deliberately.",
            existing=existing,
            different=not same,
        )

    rendered = {fmt: _render(fig, fmt) for fmt in chosen}
    if not same:
        # The old sidecar goes first, so a save interrupted here reads as unfinished, never as the old figure.
        paths.remove_file(targets[SIDECAR_EXTENSION], filesystem)
        for fmt in stale:
            paths.remove_file(saved[fmt], filesystem)
    for fmt, data in rendered.items():
        paths.write_bytes(targets[fmt], data, filesystem)
    paths.write_bytes(targets[SIDECAR_EXTENSION], (sidecar_text + "\n").encode(), filesystem)
    return targets


__all__ = [
    "FIGURES_DIRNAME",
    "FORMATS",
    "FigureExistsError",
    "PNG_DPI",
    "SIDECAR_VERSION",
    "TABS",
    "TAB_ANALYSE",
    "TAB_COHORT",
    "TAB_DATASET",
    "TAB_EXPLAIN",
    "TAB_RECORDING",
    "check_name",
    "figure_dir",
    "figure_paths",
    "fingerprint",
    "relative_to_root",
    "riseup_version",
    "save_figure",
    "suggest_name",
]
