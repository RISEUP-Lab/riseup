"""What a built index says about itself, and how staleness is decided.

The shape is the All of Us cache's manifest's, copied rather than
imported because one cohort adapter must not depend on another. The reasoning
it carries over unchanged: a marker that only says *finished* cannot say
*finished with what*, so the manifest records what was built -- the measured
columns, the counts, and every parameter that decides what the rows mean --
and :func:`classify` reads it back into one of three answers.

.. code-block:: json

    {
      "manifest_version": 1,
      "layout_version": 2,
      "columns": {"segments": ["path", "..."], "deployments": ["deployment_id", "..."]},
      "n_files": 120,
      "n_segments": 960,
      "n_deployments": 10,
      "gap_hours": 6.0,
      "join_tolerance_days": 7.0,
      "participants_sha256": "3f2a...",
      "built_at": "2026-01-01T12:00:00+00:00",
      "git_sha": "0123abc...",
      "git_dirty": true
    }

Two parameters are on the manifest because they decide what a row **is**:
``gap_hours`` decides how many deployments exist, ``join_tolerance_days``
decides who they belong to. An index built with different values is a
different index, so a mismatch reads as **stale** and is refused rather than
silently reused. ``participants_sha256`` does the same for the study file: a
re-cast ``participants.parquet`` changes the join, so the index built against
the old one is stale too.

Absent, stale and current are three answers. Only absent may build unprompted;
stale must be cleared deliberately (``--overwrite``), because rebuilding over a
stale store finds every part already present and does nothing.
"""

import datetime as _dt
import enum
import json

from riseup.preprocessing import build_settings
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths

from ._constants import DEPLOYMENT_COLUMNS
from ._constants import MANIFEST_PATH
from ._constants import SEGMENT_COLUMNS

#: Bumped when the manifest's own shape changes incompatibly.
MANIFEST_VERSION: int = 1

#: Bumped when the **index's on-disk shape** changes. 1: ``cache/segments.parquet``
#: + ``cache/deployments.parquet`` + ``cache/reconciliation.json``. 2: the
#: deployment table loses ``visit_event`` and the reconciliation loses the
#: ``test_code`` state.
LAYOUT_VERSION: int = 2


class Status(enum.Enum):
    """Whether the index under a root can be trusted as-is.

    Attributes
    ----------
    CURRENT
        Built, and agreeing with every parameter asked for. Skip it.
    ABSENT
        Nothing there. Safe to build.
    STALE
        Something is there and it does not agree. Must be cleared before a
        rebuild -- see the module docstring.
    """

    CURRENT = "current"
    ABSENT = "absent"
    STALE = "stale"


#: ``(sha, dirty)`` of the RISE UP checkout this package is imported from, or ``(None, None)`` (an installed
#: wheel, even inside someone else's git project): the one definition, ``build_settings.git_provenance``.
_git_provenance = build_settings.git_provenance


def build_manifest(
    *,
    columns: dict[str, list[str]],
    n_files: int,
    n_segments: int,
    n_deployments: int,
    gap_hours: float,
    join_tolerance_days: float,
    participants_sha256: str,
) -> dict:
    """Assemble the manifest for an index that has just been written.

    Parameters
    ----------
    columns : dict of str -> list of str
        Column names **measured from the written parquet files**, keyed by
        table (``"segments"``, ``"deployments"``). Never the declared list.
    n_files, n_segments, n_deployments : int
        Counts, measured.
    gap_hours : float
        The deployment cut threshold the build used.
    join_tolerance_days : float
        The visit-join tolerance the build used.
    participants_sha256 : str
        Hex digest of the participants file's bytes as read for this build.

    Returns
    -------
    dict
        JSON-serialisable.
    """
    sha, dirty = _git_provenance()
    return {
        "manifest_version": MANIFEST_VERSION,
        "layout_version": LAYOUT_VERSION,
        "columns": {k: list(v) for k, v in columns.items()},
        "n_files": int(n_files),
        "n_segments": int(n_segments),
        "n_deployments": int(n_deployments),
        "gap_hours": float(gap_hours),
        "join_tolerance_days": float(join_tolerance_days),
        "participants_sha256": participants_sha256,
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_sha": sha,
        "git_dirty": dirty,
    }


#: The command that builds the index, as the messages that send a user to it write it.
INDEX_COMMAND: str = "python -m riseup.run.eplus_materialize"


def index_command(manifest: dict | None = None, *, overwrite: bool = False) -> str:
    """The command line that builds the index, with the two settings it needs.

    Every message that sends a user to build or rebuild the index writes it
    here, so none leaves out ``--gap-hours`` or ``--join-tolerance-days``,
    which the command requires.

    Parameters
    ----------
    manifest : dict, optional
        An index's manifest (:func:`read_manifest`): its two settings are
        written in, to rebuild the index as it was built. ``None`` writes
        placeholders.
    overwrite : bool
        Add ``--overwrite``, which a rebuild over an existing index needs.

    Returns
    -------
    str
        One line, the dataset folder as ``<folder>``.

    >>> index_command()
    'python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours <hours> --join-tolerance-days <days>'
    >>> index_command({"gap_hours": 6.0, "join_tolerance_days": 7.0}, overwrite=True)
    'python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours 6 --join-tolerance-days 7 --overwrite'
    """
    gap = (manifest or {}).get("gap_hours")
    join = (manifest or {}).get("join_tolerance_days")
    words = [INDEX_COMMAND, "--data-root <folder>",
             "--gap-hours " + ("<hours>" if gap is None else f"{float(gap):g}"),
             "--join-tolerance-days " + ("<days>" if join is None else f"{float(join):g}")]
    if overwrite:
        words.append("--overwrite")
    return " ".join(words)


def _shown(value) -> str:
    """A setting as the command line types it (``6``, not ``6.0``), for the index's status."""
    return f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def manifest_path(root: paths.StorePath) -> paths.StorePath:
    return paths.join(root, MANIFEST_PATH)


def write_manifest(root: paths.StorePath, manifest: dict, *, filesystem=None) -> None:
    """Persist the manifest, sorted and indented so two can be diffed by eye."""
    paths.write_text(manifest_path(root), json.dumps(manifest, indent=2, sort_keys=True), filesystem)


def read_manifest(root: paths.StorePath, *, filesystem=None) -> dict | None:
    """Load the manifest, or ``None`` if nothing readable is there.

    ``None`` does **not** distinguish absent from corrupt; :func:`classify`
    consults existence separately.
    """
    try:
        return json.loads(paths.read_text(manifest_path(root), filesystem))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None


def rebuilt_since(built_from: str | None, root: paths.StorePath, *, filesystem=None) -> str | None:
    """Why tables made from the index built at ``built_from`` were made from another index than the one now on disk.

    ``built_from`` is what the tables' build record says (its setting ``index_built_at``), compared with the
    manifest's ``built_at``. ``None`` where both say the same, or either says nothing: a record that does not say
    which index it was made from (a build from before the key) is unknown, never out of date. The ``eplus`` command
    refuses such tables rather than count them complete, and a page offers to build them again.
    """
    now = _built_again(built_from, root, filesystem)
    return None if now is None else _rebuilt_words(built_from, now)


def index_rebuilt(built_from: str | None, root: paths.StorePath, *, filesystem=None) -> "canonical.StaysOpen | None":
    """:func:`rebuilt_since`, as what stands in the way of a build's record: ``None`` where it says nothing.

    Tables made from another index than the one on disk are rebuilt, never finished: the ``eplus`` command refuses
    them where it finds them complete, and refuses to resume their build, whose fingerprint holds the index's
    ``built_at``. A page asks this to say so before offering either.

    Returns
    -------
    canonical.StaysOpen or None
        :data:`canonical.OPEN_REBUILD` for :data:`canonical.WHY_INPUT_REBUILT`, with both times.
    """
    now = _built_again(built_from, root, filesystem)
    if now is None:
        return None
    said = _rebuilt_words(built_from, now)
    return canonical.StaysOpen(canonical.OPEN_REBUILD, canonical.WHY_INPUT_REBUILT, f"{said[:1].upper()}{said[1:]}.",
                               "Rebuild with --overwrite.", built_from=built_from, built_again=now)


def _built_again(built_from: str | None, root: paths.StorePath, filesystem) -> str | None:
    """When the index on disk was built, where that is not ``built_from``; ``None`` where either says nothing."""
    now = (read_manifest(root, filesystem=filesystem) or {}).get("built_at")
    return None if built_from is None or now is None or built_from == now else now


def _rebuilt_words(built_from: str, now: str) -> str:
    """:func:`rebuilt_since`'s words, for tables made from the index built ``built_from``."""
    return (f"the canonical tables were made from the segment index built {built_from}, and the index was built "
            f"again {now}, so they may not hold the sessions it now describes")


def classify(
    root: paths.StorePath,
    *,
    gap_hours: float | None = None,
    join_tolerance_days: float | None = None,
    participants_sha256: str | None = None,
    n_files: int | None = None,
    filesystem=None,
) -> tuple[Status, str]:
    """Decide whether the index can be trusted, and say why.

    Parameters
    ----------
    root : Path or str
        Dataset root.
    gap_hours, join_tolerance_days, participants_sha256, n_files : optional
        The values being asked for. **``None`` means "do not check this
        one"**, not "expect none" -- a status query that does not know the
        parameters must not report every index stale. ``n_files`` is the
        number of raw-data files the root holds *now*: an index describes the
        root it was built from, so a root that has since gained or lost files
        makes it stale (this root has been observed growing under a sync).

    Returns
    -------
    tuple of (Status, str)
        The status and a reason fit for a run log.
    """
    if not paths.exists(manifest_path(root), filesystem):
        return Status.ABSENT, "not built"
    manifest = read_manifest(root, filesystem=filesystem)
    if manifest is None:
        return Status.STALE, "the marker is not a readable manifest"

    version = manifest.get("manifest_version")
    if version != MANIFEST_VERSION:
        return Status.STALE, f"written in index format {version!r}, and this version of RISE UP writes format {MANIFEST_VERSION}"
    layout = manifest.get("layout_version")
    if layout != LAYOUT_VERSION:
        return Status.STALE, f"built in index layout {layout!r}, and this version of RISE UP reads layout {LAYOUT_VERSION}"

    recorded = manifest.get("columns") or {}
    for table, expected in (("segments", SEGMENT_COLUMNS), ("deployments", DEPLOYMENT_COLUMNS)):
        have = list(recorded.get(table) or [])
        if set(have) != set(expected):
            missing = sorted(set(expected) - set(have))
            extra = sorted(set(have) - set(expected))
            return Status.STALE, (f"{table} columns disagree: missing {', '.join(missing) or 'none'}, "
                                  f"unexpected {', '.join(extra) or 'none'}")

    if gap_hours is not None and manifest.get("gap_hours") != float(gap_hours):
        return (
            Status.STALE,
            f"built with --gap-hours {_shown(manifest.get('gap_hours'))}, asked for --gap-hours "
            f"{_shown(float(gap_hours))}: a different gap cuts the recordings into a different set of sessions",
        )
    if join_tolerance_days is not None and manifest.get("join_tolerance_days") != float(
        join_tolerance_days
    ):
        return (
            Status.STALE,
            f"built with --join-tolerance-days {_shown(manifest.get('join_tolerance_days'))}, asked for "
            f"--join-tolerance-days {_shown(float(join_tolerance_days))}: a different tolerance can match a session "
            "to a different participant",
        )
    if participants_sha256 is not None and manifest.get("participants_sha256") != participants_sha256:
        return (
            Status.STALE,
            "built against a different participants file (sha256 "
            f"{str(manifest.get('participants_sha256'))[:12]}… vs {participants_sha256[:12]}…)",
        )

    if n_files is not None and manifest.get("n_files") != int(n_files):
        return (
            Status.STALE,
            f"built from {manifest.get('n_files')} raw-data files, and the dataset folder now holds "
            f"{int(n_files)}: the index describes a folder that has changed",
        )

    return Status.CURRENT, (
        f"built {manifest.get('built_at')} with --gap-hours {_shown(manifest.get('gap_hours'))} and "
        f"--join-tolerance-days {_shown(manifest.get('join_tolerance_days'))}"
    )


__all__ = [
    "INDEX_COMMAND",
    "LAYOUT_VERSION",
    "MANIFEST_VERSION",
    "Status",
    "build_manifest",
    "classify",
    "index_command",
    "manifest_path",
    "read_manifest",
    "write_manifest",
]
