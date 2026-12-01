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
        return Status.STALE, f"manifest_version {version!r}, this code writes {MANIFEST_VERSION}"
    layout = manifest.get("layout_version")
    if layout != LAYOUT_VERSION:
        return Status.STALE, f"built under index layout {layout!r}, this code reads {LAYOUT_VERSION}"

    recorded = manifest.get("columns") or {}
    for table, expected in (("segments", SEGMENT_COLUMNS), ("deployments", DEPLOYMENT_COLUMNS)):
        have = list(recorded.get(table) or [])
        if set(have) != set(expected):
            missing = sorted(set(expected) - set(have))
            extra = sorted(set(have) - set(expected))
            return Status.STALE, f"{table} columns disagree: missing {missing}, unexpected {extra}"

    if gap_hours is not None and manifest.get("gap_hours") != float(gap_hours):
        return (
            Status.STALE,
            f"built at gap_hours={manifest.get('gap_hours')!r}, asked for {float(gap_hours)!r} "
            "-- a different cut is a different set of deployments",
        )
    if join_tolerance_days is not None and manifest.get("join_tolerance_days") != float(
        join_tolerance_days
    ):
        return (
            Status.STALE,
            f"built at join_tolerance_days={manifest.get('join_tolerance_days')!r}, asked for "
            f"{float(join_tolerance_days)!r} -- a different join is a different ownership",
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
            f"built from {manifest.get('n_files')} raw-data files, the root now holds "
            f"{int(n_files)} -- the index describes a root that has changed",
        )

    return Status.CURRENT, (
        f"built {manifest.get('built_at')} at gap_hours={manifest.get('gap_hours')}, "
        f"join_tolerance_days={manifest.get('join_tolerance_days')}"
    )


__all__ = [
    "LAYOUT_VERSION",
    "MANIFEST_VERSION",
    "Status",
    "build_manifest",
    "classify",
    "manifest_path",
    "read_manifest",
    "write_manifest",
]
