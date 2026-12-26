"""The Verily Workbench platform: the ``wb`` CLI, workspace resources, store roots.

The Verily Workbench is a **platform**, not a cohort: a workspace on it may
hold any dataset. So what this module knows is the platform's own vocabulary --
the ``wb`` CLI, a registered GCS bucket resource, whether this process runs on
a Workbench VM -- and nothing about any one cohort. In particular it has **no
default bucket**: which bucket a study's data lives in is the study's fact,
passed in by the caller (a cohort pathway keeps its own resource ids).

Every fact here is behind a function call, and the only imports are the
standard library's (``io/paths`` lazily, inside the functions that name a
``gs://`` root), so importing this module costs nothing and shells nothing out. The CLI is located
by :func:`_find_system_wb`, which prefers the system install over ``PATH`` --
running under ``uv run`` puts the virtualenv's ``bin/`` first, and anything
named ``wb`` in there shadows the real one.

Absence must not look like data: :func:`resolve_bucket` returns ``None`` for a
resource that is not registered rather than a fallback bucket, and
:func:`resolve_data_root` raises when it is given neither a root nor a
resource to resolve.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

#: ``resourceType`` value for a GCS bucket.
GCS_BUCKET_TYPE: str = "GCS_BUCKET"

#: Where the Workbench image installs the ``wb`` CLI. Checked before ``PATH``.
SYSTEM_WB_PATH: str = "/usr/bin/wb"


class WorkbenchError(RuntimeError):
    """Raised when the ``wb`` CLI is absent, fails, or returns no such resource."""


def on_workbench() -> bool:
    """Whether this process is running on a Verily Workbench VM.

    Keyed on the CLI the Workbench image installs at :data:`SYSTEM_WB_PATH`,
    which is the cheapest honest signal available: no subprocess, no network,
    one ``stat``.

    **What this is not.** It is not hypervisor detection, and deliberately so.
    "Is this a virtual machine" is both unreliable to answer and the wrong
    question -- a researcher running Linux in a VM on their own laptop is on a
    VM and is still sitting at the machine holding their data, while a governed
    analysis VM is the one place where the local disk is *not* where the data
    lives. What callers actually want to know is which
    of those two they are on, and the platform's own CLI says so.

    Returns
    -------
    bool
        ``True`` when the Workbench CLI is installed at its system location.

    Notes
    -----
    Nothing load-bearing may hang off this. A workspace whose image moves the
    CLI reads as ``False`` here, and a laptop with a file at that path reads as
    ``True`` -- so this may only decide things whose failure is cosmetic, such
    as whether a convenience control is offered. The governance rules that must
    not be got wrong are keyed on the resolved *root* instead
    (``riseup.dashboard.guards.is_governed_root``), which is a fact about where
    the data is rather than a guess about where the code is.
    """
    return os.path.isfile(SYSTEM_WB_PATH) and os.access(SYSTEM_WB_PATH, os.X_OK)


def _find_system_wb() -> str:
    """Locate the Verily Workbench CLI, ignoring anything a virtualenv shadows.

    Returns
    -------
    str
        An absolute path to the system ``wb`` when one is found, otherwise the
        bare name ``"wb"`` so ``subprocess`` resolves it (and raises
        ``FileNotFoundError`` if it cannot).

    Notes
    -----
    **Why this is not just ``["wb",...]``.** Running the driver under
    ``uv run`` prepends the virtualenv's ``bin/`` to ``PATH``. Anything named
    ``wb`` in there -- a console script from an unrelated dependency, a stale
    shim -- shadows the real CLI, and the failure is confusing rather than
    obvious: the resolved binary exists and exits non-zero, so it reads as a
    workspace problem rather than a ``PATH`` problem. The same command run
    directly in the shell works, which sends you looking in the wrong place.

    So the system location wins outright, and the ``PATH`` search that follows
    excludes the active virtualenv. Falling back to the bare name keeps the
    ``FileNotFoundError`` path in :func:`_run_wb` reachable off the Workbench,
    which is what makes the ``wb``-absent branches testable.
    """
    if on_workbench():
        return SYSTEM_WB_PATH

    venv = os.environ.get("VIRTUAL_ENV", "")
    path = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if not (venv and entry.startswith(venv))
    )
    return shutil.which("wb", path=path) or "wb"


def _run_wb(args: list[str]) -> str:
    """Run a ``wb`` subcommand and return its stdout.

    Parameters
    ----------
    args : list of str
        Arguments after the ``wb`` executable, e.g.
        ``["resource", "list", "--format=JSON"]``.

    Returns
    -------
    str
        Captured stdout.

    Raises
    ------
    WorkbenchError
        If ``wb`` cannot be found or exits non-zero. Raised rather than
        returning a sentinel: every caller here needs the answer, and a silent
        empty result would be indistinguishable from a workspace with no
        resources.

    Notes
    -----
    The failure message quotes the *resolved* binary rather than the bare name,
    because which ``wb`` ran is exactly the question when it misbehaves (see
    :func:`_find_system_wb`). It also falls back to stdout when stderr is empty:
    the CLI reports some errors on stdout, and an exit code with no accompanying
    text is the least useful thing this can hand back.
    """
    wb_bin = _find_system_wb()
    try:
        result = subprocess.run(
            [wb_bin, *args], capture_output=True, text=True, encoding="utf-8", check=True
        )
    except FileNotFoundError as exc:
        raise WorkbenchError(
            "the `wb` CLI was not found on PATH. This module only runs inside a "
            "Verily Workbench environment; `adapt()` and the synthetic fixtures "
            "are what run elsewhere."
        ) from exc
    except subprocess.CalledProcessError as exc:
        details = (
            (exc.stderr or "").strip()
            or (exc.stdout or "").strip()
            or "no error output provided"
        )
        raise WorkbenchError(
            f"`{wb_bin} {' '.join(args)}` failed with exit code "
            f"{exc.returncode}: {details}"
        ) from exc
    return result.stdout


def list_resources() -> list[dict]:
    """List the workspace's registered resources.

    Returns
    -------
    list of dict
        The parsed ``wb resource list --format=JSON`` payload.

    Raises
    ------
    WorkbenchError
        If ``wb`` is unavailable, fails, or emits unparseable JSON.
    """
    stdout = _run_wb(["resource", "list", "--format=JSON"])
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise WorkbenchError(
            f"could not parse `wb resource list --format=JSON` output: {exc}"
        ) from exc


def resolve_bucket(resource_id: str, *, resources: list[dict] | None = None) -> str | None:
    """Resolve a registered GCS bucket resource to its ``gs://`` URI.

    Parameters
    ----------
    resource_id : str
        Workbench resource id, e.g. ``"my-study-store"``. Not the bucket name:
        the bucket carries a workspace-specific suffix.
    resources : list of dict, optional
        A previously fetched :func:`list_resources` payload, to avoid shelling
        out repeatedly when several lookups happen together.

    Returns
    -------
    str or None
        ``gs://<bucketName>``, or ``None`` when no such resource is registered.

    Notes
    -----
    ``None`` rather than a hardcoded fallback, deliberately: a fallback bucket
    that differs from the one looked up means an environment where ``wb`` is
    unavailable writes to a bucket nobody reads. A missing resource is a fact
    the caller must handle -- see :func:`ensure_bucket`.
    """
    from riseup.preprocessing.io import paths

    for resource in resources if resources is not None else list_resources():
        if resource.get("resourceType") == GCS_BUCKET_TYPE and resource.get("id") == resource_id:
            return f"{paths.GCS_PREFIX}{resource['bucketName']}"
    return None


def workspace_suffix() -> str | None:
    """Return a workspace-unique token, used to name a new bucket.

    GCS bucket names are globally unique, so a resource id alone cannot be one.
    The workspace's Google project id is unique and stable, which makes it the
    natural suffix.

    Returns
    -------
    str or None
        The workspace's Google project id, or ``None`` if ``wb`` reports none.

    Notes
    -----
    Isolated in its own function on purpose: the key ``wb workspace describe``
    uses for this has moved between CLI versions, and this is the single line
    that needs changing if it moves again.
    """
    payload = json.loads(_run_wb(["workspace", "describe", "--format=JSON"]))
    for key in ("googleProjectId", "gcpProjectId", "projectId"):
        value = payload.get(key)
        if value:
            return str(value)
    return None


def validate_root(root: str, *, resources: list[dict] | None = None) -> str:
    """Check an operator-supplied store root before anything is written to it.

    A store of individual-level rows may exist **only** inside the workspace's
    own governed storage. A root resolved from a registered workspace resource
    is there by construction; a root passed by hand is the one input that
    bypasses that, so it is checked here rather than trusted.

    Parameters
    ----------
    root : str
        Store root as supplied, e.g. ``"gs://my-study-store-abc123"``. A prefix
        within a bucket is allowed -- only the bucket is checked.
    resources : list of dict, optional
        A previously fetched :func:`list_resources` payload, to avoid shelling
        out again when the caller already has one.

    Returns
    -------
    str
        The root with any trailing slash removed.

    Raises
    ------
    ValueError
        If ``root`` is not a ``gs://`` URI naming a bucket. This is the check
        that matters most: ``gsutil cp`` treats a local destination as a
        perfectly ordinary copy, so ``--root /home/jupyter/cache`` would write
        individual-level parquet to the VM's disk without erroring -- outside
        governed storage, and into the VM's local disk.
    WorkbenchError
        If the bucket is not a registered workspace resource. Skipped, with a
        printed note, when the ``wb`` CLI is unavailable: off the Workbench
        there is no governed data to misplace, and that is the environment the
        adapters and fixtures are meant to run in.

    Examples
    --------
    >>> validate_root("gs://bucket/sub/", resources=[
    ...     {"resourceType": GCS_BUCKET_TYPE, "id": "cache", "bucketName": "bucket"}
    ... ])
    'gs://bucket/sub'
    """
    from riseup.preprocessing.io import paths

    # The scheme is checked before any normalisation: rstrip("/") turns a bare
    # "gs://" into "gs:", which would then be reported as the wrong problem.
    if not paths.is_gcs(root):
        raise ValueError(
            f"--root must be a gs:// URI; got {root!r}. The store holds "
            "individual-level rows and may only be written to the "
            "workspace's governed storage. A local path would be copied "
            "without error and land outside it."
        )

    remainder = root[len(paths.GCS_PREFIX) :].rstrip("/")
    if not remainder or remainder.startswith("/"):
        raise ValueError(f"--root names no bucket; got {root!r}")

    bucket = remainder.split("/", 1)[0]
    cleaned = f"{paths.GCS_PREFIX}{remainder}"

    try:
        payload = resources if resources is not None else list_resources()
    except WorkbenchError:
        print(
            f"  Note: `wb` is unavailable, so {cleaned} could not be checked "
            "against the registered workspace resources."
        )
        return cleaned

    registered = {
        resource.get("bucketName")
        for resource in payload
        if resource.get("resourceType") == GCS_BUCKET_TYPE
    }
    if bucket not in registered:
        known = ", ".join(sorted(name for name in registered if name)) or "none"
        raise WorkbenchError(
            f"bucket {bucket!r} is not a registered resource in this workspace, "
            "so it is not governed storage and must not receive individual-level "
            f"rows. Registered buckets: {known}. Register it with "
            "`wb resource create gcs-bucket`, or omit --root to resolve the "
            "bucket from the workspace."
        )

    return cleaned


def ensure_bucket(
    resource_id: str,
    *,
    bucket_name: str | None = None,
    create: bool = False,
) -> str:
    """Resolve a bucket resource, optionally creating it if absent.

    A bucket holding individual-level rows may exist **only** inside the
    workspace's own governed storage. Registering it as a workspace resource is
    what puts it there.

    Parameters
    ----------
    resource_id : str
        Workbench resource id to resolve. Required: the platform has no default
        bucket; a study names its own.
    bucket_name : str, optional
        Globally-unique GCS bucket name to use *if* the resource has to be
        created. Defaults to ``<resource_id>-<workspace_suffix()>``.
    create : bool, optional
        Opt in to actually running ``wb resource create gcs-bucket``. Default
        ``False``.

    Returns
    -------
    str
        ``gs://<bucketName>`` of the resolved (or newly created) resource.

    Raises
    ------
    WorkbenchError
        If the resource is absent and ``create`` is ``False`` -- the message
        carries the exact command to run. Also if creation appears to succeed
        but the resource still does not resolve.

    Notes
    -----
    ``create`` defaults to ``False`` because registering a workspace resource is
    outward-facing and not trivially reversible. The default behaviour is to
    tell the operator what to run, not to run it for them.
    """
    resolved = resolve_bucket(resource_id)
    if resolved is not None:
        return resolved

    if bucket_name is None:
        suffix = workspace_suffix()
        bucket_name = f"{resource_id}-{suffix}" if suffix else resource_id

    command = (
        f"wb resource create gcs-bucket --id={resource_id} --bucket-name={bucket_name}"
    )

    if not create:
        raise WorkbenchError(
            f"no GCS bucket resource with id {resource_id!r} is registered in this "
            f"workspace. Register it with:\n\n    {command}\n\n"
            "or re-run with create=True to have this function run that command."
        )

    _run_wb(
        ["resource", "create", "gcs-bucket", f"--id={resource_id}",
         f"--bucket-name={bucket_name}"]
    )

    resolved = resolve_bucket(resource_id)
    if resolved is None:
        raise WorkbenchError(
            f"ran `{command}` but resource {resource_id!r} still does not resolve. "
            "Check `wb resource list` before retrying."
        )
    return resolved


def resolve_data_root(data_root: str | None, *, resource_id: str | None = None):
    """A store root and the filesystem that addresses it, Workbench-aware.

    A root given explicitly is classified by ``io/paths.resolve`` (a local
    :class:`~pathlib.Path`, or a URI beside its ``pyarrow.fs`` filesystem). No
    root is resolved only from a **named** workspace resource: the platform has
    no default bucket, because on a workspace holding another study a default
    would quietly read the wrong one. The generic runners therefore require
    ``--data-root``; a study's own scripts pass their resource id.

    ``io/paths`` stays generic and knows nothing about the Workbench; this is
    the Workbench half. It imports ``paths`` lazily so that importing this
    module costs nothing but the standard library.

    Parameters
    ----------
    data_root : str or None
        A local path, a ``gs://`` URI, or ``None`` to resolve ``resource_id``.
    resource_id : str, optional
        The registered bucket ``None`` means. Without one, ``None`` is refused.

    Returns
    -------
    tuple
        ``(root, filesystem)`` exactly as ``io/paths.resolve`` returns it:
        ``filesystem`` is ``None`` for a local root.

    Raises
    ------
    WorkbenchError
        If no root was given and no resource was named, or the resource does
        not resolve -- off the Workbench, or in a workspace where the bucket is
        not registered.
    """
    from riseup.preprocessing.io import paths

    if data_root:
        return paths.resolve(data_root)
    if resource_id is None:
        raise WorkbenchError(
            "no dataset folder was given, and there is no default one: name it "
            "with --data-root, as a local path or a gs:// URI."
        )
    root = resolve_bucket(resource_id)
    if root is None:
        raise WorkbenchError(
            f"resource {resource_id!r} does not resolve, so there is no default "
            "dataset folder here; pass --data-root."
        )
    return paths.resolve(root)
