"""What a store holds, measured from directory listings alone.

**Why this exists.** Every cohort-scale read in this package is supposed to
state its byte volume *before* it moves anything --
bounded memory is not bounded bytes, and it is the bytes an egress alert counts.
A hardcoded average -- a bytes-per-shard constant measured once, by hand, on
one build of one store -- would answer it wrongly for every other store. This
module measures it instead.

**It reads no data.** Sizes come from directory entries -- ``stat`` locally, the
``FileInfo`` a bucket returns from a listing -- so profiling a cohort-scale store
costs a few requests and zero bytes of content. That is the whole point: the
tool you reach for to decide whether a read is affordable must not itself be
the read.

**Measurement and presentation are separate**: :func:`store_sizes` returns a frame and
:func:`format_tree` renders one. So the arithmetic is unit-testable where a
print statement would not be, and a notebook and a terminal cannot drift apart.

It is deliberately **not** specific to one cohort and does not live in a
pathway. Every root is measured by the same call, and a pathway's
GCS layer serves its *vendor cache*, which is not part of the canonical store
at all. It is also pyarrow-only: pyarrow is a core
dependency and ships ``GcsFileSystem``, so nothing here needs ``gcsfs`` or
``gsutil``.

Examples
--------
Local::

    from riseup.preprocessing.io import tree
    print(tree.format_tree(tree.store_sizes("data/my_study")))

A bucket -- the filesystem is explicit, because a ``gs://`` root without one
would silently collapse to a relative local path::

    import pyarrow.fs
    filesystem, _ = pyarrow.fs.FileSystem.from_uri(root)
    sizes = tree.store_sizes(root, filesystem=filesystem)
    print(tree.format_tree(sizes, max_depth=2))

    gs://<bucket>                                 (1.234 GiB, 1,035 files)
    └── wearables/                                 1.233 GiB    1,034 files
        ├── daily/                                 0.041 GiB       11 files
        ├── epochs/                                1.102 GiB       12 files
        ├── intervals/                             0.085 GiB       11 files
        └── qc/                                    0.005 GiB    1,000 files
"""

import pandas as pd

from riseup.preprocessing.io import paths
from riseup.preprocessing.io.paths import StorePath

#: Byte multiples the renderer understands. Binary, because that is what
#: ``gcloud storage du`` and every figure recorded in this project's docs use.
UNITS: dict[str, int] = {
    "B": 1,
    "KiB": 1024,
    "MiB": 1024**2,
    "GiB": 1024**3,
    "TiB": 1024**4,
}

#: Columns :func:`store_sizes` returns, in order.
SIZE_COLUMNS: list[str] = ["path", "depth", "n_bytes", "n_files"]

#: Columns :func:`file_sizes` returns, in order.
FILE_SIZE_COLUMNS: list[str] = ["path", "n_bytes"]


def file_sizes(
    root: StorePath,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame:
    """Size of every **file** under ``root``, from listings only.

    The per-file counterpart of :func:`store_sizes`, which reports directories.
    Exists so a caller can price a table stored as a *single file* --
    ``wearables/daily.parquet`` has no directory of its own, so the directory
    frame cannot see it (``io/budget.table_bytes``).

    Parameters
    ----------
    root : Path or str
        Any directory, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    pandas.DataFrame
        One row per file, ascending by path: ``path`` (relative to ``root``,
        ``/``-separated) and ``n_bytes``. Empty for an absent root.
        ``frame.attrs["root"]`` carries the root as a string.

    Notes
    -----
    Opens no file -- the same one recursive listing :func:`store_sizes` makes.
    """
    location = paths.location(root, filesystem)
    entries = paths.list_tree(location, filesystem)
    frame = pd.DataFrame(entries, columns=FILE_SIZE_COLUMNS).astype(
        {"path": "string", "n_bytes": "int64"}
    )
    frame.attrs["root"] = str(location)
    return frame


def store_sizes(
    root: StorePath,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame:
    """Recursive size of every directory under ``root``, from listings only.

    Parameters
    ----------
    root : Path or str
        Any directory -- a dataset root, a ``wearables/`` store, a bucket URI.
        A ``gs://`` root **requires** ``filesystem``; without one it raises
        rather than collapsing to a relative local path.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    pandas.DataFrame
        One row per directory, ascending by path, with the root itself as
        ``path == ""`` and ``depth == 0``:

        ``path``
            Directory path relative to ``root``, ``/``-separated.
        ``depth``
            How many levels below ``root``. The root is ``0``.
        ``n_bytes``, ``n_files``
            **Recursive** totals -- everything at or beneath that directory, so
            a parent's figures include its children's and the root row is the
            whole store. Empty directories do not appear, because an object
            store has none to report.

        ``frame.attrs["root"]`` carries the root as a string, which is what
        :func:`format_tree` labels its output with.

    Notes
    -----
    Sizes are **on-disk bytes**, which for the canonical tables means
    zstd-compressed parquet -- not the memory a read of them would take. The
    two differ by roughly an order of magnitude (an epoch shard of tens of MiB
    on disk can take hundreds of MB in pandas), so this answers "how much will move
    through the machine", never "will it fit in RAM".
    """
    location = paths.location(root, filesystem)
    entries = paths.list_tree(location, filesystem)

    totals: dict[str, list[int]] = {"": [0, 0]}
    for relative, n_bytes in entries:
        parts = relative.split("/")[:-1]  # the file's ancestor directories
        totals[""][0] += n_bytes
        totals[""][1] += 1
        for depth in range(len(parts)):
            key = "/".join(parts[: depth + 1])
            bucket = totals.setdefault(key, [0, 0])
            bucket[0] += n_bytes
            bucket[1] += 1

    frame = pd.DataFrame(
        [
            {
                "path": path,
                "depth": 0 if path == "" else path.count("/") + 1,
                "n_bytes": n_bytes,
                "n_files": n_files,
            }
            for path, (n_bytes, n_files) in sorted(totals.items())
        ],
        columns=SIZE_COLUMNS,
    ).astype({"path": "string", "depth": "int64", "n_bytes": "int64", "n_files": "int64"})
    frame.attrs["root"] = str(location)
    return frame


def format_tree(
    sizes: pd.DataFrame,
    *,
    label: str | None = None,
    max_depth: int | None = None,
    unit: str = "GiB",
) -> str:
    """Render :func:`store_sizes`' frame as an indented tree.

    Parameters
    ----------
    sizes : pandas.DataFrame
        From :func:`store_sizes`.
    label : str, optional
        Heading for the root row. Defaults to ``sizes.attrs["root"]``.
    max_depth : int, optional
        Deepest level to show. Trims the **display** only -- every figure shown
        is still the full recursive total, so hiding a cohort's per-participant
        quality records does not change the byte count they contribute.
    unit : str, optional
        One of :data:`UNITS`. Default ``"GiB"``. A fixed unit rather than a
        per-row autoscale, so two rows can be compared by eye.

    Returns
    -------
    str
        Without a trailing newline, so the caller decides.

    Raises
    ------
    ValueError
        If ``unit`` is not one of :data:`UNITS`.
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {sorted(UNITS)}, got {unit!r}")
    divisor = UNITS[unit]
    # Bytes are integers; a multiple of them is not. "410.000 B" reads as a
    # measurement precision nobody has.
    precision = 0 if unit == "B" else 3

    shown = sizes if max_depth is None else sizes[sizes["depth"] <= max_depth]
    rows = {str(row.path): row for row in shown.itertuples()}

    root_row = rows.get("")
    heading = label if label is not None else sizes.attrs.get("root", "")
    if root_row is None:
        return f"{heading}  (empty)"

    lines = [
        f"{heading}  ({root_row.n_bytes / divisor:,.{precision}f} {unit}, "
        f"{root_row.n_files:,} files)"
    ]

    def children(parent: str) -> list[str]:
        prefix = f"{parent}/" if parent else ""
        return sorted(
            path
            for path in rows
            if path and path.startswith(prefix) and "/" not in path[len(prefix):]
        )

    # Rendered in two passes so the size column can be aligned: a ragged tree
    # is the thing you are reading it to compare, and eye-comparing numbers at
    # different indents is exactly what an aligned column is for.
    branches: list[tuple[str, int, int]] = []

    def render(parent: str, indent: str) -> None:
        entries = children(parent)
        for position, path in enumerate(entries):
            last = position == len(entries) - 1
            row = rows[path]
            name = path.rsplit("/", 1)[-1]
            branches.append(
                (f"{indent}{'└── ' if last else '├── '}{name}/", row.n_bytes, row.n_files)
            )
            render(path, indent + ("    " if last else "│   "))

    render("", "")
    if branches:
        # Character count, not byte count: the connectors are multi-byte.
        width = max(len(stem) for stem, _, _ in branches)
        lines.extend(
            f"{stem:<{width}}  {n_bytes / divisor:>10,.{precision}f} {unit}  "
            f"{n_files:>9,} files"
            for stem, n_bytes, n_files in branches
        )
    return "\n".join(lines)
