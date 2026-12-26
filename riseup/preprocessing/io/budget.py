"""The byte budget: what a read of a store will move, and whether to allow it.

Every cohort-scale read in this package states its byte volume before it moves
anything, so that a large read is made deliberately. Reading the
project's own bucket into the VM stays inside the perimeter: its bytes cost time,
and memory, not bytes, is the limit cohort-scale work is designed around; the
budget makes the volume visible and the choice explicit. Listings supply the
measurement (``paths.list_tree``, which ``io/tree.py`` is built on); this module
is the arithmetic and the policy on top of it, in one place.

Everything a runner needs to price a read comes from here:

- :func:`table_bytes` -- on-disk bytes of one table, or of the whole store,
  from directory listings alone.
- :func:`estimate_read_bytes` -- that figure prorated to a shard selection,
  with an optional per-shard fallback for a store the listing cannot reach.
- :func:`select_shards` -- the deterministic ``spread``/``prefix`` sampler.
- :func:`refusal` -- the standard message when an estimate is over budget,
  or ``None`` when the read may proceed; :class:`OverBudget` -- what a read
  refused over the budget raises with it.
- :func:`add_budget_arguments` / :func:`budget_from_args` -- the two flags every
  command that reads a store takes (``--byte-budget-gib``, ``--force-full-read``),
  so "the budget" means one thing on every command line.
- :func:`human` -- bytes as ``MiB``/``GiB`` for a report line.

**Opens no file.** Like ``io/tree.py``, the tool you reach for to decide
whether a read is affordable must not itself be the read.
"""

from __future__ import annotations

import argparse
import typing as t

from riseup.preprocessing.io import paths
from riseup.preprocessing.io.paths import StorePath

#: Read volume above which a run must be asked for explicitly: a speed bump that
#: makes a large read deliberate, not a measured limit. Raised per run with
#: ``--byte-budget-gib``, lifted with ``--force-full-read``.
BYTE_BUDGET_WARN: int = 3 * 1024**3

#: The two ways :func:`select_shards` can pick a sample.
SHARD_SELECTIONS: tuple[str, ...] = ("spread", "prefix")


class OverBudget(ValueError):
    """The error raised when a read is over the byte budget, or cannot be priced; the message says which.

    The byte budget is the most RISE UP reads at once without being asked to:
    3 GiB, unless the caller gives another. It is a ``ValueError``, so a caller
    that catches ``ValueError`` catches it too.
    """

    # A runner catches it by name, so the same refusal exits with one code whichever read met it first.


def table_bytes(
    root: StorePath, *, table: str | None = None, filesystem=None,
    epoch_length_s: int | None = None,
) -> int | None:
    """On-disk bytes of one canonical table, or of the whole store.

    Parameters
    ----------
    root : Path or str
        Dataset root, local or ``gs://``.
    table : str, optional
        ``"epochs"``, ``"daily"`` or ``"intervals"`` prices that table's
        directory. ``None`` (default) prices ``wearables/`` -- all three -- which
        is what a reader folding every table should ask for.
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.
    epoch_length_s : int, optional
        For a table stored once per resolution (``epochs``, ``coverage``:
        ``canonical.PER_RESOLUTION_TABLES``), price only that resolution's file
        or shard directory (``epochs/epoch_3600s``). ``None`` prices every
        resolution together, an upper bound: on a store holding both, the price
        of an hourly read would otherwise include the minute table. Ignored for
        any other table.

    Returns
    -------
    int or None
        Bytes, or ``None`` when the listing holds no such directory -- a store
        reached over a filesystem that cannot list, or a root that has no store.
        ``None`` rather than ``0`` on purpose: a zero would price the read as
        free and let it past every budget.

    Notes
    -----
    Lists only what it prices -- ``wearables/`` for the whole store, the table's
    own directory for one table -- never the dataset root, whose listing grows
    with everything beside the store (``runs/`` with every experiment,
    ``wearables/qc/`` with a JSON per participant) and costs a bucket a request
    per thousand objects, at every priced read. A sharded table is a directory,
    and ``epochs`` always has one (``wearables/epochs/epoch_60s.parquet`` sits
    inside it), but a single-file ``daily`` or ``intervals`` is
    ``wearables/daily.parquet`` with no directory of its own: that file is priced
    alone, never the store or the root -- on a raw-sensor root the root would
    overstate it by orders of magnitude, ``sourcedata/`` included.
    """
    # A URI with no filesystem raises here (paths.location), as the root's listing did.
    store = paths.join(paths.location(root, filesystem), paths.WEARABLES_DIRNAME)
    try:
        if table is None:
            return _total(paths.list_tree(store, filesystem))
        here = paths.list_tree(paths.join(store, table), filesystem)
        if epoch_length_s is not None:
            from riseup.preprocessing.io import canonical

            if table in canonical.PER_RESOLUTION_TABLES:
                # One resolution: its shard directory, else its single file.
                stem = canonical.table_stem(table, epoch_length_s=epoch_length_s)
                inside = _total([entry for entry in here if entry[0].startswith(f"{stem}/")])
                if inside is not None:
                    return inside
                files = dict(here)
                for suffix in paths.SUPPORTED_FORMATS:
                    if f"{stem}.{suffix}" in files:
                        return int(files[f"{stem}.{suffix}"])
                return None
        total = _total(here)
        if total is not None:
            return total
        # The single-file layout: the table is one file directly under the store.
        files = {name for name, is_file in paths.list_dir(store, filesystem) if is_file}
        for suffix in paths.SUPPORTED_FORMATS:
            if f"{table}.{suffix}" in files:
                return int(paths.size(paths.join(store, f"{table}.{suffix}"), filesystem))
        return None
    except (FileNotFoundError, OSError):
        return None


def _total(entries: list[tuple[str, int]]) -> int | None:
    """The bytes of a listing's files, or ``None`` for an empty listing: no file, no price."""
    return int(sum(n_bytes for _, n_bytes in entries)) if entries else None


def prorate(n_bytes: int, n_selected: int, n_total: int) -> int:
    """``n_bytes`` scaled to ``n_selected`` of ``n_total`` shards.

    A per-shard average from what is on disk today. Shards are not equal --
    where ids are issued in order, shard order tracks enrolment date, so a prefix is a biased sample --
    which is why :func:`select_shards` defaults to ``spread``, where the average
    is honest.
    """
    return int(n_bytes / max(n_total, 1) * n_selected)


def estimate_read_bytes(
    root: StorePath,
    *,
    n_selected: int,
    n_total: int,
    table: str | None = None,
    filesystem=None,
    fallback_bytes_per_shard: int | None = None,
    epoch_length_s: int | None = None,
) -> int | None:
    """Bytes a selection of shards will move, measured where possible.

    Parameters
    ----------
    root, table, filesystem, epoch_length_s
        As :func:`table_bytes`.
    n_selected, n_total : int
        The shards to read and the shards the store holds.
    fallback_bytes_per_shard : int, optional
        Per-shard figure to use when the store cannot be listed. ``None``
        (default) returns ``None`` in that case, so the caller decides whether an
        unpriced read may go ahead.

    Returns
    -------
    int or None
    """
    measured = table_bytes(root, table=table, filesystem=filesystem, epoch_length_s=epoch_length_s)
    if measured is None:
        if fallback_bytes_per_shard is None:
            return None
        return n_selected * int(fallback_bytes_per_shard)
    return prorate(measured, n_selected, n_total)


def parse_shards(spec: str | None) -> list[int] | None:
    """``"0-49"``, ``"3"``, ``"0-9,20,30-32"`` -> a sorted list of shard numbers.

    The one parser of a ``--shards`` range, shared by every runner and script that
    can do a cohort-scale job in chunks, so each chunk stays under the byte budget.
    ``None`` (no flag) means every shard.

    Raises
    ------
    ValueError
        A part that is not a shard number or a range of two, a range with an
        open end (``"0-"``), or one running backwards (``"5-3"``), which would
        name no shard and so read as a chunk with nothing to do.
    """
    if spec is None:
        return None
    wanted: set[int] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        lo, dash, hi = part.partition("-")
        try:
            first = int(lo)
            last = int(hi) if dash else first
        except ValueError:
            raise ValueError(f"{part!r} is not a shard number or a range of them, e.g. '0-79' or '0-9,20'") from None
        if last < first:
            raise ValueError(f"{part!r} runs backwards and names no shard; write {last}-{first}")
        wanted.update(range(first, last + 1))
    return sorted(wanted)


def shards_argument(text: str) -> str:
    """The ``type=`` of a ``--shards`` flag: the text unchanged, once :func:`parse_shards` accepts it.

    A malformed range is then refused by argparse, naming the flag, with the
    runners' "bad arguments" exit code 2, before anything is read.
    """
    try:
        parse_shards(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return text


def select_shards(all_shards: list[int], n: int, mode: str = "spread") -> list[int]:
    """Choose which shards to read.

    Parameters
    ----------
    all_shards : list of int
        Every shard the store holds, ascending.
    n : int
        How many to take. Clamped to ``[1, len(all_shards)]``.
    mode : {"spread", "prefix"}, optional
        ``"spread"`` (default) takes ``n`` evenly spaced across the whole range;
        ``"prefix"`` takes the first ``n``.

    Returns
    -------
    list of int
        Ascending, deduplicated.

    Raises
    ------
    ValueError
        If ``mode`` is not one of :data:`SHARD_SELECTIONS`, or ``all_shards`` is
        empty.

    Notes
    -----
    **``spread`` is the default because a prefix is a biased sample.** Shards are
    numbered by lexicographic ``participant_id``; where a cohort issues its ids
    in order they correlate with enrolment date, and an early shard's
    participants can hold markedly more epochs each than a late one's.
    Deterministic rather than randomised, so two runs of one command are
    comparable.

    Examples
    --------
    >>> select_shards(list(range(10)), 3, "spread")
    [0, 4, 9]
    >>> select_shards(list(range(10)), 3, "prefix")
    [0, 1, 2]
    """
    if mode not in SHARD_SELECTIONS:
        raise ValueError(f"mode must be one of {SHARD_SELECTIONS}, got {mode!r}")
    if not all_shards:
        raise ValueError("all_shards is empty; there is nothing to select from")
    n = max(1, min(n, len(all_shards)))
    if mode == "prefix":
        return list(all_shards[:n])
    if n == 1:
        return [all_shards[0]]
    step = (len(all_shards) - 1) / (n - 1)
    return sorted({all_shards[round(i * step)] for i in range(n)})


def human(n_bytes: float) -> str:
    """Bytes as ``GiB`` for a cohort, ``MiB`` for a fixture that would read as zero."""
    if n_bytes >= 1024**3:
        return f"{n_bytes / 1024**3:,.2f} GiB"
    return f"{n_bytes / 1024**2:,.1f} MiB"


def refusal(
    estimated: int | None,
    *,
    force: bool,
    hint: str,
    budget: int | None = None,
    force_flag: str = "--force-full-read",
    budget_flag: str = "--byte-budget-gib",
    root: StorePath | None = None,
    writes: bool = False,
) -> str | None:
    """The message to print when a read is over budget, or ``None`` to proceed.

    The same budget prices what a run would write (``writes=True``): the
    vectors a foundation model's run stores, for instance. The refusal is the
    same; its words say "write", and an unpriced write says what was not
    priced ("how much it would write is unknown") on every root.

    The refusal is the same on every root; its **words** follow the root's kind.
    Only a ``gs://`` root is read "through the VM" of a governed workspace, so
    only there does the message mention a governed platform's monitoring. On a local
    root an unpriced read is a listing that found no such table (a store that
    is absent, or reached through a link the listing could not follow), and the
    message says that instead of speaking of a VM on a laptop.

    Parameters
    ----------
    estimated : int or None
        From :func:`estimate_read_bytes`. ``None`` -- the store could not be
        priced -- is refused like an over-budget read, because an unpriced read
        is the one the rule exists to stop.
    force : bool
        Whether the operator acknowledged the volume (``--force-full-read``).
    hint : str
        One line naming the cheaper alternative, e.g.
        ``"python -m riseup.run.check_tables --data-root <root> --shards 25"``.
        Empty where there is none: the message then says only how to allow the
        read.
    budget : int, optional
        ``None`` (default) reads :data:`BYTE_BUDGET_WARN` **at call time**, so a
        test can lower the module constant and every runner sees it.
    force_flag : str, optional
        The flag's spelling in the message.
    budget_flag : str, optional
        The spelling of the flag that raises the budget, in the message.
    root : Path or str, optional
        The root being read, which chooses the wording: a ``gs://`` URI, or
        ``None`` (the kind is not known), keeps the platform sentence; any other
        root drops it.
    writes : bool, optional
        Whether ``estimated`` is what the run would write rather than read.
        Default ``False``.

    Returns
    -------
    str or None
        Multi-line text for ``stderr``, or ``None`` when the read may go ahead.
    """
    if budget is None:
        budget = BYTE_BUDGET_WARN
    if force:
        return None
    if estimated is not None and estimated <= budget:
        return None
    governed = root is None or paths.is_gcs(root)
    over = "" if estimated is None else f" (budget {human(budget)})"
    verb, noun = ("write", "write") if writes else ("read", "read")
    if governed:
        volume = "could not be priced" if estimated is None else f"would {verb} about {human(estimated)}"
        unknown = ": how much it would write is unknown" if estimated is None and writes else ""
        why = (
            f"error: this run {volume} through the VM{over}{unknown}.\n"
            f"       A {noun} this large through the VM is one a governed platform may\n"
            "       flag: make it deliberately.\n\n"
        )
    elif estimated is None and writes:
        why = "error: this run could not be priced: how much it would write is unknown.\n\n"
    elif estimated is None:
        why = (
            "error: this run could not be priced: the store's listing holds no such table,\n"
            "       so how much it would read is unknown.\n\n"
        )
    else:
        why = f"error: this run would {verb} about {human(estimated)}{over}.\n\n"
    return (
        why
        + (f"       A smaller {noun} answers the same question:\n           {hint}\n\n" if hint else "")
        + f"       If you really want this {noun}, raise {budget_flag} or add {force_flag}."
    )


_GIB = 1024**3


def _positive_gib(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number of GiB: {text!r}") from error
    if not value > 0:
        raise argparse.ArgumentTypeError(f"the byte budget must be positive, got {text!r}")
    return value


def add_budget_arguments(parser: "argparse.ArgumentParser | argparse._ArgumentGroup") -> None:
    """Add ``--byte-budget-gib`` and ``--force-full-read`` to a parser or argument group.

    The one declaration of both flags, so every command that prices a read
    offers the same two and :func:`budget_from_args` reads them the same way.
    ``--byte-budget-gib`` raises (or lowers) the threshold; ``--force-full-read``
    lifts it entirely. Unset, the budget is :data:`BYTE_BUDGET_WARN`, read at
    call time by :func:`refusal`.
    """
    # Written into the help, in the form ``run._entry``'s formatters give a default: the option's own default is
    # ``None`` (the budget is read when the command runs), for which they show nothing.
    default_gib = BYTE_BUDGET_WARN / _GIB
    parser.add_argument(
        "--byte-budget-gib", type=_positive_gib, default=None, metavar="GIB",
        help=f"Refuse a read above this many GiB (default: {default_gib:g}).",
    )
    parser.add_argument(
        "--force-full-read", action="store_true",
        help="Permit a read of any size, past the byte budget.",
    )


def budget_from_args(args: t.Any) -> int | None:
    """The byte budget ``args`` asks for, or ``None`` for the default.

    ``None`` rather than :data:`BYTE_BUDGET_WARN` itself, so :func:`refusal`
    reads the constant at call time and a test that lowers it is seen by every
    command.
    """
    gib = getattr(args, "byte_budget_gib", None)
    return None if gib is None else int(gib * _GIB)


def budget_in_force(args: t.Any) -> int | None:
    """The budget a command ran under, in bytes, for a record: ``None`` when
    ``--force-full-read`` lifted it. Unlike :func:`budget_from_args`, the default
    is resolved to :data:`BYTE_BUDGET_WARN`, because a record must say what applied.
    """
    if getattr(args, "force_full_read", False):
        return None
    chosen = budget_from_args(args)
    return BYTE_BUDGET_WARN if chosen is None else chosen
