"""Compare two builds of a canonical store: which rows and values a rebuild moved.

Read-only. ``--before`` is a copy of an earlier build (a directory holding its
``wearables/``, as a snapshot taken before a rebuild), ``--after`` the dataset
root as it is now. For every canonical table both hold (each ``epochs`` and
``coverage`` resolution, ``intervals``, ``daily``, and ``sessions`` when both
have one), the report gives:

- the rows only one side has, by the table's key (``(participant_id,
  timestamp)`` for ``epochs``, ``(participant_id, night_date)`` for
  ``intervals``, ``(participant_id, date)`` for ``daily``, and
  ``schema.COVERAGE_KEY`` and ``schema.SESSIONS_KEY``);
- per column, over the rows both sides have: how many changed, how many became
  null or stopped being null, and for a number or a time the change's mean,
  median, largest absolute value and its 5th and 95th percentiles (a time in
  seconds); for a boolean, how many went each way.

Every number is an aggregate over rows; no row, participant id or value of a
single participant is printed, so on a governed root the report is the kind
of output that may be shown (still a researcher's judgement before anything
leaves).

Usage::

    python scripts/compare_canonical_stores.py \\
        --before /path/to/snapshot/ICL --after data/ICL

``--tables`` limits the tables, ``--atol`` makes two floats within that
distance equal (default 0: any change counts), and ``--batch-size`` sets how
many participants are read at a time. It reads both stores whole, so it
states the bytes first and refuses above the byte budget like every
cohort-scale reader (``io/budget``: ``--byte-budget-gib``,
``--force-full-read``); it takes local roots only. It writes nothing, so it
has no ``OVERWRITE`` guard.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import openmp

openmp.load_torch_first()  # before anything brings in skdh (riseup/models/openmp.py says why)

from riseup.preprocessing import schema  # noqa: E402
from riseup.preprocessing.io import budget, canonical  # noqa: E402

#: Each table's row key: the uniqueness its gate enforces.
TABLE_KEYS: dict[str, list[str]] = {
    "epochs": ["participant_id", "timestamp"],
    "coverage": list(schema.COVERAGE_KEY),
    "intervals": ["participant_id", "night_date"],
    "daily": ["participant_id", "date"],
    "sessions": list(schema.SESSIONS_KEY),
}


@dataclass
class ColumnChange:
    """What changed in one column, accumulated over participant batches."""

    n_compared: int = 0
    n_changed: int = 0
    n_became_null: int = 0
    n_became_value: int = 0
    true_to_false: int = 0
    false_to_true: int = 0
    deltas: list[np.ndarray] = field(default_factory=list)
    kind: str = "other"


@dataclass
class TableChange:
    """What changed in one table."""

    n_before: int = 0
    n_after: int = 0
    n_only_before: int = 0
    n_only_after: int = 0
    n_both: int = 0
    n_rows_changed: int = 0
    columns: dict[str, ColumnChange] = field(default_factory=dict)
    only_before_columns: list[str] = field(default_factory=list)
    only_after_columns: list[str] = field(default_factory=list)


def _kind(series: pd.Series) -> str:
    """``"bool"``, ``"number"``, ``"time"`` or ``"other"`` for a column."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "time"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    return "other"


def _as_float(series: pd.Series, kind: str) -> np.ndarray:
    """A number column as float, a time column as seconds; a null is NaN."""
    if kind == "time":
        return (pd.to_datetime(series) - pd.Timestamp(0)).dt.total_seconds().to_numpy(dtype="float64")
    return series.to_numpy(dtype="float64", na_value=np.nan)


def _compare_column(before: pd.Series, after: pd.Series, change: ColumnChange, atol: float) -> np.ndarray:
    """Add one aligned pair of columns (same rows, same order) to ``change``; return which rows moved."""
    kind = _kind(after) if _kind(after) == _kind(before) else "other"
    change.kind = kind
    b_null = before.isna().to_numpy()
    a_null = after.isna().to_numpy()
    both = ~b_null & ~a_null
    differs = b_null != a_null
    if kind in ("number", "time"):
        delta = _as_float(after, kind) - _as_float(before, kind)
        moved = both & (np.abs(delta) > atol)
        change.deltas.append(delta[moved])
    elif kind == "bool":
        b = before.fillna(False).to_numpy(dtype=bool)
        a = after.fillna(False).to_numpy(dtype=bool)
        moved = both & (b != a)
        change.true_to_false += int((moved & b).sum())
        change.false_to_true += int((moved & a).sum())
    else:
        as_text = lambda x: x.astype("string").fillna("").to_numpy(dtype=object)  # noqa: E731
        moved = both & (as_text(before) != as_text(after))
    change.n_compared += len(after)
    change.n_changed += int((moved | differs).sum())
    change.n_became_null += int((~b_null & a_null).sum())
    change.n_became_value += int((b_null & ~a_null).sum())
    return moved | differs


def _participants(root: Path, table: str, epoch_length_s: int | None, fmt: str) -> list[str]:
    frame = canonical.read_canonical_tables(
        root, tables=[table], epoch_length_s=epoch_length_s, tabular_format=fmt,
        columns=["participant_id"], progress=False,
    )[table]
    return sorted(frame["participant_id"].astype(str).unique())


def _read(root: Path, table: str, epoch_length_s: int | None, fmt: str, ids: list[str]) -> pd.DataFrame:
    return canonical.read_canonical_tables(
        root, tables=[table], epoch_length_s=epoch_length_s, tabular_format=fmt,
        participant_ids=ids, progress=False,
    )[table]


def compare_table(
    before_root: Path, after_root: Path, table: str, *, epoch_length_s: int | None, fmt: str,
    atol: float, batch_size: int,
) -> TableChange:
    """Compare one table of two stores, participant batch by participant batch."""
    key = TABLE_KEYS[table]
    ids_before = _participants(before_root, table, epoch_length_s, fmt)
    ids_after = _participants(after_root, table, epoch_length_s, fmt)
    ids = sorted(set(ids_before) | set(ids_after))
    out = TableChange()
    batches = [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]
    label = table if epoch_length_s is None else f"{table} {epoch_length_s}s"
    with tqdm(total=len(ids), desc=label, unit="participant") as bar:
        for batch in batches:
            before = _read(before_root, table, epoch_length_s, fmt, batch)
            after = _read(after_root, table, epoch_length_s, fmt, batch)
            out.n_before += len(before)
            out.n_after += len(after)
            if not out.columns and not out.only_before_columns and not out.only_after_columns:
                out.only_before_columns = [c for c in before.columns if c not in after.columns]
                out.only_after_columns = [c for c in after.columns if c not in before.columns]
            merged = before.merge(after, on=key, how="outer", suffixes=("__before", "__after"),
                                  indicator=True)
            out.n_only_before += int((merged["_merge"] == "left_only").sum())
            out.n_only_after += int((merged["_merge"] == "right_only").sum())
            matched = merged[merged["_merge"] == "both"]
            out.n_both += len(matched)
            any_moved = np.zeros(len(matched), dtype=bool)
            for column in after.columns:
                if column in key or column not in before.columns:
                    continue
                change = out.columns.setdefault(column, ColumnChange())
                any_moved |= _compare_column(matched[f"{column}__before"], matched[f"{column}__after"],
                                             change, atol)
            out.n_rows_changed += int(any_moved.sum())
            bar.update(len(batch))
    return out


def _tables_to_compare(before_root: Path, after_root: Path, fmt: str, wanted: list[str] | None):
    """``(table, epoch_length_s, (state before, state after))`` for every table either store holds.

    The states are ``io/canonical.canonical_table_state``'s; a table is compared
    only when it is ``complete`` on both sides.
    """
    entries = []
    lengths = sorted(set(canonical.available_epoch_lengths(before_root, tabular_format=fmt))
                     | set(canonical.available_epoch_lengths(after_root, tabular_format=fmt)))
    for table in (*canonical.CANONICAL_TABLES, *canonical.OPTIONAL_TABLES):
        if wanted and table not in wanted:
            continue
        for length in (lengths if table in canonical.PER_RESOLUTION_TABLES else [None]):
            states = tuple(canonical.canonical_table_state(root, table, epoch_length_s=length,
                                                           tabular_format=fmt)
                           for root in (before_root, after_root))
            if states != ("absent", "absent"):
                entries.append((table, length, states))
    return entries


def _fmt(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.6g}"


def report(table: str, epoch_length_s: int | None, change: TableChange) -> list[str]:
    """The report's lines for one table."""
    name = table if epoch_length_s is None else f"{table} ({epoch_length_s} s)"
    lines = [f"## {name}",
             f"rows: {change.n_before} before, {change.n_after} after; "
             f"{change.n_only_before} only before, {change.n_only_after} only after, "
             f"{change.n_both} in both (by {', '.join(TABLE_KEYS[table])}), "
             f"{change.n_rows_changed} of them with a changed value"]
    if change.only_before_columns or change.only_after_columns:
        lines.append(f"columns only before: {change.only_before_columns}; only after: "
                     f"{change.only_after_columns}")
    moved = {c: v for c, v in change.columns.items() if v.n_changed}
    if not moved:
        lines.append("no value changed in the rows both hold")
        return lines
    lines.append("| column | rows changed | became null | became a value | change: mean | median "
                 "| p5 | p95 | max abs | true to false | false to true |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for column, v in moved.items():
        deltas = np.concatenate(v.deltas) if v.deltas else np.array([])
        stats = (["—"] * 5 if deltas.size == 0 else
                 [_fmt(deltas.mean()), _fmt(np.median(deltas)), _fmt(np.percentile(deltas, 5)),
                  _fmt(np.percentile(deltas, 95)), _fmt(np.abs(deltas).max())])
        unit = " (s)" if v.kind == "time" else ""
        flips = [str(v.true_to_false), str(v.false_to_true)] if v.kind == "bool" else ["—", "—"]
        lines.append(f"| `{column}`{unit} | {v.n_changed} of {v.n_compared} | {v.n_became_null} | "
                     f"{v.n_became_value} | " + " | ".join(stats) + " | " + " | ".join(flips) + " |")
    unchanged = [c for c, v in change.columns.items() if not v.n_changed]
    if unchanged:
        lines.append(f"unchanged: {', '.join(unchanged)}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--before", type=Path, required=True,
                        help="a copy of the earlier build: a directory holding its wearables/")
    parser.add_argument("--after", type=Path, required=True, help="the dataset root as built now")
    parser.add_argument("--tables", nargs="+", choices=sorted(TABLE_KEYS), default=None,
                        help="only these tables (default: every canonical table both hold)")
    parser.add_argument("--atol", type=float, default=0.0,
                        help="two numbers within this distance are equal (default 0)")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="participants read at a time (default 50)")
    budget.add_budget_arguments(parser)
    return parser


def run(args: argparse.Namespace) -> int:
    for side in (args.before, args.after):
        if not (side / "wearables").is_dir():
            print(f"{side} holds no wearables/ store", file=sys.stderr)
            return 1
    fmt = canonical.dataset_tabular_format(args.after)
    sizes = [budget.table_bytes(side) for side in (args.before, args.after)]
    estimated = None if None in sizes else sum(sizes)
    print(f"# Canonical store comparison\nbefore: {args.before}\nafter: {args.after}\n"
          f"reads: {'?' if estimated is None else budget.human(estimated)} (both stores, whole)\n")
    refused = budget.refusal(estimated, force=args.force_full_read, budget=budget.budget_from_args(args),
                             hint="the same command with --tables daily intervals", root=args.after)
    if refused:
        print(refused, file=sys.stderr)
        return 1
    for table, length, states in _tables_to_compare(args.before, args.after, fmt, args.tables):
        if states != ("complete", "complete"):
            name = table if length is None else f"{table} ({length} s)"
            print(f"## {name}\nnot compared: before is {states[0]}, after is {states[1]}\n")
            continue
        change = compare_table(args.before, args.after, table, epoch_length_s=length, fmt=fmt,
                               atol=args.atol, batch_size=args.batch_size)
        print("\n".join(report(table, length, change)) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
