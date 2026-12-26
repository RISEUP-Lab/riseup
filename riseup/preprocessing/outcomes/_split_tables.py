"""What the tables beside a split's matched sets share: how one declares what it holds, says which split it is of, and is
written and read back.

A study may keep what it knows of a split's matched controls in a table beside the matched sets: their care before a
start (``outcomes.control_care``) or windows of their days (``outcomes.control_windows``). Each is one parquet file
under ``splits/`` that holds, in its own metadata, a record: the split it was written for (its name and two
fingerprints), what the table declares, the version of its rows and what the study recorded of how they were built. The
rows, their gate and their version are each table's own.
"""

from __future__ import annotations

import io as _io
import json
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths
from riseup.preprocessing.outcomes import split_files

#: What names a matched set's member: a control of two sets is a member of each.
MEMBER_KEY: list[str] = ["set_id", "participant_id"]


def checked_labellings(description: str, labellings: t.Iterable[str], what: str) -> tuple[str, ...]:
    """The labellings one entry of a table declares, once they and its description are checked; ``what`` names the
    entry in the message (``"a characteristic"``).

    Raises
    ------
    ValueError
        A description without words; no labelling, one named twice, or one that is not an identifier.
    """
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"{what}'s description says what it is, in words; got {description!r}")
    if isinstance(labellings, str):
        raise ValueError(f"{what}'s labellings are a list of names, got {labellings!r}")
    names = tuple(labellings)
    if not names or len(set(names)) != len(names) or not all(
            isinstance(n, str) and schema.ID_PATTERN.fullmatch(n) for n in names):
        raise ValueError(f"{what} names the labellings whose matched sets it covers, each once; got {labellings!r}")
    return names


def controls(matched_sets: pd.DataFrame, labellings: t.Iterable[str], where: str) -> dict[str, pd.MultiIndex]:
    """``{labelling: (set_id, participant_id) of every control of its matched sets}``, sorted; a labelling of no set
    refused."""
    own = matched_sets.loc[(matched_sets["role"].astype(str) == "control").to_numpy(dtype=bool)]
    held = set(matched_sets["labelling"].astype(str))
    out = {}
    for labelling in sorted(set(labellings)):
        if labelling not in held:
            raise ValueError(f"{where}: the split's matched sets hold none of {labelling!r}; they are of {sorted(held)}")
        mine = own.loc[(own["labelling"].astype(str) == labelling).to_numpy(dtype=bool), MEMBER_KEY]
        out[labelling] = pd.MultiIndex.from_arrays(
            [mine["set_id"].to_numpy(dtype="int64"), mine["participant_id"].astype(str).to_numpy(dtype=object)],
            names=MEMBER_KEY).sort_values()
    return out


def split_codes(frozen: split_files.FrozenSplit) -> dict[str, str]:
    """The split a table is written for, by name and by the two fingerprints it is held to (the matched sets' read off
    the freeze record, against which ``split_files.read_matched_sets`` has checked the file)."""
    return {"split": frozen.name, "assignment_hash": frozen.assignment_hash,
            "matching_hash": (frozen.record or {})[split_files.MATCHING_RECORD_KEY]}


def plain_source(source: t.Mapping[str, t.Any] | None, where: str) -> dict[str, t.Any]:
    """What a study records of how it built a table, as JSON reads it back; anything else refused."""
    try:
        return json.loads(json.dumps(dict(source or {})))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: source must be JSON-serialisable: {error}") from None


def write(root: paths.StorePath, frozen: split_files.FrozenSplit, rows: pd.DataFrame, *, file: str, key: bytes,
          record: t.Mapping[str, t.Any], held_version: t.Callable[[], str], filesystem=None, overwrite: bool = False,
          dry_run: bool = False) -> str:
    """Write gated ``rows`` as ``splits/<file>`` with ``record`` and the split's codes under the metadata key ``key``,
    and return the record's ``version``.

    A file that holds the same record but for its ``source`` is not written again: it is read through its own gate
    (``held_version``, the table's reader), so a file changed since is never taken for it.

    Raises
    ------
    FileExistsError
        Another table is there and ``overwrite`` is not set.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    record = {**split_codes(frozen), **record}
    path = paths.join(root, split_files.SPLITS_DIRNAME, file)
    if paths.exists(path, filesystem):
        held = (pq.read_table(_io.BytesIO(paths.read_bytes(path, filesystem))).schema.metadata or {}).get(key)
        held = {} if held is None else json.loads(held.decode("utf-8"))
        if {k: v for k, v in held.items() if k != "source"} == {k: v for k, v in record.items() if k != "source"}:
            return held_version()
        if not overwrite:
            raise FileExistsError(f"{split_files.SPLITS_DIRNAME}/{file} exists and holds another table: pass "
                                  "overwrite=True to replace it")
    if dry_run:
        return record["version"]
    table = pa.Table.from_pandas(rows, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           key: json.dumps(record, sort_keys=True).encode("utf-8")})
    buffer = _io.BytesIO()
    pq.write_table(table, buffer)
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    return record["version"]


def read(root: paths.StorePath, frozen: split_files.FrozenSplit, *, file: str, key: bytes, what: str, writer: str,
         filesystem=None, byte_budget: int | None = None,
         force_full_read: bool = False) -> tuple[pd.DataFrame, dict[str, t.Any], pd.DataFrame]:
    """``splits/<file>`` as stored, its record and the split's matched sets, the split it names checked against
    ``frozen``. ``what`` names the table in a message (``"table of its controls' care"``) and ``writer`` the function
    that writes it. The caller gates the rows and holds them to the record's ``version`` (:func:`check_version`).

    Raises
    ------
    FileNotFoundError
        No such file, or no matched sets.
    ValueError
        The matched sets not frozen, or changed; over the byte budget (``io.budget.OverBudget``); a file without a
        record; a table written for another split, other sets or other matched sets.
    """
    import pyarrow.parquet as pq

    where = f"{split_files.SPLITS_DIRNAME}/{file}"
    path = paths.join(root, split_files.SPLITS_DIRNAME, file)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"split {frozen.name!r} has no {what}: {where} does not exist")
    message = budget.refusal(paths.size(path, filesystem), force=force_full_read, budget=byte_budget,
                             hint="raise the budget for this one file", force_flag="force_full_read=True",
                             budget_flag="byte_budget", root=path)
    if message:
        raise budget.OverBudget(message)
    sets = split_files.read_matched_sets(frozen, root, filesystem=filesystem, byte_budget=byte_budget,
                                         force_full_read=force_full_read)
    table = pq.read_table(_io.BytesIO(paths.read_bytes(path, filesystem)))
    held = (table.schema.metadata or {}).get(key)
    if held is None:
        raise ValueError(f"{where} records neither its split nor what it holds: write it with {writer}")
    record = json.loads(held.decode("utf-8"))
    differ = {k: (record.get(k), v) for k, v in split_codes(frozen).items() if record.get(k) != v}
    if differ:
        raise ValueError(f"{where} was written for another split: " + "; ".join(
            f"its {k} is {theirs}, the split's {mine}" for k, (theirs, mine) in differ.items()))
    return table.to_pandas(), record, sets


def check_version(version: str, record: t.Mapping[str, t.Any], where: str) -> None:
    """Refuse rows whose version is not the one their record was written with."""
    if version != record.get("version"):
        raise ValueError(f"{where} holds rows {version}, and was written with {record.get('version')}: the file changed "
                         "after it was written")
