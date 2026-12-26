"""The canonical coverage table: its builder and its gate.

In-memory fixtures throughout, two of them golden: a session-day shared by two sessions (a
shape a real recording can have), and a worked example of holes and partial days. The last tests run the builder over the real local
stores and skip without them.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import coverage
from riseup.preprocessing.windowing import segments

T = pd.Timestamp


def _epochs(spans, *, epoch_length_s, participant_id="sub-001", session_id="ses-001"):
    """Canonical epochs over half-open ``[start, end)`` spans, one row per epoch slot."""
    stamps = np.concatenate(
        [pd.date_range(T(a), T(b), freq=f"{epoch_length_s}s", inclusive="left").to_numpy() for a, b in spans]
    )
    n = len(stamps)
    frame = pd.DataFrame({c: pd.Series([pd.NA] * n) for c in schema.EPOCH_COLUMNS})
    frame["participant_id"] = participant_id
    frame["session_id"] = session_id
    frame["timestamp"] = stamps
    frame["epoch_length_s"] = epoch_length_s
    frame["source"] = "test"
    for column, dtype in schema.EPOCH_DTYPES.items():
        if dtype == "float64":
            frame[column] = np.nan
    return frame.astype(schema.EPOCH_DTYPES)


def _rows(table):
    """The table as plain tuples, for comparison with a hand-written expectation."""
    return [
        (r.session_id if not pd.isna(r.session_id) else None, r.date, r.first_epoch, r.last_epoch_end, r.n_epochs)
        for r in table.itertuples()
    ]


# --- golden ------------------------------------------------------------------


def test_two_sessions_on_one_day_get_a_row_each():
    """A day two sessions share: one session ends at 09:00 and the next starts at 11:00. Each keeps
    its own edges, which is what each session's block needs."""
    epochs = pd.concat(
        [
            _epochs([("2026-06-01 10:00", "2026-06-02 09:00")], epoch_length_s=60, session_id="ses-002"),
            _epochs([("2026-06-02 11:00", "2026-06-03 06:00")], epoch_length_s=60, session_id="ses-003"),
        ],
        ignore_index=True,
    )
    table = coverage.build_coverage_table(epochs, 60)
    schema.assert_canonical_coverage(table)
    assert _rows(table) == [
        ("ses-002", T("2026-06-01"), T("2026-06-01 10:00"), T("2026-06-02 00:00"), 14 * 60),
        ("ses-002", T("2026-06-02"), T("2026-06-02 00:00"), T("2026-06-02 09:00"), 9 * 60),
        ("ses-003", T("2026-06-02"), T("2026-06-02 11:00"), T("2026-06-03 00:00"), 13 * 60),
        ("ses-003", T("2026-06-03"), T("2026-06-03 00:00"), T("2026-06-03 06:00"), 6 * 60),
    ]


def test_the_worked_example():
    """Hourly, 1 Mar from 14:00, a 1-day hole, a 4-day hole, 31 Mar until 19:00.
    26 rows; the empty days have none."""
    epochs = _epochs(
        [("2026-03-01 14:00", "2026-03-10"), ("2026-03-11", "2026-03-21"), ("2026-03-25", "2026-03-31 19:00")],
        epoch_length_s=3600,
    )
    table = coverage.build_coverage_table(epochs, 3600)
    schema.assert_canonical_coverage(table)
    assert len(table) == 26
    assert not set(pd.date_range("2026-03-21", "2026-03-24")) & set(table["date"])
    assert T("2026-03-10") not in set(table["date"])
    first, last = table.iloc[0], table.iloc[-1]
    assert (first.first_epoch, first.last_epoch_end, first.n_epochs) == (T("2026-03-01 14:00"), T("2026-03-02"), 10)
    assert (last.first_epoch, last.last_epoch_end, last.n_epochs) == (T("2026-03-31"), T("2026-03-31 19:00"), 19)
    complete = (table["first_epoch"] == table["date"]) & (table["last_epoch_end"] == table["date"] + pd.Timedelta(1, "D"))
    assert int(complete.sum()) == 24


# --- the builder's rules -------------------------------------------------------


def test_any_row_counts_as_recorded_and_a_hole_inside_a_day_keeps_its_edges():
    """Presence, not validity: a day holding only non-wear is recorded. A hole inside a day
    lowers n_epochs and leaves first and last alone."""
    epochs = _epochs([("2026-01-01 00:00", "2026-01-01 06:00"), ("2026-01-01 20:00", "2026-01-02 00:00")],
                     epoch_length_s=3600)
    epochs["wear_flag"] = pd.array([False] * len(epochs), dtype="boolean")
    table = coverage.build_coverage_table(epochs, 3600)
    assert _rows(table) == [("ses-001", T("2026-01-01"), T("2026-01-01"), T("2026-01-02"), 10)]


@pytest.mark.parametrize("drop_session", [False, True])
def test_a_null_or_absent_session_is_one_unnamed_session(drop_session):
    epochs = _epochs([("2026-01-01", "2026-01-03")], epoch_length_s=3600, session_id=None)
    epochs["session_id"] = pd.array([pd.NA] * len(epochs), dtype="string")
    if drop_session:
        epochs = epochs.drop(columns="session_id")
    table = coverage.build_coverage_table(epochs, 3600)
    schema.assert_canonical_coverage(table)
    assert len(table) == 2 and table["session_id"].isna().all()


def test_order_and_participants_do_not_matter():
    a = _epochs([("2026-01-01", "2026-01-03")], epoch_length_s=3600, participant_id="sub-002")
    b = _epochs([("2026-01-02 12:00", "2026-01-04")], epoch_length_s=3600, participant_id="sub-001")
    one = coverage.build_coverage_table(pd.concat([a, b], ignore_index=True), 3600)
    two = coverage.build_coverage_table(pd.concat([b, a], ignore_index=True).sample(frac=1, random_state=0), 3600)
    pd.testing.assert_frame_equal(one, two)
    assert one["participant_id"].tolist() == ["sub-001"] * 2 + ["sub-002"] * 2


def test_the_keys_alone_give_the_same_table():
    """A backfill reads only participant_id, session_id and timestamp."""
    epochs = _epochs([("2026-01-01 05:00", "2026-01-03")], epoch_length_s=60)
    whole = coverage.build_coverage_table(epochs, 60)
    keys = coverage.build_coverage_table(epochs[["participant_id", "session_id", "timestamp"]], 60)
    pd.testing.assert_frame_equal(whole, keys)


def test_an_empty_frame_gives_a_typed_empty_table():
    empty = pd.DataFrame(columns=schema.EPOCH_COLUMNS).astype(schema.EPOCH_DTYPES)
    table = coverage.build_coverage_table(empty, 60)
    assert table.empty and list(table.columns) == schema.COVERAGE_COLUMNS
    schema.assert_canonical_coverage(table)


def test_the_resolution_must_agree_with_the_frame():
    epochs = _epochs([("2026-01-01", "2026-01-02")], epoch_length_s=60)
    with pytest.raises(ValueError, match="^epochs carries epoch_length_s 60, but .* one resolution per table"):
        coverage.build_coverage_table(epochs, 3600)
    mixed = pd.concat([epochs.iloc[:1], epochs.iloc[:1].assign(epoch_length_s=3600)], ignore_index=True)
    with pytest.raises(ValueError, match="^epochs carries epoch_length_s 60, 3600, but"):
        coverage.build_coverage_table(mixed, 60)
    with pytest.raises(ValueError, match="positive whole number"):
        coverage.build_coverage_table(epochs, 0)
    with pytest.raises(ValueError, match=r"^epochs is missing required column\(s\) participant_id, timestamp$"):
        coverage.build_coverage_table(epochs.drop(columns=["participant_id", "timestamp"]), 60)


def test_recorded_days_agree_with_the_segments_definition():
    """Until segments reads coverage rows, its own extractor must name the same days."""
    epochs = pd.concat(
        [
            _epochs([("2026-06-01 10:00", "2026-06-02 08:41")], epoch_length_s=60, session_id="ses-002"),
            _epochs([("2026-06-02 11:23", "2026-06-04")], epoch_length_s=60, session_id="ses-003"),
        ],
        ignore_index=True,
    )
    table = coverage.build_coverage_table(epochs, 60)
    days = segments.recorded_days_from_epochs(epochs)
    key = ["participant_id", "session_id", "date"]
    pd.testing.assert_frame_equal(
        table[key].sort_values(key).reset_index(drop=True), days[key].sort_values(key).reset_index(drop=True)
    )


# --- the gate ----------------------------------------------------------------


def _valid():
    return coverage.build_coverage_table(
        pd.concat(
            [
                _epochs([("2026-01-01 10:00", "2026-01-03")], epoch_length_s=3600),
                _epochs([("2026-01-01", "2026-01-02")], epoch_length_s=3600, participant_id="sub-002"),
            ],
            ignore_index=True,
        ),
        3600,
    )


def _broken(change):
    table = _valid()
    change(table)
    return table


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.drop(columns="n_epochs", inplace=True), "missing required"),
        (lambda t: t.__setitem__("n_epochs", t["n_epochs"].astype("float64")), "wrong dtype"),
        (lambda t: t.loc.__setitem__((0, "participant_id"), "sub 001"), "must match"),
        (lambda t: t.loc.__setitem__((1, "first_epoch"), t.loc[0, "first_epoch"]), "must be unique"),
        (lambda t: t.loc.__setitem__((0, "date"), T("2026-01-01 10:00")), "at midnight"),
        (lambda t: t.loc.__setitem__((0, "last_epoch_end"), T("2026-01-02 01:00")), "inside its own date"),
        (lambda t: t.loc.__setitem__((0, "first_epoch"), T("2026-01-01 10:30")), "epoch grid"),
        (lambda t: t.loc.__setitem__((0, "n_epochs"), 99), "n_epochs"),
        (lambda t: t.loc.__setitem__((0, "epoch_length_s"), 60), "exactly one epoch_length_s"),
    ],
)
def test_the_gate_refuses(change, message):
    with pytest.raises(schema.SchemaError, match=message):
        schema.assert_canonical_coverage(_broken(change))


def test_the_gate_refuses_two_sessions_over_the_same_hours():
    """The protection session_id would otherwise give. Two deployments whose hours interleave
    repeat no timestamp, so the epochs key cannot catch them; this gate does, and the epochs
    gate applies the same rule to the session-days it would produce."""
    first = _epochs([("2026-01-01 00:00", "2026-01-01 12:00")], epoch_length_s=3600, session_id="ses-001")
    first = first[~first["timestamp"].dt.hour.isin([6, 7])]
    second = _epochs([("2026-01-01 06:00", "2026-01-01 08:00")], epoch_length_s=3600, session_id="ses-002")
    epochs = pd.concat([first, second], ignore_index=True).sort_values("timestamp", ignore_index=True)
    table = coverage.build_coverage_table(epochs, 3600)
    with pytest.raises(schema.SchemaError, match="overlap in time"):
        schema.assert_canonical_coverage(table)
    with pytest.raises(schema.SchemaError, match="overlap within a day"):
        schema.assert_canonical_epochs(epochs)


def test_the_gate_refuses_an_unsorted_table():
    table = _valid().iloc[::-1].reset_index(drop=True)
    with pytest.raises(schema.SchemaError, match="monotonically increasing"):
        schema.assert_canonical_coverage(table)


def test_the_gate_names_no_participant():
    table = _broken(lambda t: t.loc.__setitem__((0, "n_epochs"), 99))
    with pytest.raises(schema.SchemaError) as raised:
        schema.assert_canonical_coverage(table)
    assert "sub-001" not in str(raised.value)


# --- the real local stores ------------------------------------------------------


@pytest.mark.parametrize("epoch_length_s", [60, 3600])
def test_the_icl_store_gives_a_conformant_table(icl_store, epoch_length_s):
    epochs = canonical.read_canonical_tables(
        icl_store, tables=["epochs"], epoch_length_s=epoch_length_s, progress=False
    )["epochs"]
    table = coverage.build_coverage_table(epochs, epoch_length_s)
    schema.assert_canonical_coverage(table)
    assert int(table["n_epochs"].sum()) == len(epochs)
