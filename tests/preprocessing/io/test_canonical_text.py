"""Reading canonical tables saved as CSV or TSV: each column as its declared type, or refused with the reason.

Built on copies of the longitudinal demo saved as text the ways other software saves them: pandas' ``to_csv``, and
R's ``write.csv``, which writes a midnight as the date alone among times written in full. A copy that keeps every value
reads back as the parquet demo reads; a copy that breaks a rule is refused with a message naming the table, the column
and how many rows.
"""

from __future__ import annotations

import json
import pathlib
import re

import pandas as pd
import pytest

from riseup.demo import longitudinal
from riseup.demo import write as demo_write
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

TABLES = ("epochs", "intervals", "daily")


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> dict[str, pd.DataFrame]:
    """The demo's canonical tables, as the parquet folder reads them."""
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-longitudinal"
    demo_write.write_root(root, longitudinal.build(0, n_participants=4, n_days=56, progress=False), command="test")
    return canonical.read_canonical_tables(root, tables=list(TABLES), progress=False)


def _text_folder(folder: pathlib.Path, tables: dict[str, pd.DataFrame], *, fmt: str = "csv") -> pathlib.Path:
    """``tables`` saved by pandas into a new dataset folder declaring ``fmt``."""
    (folder / "wearables" / "epochs").mkdir(parents=True)
    (folder / "dataset_description.json").write_text(
        json.dumps({"Name": "copy", "TabularFileFormat": fmt}), encoding="utf-8", newline="\n")
    for name, frame in tables.items():
        length = int(frame["epoch_length_s"].iloc[0]) if name == "epochs" else None
        path = canonical.canonical_path(folder, name, tabular_format=fmt, epoch_length_s=length)
        frame.to_csv(path, sep="," if fmt == "csv" else "\t", index=False, lineterminator="\n")
    return folder


def _epochs_file(folder: pathlib.Path, fmt: str = "csv") -> pathlib.Path:
    return canonical.canonical_path(folder, "epochs", tabular_format=fmt, epoch_length_s=3600)


def _edit(path: pathlib.Path, edit) -> None:
    """Change the text of one file as written, every cell a string."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(frame)
    frame.to_csv(path, index=False, lineterminator="\n")


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_copy_reads_back_as_the_parquet_folder(tmp_path, demo, fmt):
    folder = _text_folder(tmp_path / "copy", demo, fmt=fmt)
    read = canonical.read_canonical_tables(folder, tables=list(TABLES), validate=True, progress=False)
    for name in TABLES:
        pd.testing.assert_frame_equal(read[name], demo[name], check_exact=True)


def test_a_copy_r_wrote_with_midnights_as_dates_is_refused_and_says_how_to_write_it(tmp_path, demo):
    folder = _text_folder(tmp_path / "copy", demo)
    path = _epochs_file(folder)
    path.write_text(path.read_text(encoding="utf-8").replace(" 00:00:00", ""), encoding="utf-8", newline="\n")
    midnights = int((demo["epochs"]["timestamp"].dt.hour == 0).sum())
    with pytest.raises(schema.SchemaError) as refused:
        canonical.read_canonical_tables(folder, tables=["epochs"], progress=False)
    message = str(refused.value)
    assert message.startswith(f"epochs: 'timestamp' holds {midnights:,} time(s) written as the date alone")
    assert "2025-03-03 00:00:00" in message and 'format(x, "%Y-%m-%d %H:%M:%S")' in message


def test_r_s_true_and_false_are_read_and_a_date_column_may_hold_dates_alone(tmp_path, demo):
    folder = _text_folder(tmp_path / "copy", demo)
    daily = canonical.canonical_path(folder, "daily", tabular_format="csv")
    _edit(daily, lambda f: f.__setitem__("is_valid_day", f["is_valid_day"].str.upper()))
    assert "TRUE" in daily.read_text(encoding="utf-8") and not re.search(r"\d{4}-\d{2}-\d{2} 00:00:00", daily.read_text(encoding="utf-8"))
    read = canonical.read_canonical_tables(folder, tables=["daily"], validate=True, progress=False)["daily"]
    pd.testing.assert_frame_equal(read, demo["daily"], check_exact=True)


@pytest.mark.parametrize("missing", ["", "NA"])
def test_a_missing_value_in_a_true_or_false_column_is_refused(tmp_path, demo, missing):
    """``is_valid_day`` and ``night_qc_pass`` say true or false on every row: pandas would read a gap as True."""
    folder = _text_folder(tmp_path / "copy", demo)
    _edit(canonical.canonical_path(folder, "daily", tabular_format="csv"),
          lambda f: f.loc.__setitem__((f.index[:3], "is_valid_day"), missing))
    with pytest.raises(schema.SchemaError, match="daily: 'is_valid_day' is missing on 3 row"):
        canonical.read_canonical_tables(folder, tables=["daily"], progress=False)
    _edit(canonical.canonical_path(folder, "intervals", tabular_format="csv"),
          lambda f: f.loc.__setitem__((f.index[:1], "night_qc_pass"), "maybe"))
    with pytest.raises(schema.SchemaError, match="intervals: 'night_qc_pass' holds 1 value.s. that are not true or"):
        canonical.read_canonical_tables(folder, tables=["intervals"], progress=False)


def test_a_missing_wear_flag_stays_missing(tmp_path, demo):
    folder = _text_folder(tmp_path / "copy", demo)
    _edit(_epochs_file(folder), lambda f: f.loc.__setitem__((f.index[f["wear_flag"] != ""][:2], "wear_flag"), ""))
    read = canonical.read_canonical_tables(folder, tables=["epochs"], validate=True, progress=False)["epochs"]
    assert str(read["wear_flag"].dtype) == "boolean"
    assert int(read["wear_flag"].isna().sum()) == int(demo["epochs"]["wear_flag"].isna().sum()) + 2


def test_identifiers_are_read_as_text(tmp_path, demo):
    epochs = demo["epochs"].assign(participant_id=demo["epochs"]["participant_id"].str.replace("demo-", "", regex=False))
    folder = _text_folder(tmp_path / "copy", {"epochs": epochs})
    read = canonical.read_canonical_tables(folder, tables=["epochs"], validate=True, progress=False)["epochs"]
    assert read["participant_id"].iloc[0] == "001"
    assert list(canonical.cohort_participants(folder, epoch_length_s=3600)["participant_id"])[:1] == ["001"]


@pytest.mark.parametrize(("column", "value", "says"), [
    ("steps", "lots", "'steps' holds 1 value(s) that are not numbers"),
    ("n_valid_minutes", "30.5", "'n_valid_minutes' holds 1 value(s) that are not whole numbers"),
    ("epoch_length_s", "", "'epoch_length_s' is missing on 1 row(s)"),
    ("timestamp", "03/03/2025 08:00", "'timestamp' holds 1 value(s) that are not a date and time"),
])
def test_a_value_that_cannot_be_cast_is_refused_with_its_column(tmp_path, demo, column, value, says):
    folder = _text_folder(tmp_path / "copy", demo)
    _edit(_epochs_file(folder), lambda f: f.loc.__setitem__((f.index[5], column), value))
    with pytest.raises(schema.SchemaError) as refused:
        canonical.read_canonical_tables(folder, tables=["epochs"], progress=False)
    assert str(refused.value).startswith(f"epochs: {says}")


def test_a_time_with_a_zone_is_refused_in_text_and_under_validate_in_parquet(tmp_path, demo):
    folder = _text_folder(tmp_path / "copy", demo)
    path = _epochs_file(folder)
    path.write_text(re.sub(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})", r"\1T\2Z", path.read_text(encoding="utf-8")),
                    encoding="utf-8", newline="\n")
    with pytest.raises(schema.SchemaError, match="'timestamp' holds .* time.s. with a time zone"):
        canonical.read_canonical_tables(folder, tables=["epochs"], progress=False)

    folder = tmp_path / "zoned"
    _text_folder(folder, {}, fmt="parquet")
    zoned = demo["epochs"].assign(timestamp=demo["epochs"]["timestamp"].dt.tz_localize("UTC"))
    zoned.to_parquet(_epochs_file(folder, "parquet"), index=False)
    with pytest.raises(schema.SchemaError, match="'timestamp' holds .* time.s. with a time zone"):
        canonical.read_canonical_tables(folder, tables=["epochs"], validate=True, progress=False)
    with pytest.raises(TypeError):  # without validate, as pandas refuses it
        canonical.read_canonical_tables(folder, tables=["epochs"], progress=False)


def test_a_file_named_for_another_epoch_length_is_refused_under_validate(tmp_path, demo):
    folder = _text_folder(tmp_path / "misnamed", {}, fmt="parquet")
    demo["epochs"].to_parquet(canonical.canonical_path(folder, "epochs", tabular_format="parquet", epoch_length_s=60),
                              index=False)
    with pytest.raises(schema.SchemaError, match=r"epochs: the file is named for epochs of 60 s \(epoch_60s\), but "
                                                 r"its rows hold epochs of 3600 s"):
        canonical.read_canonical_tables(folder, tables=["epochs"], validate=True, progress=False)
    # Without validate it reads, as before: the name is the caller's to trust.
    assert len(canonical.read_canonical_tables(folder, tables=["epochs"], progress=False)["epochs"]) == len(demo["epochs"])


def test_a_column_named_in_columns_that_the_file_does_not_hold_is_refused(tmp_path, demo):
    folder = _text_folder(tmp_path / "copy", {"epochs": demo["epochs"].drop(columns="session_id")})
    with pytest.raises(schema.SchemaError, match=r"epochs: missing column\(s\) session_id; the file holds "
                                                 r"participant_id, timestamp, epoch_length_s, "):
        canonical.derive_coverage(folder, epoch_length_s=3600, progress=False)
    with pytest.raises(ValueError, match=r"^epochs declares no column\(s\) stepz, hr$"):
        canonical.read_canonical_tables(folder, tables=["epochs"], columns=["stepz", "hr"], progress=False)


def test_deriving_coverage_with_check_epochs_refuses_epochs_off_the_clock_and_writes_nothing(tmp_path, demo):
    epochs = demo["epochs"].copy()
    epochs.loc[epochs.index[10], "timestamp"] += pd.Timedelta(minutes=30)
    folder = _text_folder(tmp_path / "copy", {"epochs": epochs}, fmt="parquet")
    epochs.to_parquet(_epochs_file(folder, "parquet"), index=False)
    _epochs_file(folder).unlink(missing_ok=True)
    with pytest.raises(schema.SchemaError, match="epochs: every timestamp must lie on the 3600 s epoch grid"):
        canonical.derive_coverage(folder, epoch_length_s=3600, check_epochs=True, progress=False)
    assert not canonical.canonical_path(folder, "coverage", tabular_format="parquet", epoch_length_s=3600).exists()


def test_a_parquet_file_with_a_gap_in_a_true_or_false_column_is_refused_under_validate(tmp_path, demo):
    """Saved from R, a logical NA is a null in parquet; cast as it is read, it would become True or False."""
    folder = _text_folder(tmp_path / "copy", {}, fmt="parquet")
    daily = demo["daily"].astype({"is_valid_day": object})
    daily.loc[daily.index[:2], "is_valid_day"] = None
    daily.to_parquet(canonical.canonical_path(folder, "daily", tabular_format="parquet"), index=False)
    with pytest.raises(schema.SchemaError, match="daily: 'is_valid_day' is missing on 2 row"):
        canonical.read_canonical_tables(folder, tables=["daily"], validate=True, progress=False)
    # A plain read casts as it always has.
    read = canonical.read_canonical_tables(folder, tables=["daily"], progress=False)["daily"]
    assert str(read["is_valid_day"].dtype) == "bool"
