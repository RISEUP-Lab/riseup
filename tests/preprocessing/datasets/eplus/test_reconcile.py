"""The visit-row join -- pure, no fixture files, no ``fastavro``."""

import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus.materialize import _reconcile as rec
from riseup.preprocessing.datasets.eplus.materialize._constants import AMBIGUOUS
from riseup.preprocessing.datasets.eplus.materialize._constants import DEPLOYMENT_DTYPES
from riseup.preprocessing.datasets.eplus.materialize._constants import EXTRA_DEPLOYMENT
from riseup.preprocessing.datasets.eplus.materialize._constants import MATCHED
from riseup.preprocessing.datasets.eplus.materialize._constants import UNKNOWN_CODE


def _deployments(specs: list[tuple[str, str, str, float]], *, offsets_s: str = "3600") -> pd.DataFrame:
    """``(code, serial, start_utc, hours)`` per deployment, its files at ``offsets_s``."""
    rows = []
    for i, (code, sn, start, hours) in enumerate(specs):
        s = pd.Timestamp(start, tz="UTC")
        rows.append(
            {
                "deployment_id": f"{code}-{sn[-3:]}-{s.strftime('%Y%m%dT%H%M')}",
                "code": code, "device_sn": sn, "device_sn_suffix": sn[-3:],
                "start_utc": s, "end_utc": s + pd.to_timedelta(float(hours), unit="h"),
                "duration_h": hours, "gap_before_h": float("nan"), "n_files": 1, "n_bytes": 100 + i,
                "timezone_offsets_s": offsets_s, "n_timezone_offsets": len(offsets_s.split(";")),
                "participant_id": pd.NA, "visit_date": pd.NaT,
                "visit_offset_days": float("nan"), "reconciliation": pd.NA,
            }
        )
    return pd.DataFrame(rows, columns=list(DEPLOYMENT_DTYPES)).astype(DEPLOYMENT_DTYPES)


def _visits(rows: list[tuple]) -> pd.DataFrame:
    """``(participant_id, code, device_sn cell, timestamp)`` per row -- exactly the
    four columns the pathway requires, and nothing tied to a data-capture tool."""
    out = pd.DataFrame(
        [
            {"participant_id": r[0], "session_id": r[1], "device_sn": r[2],
             "timestamp": pd.Timestamp(r[3]) if r[3] is not None else pd.NaT}
            for r in rows
        ]
    )
    out["participant_id"] = out["participant_id"].astype("string")
    out["session_id"] = out["session_id"].astype("string")
    return out


SN = "X00002"


def test_a_visit_inside_the_span_matches_at_offset_zero():
    deps = _deployments([("ZZZ_521", SN, "2024-02-05 15:10", 58)])
    out, report = rec.reconcile(deps, _visits([("ZZZ_012", "ZZZ_521", "002", "2024-02-06 10:00")]), tolerance_days=7)
    assert out.loc[0, "reconciliation"] == MATCHED
    assert out.loc[0, "participant_id"] == "ZZZ_012"
    assert out.loc[0, "visit_offset_days"] == 0.0
    assert out.loc[0, "visit_date"] == pd.Timestamp("2024-02-06")
    assert report["n_visit_rows_matched"] == 1 and report["deployments"][MATCHED]["n_deployments"] == 1


def test_the_nearest_visit_within_tolerance_wins_and_the_offset_is_signed():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    visits = _visits([("P1", "A", "002", "2024-03-05 10:00"), ("P1", "A", "002", "2024-03-14 10:00")])
    out, _ = rec.reconcile(deps, visits, tolerance_days=7)
    # 2 days after the end beats 5 days before the start.
    assert out.loc[0, "visit_date"] == pd.Timestamp("2024-03-14")
    assert out.loc[0, "visit_offset_days"] == 2.0


def test_the_span_is_read_on_the_devices_local_days():
    # Worn 2024-06-01 11:00 to 2024-06-02 00:30 local (+7200 s): 09:00 to 22:30
    # UTC on 2024-06-01. The return visit, 2024-06-02 10:00 local, falls on the
    # span's last local day.
    deps = _deployments([("A", SN, "2024-06-01 09:00", 13.5)], offsets_s="7200")
    out, _ = rec.reconcile(deps, _visits([("P1", "A", "002", "2024-06-02 10:00")]), tolerance_days=7)
    assert out.loc[0, "reconciliation"] == MATCHED
    assert out.loc[0, "visit_offset_days"] == 0.0


def test_the_visit_inside_the_local_span_beats_one_a_local_day_before_it():
    # The same deployment; one person's visits the local day before the span
    # and on its last local day. Read on UTC days the two would tie at one day
    # each and the earlier would be recorded.
    deps = _deployments([("A", SN, "2024-06-01 09:00", 13.5)], offsets_s="7200")
    visits = _visits([("P1", "A", "002", "2024-05-31 10:00"), ("P1", "A", "002", "2024-06-02 10:00")])
    out, _ = rec.reconcile(deps, visits, tolerance_days=7)
    assert out.loc[0, "visit_date"] == pd.Timestamp("2024-06-02")
    assert out.loc[0, "visit_offset_days"] == 0.0


def test_a_span_across_a_spring_forward_ends_on_the_later_offsets_day():
    # 2024-03-30 22:30 UTC (23:30 at +3600) to 2024-03-31 22:30 UTC, by then at
    # +7200: 00:30 on 2024-04-01 local.
    deps = _deployments([("A", SN, "2024-03-30 22:30", 24)], offsets_s="3600;7200")
    out, _ = rec.reconcile(deps, _visits([("P1", "A", "002", "2024-04-01 10:00")]), tolerance_days=7)
    assert out.loc[0, "visit_offset_days"] == 0.0


def test_beyond_tolerance_is_an_extra_deployment_of_a_known_code():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    out, report = rec.reconcile(deps, _visits([("P1", "A", "002", "2024-04-30 10:00")]), tolerance_days=7)
    assert out.loc[0, "reconciliation"] == EXTRA_DEPLOYMENT
    assert out.loc[0, "participant_id"] is pd.NA
    assert report["n_visit_rows_unmatched"] == 1


def test_a_code_the_study_file_never_names_is_unknown_whatever_it_is_called():
    # No naming convention is read into a code: one study's bench-device prefix
    # is another study's participant code. The report names every such code.
    deps = _deployments([("ZZZ_102", SN, "2024-03-04 13:00", 57), ("ZZZ_190", SN, "2024-01-01 00:00", 1),
                         ("DEM3", SN, "2024-01-01 00:00", 1)])
    out, report = rec.reconcile(deps, _visits([("P1", "OTHER", "002", "2024-03-04 10:00")]), tolerance_days=7)
    assert list(out["reconciliation"]) == [UNKNOWN_CODE] * 3
    assert report["codes_absent_from_participants"] == ["DEM3", "ZZZ_102", "ZZZ_190"]


def test_two_people_equally_near_is_ambiguous_never_a_guess():
    deps = _deployments([("ZZZ_522", SN, "2024-02-12 10:00", 42)])
    visits = _visits([("ZZZ_011", "ZZZ_522", "002", "2024-02-12 10:00"), ("ZZZ_014", "ZZZ_522", "002", "2024-02-12 10:00")])
    out, report = rec.reconcile(deps, visits, tolerance_days=7)
    assert out.loc[0, "reconciliation"] == AMBIGUOUS
    assert out.loc[0, "participant_id"] is pd.NA
    assert report["ambiguous_deployments"] == [deps.loc[0, "deployment_id"]]


def test_the_same_person_logged_twice_is_matched_not_ambiguous():
    deps = _deployments([("A", SN, "2024-02-01 10:00", 42)])
    visits = _visits([("P1", "A", "002", "2024-02-01 10:00", "v1"), ("P1", "A", "002", "2024-02-01 10:00", "v1-dup")])
    out, report = rec.reconcile(deps, visits, tolerance_days=7)
    assert out.loc[0, "reconciliation"] == MATCHED and out.loc[0, "participant_id"] == "P1"
    assert report["n_visit_rows_matched"] == 2  # rows are not consumed


def test_code_reuse_resolves_by_serial_and_date():
    deps = _deployments([
        ("ZZZ_521", "X000002", "2023-10-02 09:00", 42),
        ("ZZZ_521", "X000002", "2024-02-05 15:10", 58),
        ("ZZZ_521", "X000004", "2024-02-16 15:00", 55),
    ])
    visits = _visits([("ZZZ_012", "ZZZ_521", "002", "2024-02-05 10:00"), ("ZZZ_013", "ZZZ_521", "004", "2024-02-16 10:00")])
    out, _ = rec.reconcile(deps, visits, tolerance_days=7)
    assert list(out["reconciliation"]) == [EXTRA_DEPLOYMENT, MATCHED, MATCHED]
    assert list(out["participant_id"].astype(object).where(out["participant_id"].notna(), None)) == [None, "ZZZ_012", "ZZZ_013"]


def test_one_visit_row_may_account_for_several_deployments():
    deps = _deployments([
        ("ZZZ_321", SN, "2024-10-07 08:00", 49),
        ("ZZZ_321", SN, "2024-10-09 17:30", 55),
        ("ZZZ_321", SN, "2024-10-31 21:30", 61),
    ])
    out, report = rec.reconcile(deps, _visits([("ZZZ_015", "ZZZ_321", "002", "2024-10-08 11:00")]), tolerance_days=7)
    assert list(out["reconciliation"]) == [MATCHED, MATCHED, EXTRA_DEPLOYMENT]
    assert report["n_participants_with_deployment"] == 1


@pytest.mark.parametrize("cell,expected", [
    ("002", "002"), ("X00002", "002"), ('" 002"', "002"), ("002 ", "002"), ("", None), (None, None), ("X", None),
])
def test_serial_cells_are_normalised_to_the_suffix(cell, expected):
    assert rec.normalise_serial_suffix(cell) == expected


def test_a_row_without_a_usable_serial_matches_nothing_and_is_reported():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    out, report = rec.reconcile(deps, _visits([("P1", "A", "", "2024-03-10 10:00")]), tolerance_days=7)
    assert out.loc[0, "reconciliation"] == EXTRA_DEPLOYMENT
    assert report["n_visit_rows_without_serial"] == 1
    assert report["visit_rows_without_serial"][0]["participant_id"] == "P1"


def test_a_row_without_a_timestamp_matches_nothing_and_is_reported():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    out, report = rec.reconcile(deps, _visits([("P1", "A", "002", None)]), tolerance_days=7)
    assert out.loc[0, "reconciliation"] == EXTRA_DEPLOYMENT
    assert report["n_visit_rows_without_date"] == 1


def test_the_other_direction_is_reported_never_netted():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    visits = _visits([("P1", "A", "002", "2024-03-10 10:00"), ("P2", "B", "002", "2024-03-10 10:00"),
                      ("P3", "A", "002", "2025-01-01 10:00")])
    _, report = rec.reconcile(deps, visits, tolerance_days=7)
    assert report["n_visit_rows"] == 3 and report["n_visit_rows_matched"] == 1
    assert report["n_visit_rows_without_folder"] == 1  # code B has no deployment at all
    assert report["participants_without_deployment"] == ["P2", "P3"]
    assert [r["participant_id"] for r in report["visit_rows_unmatched"]] == ["P2", "P3"]
    assert report["n_codes_in_participants"] == 2 and report["n_codes_on_disk"] == 1


def test_per_state_totals_carry_bytes_hours_and_the_24h_count():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48), ("A", SN, "2024-05-10 09:00", 2)])
    _, report = rec.reconcile(deps, _visits([("P1", "A", "002", "2024-03-10 10:00")]), tolerance_days=7)
    assert report["deployments"][MATCHED] == {"n_deployments": 1, "n_bytes": 100, "hours": 48.0, "n_ge_24h": 1}
    assert report["deployments"][EXTRA_DEPLOYMENT] == {"n_deployments": 1, "n_bytes": 101, "hours": 2.0, "n_ge_24h": 0}


def test_a_negative_tolerance_and_a_missing_column_are_refused():
    deps = _deployments([("A", SN, "2024-03-10 09:00", 48)])
    with pytest.raises(ValueError, match="tolerance_days"):
        rec.reconcile(deps, _visits([("P1", "A", "002", "2024-03-10 10:00")]), tolerance_days=-1)
    with pytest.raises(ValueError, match="visit columns"):
        rec.reconcile(deps, _visits([("P1", "A", "002", "2024-03-10 10:00")]).drop(columns="device_sn"), tolerance_days=7)
