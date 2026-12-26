"""``alarms.day_series`` and ``layout.from_rows`` read the rows through integer codes, never a string a row: the series
and the layouts they build are the ones the string reading built (the record step's memory at
cohort scale).

``_reference_day_series`` is the reading as it stood before, kept here as the yardstick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import alarms, layout

OUTPUTS = ["daily.m1", "z.m1", "domain.activity"]


def _reference_day_series(scores: pd.DataFrame, outputs, *, people=None) -> alarms.DaySeries:
    pid = "participant_id"
    ids = pd.Index(sorted(scores[pid].astype(str).unique()) if people is None else [str(p) for p in people])
    days = pd.DatetimeIndex(scores["date"]).normalize().values.astype("datetime64[D]").astype("int64")
    frame = scores.assign(_pid=scores[pid].astype(str), _day=days)
    frame = frame.loc[frame["_pid"].isin(ids)]
    codes = ids.get_indexer(frame["_pid"])
    first = np.zeros(len(ids), dtype="int64")
    span = np.zeros(len(ids), dtype="int64")
    if len(frame):
        lo = pd.Series(frame["_day"].to_numpy()).groupby(codes).min()
        hi = pd.Series(frame["_day"].to_numpy()).groupby(codes).max()
        first[lo.index.to_numpy()] = lo.to_numpy()
        span[hi.index.to_numpy()] = hi.to_numpy() - lo.to_numpy() + 1
    n_days = int(span.max()) if len(span) else 0
    col = frame["_day"].to_numpy() - first[codes]
    values = {}
    output = frame["output"].astype(str).to_numpy()
    value = frame["value"].to_numpy(dtype="float64")
    for name in outputs:
        grid = np.full((len(ids), n_days), np.nan)
        here = output == name
        grid[codes[here], col[here]] = value[here]
        values[name] = grid
    restart = np.zeros((len(ids), n_days), dtype=bool)
    here = (output == "burn_in") & (value == 1.0)
    restart[codes[here], col[here]] = True
    valid = None
    if (output == "burn_in").any():
        valid = np.zeros((len(ids), n_days), dtype=bool)
        valid[codes[output == "burn_in"], col[output == "burn_in"]] = True
    dormant = None
    if (output == "burn_in").any() or (output == "frozen").any():
        dormant = np.zeros((len(ids), n_days), dtype=bool)
        here = (output == "frozen") & (value == 1.0)
        dormant[codes[here], col[here]] = True
        for name in values:
            if name not in ("joined", "frozen", "burn_in"):
                values[name][dormant] = np.nan                # a dormant day's score is withheld
    return alarms.DaySeries(people=ids, first_day=first, values=values, restart=restart, valid=valid,
                            dormant=dormant)


def _rows(seed: int, *, categorical: bool) -> pd.DataFrame:
    """A round's rows in no order: eight people (one with burn-in rows only), five outputs, a few hundred days; a
    ``burn_in`` row on every day a person has a row, as a round writes one on every window it scores."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(8):
        start = pd.Timestamp("2021-01-01") + pd.Timedelta(int(rng.integers(0, 200)), "D")
        n = int(rng.integers(5, 300))
        dates = start + pd.to_timedelta(np.sort(rng.choice(400, n, replace=False)), unit="D")
        for output in ("burn_in", "daily.m1", "z.m1", "domain.activity", "joined", "frozen"):
            if i == 7 and output not in ("burn_in", "frozen"):
                continue
            keep = rng.random(n) < 0.8
            keep |= output in ("burn_in", "frozen")           # both flags on every window, as a round writes them
            value = (rng.random(n) < 0.1).astype(float) if output in ("burn_in", "joined", "frozen") \
                else rng.uniform(0.01, 0.99, n)
            out.append(pd.DataFrame({"participant_id": f"p{i:02d}", "date": dates[keep], "output": output,
                                     "value": value[keep]}))
    frame = pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if categorical:
        frame = frame.astype({"participant_id": "category", "output": "category"})
    return frame


def _same(a: alarms.DaySeries, b: alarms.DaySeries) -> None:
    assert a.people.equals(b.people) and a.people.dtype == b.people.dtype
    np.testing.assert_array_equal(a.first_day, b.first_day)
    assert a.first_day.dtype == b.first_day.dtype
    assert list(a.values) == list(b.values)
    for name in a.values:
        np.testing.assert_array_equal(a.values[name], b.values[name])
        assert a.values[name].dtype == b.values[name].dtype
    np.testing.assert_array_equal(a.restart, b.restart)
    assert (a.valid is None) == (b.valid is None)
    if a.valid is not None:
        np.testing.assert_array_equal(a.valid, b.valid)
    assert (a.dormant is None) == (b.dormant is None)
    if a.dormant is not None:
        np.testing.assert_array_equal(a.dormant, b.dormant)


@pytest.mark.parametrize("categorical", [True, False])
@pytest.mark.parametrize("people", [None, ["p05", "p01", "nobody", "p07", "p03"]])
def test_day_series_is_the_string_readings(categorical, people):
    rows = _rows(3, categorical=categorical)
    _same(alarms.day_series(rows, OUTPUTS, people=people), _reference_day_series(rows, OUTPUTS, people=people))


def test_a_mask_reads_what_the_narrowed_copy_read():
    rows = _rows(4, categorical=True)
    keep = rows["output"].isin(["daily.m1", "burn_in", "frozen"]).to_numpy() \
        & (rows["participant_id"] != "p02").to_numpy()
    people = ["p00", "p02", "p04", "p07"]
    _same(alarms.day_series(rows, ["daily.m1"], people=people, keep=keep),
          _reference_day_series(rows.loc[keep], ["daily.m1"], people=people))


def test_a_date_with_a_time_of_day_falls_on_its_day():
    rows = pd.DataFrame({"participant_id": ["a", "a", "b"], "output": ["daily.m1"] * 3, "value": [0.1, 0.2, 0.3],
                         "date": pd.to_datetime(["1969-12-31 12:00", "1970-01-02 23:59", "2022-03-01 00:00"])})
    _same(alarms.day_series(rows, ["daily.m1"]), _reference_day_series(rows, ["daily.m1"]))


def _units(people):
    rows = []
    for k, p in enumerate(people):
        rows.append({"participant_id": p, "kind": "cold", "start": pd.Timestamp("2021-02-01"),
                     "end": pd.Timestamp("2021-06-30"), "anchor": pd.NaT, "start_key": None, "hot_pre": None,
                     "hot_post": None, "task_set": "task_fit", "representative": k % 3 != 0})
        if k % 2:
            rows.append({"participant_id": p, "kind": "hot", "start": pd.Timestamp("2021-07-01"),
                         "end": pd.Timestamp("2021-09-01"), "anchor": pd.Timestamp("2021-08-26"),
                         "start_key": f"{p}:1", "hot_pre": 56, "hot_post": 7, "task_set": "task_select",
                         "representative": k % 3 != 0})
    return pd.DataFrame(rows).astype({"participant_id": "string", "kind": "string", "start_key": "string",
                                      "hot_pre": "Int64", "hot_post": "Int64", "task_set": "string",
                                      "representative": "boolean"})


def test_from_rows_builds_the_layout_the_narrowed_copy_built(monkeypatch):
    rows = _rows(5, categorical=True)
    units = _units(["p00", "p01", "p03", "p04", "p06"])
    known = pd.DataFrame({"participant_id": ["p01"], "label_start": [pd.Timestamp("2021-08-10")]})
    new = layout.from_rows(rows, units, known, outputs=OUTPUTS, flags=("joined",))
    keep = (rows["output"].isin([*OUTPUTS, "joined", "burn_in", "frozen"]).to_numpy(dtype=bool)
            & rows["participant_id"].isin(sorted(units["participant_id"].unique())).to_numpy(dtype=bool))
    monkeypatch.setattr(alarms, "day_series",
                        lambda scores, outputs, *, people=None, keep=None: _reference_day_series(scores, outputs,
                                                                                                 people=people))
    old = layout.build(rows.loc[keep], units, known, outputs=OUTPUTS, flags=("joined",))
    _same(new.series, old.series)
    assert list(new.flags) == list(old.flags) == ["joined"]
    np.testing.assert_array_equal(new.flags["joined"], old.flags["joined"])
    for name in ("cold", "cold_days", "controls", "subset"):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
    pd.testing.assert_frame_equal(new.starts, old.starts, check_exact=True)
