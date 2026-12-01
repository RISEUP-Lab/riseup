"""A test helper: a layout's starts paired with controls through ``profiles.match_episodes``, as a matched-sets file
of one row per member per start would pair them (``Layout.with_pairs``)."""

from __future__ import annotations

import pandas as pd

from riseup.analysis.novelty import layout, profiles


def paired(lay: layout.Layout, units: pd.DataFrame, pairs: list[tuple[str, str]], *, hot_pre: int,
           hot_post: int) -> layout.Layout:
    """``lay`` with each ``(case, control)`` pair placed: one matched set per case's first start, its window the
    case's hot unit's span (today's form, ``[anchor − hot_pre, anchor + hot_post]``)."""
    hot = units.loc[units["kind"] == "hot"]
    rows = []
    for set_id, (case, control) in enumerate(pairs):
        start = hot.loc[hot["participant_id"] == case].iloc[0]
        for rank, person in enumerate([case, control]):
            rows.append({"set_id": set_id, "task": "state", "labelling": "x_state",
                         "case_state": str(start["label_state"]), "role": "case" if rank == 0 else "control",
                         "participant_id": person, "rank": rank, "window_start": start["start"],
                         "window_end": start["end"]})
    first = units.drop_duplicates("participant_id")
    subsets = pd.Series(first["task_set"].to_numpy(), index=first["participant_id"].astype(str).to_numpy())
    matched = profiles.match_episodes(hot[["participant_id", "start", "end", "anchor", "label_state", "task_set"]],
                                      pd.DataFrame(rows), labelling="x_state", subsets=subsets,
                                      selection=sorted(set(subsets.dropna())), hot_pre=hot_pre, hot_post=hot_post)
    return lay.with_pairs(matched, units)
