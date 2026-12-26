"""Explore ▸ Recording ▸ Sleep: one participant's nights.

**It renders; it decides nothing.** Which nights exist, what a flag means in
words, which measures a person has and the typical night are
:mod:`riseup.viz.views.sleep`; the limits a night was checked against come from
the participant's own quality record (:mod:`riseup.viz.views.qc_record`).
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.dashboard.tabs import explore_compare
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import compare as compare_view
from riseup.viz.views import qc_record as qc_record_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import sleep as sleep_view

_KEY = "riseup.explore.sleep"

_MEASURE_NAMES = {m.key: m.label for m in sleep_view.MEASURES}


def _summary_lines(view: sleep_view.Sleep) -> list[str]:
    s = view.summary
    head = f"**{s.n_nights:,}** night{'s' if s.n_nights != 1 else ''} with a sleep window"
    head += f" · **{s.n_passed:,}** passed the night checks · **{s.n_flagged:,}** flagged"
    lines = [head]
    typical = []
    if s.median_tst_min is not None:
        typical.append(f"{sleep_view.duration_words(s.median_tst_min)} asleep")
    if s.median_waso_min is not None:
        typical.append(f"{sleep_view.duration_words(s.median_waso_min)} awake after falling asleep")
    if typical and s.n_passed:
        lines.append(f"Typical night (the median of the {s.n_passed:,} that passed): "
                     + ", ".join(typical))
    if s.n_no_sleep:
        lines.append(f"{s.n_no_sleep:,} recorded night{'s' if s.n_no_sleep != 1 else ''} with "
                     "no sleep window detected")
    return lines


def render(rec: recording_view.Recording, source_record, *, session: str | None = None,
           dates=None) -> None:
    """Draw the Sleep sub-tab for one recording.

    ``rec`` is already confined to ``session`` and ``dates`` (first day, day
    after the last) when they are chosen.
    ``source_record`` is the Explore tab's sidecar builder, so every saved
    figure fingerprints the files it was drawn from the same way.
    """
    root = str(state.root())
    if rec.intervals.empty:
        where = ("in these dates" if dates is not None
                 else f"in session {session}" if session else "in this dataset")
        st.info(
            f"{rec.participant_id} has no nights with a sleep window {where}. "
            "Either the tables hold no sleep information, or no night could be detected."
        )
        return
    record = cache.read_qc_record(root, rec.participant_id, state.filesystem())
    bounds = qc_record_view.night_bounds(record.record)
    view = sleep_view.sleep_view(rec, bounds=bounds)

    st.markdown("  \n".join(_summary_lines(view)))
    title = compare_view.Slot(rec.participant_id, session).label()
    diary = mpl.sleep_diary_figure(view, title=title)
    st.pyplot(diary)

    def provenance_diary() -> dict:
        return {
            "figure": "sleep_diary",
            "inputs": {"participant_id": rec.participant_id, "session_id": session,
                       "dates": explore_compare.dates_record(dates), "night_bounds": bounds},
            "source": source_record(rec),
        }

    save_form.render(
        diary,
        key=f"{_KEY}.save.diary",
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name("sleep", rec.participant_id, session, "nights"),
        provenance=provenance_diary,
    )

    if view.measures:
        # One row each: the pills and the switch both need the page's width.
        chosen = st.pills(
            "Measures",
            list(view.measures),
            selection_mode="multi",
            default=list(sleep_view.default_measures(view)),
            format_func=lambda k: _MEASURE_NAMES[k],
            key=f"{_KEY}.measures.{'|'.join(view.measures)}",
        )
        recomputed = False
        if view.has_epoch_values:
            recomputed = st.toggle(
                "Also show values recomputed from the minute-by-minute sleep stages",
                key=f"{_KEY}.recomputed",
                help="A second, independent estimate. It notices time the device was off "
                "inside the sleep window, so the two can disagree.",
            )
        if chosen:
            series = [sleep_view.measure_series(view, k) for k in view.measures if k in chosen]
            axis = actigram_view.folded_axis(rec)
            measures = mpl.sleep_measures_figure(view, series, recomputed=recomputed, title=title,
                                                 axis=axis)
            st.pyplot(measures)

            def provenance_measures() -> dict:
                return {
                    "figure": "sleep_measures",
                    "inputs": {"participant_id": rec.participant_id, "session_id": session,
                               "dates": explore_compare.dates_record(dates),
                               "measures": [s.key for s in series],
                               "recomputed_from_stages": bool(recomputed),
                               "folded_gaps": [f.gap.n_days for f in axis.folds]},
                    "source": source_record(rec),
                }

            save_form.render(
                measures,
                key=f"{_KEY}.save.measures",
                tab=figures.TAB_RECORDING,
                participant_id=rec.participant_id,
                suggested_name=figures.suggest_name(
                    "sleep", rec.participant_id, session, "_".join(s.key for s in series)
                ),
                provenance=provenance_measures,
            )
        else:
            st.info("Choose at least one measure.")
    if view.prv_note:
        st.caption(view.prv_note)

    with st.expander("Every night", icon=":material/table:"):
        st.dataframe(sleep_view.night_table(view), hide_index=True, width="stretch")
        st.caption(sleep_view.LATENCY_NOTE)
    words = sleep_view.bounds_words(bounds)
    with st.expander("How nights are checked", icon=":material/help:"):
        st.markdown(
            "Each night's sleep window is checked for values that cannot be right. A night that "
            "fails a check is kept and flagged, never changed or removed."
        )
        if words:
            st.markdown("The limits used for this recording:\n\n" + "\n".join(f"- {w}" for w in words))
        else:
            st.markdown("This recording's quality record does not state the limits it was "
                        "checked against.")


def render_compare(slots, source_record) -> None:
    """Sleep in compare mode: each slot's diary and measures, side by side, on shared scales.

    ``slots`` are ``explore_compare.Shown``, each already confined to its
    session and dates. The diaries share one clock range
    (``compare.diary_hours``) and each measure one value range
    (``compare.measure_limits``); only the measures every slot has are offered.
    """
    root = str(state.root())
    drawn, views, bounds_of = [], [], {}
    for shown in slots:
        if shown.rec.intervals.empty:
            st.caption(f"{shown.slot.label()} has no nights with a sleep window "
                       + ("in these dates." if shown.dates is not None else "here."))
            continue
        pid = shown.slot.participant_id
        if pid not in bounds_of:
            record = cache.read_qc_record(root, pid, state.filesystem())
            bounds_of[pid] = qc_record_view.night_bounds(record.record)
        drawn.append(shown)
        views.append(sleep_view.sleep_view(shown.rec, bounds=bounds_of[pid]))
    if not drawn:
        st.info("None of these recordings has a night with a sleep window. Either the tables hold "
                "no sleep information, or no night could be detected.")
        return
    for shown, view in zip(drawn, views):
        st.markdown(f"**{shown.slot.label()}**: " + "  \n".join(_summary_lines(view)))

    titles = explore_compare.titles(drawn)
    chosen_layout = explore_compare.layout()
    per_row = compare_view.LAYOUTS[chosen_layout]
    hours = compare_view.diary_hours(views)
    diary = mpl.compare_sleep_diary_figure(views, titles, hours=hours, per_row=per_row)
    st.pyplot(diary)
    explore_compare.notes("Each person keeps their own nights. The clock runs over the same hours "
                          "in every diary.")
    people = [s.slot.participant_id for s in drawn]
    save_form.render(
        diary, key=f"{_KEY}.save.compare_diary", tab=figures.TAB_RECORDING,
        participant_id=people[0],
        suggested_name=figures.suggest_name("compare_sleep",
                                            *explore_compare.name_parts(drawn), "nights"),
        provenance=lambda: {
            "figure": "compare_sleep_diary",
            "inputs": {"slots": explore_compare.slots_record(drawn), "clock_hours": list(hours),
                       "night_bounds": [bounds_of[p] for p in dict.fromkeys(people)],
                       "layout": chosen_layout},
            "source": explore_compare.source(drawn, source_record),
        },
    )

    shared = compare_view.shared_items([v.measures for v in views], titles)
    if not shared.items:
        st.info("These recordings have no per-night measure in common. "
                + (shared.note(_MEASURE_NAMES.get) or ""))
        return
    defaults = [m for m in sleep_view.default_measures(views[0]) if m in shared.items]
    chosen = st.pills(
        "Measures", list(shared.items), selection_mode="multi",
        default=defaults or list(shared.items[:1]),
        format_func=lambda k: _MEASURE_NAMES[k],
        key=f"{_KEY}.compare.measures.{'|'.join(shared.items)}",
    )
    recomputed = False
    if any(v.has_epoch_values for v in views):
        recomputed = st.toggle(
            "Also show values recomputed from the minute-by-minute sleep stages",
            key=f"{_KEY}.compare.recomputed",
            help="A second, independent estimate, where a recording has sleep stages.",
        )
    if not chosen:
        st.info("Choose at least one measure.")
        return
    series = [[sleep_view.measure_series(v, k) for k in shared.items if k in chosen] for v in views]
    ylims = compare_view.measure_limits(series, recomputed=recomputed)
    axes = [actigram_view.folded_axis(s.rec) for s in drawn]
    measures = mpl.compare_sleep_measures_figure(views, series, titles, ylims=ylims, axes=axes,
                                                 recomputed=recomputed, per_row=per_row)
    st.pyplot(measures)
    explore_compare.notes(compare_view.MEASURES_NOTE, shared.note(_MEASURE_NAMES.get))
    save_form.render(
        measures, key=f"{_KEY}.save.compare_measures", tab=figures.TAB_RECORDING,
        participant_id=people[0],
        suggested_name=figures.suggest_name("compare_sleep", *explore_compare.name_parts(drawn),
                                            "_".join(s.key for s in series[0])),
        provenance=lambda: {
            "figure": "compare_sleep_measures",
            "inputs": {"slots": explore_compare.slots_record(drawn),
                       "measures": [s.key for s in series[0]],
                       "recomputed_from_stages": bool(recomputed),
                       "value_ranges": {k: list(v) for k, v in ylims.items()},
                       "layout": chosen_layout},
            "source": explore_compare.source(drawn, source_record),
        },
    )
