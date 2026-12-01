"""Explore ▸ Recording ▸ Features: one participant's window-level features.

**It renders; it decides nothing.** Which sets exist, what a set is in words,
which features it offers, how windows are laid out, what the window QC says and
why a set has no circadian features are :mod:`riseup.viz.views.features`.
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.dashboard.tabs import explore_compare
from riseup.preprocessing.io import canonical
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import compare as compare_view
from riseup.viz.views import features as features_view
from riseup.viz.views import recording as recording_view

_KEY = "riseup.explore.features"


def render(rec: recording_view.Recording, source_record, *, session: str | None = None,
           dates=None) -> None:
    """Draw the Features sub-tab for one recording.

    ``rec`` is already confined to ``session`` and ``dates`` (first day, day
    after the last) when they are chosen; the windows are kept to them here.
    """
    root = str(state.root())
    filesystem = state.filesystem()
    sets = cache.feature_sets(root, filesystem)
    finished = [s for s in sets if s.complete]
    if not finished:
        st.info("No window-level features have been computed for this dataset. "
                "**Preprocess ▸ Features** computes them.")
        if sets:
            st.caption("Being computed or not finished: " + ", ".join(f"`{s.slug}`" for s in sets))
        return

    by_slug = {s.slug: s for s in finished}
    slug = st.selectbox(
        "Feature set",
        list(by_slug),
        format_func=lambda s: by_slug[s].label,
        key=f"{_KEY}.set",
        help="A feature set is one choice of window length, step and signal, computed on "
        "Preprocess ▸ Features. Values are comparable only within one set.",
    )
    choice = by_slug[slug]
    st.caption(f"`{slug}`")
    unfinished = [s.slug for s in sets if not s.complete]
    if unfinished:
        st.caption("Not finished, so not offered: " + ", ".join(f"`{s}`" for s in unfinished))
    if choice.from_earlier_build:
        st.warning("This feature set was computed from an earlier build of the tables, so it "
                   "may not match what the other views show.")

    person = cache.read_person_windows(root, rec.participant_id, slug, filesystem)
    if person.frame.empty:
        st.info(features_view.absent_note(rec.participant_id, choice.config, rec))
        return

    view = features_view.feature_windows(person, session=session, dates=dates)
    if view.empty:
        where = "starting in these dates" if dates is not None else f"in session {session}"
        st.info(f"{rec.participant_id} has no windows of this feature set {where}.")
        return
    note = features_view.not_applicable_note(view, rec)
    if note:
        st.info(note)

    chosen = st.multiselect(
        f"Features (up to {features_view.MAX_PANELS})",
        list(view.offered),
        default=list(view.default_features()),
        max_selections=features_view.MAX_PANELS,
        format_func=lambda f: features_view.feature_label(f, view.config),
        key=f"{_KEY}.chosen.{slug}.{rec.participant_id}",
        help="Summary measures (mean, sd, cv) are computed on every window. Circadian "
        "features are computed only where a window passes the checks shown under the figure.",
    )
    if not chosen:
        st.info("Choose at least one feature.")
        return

    panels = features_view.panels(view, chosen)
    axis = actigram_view.folded_axis(rec)
    fig = mpl.feature_figure(view, panels, labels=rec.labels, label_states=rec.label_states,
                             title=compare_view.Slot(rec.participant_id, session).label(), axis=axis)
    st.pyplot(fig)
    st.caption(features_view.overlap_note(view))
    lines = features_view.qc_lines(view)
    if lines:
        st.markdown(" ".join(lines))

    with st.expander("What these measures are", icon=":material/help:"):
        st.markdown("\n".join(
            f"- **{features_view.feature_label(f, view.config)}**: {features_view.FEATURE_HELP[f]}"
            for f in chosen if f in features_view.FEATURE_HELP
        ))
    with st.expander("The numbers, window by window", icon=":material/table:"):
        st.dataframe(features_view.window_table(view, panels), hide_index=True, width="stretch")
    with st.expander("How this set was computed", icon=":material/settings:"):
        st.dataframe(
            [{"Setting": label, "Value": value, "What it decides": words}
             for label, value, words in features_view.config_rows(view.config)],
            hide_index=True, width="stretch",
        )

    def provenance() -> dict:
        return {
            "figure": "features",
            "inputs": {
                "participant_id": rec.participant_id,
                "feature_set": slug,
                "config": view.config,
                "features": list(chosen),
                "session_id": session,
                "dates": explore_compare.dates_record(dates),
                "folded_gaps": [f.gap.n_days for f in axis.folds],
            },
            "source": {
                "tables": [
                    *source_record(rec)["tables"],
                    *[
                        {"table": f"{canonical.FEATURES_DIRNAME}/{table}",
                         "file": figures.relative_to_root(state.root(), path),
                         "fingerprint": figures.fingerprint(path, state.filesystem())}
                        for table, path in person.files
                    ],
                ]
            },
        }

    save_form.render(
        fig,
        key=f"{_KEY}.save",
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name("features", rec.participant_id, session, slug,
                                            "_".join(chosen)),
        provenance=provenance,
    )


def render_compare(slots, source_record) -> None:
    """Features in compare mode: one feature set, each slot's windows side by side, on shared scales.

    ``slots`` are ``explore_compare.Shown``, each already confined to its
    session and dates. Only the features every slot offers are offered, and
    each one has one value range across the slots (``compare.feature_limits``).
    """
    root = str(state.root())
    filesystem = state.filesystem()
    finished = [s for s in cache.feature_sets(root, filesystem) if s.complete]
    if not finished:
        st.info("No window-level features have been computed for this dataset. "
                "**Preprocess ▸ Features** computes them.")
        return
    by_slug = {s.slug: s for s in finished}
    slug = st.selectbox(
        "Feature set", list(by_slug), format_func=lambda s: by_slug[s].label,
        key=f"{_KEY}.compare.set",
        help="A feature set is one choice of window length, step and signal, computed on "
        "Preprocess ▸ Features. Values are comparable only within one set, so every person "
        "or session is drawn from the same one.",
    )
    st.caption(f"`{slug}`")
    if by_slug[slug].from_earlier_build:
        st.warning("This feature set was computed from an earlier build of the tables, so it "
                   "may not match what the other views show.")

    people: dict[str, features_view.PersonWindows] = {}
    drawn, views = [], []
    for shown in slots:
        pid = shown.slot.participant_id
        if pid not in people:
            people[pid] = cache.read_person_windows(root, pid, slug, filesystem)
        person = people[pid]
        view = (features_view.feature_windows(person, session=shown.slot.session,
                                              dates=shown.dates)
                if not person.frame.empty else None)
        if view is None or view.empty:
            st.caption(f"{shown.slot.label()} has no windows of this feature set"
                       + (" in these dates." if shown.dates is not None else "."))
            continue
        drawn.append(shown)
        views.append(view)
    if not drawn:
        st.info("None of these recordings has windows of this feature set.")
        return

    titles = explore_compare.titles(drawn)
    shared = compare_view.shared_items([v.offered for v in views], titles)

    def label(feature: str) -> str:
        return features_view.feature_label(feature, views[0].config)

    if not shared.items:
        st.info("These recordings have no feature in common. " + (shared.note(label) or ""))
        return
    defaults = [f for f in views[0].default_features() if f in shared.items]
    chosen = st.multiselect(
        f"Features (up to {features_view.MAX_PANELS})", list(shared.items),
        default=defaults or list(shared.items[:1]), max_selections=features_view.MAX_PANELS,
        format_func=label, key=f"{_KEY}.compare.chosen.{slug}.{'|'.join(shared.items)}",
    )
    if not chosen:
        st.info("Choose at least one feature.")
        return
    panels = [features_view.panels(v, chosen) for v in views]
    ylims = compare_view.feature_limits(panels)
    axes = [actigram_view.folded_axis(s.rec) for s in drawn]
    chosen_layout = explore_compare.layout()
    fig = mpl.compare_feature_figure(
        views, panels, titles, ylims=ylims, axes=axes,
        labels=[s.rec.labels for s in drawn], label_states=[s.rec.label_states for s in drawn],
        per_row=compare_view.LAYOUTS[chosen_layout],
    )
    st.pyplot(fig)
    explore_compare.notes(compare_view.MEASURES_NOTE, shared.note(label),
                          compare_view.devices_differ([s.rec for s in drawn]))
    with st.expander("What these measures are", icon=":material/help:"):
        st.markdown("\n".join(
            f"- **{label(f)}**: {features_view.FEATURE_HELP[f]}"
            for f in chosen if f in features_view.FEATURE_HELP
        ))

    def provenance() -> dict:
        tables = explore_compare.source(drawn, source_record)["tables"]
        for pid in dict.fromkeys(s.slot.participant_id for s in drawn):
            tables.extend(
                {"table": f"{canonical.FEATURES_DIRNAME}/{table}",
                 "file": figures.relative_to_root(state.root(), path),
                 "fingerprint": figures.fingerprint(path, state.filesystem())}
                for table, path in people[pid].files
            )
        return {
            "figure": "compare_features",
            "inputs": {"slots": explore_compare.slots_record(drawn), "feature_set": slug,
                       "config": views[0].config, "features": list(chosen),
                       "value_ranges": {k: list(v) for k, v in ylims.items()},
                       "layout": chosen_layout},
            "source": {"tables": tables},
        }

    save_form.render(
        fig, key=f"{_KEY}.save.compare", tab=figures.TAB_RECORDING,
        participant_id=drawn[0].slot.participant_id,
        suggested_name=figures.suggest_name(
            "compare_features", *explore_compare.name_parts(drawn), slug,
            "_".join(chosen)),
        provenance=provenance,
    )
