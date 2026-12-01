"""The Dataset tab's participants explorer: see the file, every column, one column.

**It renders; it decides nothing.** Which class a column is, what its counts
are, whether it is free text, what the figure looks like and where it is saved
are all answered in ``riseup.viz`` -- ``views.cohort``, ``render.mpl`` and
``figures`` -- each tested without a browser. This module lays them out.

Three sub-tabs, lazy like every tab strip in the app:
only the open one runs.

- **File preview** -- the file as supplied, free-text columns hidden and named.
- **All columns** -- one row per column in plain words, empty and constant
  columns folded away and counted.
- **One column** -- its counts, its statistics, its figure, and a form that
  saves the figure into ``<root>/figures/dataset/``.

Counts are shown exactly. Saving writes into the dataset root and nowhere else;
this page offers no download, so nothing leaves the environment through it (Explore ▸ Cohort's
tables are the one download, offered on a local root only).
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.preprocessing.tables import participants as participants_table
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import cohort

#: Widget keys, namespaced so no other tab can collide with them.
_KEY = "riseup.dataset.participants"

#: Row counts offered in the preview.
PREVIEW_ROWS: tuple[int, ...] = (10, 50, 200)

#: Classes the column table folds away by default.
_FOLDED = (cohort.EMPTY, cohort.CONSTANT)

#: Why a column has no figure, in the reader's words.
_NO_FIGURE: dict[str, str] = {
    cohort.FREE_TEXT: (
        "This is **free text**, so its values are not shown here: prose in a "
        "participants file can identify people. You can read it in **File "
        "preview** by switching on *Show free-text columns*."
    ),
    cohort.IDENTIFIER: (
        "Every value here is **different for everyone**, so there is no "
        "distribution to draw."
    ),
    cohort.MANY_LEVEL_TEXT: (
        "This is **text with many different values** -- too many to count one "
        "by one, so the values are not listed."
    ),
    cohort.EMPTY: "**Nobody has a value** in this column.",
    cohort.CONSTANT: "**Everybody has the same value** in this column.",
}


def render(report) -> None:
    """Draw the explorer for the open root, if it has a readable participants file."""
    if report.participants_filename is None:
        return
    root = str(state.root())
    filesystem = state.filesystem()
    try:
        frame = cache.read_participants(root, filesystem)
        profile = cache.profile_participants(root, filesystem)
    except (FileNotFoundError, ValueError, OSError):
        # The reasons are already listed under "Participants" above.
        return

    st.subheader("Explore the participants file")
    preview, columns, one = st.tabs(
        ["File preview", "All columns", "One column"],
        key=f"{_KEY}.view",
        on_change="rerun",
    )
    if preview.open:
        with preview:
            _render_preview(frame, profile)
    if columns.open:
        with columns:
            _render_columns(profile)
    if one.open:
        with one:
            _render_one_column(root, filesystem, report, profile)


# --- file preview -----------------------------------------------------------


def _render_preview(frame: pd.DataFrame, profile: cohort.Profile) -> None:
    n = st.segmented_control(
        "Rows to show",
        PREVIEW_ROWS,
        default=PREVIEW_ROWS[0],
        required=True,
        key=f"{_KEY}.preview_rows",
    )
    show_free_text = False
    if profile.free_text:
        show_free_text = st.toggle(
            "Show free-text columns",
            key=f"{_KEY}.show_free_text",
            help="Free text can identify people, so it is hidden unless you ask for it.",
        )
    head = cohort.participants_head(
        frame, n, profile.settings, include_free_text=show_free_text
    )
    if head.withheld:
        st.caption(
            f"{len(head.withheld):,} free-text column(s) hidden: "
            + ", ".join(f"`{c}`" for c in head.withheld)
        )
    st.caption(
        f"The first {min(n, len(frame)):,} of {len(frame):,} rows, exactly as the file "
        "holds them."
    )
    st.dataframe(head.rows, hide_index=True)


# --- all columns --------------------------------------------------------------


def _render_columns(profile: cohort.Profile) -> None:
    table = profile.columns
    folded = table["column_class"].isin(_FOLDED)
    show_all = False
    if folded.any():
        show_all = st.toggle(
            f"Show the {int(folded.sum()):,} empty or same-for-everyone columns",
            key=f"{_KEY}.show_folded",
        )
    shown = table if show_all else table[~folded]

    n = profile.n_participants or 1
    display = pd.DataFrame(
        {
            "Column": shown["column"],
            "Kind": shown["column_class"].map(cohort.CLASS_LABELS),
            "Groups people": shown["groupable"],
            "Have a value": shown["n_filled"],
            "Share": 100.0 * shown["n_filled"] / n,
            "Differs between visits": shown["n_disagree"],
            "Missing": shown["n_missing"],
            "Distinct values": shown["n_distinct"],
        }
    )
    st.caption(
        f"Counted over {profile.n_participants:,} people. \"Differs between visits\" "
        "counts people whose rows hold different values; \"A few values\" means "
        f"{profile.settings.max_categorical_levels} or fewer."
    )
    st.dataframe(
        display,
        hide_index=True,
        column_config={
            "Groups people": st.column_config.CheckboxColumn(),
            "Share": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100
            ),
        },
    )
    if profile.left_out:
        st.caption(
            "Left out: "
            + ", ".join(f"`{c}`" for c in profile.left_out)
            + " -- these change from row to row by design (a session, a time, a "
            "label), so they are not a property of a person."
        )


# --- one column -----------------------------------------------------------------

#: Under a figure counted over people, where some people's visits disagree:
#: what the grey bar holds, in the reader's terms.
PEOPLE_NOTE: str = (
    "Each person counts once. Someone whose visits hold different values (say 0 "
    f"at one visit and 2 at another) is shown under \"{mpl.CONFLICT_LABEL}\" "
    "rather than under either value."
)

#: Under a figure counted over visits.
VISITS_NOTE: str = (
    "Each visit counts once, so a person seen three times counts three times: "
    "the distribution to read for a value that changes between visits."
)


def _render_one_column(root: str, filesystem, report, profile: cohort.Profile) -> None:
    options = list(profile.columns["column"])
    if not options:
        st.info("This file has no columns to describe beyond the identifiers.")
        return
    kinds = dict(zip(profile.columns["column"], profile.columns["column_class"]))
    column = st.selectbox(
        "Column",
        options,
        format_func=lambda c: f"{c}  ·  {cohort.CLASS_LABELS[kinds[c]]}",
        key=f"{_KEY}.column",
    )
    count = cohort.COUNT_PEOPLE
    # Only a file with more rows than people has visits to count; otherwise
    # the two counts are the same and the switch would offer nothing.
    if (report.n_participants_rows or 0) > (report.n_participants_supplied or 0):
        count = st.segmented_control(
            "Count",
            cohort.COUNT_CHOICES,
            default=cohort.COUNT_PEOPLE,
            format_func=str.capitalize,
            key=f"{_KEY}.count",
            help="People: each person once, by the value their visits agree on. "
                 "Visits: each row of the participants file once.",
        ) or cohort.COUNT_PEOPLE
    description = cache.describe_column(root, column, filesystem, count)
    st.caption(mpl.count_line(description))

    if not mpl.can_draw(description):
        st.info(
            _NO_FIGURE.get(
                description.column_class,
                "Nobody has a value this column can be drawn from.",
            )
        )
        if description.column_class == cohort.CONSTANT and description.levels is not None:
            st.markdown(f"The value: `{mpl.format_level(description.levels['level'].iloc[0])}`")
        return

    _render_numbers(description)
    fig = mpl.column_distribution(description)
    st.pyplot(fig, width="content")
    if description.unit == cohort.COUNT_VISITS:
        st.caption(VISITS_NOTE)
    elif description.n_disagree:
        st.caption(PEOPLE_NOTE)
    _render_save_form(root, filesystem, report, profile, description, fig)


def _render_numbers(d: cohort.ColumnDescription) -> None:
    if d.statistics is not None:
        s = d.statistics
        rows = [
            (d.unit.capitalize(), f"{len(d.values):,}"),
            ("Mean", f"{s['mean']:,.4g}"),
            ("Standard deviation", "not defined" if s["sd"] is None else f"{s['sd']:,.4g}"),
            ("Minimum", f"{s['min']:,.4g}"),
            ("25th percentile", f"{s['q1']:,.4g}"),
            ("Median", f"{s['median']:,.4g}"),
            ("75th percentile", f"{s['q3']:,.4g}"),
            ("Maximum", f"{s['max']:,.4g}"),
        ]
        st.table(pd.DataFrame(rows, columns=["", "Value"]).set_index(""))
    elif d.levels is not None:
        levels = pd.DataFrame(
            {
                "Value": [mpl.format_level(v) for v in d.levels["level"]],
                d.unit.capitalize(): d.levels["count"],
                f"Share of all {d.unit}": [f"{p:.0f}%" for p in d.levels["percent"]],
            }
        )
        st.dataframe(levels, hide_index=True)
    elif d.column_class == cohort.DATE:
        st.markdown(
            f"Earliest **{d.earliest:%Y-%m-%d}** · latest **{d.latest:%Y-%m-%d}**"
            + (f" · **{d.n_unreadable:,}** not a valid date" if d.n_unreadable else "")
        )


def _render_save_form(
    root: str, filesystem, report, profile: cohort.Profile, d: cohort.ColumnDescription, fig
) -> None:
    def provenance() -> dict:
        source = participants_table.find_participants_file(root, filesystem=filesystem)
        return {
            "figure": "column_distribution",
            "inputs": {
                "column": d.column,
                "column_class": d.column_class,
                "count": d.unit,
                "settings": dataclasses.asdict(profile.settings),
            },
            "source": {
                "file": report.participants_filename,
                "fingerprint": figures.fingerprint(source, filesystem),
            },
        }

    save_form.render(
        fig,
        key=f"{_KEY}.save.{d.column}.{d.unit}",
        tab=figures.TAB_DATASET,
        suggested_name=figures.suggest_name(
            d.column, "distribution", "by_visit" if d.unit == cohort.COUNT_VISITS else None
        ),
        provenance=provenance,
    )
