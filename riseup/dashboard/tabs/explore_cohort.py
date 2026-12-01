"""Explore ▸ Cohort: who is in the dataset, a filter over the participants file, and the recordings in numbers.

**It renders; it decides nothing.** Which columns can filter and how, who a
filter keeps, what a summary read costs and whether it is sampled, and every
number shown are :mod:`riseup.viz.views.cohort` and
:mod:`riseup.viz.views.cohort_summary`.

**The filter is Explore's own state.** Who it keeps is kept under this tab's
keys, so the Recording sub-tab can narrow its picker to them; it is never
promoted to ``state.py``.

**The tables behind the page** (:mod:`riseup.viz.views.cohort_export`) are
downloaded on a local root and saved into the dataset folder on a governed
one (:mod:`riseup.viz.extracts`), where a download would copy individual-level
rows off the platform.
"""

from __future__ import annotations

import json
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.viz import extracts
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import cohort as cohort_view
from riseup.viz.views import cohort_export as export_view
from riseup.viz.views import cohort_labels as labels_view
from riseup.viz.views import compare as compare_view
from riseup.viz.views import coverage as coverage_view
from riseup.viz.views import cohort_summary as summary_view
from riseup.viz.views import recording as recording_view
from riseup.viz.words import plural
from riseup.viz.words import size_words

_KEY = "riseup.explore.cohort"
#: Where the Recording sub-tab finds who the filter keeps.
MATCH_KEY = f"{_KEY}.match"
#: The Explore keys "Open in Recording" writes, owned by ``explore.py``.
EXPLORE_VIEW_KEY = "riseup.explore.view"
OPEN_PARTICIPANT_KEY = "riseup.explore.open_participant"
OPEN_SESSION_KEY = "riseup.explore.open_session"

_CONFLICT_WORDS = {
    cohort_view.CONFLICTS_INCLUDE: "Include them",
    cohort_view.CONFLICTS_EXCLUDE: "Leave them out",
    cohort_view.CONFLICTS_ONLY: "Show only them",
}
_NO_LABEL = "(any)"


def _k(name: str, root: str) -> str:
    return f"{_KEY}.{name}.{root}"


def clear_filter(root: str) -> None:
    """Forget every condition and who they kept."""
    st.session_state[_k("columns", root)] = []
    st.session_state.pop(_k("label", root), None)
    st.session_state.pop(MATCH_KEY, None)


#: The ends of the filter's widget keys whose value IS a condition. The
#: condition's remove button shares their prefix and cannot be set.
_KEPT_SUFFIXES: tuple[str, ...] = (".values", ".range", ".dates", ".conflicts", ".states")


def keep_filter(root: str) -> None:
    """Carry the filter's widget values across a run that does not draw them.

    Streamlit forgets a widget's value on any run that does not draw it, and
    the Cohort sub-tab is drawn only while it is open. Without this, looking at
    the Recording sub-tab and coming back found the chosen conditions emptied
    and the filter silently gone. Assigning a key to itself marks it as the
    user's, which Streamlit keeps. Call it only on a run that does not draw
    the Cohort sub-tab.
    """
    prefix = _k("cond.", root)[: -len(f".{root}")]
    kept = [_k("label", root), _k("read_all", root)]
    for key in list(st.session_state.keys()):
        key = str(key)
        if key.startswith(prefix) and key.endswith(f".{root}") \
                and key[: -len(f".{root}")].endswith(_KEPT_SUFFIXES):
            kept.append(key)
    for key in kept:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def current_match(root: str) -> dict | None:
    """Who the filter keeps on this root, or ``None`` when no filter is active."""
    match = st.session_state.get(MATCH_KEY)
    if not match or match.get("root") != root or not match.get("active"):
        return None
    return match


def render() -> None:
    """Draw the Cohort sub-tab."""
    root = str(state.root())
    filesystem = state.filesystem()
    try:
        participants = cache.read_participants(root, filesystem)
    except (FileNotFoundError, ValueError, OSError):
        participants = None
    try:
        lengths = cache.epoch_lengths(root, filesystem)
        store_people = cache.list_participants(root, lengths[0], filesystem) if lengths else ()
    except (recording_view.StoreNotReadable, FileNotFoundError, ValueError, OSError):
        store_people = ()

    st.subheader("Who is in this dataset")
    members = summary_view.membership(participants, store_people)
    st.markdown(summary_view.membership_words(members))
    if participants is None and not store_people:
        return

    label_files = labels_view.offered(cache.label_files(root, filesystem))
    if participants is not None:
        match, record = _render_filter(root, filesystem, participants, store_people, label_files)
        people = match.people
        used = st.session_state.get(_k("columns", root), [])
    else:
        people, used, record = tuple(store_people), [], []
        st.session_state.pop(MATCH_KEY, None)

    st.subheader("The people who match" if used or current_match(root) else "The people")
    summary = _render_summary(root, filesystem, participants, people, store_people)
    gap = None
    if summary is not None:
        gap = st.selectbox(summary_view.stretch_choice_label(), coverage_view.GAP_CHOICES, index=None,
                           placeholder=summary_view.STRETCH_CHOICE_PLACEHOLDER,
                           format_func=coverage_view.gap_words, help=summary_view.STRETCH_CHOICE_HELP,
                           key=_k("stretch_gap", root))
        if gap is not None:
            summary = summary._replace(people=summary_view.with_stretch(summary.people, cache.longest_stretches(
                root, summary.asked, summary.read_all, gap, False, filesystem)))
    words = cache.column_words(root, filesystem) if participants is not None else {}
    labels = {}
    for option in used:
        if labels_view.is_option(option):
            f = label_files.get(labels_view.name_of(option))
            labels[f"{f.name} (label file)"] = labels_view.states_cell(
                cache.label_rows(root, f.name, filesystem), f)
    table = summary_view.matches_table(participants, people, store_people,
                                       columns=[c for c in used if not labels_view.is_option(c)],
                                       summary=None if summary is None else summary.people, words=words,
                                       labels=labels, max_gap_days=gap)
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="multi-row", key=_k("table", root))
    rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    picked = [str(table.iloc[r][summary_view.COLUMN_WORDS["participant_id"]]) for r in rows]
    recorded = [p for p in picked if p in set(store_people)]
    chosen = recorded[0] if len(picked) == 1 and recorded else None
    sessions = (current_match(root) or {}).get("sessions", {}).get(chosen, ()) if chosen else ()
    c1, c2 = st.columns(2)
    with c1:
        st.button(
            f"Open {chosen} in Recording" if chosen else "Open in Recording",
            disabled=chosen is None,
            on_click=_open_in_recording, args=(chosen, sessions[0] if sessions else None),
            help=None if chosen else "Select one person with a recording.",
            key=_k("open", root),
        )
    with c2:
        can_compare = 2 <= len(recorded) <= compare_view.MAX_SLOTS and len(recorded) == len(picked)
        st.button(
            f"Compare these {len(recorded)}" if can_compare else "Compare",
            disabled=not can_compare,
            on_click=_compare, args=(recorded,),
            help=None if can_compare else
            f"Select 2 to {compare_view.MAX_SLOTS} people, each with a recording.",
            key=_k("compare", root),
        )

    group = None
    if summary is not None:
        group = _render_distribution(root, participants, summary, words, label_files, gap)
    _render_extract(root, filesystem, participants, people, store_people, summary, gap,
                    [*used, *([group] if group else [])], label_files, words, record)


# --- the filter --------------------------------------------------------------------


def _render_filter(root: str, filesystem, participants, store_people,
                   label_files: labels_view.Offered) -> tuple[cohort_view.Match, list[dict]]:
    """The filter's widgets; returns who it keeps, and the filter as a record (``cohort_export.filter_record``)."""
    specs = {s.column: s for s in cache.filter_columns(root, filesystem)}
    files = {labels_view.option(f.name): f for f in label_files.files}
    words = cache.column_words(root, filesystem)
    chosen_key = _k("columns", root)
    st.session_state.setdefault(chosen_key, [])
    # A label file's widgets carry its option in their keys, so the remembered
    # list is pruned to what this root still offers.
    chosen: list[str] = [c for c in st.session_state[chosen_key] if c in specs or c in files]

    st.subheader("Filter")
    if not specs and not files and not cohort_view.label_states(participants):
        st.info("No column of the participants file can divide people: every column is empty, "
                "the same for everyone, different for everyone, or free text.")
        return cohort_view.apply_filter(participants, []), []

    def add() -> None:
        picked = st.session_state.get(_k("add", root))
        if picked and picked not in st.session_state[chosen_key]:
            st.session_state[chosen_key] = [*st.session_state[chosen_key], picked]
        st.session_state[_k("add", root)] = None

    conditions: list[cohort_view.Condition] = []
    labelled: list[frozenset[str]] = []
    kept_states: dict[str, list[str]] = {}
    for column in chosen:
        if column in files:
            kept = _render_label_condition(root, filesystem, column, files[column])
            if kept is not None:
                labelled.append(kept)
                kept_states[files[column].name] = list(st.session_state.get(_k(f"cond.{column}.states", root), []))
            continue
        condition = _render_condition(root, specs[column], cohort_view.words_for(words, column))
        if condition is not None:
            conditions.append(condition)

    label = None
    states = cohort_view.label_states(participants)
    if states:
        state_words = cohort_view.words_for(words, schema.LABEL_STATE_COLUMN)
        picked = st.selectbox("Has a period labelled", (_NO_LABEL, *state_words.ordered(states)),
                              key=_k("label", root),
                              format_func=lambda v: v if v == _NO_LABEL else state_words.value(v),
                              help="Keeps people with at least one period of this label in the "
                              "participants file.")
        label = None if picked == _NO_LABEL else picked

    offered = [c for c in specs if c not in chosen]
    offered_files = [o for o in files if o not in chosen]
    if offered or offered_files:
        count = ", ".join(part for part in (
            plural(len(offered), "column") if offered else "",
            plural(len(offered_files), "label file") if offered_files else "") if part)
        st.selectbox(
            f"Add a condition ({count}; type to search names and descriptions)",
            [*offered, *offered_files], index=None, placeholder="choose a column or a label file",
            format_func=lambda c: labels_view.file_words(files[c]) if c in files
            else cohort_view.filter_column_words(specs[c], words),
            key=_k("add", root), on_change=add,
        )
    unoffered = labels_view.offered_words(label_files)
    if unoffered:
        st.caption(unoffered)

    match = cohort_view.apply_filter(participants, conditions, label_state=label, labelled=labelled)
    record = export_view.filter_record(conditions, label_state=label, label_files=kept_states)
    st.session_state[MATCH_KEY] = {
        "root": root, "people": match.people, "sessions": match.sessions, "active": match.active,
    }
    if match.active:
        members = summary_view.membership(
            participants[participants["participant_id"].astype(str).isin(set(match.people))],
            store_people,
        )
        c1, c2 = st.columns([4, 1])
        with c1:
            st.markdown(f"**{plural(len(match.people), 'person', 'people')}** "
                        f"{'matches' if len(match.people) == 1 else 'match'} · **{members.n_both:,}** "
                        f"{'has' if members.n_both == 1 else 'have'} a recording. The Recording tab lists "
                        f"only {'them' if members.n_both != 1 else 'that person'}.")
        with c2:
            st.button("Clear the filter", on_click=clear_filter, args=(root,),
                      key=_k("clear", root))
    return match, record


def _render_condition(root: str, spec: cohort_view.FilterColumn,
                      words: cohort_view.ColumnWords) -> cohort_view.Condition | None:
    key = lambda name: _k(f"cond.{spec.column}.{name}", root)  # noqa: E731
    with st.container(border=True):
        head, remove = st.columns([12, 1])
        with head:
            st.markdown(f"**{words.label}** · {cohort_view.LEVEL_WORDS[spec.level]}")
            if words.description:
                st.caption(words.description)
            if spec.level == cohort_view.LEVEL_VISIT:
                st.caption("At least one visit must match; with several such conditions, the "
                           "same visit must match them all.")
        with remove:
            st.button("✕", key=key("remove"), help="Remove this condition",
                      on_click=_remove, args=(root, spec.column))
        condition: cohort_view.Condition | None
        if spec.kind == cohort_view.KIND_VALUES:
            values = st.multiselect("Values", words.ordered(spec.options), key=key("values"),
                                    format_func=words.value,
                                    placeholder="choose one or more values")
            condition = cohort_view.Condition(spec.column, values=tuple(values)) if values else None
            if not values:
                st.caption("Choose at least one value; until then this condition keeps everyone.")
        elif spec.kind == cohort_view.KIND_RANGE:
            low, high = spec.options
            if low == high:
                st.caption(f"Every value is {low:g}.")
                return None
            a, b = st.slider(f"Between ({words.units})" if words.units else "Between",
                             min_value=float(low), max_value=float(high),
                             value=(float(low), float(high)), key=key("range"))
            condition = cohort_view.Condition(spec.column, low=a, high=b)
        else:
            low, high = spec.options
            picked = st.date_input("Between", value=(low.date(), high.date()),
                                   min_value=low.date(), max_value=high.date(), key=key("dates"))
            if not isinstance(picked, (list, tuple)) or len(picked) != 2:
                return None
            condition = cohort_view.Condition(spec.column, low=picked[0], high=picked[1])
        if condition is not None and spec.level == cohort_view.LEVEL_PERSON and spec.n_conflicting:
            conflicts = st.selectbox(
                f"{spec.n_conflicting:,} people have a value that differs between their visits",
                cohort_view.CONFLICT_CHOICES, index=1, format_func=_CONFLICT_WORDS.get,
                key=key("conflicts"),
            )
            condition = cohort_view.Condition(spec.column, values=condition.values,
                                              low=condition.low, high=condition.high,
                                              conflicts=conflicts)
        return condition


def _render_label_condition(root: str, filesystem, option: str,
                            f) -> frozenset[str] | None:
    key = lambda name: _k(f"cond.{option}.{name}", root)  # noqa: E731
    with st.container(border=True):
        head, remove = st.columns([12, 1])
        with head:
            st.markdown(f"**{f.name}** · label file, {labels_view.MODE_WORDS.get(f.mode, f.mode)}")
            if f.description:
                st.caption(f.description)
            st.caption("Keeps people with at least one "
                       + ("recording session" if f.mode == "session" else "period")
                       + " labelled one of these categories, whenever it falls.")
        with remove:
            st.button("✕", key=key("remove"), help="Remove this condition",
                      on_click=_remove, args=(root, option))
        by_state = {s.state: s for s in f.states}
        states = st.multiselect("Categories", list(by_state), key=key("states"),
                                format_func=lambda s: labels_view.state_words(by_state[s]),
                                placeholder="choose one or more categories")
        if not states:
            st.caption("Choose at least one category; until then this condition keeps everyone.")
            return None
        return labels_view.people_with(cache.label_rows(root, f.name, filesystem), states)


def _remove(root: str, column: str) -> None:
    key = _k("columns", root)
    st.session_state[key] = [c for c in st.session_state.get(key, []) if c != column]


def _open_in_recording(participant: str | None, session: str | None) -> None:
    if not participant:
        return
    st.session_state[EXPLORE_VIEW_KEY] = "Recording"
    st.session_state[OPEN_PARTICIPANT_KEY] = participant
    if session:
        st.session_state[OPEN_SESSION_KEY] = (participant, session)


def _compare(people: list[str]) -> None:
    from riseup.dashboard.tabs import explore_compare

    st.session_state[EXPLORE_VIEW_KEY] = "Recording"
    explore_compare.fill_slots(people)


# --- recording summaries -----------------------------------------------------------


class _Measured(t.NamedTuple):
    """What Measure read, and how to read it again per session."""

    plan: t.Any
    people: t.Any
    asked: tuple[str, ...]
    read_all: bool


def _render_summary(root: str, filesystem, participants, people, store_people) -> _Measured | None:
    """The Measure control; returns what was measured once it is, else ``None``."""
    with_recording = tuple(p for p in people if p in set(store_people))
    if not with_recording:
        return None
    read_all = bool(st.session_state.get(_k("read_all", root)))
    plan = cache.plan_summary(root, with_recording, read_all, filesystem)
    measured_key = _k("measured", root)
    wanted = (with_recording, read_all)
    with st.container(border=True):
        st.markdown("**Recording summaries**")
        st.caption(summary_view.plan_words(plan))
        if plan.sampled and plan.full_allowed:
            st.checkbox(f"Read everyone instead ({size_words(plan.full_bytes, about=True)})",
                        key=_k("read_all", root))
        if plan.refusal:
            st.warning(plan.refusal)
            return None
        if st.session_state.get(measured_key) != wanted:
            if st.button(f"Measure the {plural(len(plan.people), 'recording')}", key=_k("measure", root),
                         type="primary"):
                st.session_state[measured_key] = wanted
                st.rerun()
            return None
    plan, measured = cache.summarise(root, with_recording, read_all, filesystem)
    return _Measured(plan, measured, with_recording, read_all)


def _render_distribution(root: str, participants, measured: _Measured, words,
                         label_files: labels_view.Offered, gap: int | None) -> str | None:
    """The distribution figure and its save form; returns what it is split by (a column or a label file)."""
    plan, summary = measured.plan, measured.people
    profile = cache.profile_participants(root, state.filesystem()) if participants is not None else None
    specs = cache.filter_columns(root, state.filesystem()) if participants is not None else ()
    groupable = summary_view.split_columns(profile, specs) if profile is not None else []
    c1, c2 = st.columns(2)
    with c1:
        measures = [*summary_view.MEASURES, *([summary_view.STRETCH_COLUMN] if gap is not None else [])]
        measure = st.selectbox("Show", measures,
                               format_func=lambda m: summary_view.measure_words(m, max_gap_days=gap),
                               key=_k("measure_kind", root))
    with c2:
        files = {labels_view.option(f.name): f for f in label_files.files}
        group = st.selectbox("Split by", [None, *groupable, *files], key=_k("group", root),
                             format_func=lambda g: "nothing" if g is None
                             else labels_view.file_words(files[g]) if g in files
                             else cohort_view.words_for(words, g).label)
    split, placed = None, None
    if group in files:
        f = files[group]
        split = labels_view.LabelSplit(f, labels_view.state_per_person(
            cache.label_rows(root, f.name, state.filesystem())))
    elif summary_view.splits_by_session({s.column: s for s in specs}.get(group)):
        try:
            placed = cache.session_values(root, group, state.filesystem())
        except ValueError as error:
            st.warning(str(error))
        else:
            if placed is None:
                st.caption(summary_view.unplaced_words(group))
    if placed is not None:
        sessions = cache.summarise_sessions(root, measured.asked, measured.read_all, state.filesystem())
        if measure == summary_view.STRETCH_COLUMN:
            sessions = summary_view.with_stretch(sessions, cache.longest_stretches(
                root, measured.asked, measured.read_all, gap, True, state.filesystem()))
        d = summary_view.session_distribution(sessions, measure, placed=placed, group_column=group,
                                              sampled=plan.sampled, words=words, max_gap_days=gap)
    else:
        d = summary_view.distribution(summary, measure, participants=participants,
                                      group_column=None if split else group, sampled=plan.sampled,
                                      words=words, label_split=split, max_gap_days=gap)
    fig = mpl.cohort_distribution(d)
    st.pyplot(fig)

    def provenance() -> dict:
        match = current_match(root) or {}
        return {
            "figure": "cohort_distribution",
            "inputs": {
                "measure": measure,
                "split_by": group,
                "filter_columns": list(st.session_state.get(_k("columns", root), [])),
                "n_people": d.n_people,
                "n_sessions": d.n_sessions,
                "stretch_max_gap_days": gap,
                "filtered": bool(match),
                "sampled": plan.sampled,
                "shards": list(plan.shards),
                "epoch_length_s": plan.epoch_length_s,
            },
        }

    save_form.render(
        fig,
        key=_k("save", root),
        tab=figures.TAB_COHORT,
        suggested_name=figures.suggest_name("cohort", measure, group or "all"),
        provenance=provenance,
    )
    return group


# --- the tables behind the page ----------------------------------------------------


def _render_extract(root: str, filesystem, participants, people, store_people,
                    measured: _Measured | None, gap: int | None, used: t.Sequence[str],
                    label_files: labels_view.Offered, words, record: list[dict]) -> None:
    """The page's tables as one zip: a download on a local root, saved into the dataset folder on a governed one."""
    names = list(dict.fromkeys(labels_view.name_of(o) for o in used if labels_view.is_option(o)))
    per_person = None if measured is None else measured.people
    by_session = export_view.has_sessions(per_person)
    withheld = cohort_view.free_text_columns(participants) if participants is not None else ()

    st.subheader("The tables behind this page")
    with st.container(border=True):
        st.markdown(export_view.extract_words(
            n_people=len(people), has_participants=participants is not None, measured=measured is not None,
            per_session=by_session, label_files=names))
        include = False
        if withheld:
            include = st.checkbox(
                f"Include the free-text column{'s' if len(withheld) != 1 else ''}: " + ", ".join(withheld),
                key=_k("extract_free_text", root),
                help="Left out by default, as in the participants file's preview: a cell may hold a "
                "paragraph of someone's history.")

        def build() -> bytes:
            sessions = None
            if by_session:
                sessions = cache.summarise_sessions(root, measured.asked, measured.read_all, filesystem)
                if gap is not None:
                    sessions = summary_view.with_stretch(sessions, cache.longest_stretches(
                        root, measured.asked, measured.read_all, gap, True, filesystem))
            tables = export_view.cohort_tables(
                participants=participants, people=people, words=words, per_person=per_person,
                per_session=sessions, max_gap_days=gap, include_free_text=include,
                labels=[(label_files.get(n), cache.label_rows(root, n, filesystem)) for n in names])
            about = export_view.about_record(
                tables, filter=record, n_listed=len(people),
                n_recorded=len(set(people) & set(store_people)),
                measured=None if measured is None else measured.plan, max_gap_days=gap,
                sources=export_view.sources_record(root, names, filesystem=filesystem))
            return export_view.zip_bytes(tables, about)

        suggested = figures.suggest_name(paths.basename(root), "cohort")
        if guards.is_governed_root(root):
            _render_extract_save(root, filesystem, build, suggested)
        else:
            _render_extract_download(root, build, suggested, json.dumps(
                [list(people), None if measured is None else [list(measured.asked), measured.read_all],
                 gap, names, include, record], default=str))


def _render_extract_download(root: str, build: t.Callable[[], bytes], name: str, wanted: str) -> None:
    """Prepare the zip on a click, then offer it; a change on the page asks for it again."""
    prepared_key = _k("extract", root)
    prepared = st.session_state.get(prepared_key)
    if prepared is not None and prepared[0] == wanted:
        st.download_button(f"Download {name}.zip", prepared[1], file_name=f"{name}.zip",
                           mime="application/zip", on_click="ignore", icon=":material/download:",
                           key=_k("extract_download", root))
        return
    if st.button("Prepare the tables", icon=":material/table_view:", key=_k("extract_prepare", root)):
        try:
            with st.spinner("Preparing the tables..."):
                st.session_state[prepared_key] = (wanted, build())
        except (ValueError, OSError) as exc:
            st.error(f"The tables could not be prepared. ({exc})")
            return
        st.rerun()


def _render_extract_save(root: str, filesystem, build: t.Callable[[], bytes], suggested: str) -> None:
    """On a governed root: save the zip into ``extracts/cohort/`` in the dataset folder, where it stays."""
    directory = f"{extracts.EXTRACTS_DIRNAME}/{extracts.TAB_COHORT}/"
    st.caption(export_view.GOVERNED_WORDS)
    with st.form(key=_k("extract_form", root), border=False):
        name = st.text_input("Name", value=suggested, help="Letters, digits, '.', '_' and '-' only; no extension.")
        replace = st.checkbox("Replace it if tables with this name are already saved")
        submitted = st.form_submit_button(f"Save to {directory}", icon=":material/save:")
    if not submitted:
        return
    name = name.strip()
    try:
        extracts.check_name(name)
        with st.spinner("Preparing the tables..."):
            extracts.save_extract(build(), root, tab=extracts.TAB_COHORT, name=name, overwrite=replace,
                                  filesystem=filesystem)
    except extracts.ExtractExistsError:
        st.warning("Tables with that name are already saved. Choose another name, or tick *Replace it*.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except OSError as exc:
        st.error(f"This folder can't be written to, so nothing was saved. ({exc})")
        return
    st.success(f"Saved `{directory}{name}.{extracts.EXTENSION}`, inside the dataset folder.")


__all__: t.Sequence[str] = ("MATCH_KEY", "clear_filter", "current_match", "keep_filter",
                            "render")
