"""Tab 0 -- resolve a dataset root and report what it lets you do.

Every other tab reads the root this one resolves, so this is where the app
either starts working or explains why it cannot.

**It renders; it decides nothing.** Each judgement on this page comes from
``riseup.viz.views.dataset``, which is pure and unit-tested against a synthetic
root for a cohort nobody here has ever seen. What this module adds is layout.
Counts are shown exactly, on every root: a disclosure floor applies at an
export step, never to what a researcher sees of their own data.

The page is written for a **stranger's directory**. The first thing a
researcher points the app at is their own data, which matches no layout in this
project's documentation, so nothing here asks which cohort a root is: every
statement is evidence the report measured, and everything unavailable says why.

Before a dataset is open, and in a folder that holds none, the page also offers
to **make a demo dataset** of invented people (:func:`_render_demo`), launched
as a long job like a Preprocess build; ``riseup.viz.views.demo`` decides what
it says, and the page imports nothing from the demo generators.
"""

from __future__ import annotations

import pathlib

import streamlit as st

from riseup.preprocessing.io import workbench
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.dashboard import browse
from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import state
from riseup.dashboard.tabs import dataset_participants
from riseup.viz.views import features as features_view
from riseup.viz.views.dataset import STATE_FROM_UNFINISHED_BUILD
from riseup.viz.words import example_path
from riseup.viz.words import plural
from riseup.viz.words import size_words

#: How each store state is presented. The wording matters more than the icon:
#: ``stale`` is the state that reads as success, so its line has to say what a
#: read would actually return rather than merely flagging it.
_STATE_PRESENTATION: dict[str, tuple[str, str]] = {
    canonical.STATE_COMPLETE: ("✅", "finished, and safe to read"),
    canonical.STATE_PARTIAL: (
        "⚠️",
        "never marked finished, so a read could quietly give you part of the "
        "cohort",
    ),
    canonical.STATE_STALE: (
        "🛑",
        "part-way through a rebuild, so a read returns the **previous** "
        "version rather than the new one",
    ),
    canonical.STATE_ABSENT: ("–", "not in this dataset"),
    # Finished on disk, under a build record that did not finish (``dataset_view.shown_state``).
    STATE_FROM_UNFINISHED_BUILD: ("⚠️", "complete on disk, but perhaps from an earlier build"),
}


def _bullets(items, *, code: bool = True) -> None:
    """Render a sequence as a markdown list.

    ``st.write`` on a list emits a JSON blob. That is the wrong register for
    this audience -- the dashboard exists for researchers who would rather not
    read Python, and a bracketed array of hundreds of quoted strings is Python.
    """
    marks = [f"`{item}`" if code else str(item) for item in items]
    st.markdown("\n".join(f"- {mark}" for mark in marks))


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Dataset selection", prefixes=("riseup.dataset",), key="dataset")
    st.caption(
        "Point RISE UP at the folder holding your dataset. It will tell you "
        "what it found there, and what that lets you do."
    )

    _render_root_input()

    if not state.has_root():
        _render_getting_started()
        return

    root = state.root()
    notice = guards.governance_notice(root)
    if notice:
        st.warning(notice, icon="🔒")
    from riseup.viz.views import dataset as dataset_view

    long_path = dataset_view.long_path_notice(root, paths.path_length_limit())
    if long_path:
        st.warning(long_path, icon="📏")

    try:
        report = cache.describe_root(str(root), state.filesystem())
    except ValueError as exc:
        # The one thing describe_root raises: a root that cannot be addressed.
        st.error(str(exc))
        return

    from riseup.viz.views import dataset as dataset_view

    if report.root_kind in (
        dataset_view.ROOT_MISSING,
        dataset_view.ROOT_NOT_A_DIRECTORY,
    ):
        # Before this check, a path that did not exist produced a full report
        # of everything the folder could not do, with an operating-system error
        # buried inside one of the findings. The reader could not act on any of
        # it, and the one thing they needed to know was not said.
        _render_unopenable(report, dataset_view)
        return

    if dataset_view.holds_no_dataset(report):
        # One statement rather than a refusal for every part of a dataset: a
        # folder opened by mistake, or one still to be assembled, needs to be
        # told what goes in it, once.
        _render_no_dataset(report)
        return

    st.header("Dataset overview")
    _render_capabilities(dataset_view, dataset_view.capabilities(report), report)

    left, right = st.columns(2)
    with left:
        _render_description(report, dataset_view)
        _render_participants(report)
    with right:
        _render_store(report, dataset_view)
        _render_rest_of_root(report)

    # Full width, below the two columns: a table of hundreds of columns and a
    # figure do not fit in half the page.
    dataset_participants.render(report)


# --- the root ---------------------------------------------------------------


#: Where the folder picker is currently looking.
#:
#: Session state, but not the *global* kind :mod:`riseup.dashboard.state` is
#: reserved for: it belongs to one control on one tab, it is written and read
#: inside a single dialog, and it is dropped the moment that dialog closes. The
#: resolved root remains the only thing any other tab reads.
_BROWSE_KEY: str = "riseup.dataset.browse_cursor"


def _render_root_input() -> None:
    """The path box, which must accept a bucket URI as readily as a path.

    Typing stays the primary route, because it is the only one that works
    everywhere: a bucket URI cannot be browsed to, and on a governed platform
    the machine running this code is not the machine the user is sitting at.
    The picker beside it is a convenience on the case where those two are the
    same machine, and :func:`riseup.dashboard.guards.offers_filesystem_browser`
    decides whether that case holds.
    """
    with st.form("dataset-root"):
        typed = st.text_input(
            "Dataset folder",
            value=str(state.root() or ""),
            placeholder=f"{example_path('path', 'to', 'my-study')}   or   gs://my-bucket/my-study",
            help=(
                "Type the path to your dataset folder on this machine, for "
                f"example {example_path('path', 'to', 'my-study')}, or for a dataset in cloud "
                "storage its address, starting gs://. There is no "
                "default dataset: emptying the box and clicking Open closes the "
                "one that is open."
            ),
        )
        # Two submit buttons rather than a button beside the form: a plain
        # `st.button` inside a form is an error, and a form placed in one column
        # with a button in the next does not line the two up.
        controls = st.columns([1, 1, 4])
        submitted = controls[0].form_submit_button("Open", type="primary")
        browsing = guards.offers_filesystem_browser() and controls[1].form_submit_button(
            "📂 Browse…"
        )

    if browsing:
        st.session_state[_BROWSE_KEY] = str(browse.start_from(paths.typed_path(typed)))

    # The cursor's presence *is* the "picker is open" flag, and the dialog is
    # re-opened from it on every run rather than only on the click that started
    # it. Relying on the click alone works until something triggers a full
    # rerun while the picker is open, at which point the dialog silently
    # vanishes mid-navigation and the user is back at the box they were trying
    # not to type into.
    if _BROWSE_KEY in st.session_state:
        _folder_picker()
        return

    if submitted:
        _open_root(typed)


def _open_root(typed: str) -> None:
    """Resolve what the user gave us, record it, and redraw the page.

    One definition, because the box and the picker both end here and two
    resolutions would be two chances to disagree about what the root is. An
    empty box closes the open dataset (:func:`riseup.dashboard.state.clear`),
    and with none open says that a path is needed.
    """
    typed = paths.typed_path(typed)  # on Windows without the quotes "Copy as path" adds
    if not typed and state.has_root():
        # Emptying the box is a deliberate act: it closes the open dataset, so
        # no tab goes on showing a folder whose path is no longer on the page.
        state.clear()
        st.session_state.pop(_BROWSE_KEY, None)
        st.rerun()
    if not typed:
        # There is no default store: the Workbench is a platform that may hold
        # any study, so an empty box names nothing. Asking the
        # platform anyway would shell out to a CLI called `wb` -- and on a
        # machine with conda installed that name belongs to something else
        # entirely, so the reader was shown an unrelated program's usage error.
        st.error(
            "No path given. Type the address of your dataset in cloud storage, "
            "starting gs://." if workbench.on_workbench() else
            "No path given. Type the path to your dataset folder, or use "
            "**📂 Browse…** to find it on this machine.",
            icon="🚫",
        )
        return

    try:
        resolved, filesystem = workbench.resolve_data_root(typed)
    except Exception as exc:  # noqa: BLE001 -- the message is the product here
        # `resolve_data_root` raises ValueError for an unaddressable URI, and
        # its message names the fix, so showing it is more useful than
        # classifying the failure.
        st.error(str(exc))
        return

    state.set_root(resolved, filesystem)
    cache.forget_root(str(resolved))
    st.session_state.pop(_BROWSE_KEY, None)
    st.rerun()


def _close_picker() -> None:
    """Forget where the picker was looking.

    Dismissing the dialog has to clear the cursor, because the cursor is what
    re-opens it: without this, closing the picker with its own X would reopen
    it on the next run.
    """
    st.session_state.pop(_BROWSE_KEY, None)


@st.dialog("Choose a dataset folder", width="large", on_dismiss=_close_picker)
def _folder_picker() -> None:
    """Walk this machine's folders and pick one.

    **The picker lists folders and says nothing about them.** No tick marks a
    directory as a RISE UP root: that judgement has one home, the capability
    report this page draws underneath, and a cheaper copy of it drawn as an
    icon would be a second answer to the same question from weaker evidence.
    Choosing a folder that turns out to hold nothing is not a failure here --
    the report says what is missing and what each missing piece would unlock,
    which is a better answer than a greyed-out row.
    """
    here = pathlib.Path(st.session_state[_BROWSE_KEY])
    st.markdown(f"`{here}`")


    steps = st.columns([1, 1, 3])
    if steps[0].button(
        "↑ Up",
        disabled=browse.at_top(here),
        width="stretch",
    ):
        _look_at(browse.parent(here))
    if steps[1].button("Open this folder", type="primary", width="stretch"):
        _open_root(str(here))
        return

    result = browse.listing(here)
    if result.error:
        # A folder that cannot be read is an ordinary state on any shared
        # machine, and the way out of it is the Up button drawn above -- so the
        # reason is said, and the dialog stays usable.
        st.warning(result.error, icon="🔒")
    elif not result.entries:
        st.caption("No sub-folders here. Open this folder, or go back up.")

    for entry in result.entries:
        if st.button(
            f"📁 {entry.name}",
            key=f"riseup-browse-{entry}",
            width="stretch",
        ):
            _look_at(entry)

    if result.truncated:
        st.caption(
            f"Showing the first {browse.ENTRY_LIMIT} sub-folders of this "
            "folder. If the one you want is not here, type its path in the box "
            "instead."
        )


def _look_at(path: pathlib.Path) -> None:
    """Move the picker and redraw.

    A plain rerun rather than ``scope="fragment"``. The narrower one is only
    legal *during* a fragment rerun, and the dialog's first draw happens inside
    the ordinary script run that opened it -- so the tighter scope raises on
    exactly the first click a user makes. The full rerun costs a redraw of a
    page whose one expensive read is cached, and the dialog comes back because
    the cursor it is keyed on is still set.
    """
    st.session_state[_BROWSE_KEY] = str(path)
    st.rerun()


#: What a dataset folder can hold, written for the person who has to assemble
#: one. Every claim here is checked against the code that reads it: the three
#: accepted participants extensions are what ``find_participants_file`` takes,
#: and ``participants.json`` rather than ``dataset_description.json`` is the
#: column dictionary.
WHAT_A_DATASET_HOLDS: str = """
**You supply:**

- **`participants.csv`, `participants.tsv` or `participants.parquet`** (one of
  the three): the master spreadsheet, provided by you, with one row
  per observation, so a participant seen several times has several rows. It
  says which recordings belong to whom, and carries the clinical and
  demographic information you would want to group or compare by.
- **`participants.json`** (optional): a cheat sheet for the main spreadsheet,
  explaining the meaning and the options of every column in it.
- **`dataset_description.json`**: key details about the dataset, including its
  official name, licence, authors and how its tables are saved.

**And then either of:**

- **`sourcedata/`**: the original recordings, exactly as they came off the
  devices.
- **`wearables/`**: the **canonical tables**, which are the one tidy format
  every other part of RISE UP reads, whatever device the data came from.

Bring your own `wearables/` tables to go straight to exploring and modelling:
**Check my tables**, in the Preprocess tab, checks them against the same rules
RISE UP's own tables meet. Don't have processed tables yet? RISE UP can build
them for you from your original `sourcedata/` files, with its built-in device
readers.
"""

#: Said before a folder is opened, under the guide: the page measures whatever
#: is there, so nothing has to be assembled first.
NOTHING_REQUIRED_TO_LOOK: str = (
    "**None of the above has to be there for you to look.** Open the folder and "
    "this page reports what is present, and what each missing piece would let "
    "you do."
)


def _render_getting_started() -> None:
    st.info(
        "Nothing open yet. Type the path to your dataset folder above, or use "
        "**📂 Browse…** to find it on this machine, then click **Open**.",
        icon="👋",
    )
    with st.expander("What RISE UP looks for in that folder"):
        st.markdown(WHAT_A_DATASET_HOLDS)
        st.markdown(NOTHING_REQUIRED_TO_LOOK)
    _render_demo(None, opened_holds_nothing=False)


def _render_no_dataset(report) -> None:
    st.info(
        "None of the files RISE UP looks for are in this folder. If it is the "
        "right folder, here is what goes in it; otherwise, choose another.",
        icon="📂",
    )
    st.markdown(WHAT_A_DATASET_HOLDS)
    _render_rest_of_root(report)
    # Nothing in it at all (no stray file either): the reader may have made it for a demo.
    _render_demo(str(report.root), opened_holds_nothing=not report.unrecognised_entries)


# --- a demo dataset -----------------------------------------------------------

#: The keys of the demo section's controls.
_DEMO_KEY: str = "riseup.dataset.demo"

#: How the page presents each level of :class:`riseup.viz.views.demo.Outcome`.
_LEVELS = {"success": (st.success, "✅"), "info": (st.info, "ℹ️"), "warning": (st.warning, "⚠️"),
           "error": (st.error, "❌")}


def _render_demo(opened: str | None, *, opened_holds_nothing: bool) -> None:
    """Make a demo dataset: the kinds, the folder, the command, and the run.

    Offered off a governed platform only, and never beside a dataset opened from
    a bucket (``demo_view.offered``). The folder is suggested from the one open,
    or the home folder (``demo_view.suggested_folder``), and stays the reader's
    to change. **Make** launches ``riseup.run.demo`` as its own process, as the
    Preprocess tab launches a build (checked by the runner's parser first, and
    refused while another run writes the folder); the page then follows it
    (``pane.follow``), says how it ended, and offers to open what it made. The
    runner is the lock: it writes only into an absent or empty folder.
    """
    from riseup.viz.views import demo as demo_view

    if not demo_view.offered(opened, on_workbench=workbench.on_workbench()):
        return
    from riseup.dashboard import jobs
    from riseup.dashboard import pane
    from riseup.viz.views import dataset as dataset_view
    from riseup.viz.views import preprocess as pp

    st.subheader("Make a demo dataset")
    st.markdown(demo_view.INVENTED_WORDS)
    kinds = demo_view.kinds()
    kind = st.radio("Which demo dataset", kinds, format_func=demo_view.title,
                    captions=[demo_view.caption(k) for k in kinds], key=f"{_DEMO_KEY}.kind")
    # Keyed on the kind and the folder open, so either change brings its own suggestion.
    typed = st.text_input(
        "Folder to make it in",
        value=demo_view.suggested_folder(kind, opened=opened, opened_holds_nothing=opened_holds_nothing,
                                         home=str(pathlib.Path.home())),
        key=f"{_DEMO_KEY}.folder.{kind}.{opened}",
        help=demo_view.FOLDER_HELP,
    )
    folder = demo_view.typed_folder(typed)
    problem = demo_view.folder_problem(folder)
    if problem:
        st.warning(problem, icon="📂")
        return

    record = jobs.latest_for(folder, demo_view.RUNNER)
    if record is not None and jobs.state(record) == jobs.RUNNING:
        st.markdown(f"**Making the demo dataset in `{folder}`.** {demo_view.RUNNING_WORDS}")
        pane.follow(folder, record, stop_words=demo_view.STOPPING_WORDS, key=f"{_DEMO_KEY}.stop")
        return
    said = (None if record is None else
            demo_view.outcome(folder, jobs.outcome(record), folder_exists=pathlib.Path(folder).is_dir()))
    if said is not None:
        show, icon = _LEVELS[said.level]
        show(said.words, icon=icon)
        if said.show_output:
            st.code("\n".join(jobs.tail(record, pane.LOG_LINES)) or "(nothing printed)", language="text",
                    wrap_lines=True)
        if said.can_open:
            # The folder holds a finished demo: opening it is the one thing left to do here.
            if st.button("Open it", type="primary", key=f"{_DEMO_KEY}.open"):
                _open_root(folder)
            return

    long_path = dataset_view.long_path_notice(folder, paths.path_length_limit())
    if long_path:
        st.warning(long_path, icon="📏")
    argv = demo_view.demo_argv(folder, kind)
    pane.command_box(pp.command_text(demo_view.RUNNER, argv))
    if st.button(demo_view.button_label(kind), type="primary", key=f"{_DEMO_KEY}.go"):
        refused = pane.invalid(demo_view.RUNNER, argv)
        if refused:
            st.error(f"Not started: {refused}")
        elif pane.is_live(folder):
            st.warning("Another run is writing this folder; not started. Try again once it has finished.")
        else:
            jobs.launch(demo_view.RUNNER, argv, root=folder, command=pp.command_text(demo_view.RUNNER, argv))
            st.rerun()


def _render_unopenable(report, dataset_view) -> None:
    """A path that is not a folder, said once and plainly."""
    if report.root_kind == dataset_view.ROOT_MISSING:
        st.error(
            f"There is no folder at `{report.root}` on this machine. Check the "
            "path for a typo, or use **📂 Browse…** to find it.",
            icon="🚫",
        )
    else:
        st.error(
            f"`{report.root}` is a file, not a folder. RISE UP opens the "
            "folder that holds a dataset, not one of the files inside it.",
            icon="🚫",
        )


# --- the capability report --------------------------------------------------


def _render_capabilities(dataset_view, capabilities, report) -> None:
    """The headline: what you can do, then what to do about the rest.

    Blocked capabilities are grouped by the one thing that would unlock them,
    because they usually share it: a folder with no canonical tables blocks
    two at once, and two refusals read as two problems.
    :func:`riseup.viz.views.dataset.unlocks` does the grouping, so which
    capabilities share a fate is a tested statement rather than a layout. The
    one specific a remedy cannot say (which tables, which file types) is
    carried on the group and shown under it, so nothing needs a list of
    reasons of its own.

    An unavailable capability with no reason is a bug, and always was.

    **Three colours, because there are three kinds of statement.** What you can
    do is green; what is not available *yet* is amber, and carries the one
    thing that would change that; what is unavailable with nothing to be done
    about it is blue. Red would read as "something is broken" for a folder that
    is merely incomplete.
    """
    available = [c for c in capabilities if c.available]
    blocked = [c for c in capabilities if not c.available]

    if available:
        lines = [f"- {dataset_view.available_words(c, report)}" for c in available]
        st.success("You can:\n\n" + "\n".join(lines), icon="✅")
        for capability in available:
            note = dataset_view.caveat_words(capability)
            if note:
                st.caption(note)

    for unlock in dataset_view.unlocks(capabilities):
        body = f"**Not yet: {unlock.summary}**\n\n{unlock.remedy}"
        if unlock.details:
            body += "\n\n" + " ".join(unlock.details)
        st.warning(body, icon="🔒")

    # Blocked, but by nothing the reader could add to the folder. Said plainly
    # rather than dressed up as a task they cannot complete.
    for capability in blocked:
        if capability.cause is None:
            reason = capability.reason or ""
            st.info(f"**Not with this dataset: {capability.name}**\n\n"
                    f"{reason[:1].upper()}{reason[1:]}.", icon="ℹ️")


# --- the three files and the store ------------------------------------------


def _render_description(report, dataset_view) -> None:
    st.subheader("Dataset description")
    if not report.description_present:
        st.markdown(
            "No `dataset_description.json` here: a small file giving the dataset "
            "a short name and saying how its tables are saved. RISE UP needs it "
            "before it can build canonical tables or run experiments in this folder."
        )
    else:
        facts = dataset_view.description_words(report)
        if facts:
            st.markdown(" · ".join(facts))
        needed, optional = dataset_view.missing_description_words(report)
        # Only where the file exists: listing every key as missing under a
        # sentence saying the file is not there says the same thing twice.
        if needed:
            st.warning(
                "Missing, and needed before RISE UP can build tables or run experiments "
                "here: " + ", ".join(needed) + "."
            )
        if optional:
            st.caption("Not given: " + ", ".join(optional) + ".")
        if report.deployment_regime is None:
            st.caption(
                "Not saying how devices were deployed is allowed: RISE UP then "
                "leaves it to the recordings to show whether a gap means the "
                "device was not worn, or had not been issued yet."
            )
    for problem in report.description_problems:
        st.error(problem)


def _render_participants(report) -> None:
    st.subheader("Participants")
    if report.participants_problems:
        if not report.participants_present:
            st.markdown("No participants file here.")
        else:
            # The file is there and cannot be used: the gate's own messages say
            # exactly why, and they are what a person repairing it needs.
            for problem in report.participants_problems:
                st.warning(problem)
        # A label file is read without the participants file, so a root holding
        # some keeps its clinical labels.
        n_label_files = len(report.label_files)
        cannot = (
            "is group people by what this file records. The "
            f"{n_label_files} label file{'s' if n_label_files != 1 else ''} this dataset "
            "holds can still be used as clinical labels."
            if n_label_files else "is group people or use clinical labels."
        )
        st.caption(
            "RISE UP never creates this file. Without it you can still view "
            "each participant's recordings, because the canonical tables carry "
            "the participant ids themselves; what you cannot do " + cannot
        )
    if report.participants_filename is None:
        return

    st.markdown(
        f"`{report.participants_filename}` · "
        f"**{plural(report.n_participants_rows or 0, 'row')}** · "
        f"**{plural(report.n_participants_supplied or 0, 'participant')}** · "
        f"**{plural(len(report.participants_columns), 'column')}**"
    )
    if report.n_participants_rows and report.n_participants_supplied:
        if report.n_participants_rows > report.n_participants_supplied:
            st.caption(
                "More rows than participants, so some people have more than one "
                "row: one row per visit."
            )

    if report.grouping_candidates:
        st.markdown(
            f"**{len(report.grouping_candidates):,} of those "
            f"{len(report.participants_columns):,} columns could group this "
            "cohort**: each has a few values that many people share, such as "
            "sex or study arm. The rest are empty, the same for everybody, "
            "different for everybody, dates, measurements or free text."
        )
        with st.expander("Which columns can group this cohort"):
            _bullets(report.grouping_candidates)
    else:
        st.markdown(
            "**Nothing here divides the cohort.** Grouping needs a column with "
            "a few values that many people share, such as sex or study arm; "
            "every column here is empty, the same for everybody, different "
            "for everybody, a date, a measurement or free text."
        )

    if not report.participants_dictionary_present:
        st.caption(
            "No `participants.json` data dictionary. Unannotated column names can become cryptic "
            "months later, even to you."
        )

    if report.invalid_identifier_count:
        st.error(
            f"{plural(report.invalid_identifier_count, 'participant id')} "
            f"{'contains' if report.invalid_identifier_count == 1 else 'contain'} "
            f"characters RISE UP cannot use: ids become filenames "
            f"and path segments, so a space, a `/` or an accent produces a wrong "
            f"or unwritable path. Renaming them is up to you."
        )
        # Shown on request: a person repairing their own spreadsheet needs to
        # see which ids. The schema gate deliberately does not echo them, because
        # its text travels further than this page does.
        with st.expander("Show the offending ids"):
            _bullets(report.invalid_identifiers)


def _render_store(report, dataset_view) -> None:
    st.subheader("Canonical tables")
    if not report.table_states:
        # What to do about it is in the box at the top of the page; this says
        # what the tables are, once.
        st.markdown(
            "No canonical tables here yet. They are the one tidy format every "
            "other part of RISE UP reads, whatever device the data came from."
        )
        return

    unfinished = report.last_build.unfinished
    if unfinished:
        # The tables' own states cannot say which build wrote them; the build record can.
        members = (dataset_view.store_membership(report.root, state.filesystem())
                   if report.last_build.state == canonical.BUILD_STOPPED else None)
        st.warning(dataset_view.unfinished_build_words(report.last_build, members), icon="⚠️")
    if dataset_view.all_tables_finished(report):
        st.markdown("✅ **All finished, and safe to read:**")
        _bullets(dataset_view.tables_in_words(report), code=False)
    else:
        for entry in report.table_states:
            icon, wording = _STATE_PRESENTATION[dataset_view.shown_state(entry.state, report.last_build)]
            st.markdown(f"{icon} **{entry.label}**: {wording}")

    if report.n_participants_in_store is not None:
        st.caption(
            f"{plural(report.n_participants_in_store, 'participant')} in the canonical tables"
            + (f" · {size_words(report.store_bytes)} on disk" if report.store_bytes else "")
        )

    signals, measures, also = dataset_view.signals_in_words(report.populated_epoch_columns)
    if signals:
        st.markdown("**Signals measured**")
        _bullets(signals, code=False)
    if measures:
        st.caption("Quality measures: " + ", ".join(measures) + ".")
    if also:
        st.caption("Also recorded: " + ", ".join(also) + ".")
    # A signal the recordings hold and the last build left out is not processed yet; the rest are not measured.
    unprocessed_columns = dataset_view.unprocessed_columns(report)
    unprocessed, _, _ = dataset_view.signals_in_words(unprocessed_columns)
    if unprocessed:
        with st.expander(f"{dataset_view.NOT_PROCESSED_TITLE}: {plural(len(unprocessed), 'signal')}"):
            st.caption(dataset_view.NOT_PROCESSED_WORDS)
            _bullets(unprocessed, code=False)
    unmeasured, _, _ = dataset_view.signals_in_words(
        [c for c in report.empty_epoch_columns if c not in unprocessed_columns])
    if unmeasured:
        with st.expander(f"{dataset_view.NOT_MEASURED_TITLE}: {plural(len(unmeasured), 'signal')}"):
            st.caption(dataset_view.NOT_MEASURED_WORDS)
            _bullets(unmeasured, code=False)

    if report.feature_configs:
        st.markdown("**Features already computed**")
        _bullets(_feature_set_lines(report), code=False)

    for problem in report.store_problems:
        st.warning(problem)


def _feature_set_lines(report) -> list[str]:
    """Each feature set in words, with its state (``views.features.set_line``).

    The words come from each set's own ``config.json``; a set whose
    configuration cannot be read keeps the folder name it is listed by.
    """
    try:
        sets = {s.slug: s for s in cache.feature_sets(report.root, state.filesystem())}
    except (ValueError, OSError):
        sets = {}
    return [features_view.set_line(sets[slug]) if slug in sets else f"`{slug}`"
            for slug in report.feature_configs]


def _render_rest_of_root(report) -> None:
    # Both of these are tail detail: worth having, and not worth the room they
    # take on first read. Folded, they are one line each until asked for.
    if report.sourcedata_extensions:
        total = sum(n for _, n in report.sourcedata_extensions)
        with st.expander(f"Original recordings: {plural(total, 'file')}"):
            st.caption("By file extension, most frequent first.")
            _bullets(
                [f"`{ext}`: {plural(n, 'file')}" for ext, n in report.sourcedata_extensions],
                code=False,
            )

    if report.unrecognised_entries:
        with st.expander(
            f"Also in this folder: {plural(len(report.unrecognised_entries), 'item')}"
        ):
            st.caption(
                "Not part of what RISE UP expects a dataset folder to hold. "
                "Reported here for your reference:"
            )
            _bullets(report.unrecognised_entries)
